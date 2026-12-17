"""MERIDIAN v0.9: Universal Multi-Scale Particle-Mesh Manifold Embedding.

Unified continuous formulation with zero dataset-specific tuning knobs:
  1. Multi-scale hybrid local affinities (50/50 Shannon-Gaussian on 4k shell +
     sharp fuzzy exponential on k neighbors) with exact Student-t KL + coercive
     pseudo-Huber tail and outlier-safe robust quantile particle-mesh FFT repulsion.
  2. Scale-balanced Gauss-developable point-to-landmark and mass-weighted
     patch-centroid correlation (unrolling flat coiled sheets while preserving
     global pairwise and centroid geometry across arbitrary high-D data).
  3. Dimensionless self-stopping Jacobs momentum optimizer (shared by fit() and
     incremental partial_fit()) followed by per-chart local intrinsic-dimension
     overlapping Morton chart refinement (nu_c = 1 + w_iso_c).
  4. Streaming dense & sparse CSR megascale atlas + zero-drift online transform().
"""
from __future__ import annotations

import math
import pickle
import threading
import numpy as np
import torch

from ._macro import macro_target, pair_scale
from ._metrics import (
    normalize_rows_float32,
    parse_precomputed_fit,
    parse_precomputed_query,
    preprocess_fit,
    preprocess_fit_stats,
    preprocess_transform,
    validate_metric,
)
from .geodesic import compute_developable_macro_metric
from .ood import fit_ood_state, fit_open_space, place_queries_with_diagnostics
from .primitives import (
    build_soft_barycenter_weights,
    burer_monteiro_init,
    calibrate_hybrid_affinities,
    density_tempered_seeding,
    fft_cauchy_repulsion_2d,
    get_device,
    ivf_knn,
)


_CUDA_GRAPH_TLS = threading.local()


def _get_cuda_graph_ctx(dev: torch.device):
    """Return a thread-local (pool, stream) kept alive by a 1-op anchor graph.

    Keeping one tiny anchor graph on the pool guarantees PyTorch's caching allocator
    use_count stays >= 1 across repeated capture/reset cycles, preventing both
    per-fit reserved-VRAM growth and PyTorch's pool-reuse assertion.
    """
    di = dev.index if dev.index is not None else torch.cuda.current_device()
    cache = getattr(_CUDA_GRAPH_TLS, "ctx", None)
    if cache is None:
        cache = {}
        _CUDA_GRAPH_TLS.ctx = cache
    entry = cache.get(di)
    if entry is not None:
        return entry[0], entry[1]
    with torch.cuda.device(dev):
        g_pool = torch.cuda.graph_pool_handle()
        s_cap = torch.cuda.Stream(device=dev)
        anchor_t = torch.empty(1, device=dev, dtype=torch.float32)
        anchor_g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s_cap):
            anchor_g.capture_begin(pool=g_pool)
            anchor_t.zero_()
            anchor_g.capture_end()
    cache[di] = (g_pool, s_cap, anchor_g, anchor_t)
    return g_pool, s_cap


def _compute_barycenters(
    Y: torch.Tensor, lm_idx: torch.Tensor, B_vals: torch.Tensor, lm_mass: torch.Tensor
) -> torch.Tensor:
    M = lm_mass.shape[0]
    d = Y.shape[1]
    Z = torch.zeros((M, d), device=Y.device, dtype=Y.dtype)
    for c in range(lm_idx.shape[1]):
        Z.index_add_(0, lm_idx[:, c], Y * B_vals[:, c].unsqueeze(1))
    return Z / torch.clamp(lm_mass, min=1e-8).unsqueeze(1)


def _macro_cauchy_grad(
    Z: torch.Tensor, d_hat: torch.Tensor, W_base: torch.Tensor,
    r0_override: torch.Tensor | None = None,
):
    """Scale-invariant Cauchy KL macro gradient used when opt-in compression > 0."""
    from ._macro import pair_scale_tensor
    M0 = Z.shape[0]
    with torch.no_grad():
        z_norm = (Z * Z).sum(dim=1)
        r2 = torch.clamp(z_norm.unsqueeze(1) + z_norm.unsqueeze(0) - 2.0 * (Z @ Z.T), min=0.0)
        r2.fill_diagonal_(0.0)
        r = torch.sqrt(r2 + 1e-12)
        step = 1 if M0 <= 512 else max(1, M0 // 256)
        if Z.is_cuda:
            R0 = r0_override.clamp_min(1e-4) if r0_override is not None else pair_scale_tensor(r[::step, ::step], W_base[::step, ::step], floor=1e-6).clamp_min(1e-4)
        else:
            R0 = max(pair_scale(r[::step, ::step], W_base[::step, ::step], floor=1e-6), 1e-4)
        inv_R02 = 1.0 / (R0 * R0)
        r_hat2 = r2 * inv_R02
        d_hat2 = d_hat * d_hat
        W_sum = torch.clamp(W_base.sum(), min=1e-12)
        coeff = (r_hat2 - d_hat2) / ((r_hat2 + 0.25) * (1.0 + r_hat2) * (1.0 + d_hat2))
        coeff = W_base * coeff * (4.0 * inv_R02 / W_sum)
        row_s = coeff.sum(dim=1, keepdim=True)
        grad_Z = row_s * Z - (coeff @ Z)
    return grad_Z, R0


def _project_macro(z: torch.Tensor, force: torch.Tensor, mass_fraction: torch.Tensor) -> torch.Tensor:
    """Remove translation and radial dilation from a patch-level force."""
    weighted_mean = (mass_fraction * force).sum(dim=0, keepdim=True)
    force = force - weighted_mean
    z_centered = z - (mass_fraction * z).sum(dim=0, keepdim=True)
    denom = (mass_fraction * z_centered.square()).sum()
    if denom > 1e-12:
        radial = (mass_fraction * force * z_centered).sum() / denom
        force = force - radial * z_centered
    return force


def _intrinsic_dim_w2d(
    knn_dists: torch.Tensor, valid: torch.Tensor | None = None, n_components: int = 2
) -> tuple[float, float]:
    """Levina-Bickel intrinsic dimension and smooth isometry weight w_iso = min(1, (d / d_hat)^d)."""
    with torch.no_grad():
        N, k = knn_dists.shape
        if k < 3:
            return float(n_components), 1.0
        if valid is None:
            rk = knn_dists[:, -1].clamp_min(1e-12)
            dup_cut = 2e-3 * rk.unsqueeze(1)
            d_pos = knn_dists[:, :-1]
            v_pos = d_pos > dup_cut
            log_ratios = torch.where(v_pos, torch.log(rk.unsqueeze(1) / d_pos.clamp_min(1e-12)), torch.zeros_like(d_pos))
            cnt = v_pos.sum(dim=1).clamp_min(1).float()
            good = (v_pos.sum(dim=1) > 0) & (rk > 1e-12)
            inv_d = log_ratios.sum(dim=1) / cnt
        else:
            d_valid = torch.where(valid, knn_dists, torch.zeros_like(knn_dists))
            rk = d_valid.max(dim=1).values.clamp_min(1e-12)
            dup_cut = 2e-3 * rk.unsqueeze(1)
            v_pos = valid & (knn_dists > dup_cut) & (knn_dists < rk.unsqueeze(1) * (1.0 - 1e-6))
            log_ratios = torch.where(v_pos, torch.log(rk.unsqueeze(1) / knn_dists.clamp_min(1e-12)), torch.zeros_like(knn_dists))
            cnt = v_pos.sum(dim=1).clamp_min(1).float()
            good = (v_pos.sum(dim=1) > 0) & (rk > 1e-12)
            inv_d = log_ratios.sum(dim=1) / cnt

        if bool(good.any()):
            mean_inv = float(inv_d[good].mean().item())
            d_hat = max(1.0, min(200.0, 1.0 / max(mean_inv, 1e-6)))
        else:
            d_hat = float(n_components)
        d = float(n_components)
        w_iso = min(1.0, (d / max(d, d_hat)) ** d)
        return d_hat, w_iso


def _run_optimization(
    *,
    Y: torch.Tensor,
    N: int,
    out_dim: int,
    dev: torch.device,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    edge_w: torch.Tensor,
    lm_idx: torch.Tensor,
    B_vals: torch.Tensor,
    lm_mass: torch.Tensor,
    lm_pts: torch.Tensor | None,
    B_tgt: torch.Tensor | None,
    has_patch: bool,
    W_p: torch.Tensor | None,
    Bp_mat: torch.Tensor | None,
    inv_m_norm: torch.Tensor | None,
    comp: float,
    target_comp: torch.Tensor | None,
    W_comp: torch.Tensor | None,
    n_total: int,
    n_early: int,
    ramp_steps: float,
    early_exag: float,
    gamma_macro: float,
    grid_size: int,
    core: bool,
    seed: int,
    warm_start: bool = False,
    self_stop_tol: float = 5e-4,
    mass_pt: torch.Tensor | None = None,
    B_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unified Phase-A/B particle-mesh Student-t KL + landmark/patch correlation optimizer.

    Shared identically by MERIDIAN._fit_reference() (cold start with Phase A) and
    _incremental._warm_relax_reference() (warm start in Phase B only).
    """
    is_cuda = dev.type == "cuda"
    use_global = gamma_macro > 0.0 and B_tgt is not None and lm_pts is not None
    L = int(lm_pts.shape[0]) if lm_pts is not None else 0

    if out_dim == 3:
        from ._nd import _fft_cauchy_repulsion_3d_impl
    elif out_dim > 3:
        from ._nd import rff_cauchy_repulsion_nd

    attraction = None
    landmarks = None
    if dev.type == "cpu" and out_dim in (2, 3):
        from ._cpu import Attraction, Landmarks, jacobs_step_cpu, lmc_grad_bal_cpu
        if edge_src.numel() > 0:
            attraction = Attraction(N, edge_src, edge_dst, edge_w)
        landmarks = Landmarks(lm_idx, B_vals, lm_mass)
    elif dev.type == "cpu":
        from ._cpu import jacobs_step_cpu, lmc_grad_bal_cpu

    cuda_att = None
    grad_att_buf = None
    g_pt_buf = None
    sums3 = None
    bary_reduce_cuda = None
    inv_lm_mass = (1.0 / lm_mass.clamp_min(1e-8)).contiguous()
    z_live_buf = torch.empty((int(lm_mass.shape[0]), out_dim), device=dev, dtype=Y.dtype) if is_cuda else None
    g_patch_buf = torch.empty((int(lm_mass.shape[0]), out_dim), device=dev, dtype=Y.dtype) if is_cuda else None
    B_vals_w = (B_vals * mass_pt.unsqueeze(1)).contiguous() if mass_pt is not None else B_vals
    w_frac = (mass_pt / mass_pt.sum().clamp_min(1e-12)).unsqueeze(1) if mass_pt is not None else None
    inv_mass_col = (1.0 / mass_pt.clamp_min(1e-6)).unsqueeze(1) if mass_pt is not None else None
    if is_cuda:
        from ._opt_cuda import (
            CudaAttraction,
            bary_reduce_cuda as _bary_reduce_cuda,
            bary_spread_cuda,
            jacobs_step_cuda,
            lmc_grad_bal_cuda,
        )
        bary_reduce_cuda = _bary_reduce_cuda
        if out_dim in (2, 3) and edge_src.numel() > 0:
            cuda_att = CudaAttraction(N, edge_src, edge_dst, edge_w)
            grad_att_buf = torch.empty_like(Y)
        if use_global and out_dim in (2, 3):
            g_pt_buf = torch.empty_like(Y)
            sums3 = torch.empty(3, device=dev, dtype=torch.float64)


    vel = torch.zeros_like(Y)
    gains = torch.ones_like(Y)
    lr = max(float(N) / 12.0, 1.0)
    w_glob_eff = 4.8 * gamma_macro
    w_patch_eff = 1.5 * gamma_macro
    G_main_2d = min(int(grid_size), 256) if N <= 16384 else int(grid_size)
    grid_3d = min(int(grid_size), 64)
    box_cache: dict = {}

    mom_switch = min(15, n_total // 3) if warm_start else (n_early + 25)
    refresh_until = 20 if warm_start else (n_early + 60)
    stop_after = 20 if warm_start else (n_early + max(100, int(math.ceil(ramp_steps)) + 50))
    steady_after = max(mom_switch, refresh_until, (0 if warm_start else n_early + int(math.ceil(ramp_steps))))
    settled = 0
    can_graph = (
        is_cuda
        and out_dim in (2, 3)
        and B_mask is None
        and (comp == 0.0)
        and (bary_reduce_cuda is not None)
        and (not torch.cuda.is_current_stream_capturing())
    )
    cuda_graph: torch.cuda.CUDAGraph | None = None
    graph_failed = False

    def _run_steady_phase_b_step():
        if out_dim == 2:
            gr, _ = fft_cauchy_repulsion_2d(
                Y, grid_size=G_main_2d, beta_rep=1.0, return_grid=False,
                mass_pt=mass_pt, core=core, box_cache=box_cache, refresh_box=False,
                exact_small=True,
            )
            zp3, mh3 = 1.0, 0.0
        else:
            gr, zp3, mh3, _ = _fft_cauchy_repulsion_3d_impl(
                Y, grid_size=grid_3d, beta_rep=1.0, return_grid=False,
                mass_pt=mass_pt, core=core, box_cache=box_cache, refresh_box=False,
                exact_small=True,
            )
        use_p3m = out_dim == 3 and not core and (isinstance(mh3, torch.Tensor) or mh3 > 0.0)
        if cuda_att is not None:
            if use_p3m:
                z_den = zp3.clamp_min(1e-6) if isinstance(zp3, torch.Tensor) else torch.tensor(max(float(zp3), 1e-6), device=dev, dtype=torch.float32)
                rsc_vec = (-4.0 / z_den).reshape(1).contiguous()
                h3_vec = mh3.reshape(1).contiguous() if isinstance(mh3, torch.Tensor) else torch.tensor([float(mh3)], device=dev, dtype=torch.float32)
                cuda_att.with_cauchy_p3m_3d(Y, 4.0, 0.010, rsc_vec, h3_vec, grad_att_buf, gr)
            else:
                cuda_att(Y, 4.0, grad_att_buf, c_tail=0.010)
            g = grad_att_buf + gr
        else:
            g = gr
        if inv_mass_col is not None:
            g.mul_(inv_mass_col)
        if use_global:
            y_lm = Y[lm_pts].contiguous()
            lmc_grad_bal_cuda(Y, y_lm, B_tgt, sums3, g_pt_buf)
            gp = g_pt_buf
            gpb = bary_reduce_cuda(gp, lm_idx, B_vals_w, inv_lm_mass, g_patch_buf)
            bary_spread_cuda(gpb, lm_idx, B_vals, gp, alpha_self=0.5, alpha_spread=0.5)
            if w_frac is not None:
                gp.sub_((w_frac * gp).sum(dim=0, keepdim=True))
            else:
                gp.sub_(gp.mean(dim=0, keepdim=True))
            g.add_(gp, alpha=w_glob_eff)
            if has_patch and W_p is not None and Bp_mat is not None and inv_m_norm is not None:
                zl = bary_reduce_cuda(Y, lm_idx, B_vals_w, inv_lm_mass, z_live_buf)
                zn = (zl * zl).sum(dim=1)
                rz_d = torch.sqrt((zn.unsqueeze(1) + zn.unsqueeze(0) - 2.0 * (zl @ zl.T)).clamp_min_(0.0) + 1e-6)
                az = torch.sqrt(rz_d + 1e-2)
                az_c = az - (W_p * az).sum()
                sz = torch.sqrt((W_p * az_c.square()).sum() + 1e-12)
                rc = (W_p * az_c * Bp_mat).sum() / sz
                wz = (-W_p * (Bp_mat - rc * (az_c / sz))) / (az * (rz_d + 1e-2))
                gz = (wz.sum(dim=1, keepdim=True) * zl - (wz @ zl)) * inv_m_norm
                bary_spread_cuda(gz, lm_idx, B_vals, g, alpha_self=1.0, alpha_spread=w_patch_eff)
        jacobs_step_cuda(Y, vel, gains, g.contiguous(), lr, 0.8)
        if w_frac is not None:
            Y.sub_((w_frac * Y).sum(dim=0, keepdim=True))
        else:
            Y.sub_(Y.mean(dim=0, keepdim=True))

    Y = Y.contiguous()
    for epoch in range(1, n_total + 1):
        if not warm_start and epoch == n_early + 1:
            vel.zero_()
            gains.fill_(1.0)
        phase_b = True if warm_start else (epoch > n_early)
        att_scale = 4.0 if phase_b else (4.0 * early_exag)
        c_tail = 0.010 if phase_b else 0.0
        mom = 0.5 if epoch <= mom_switch else 0.8
        refresh = (epoch <= refresh_until) or ((epoch % 8) == 1)
        if can_graph and (not graph_failed) and (not refresh) and epoch > steady_after:
            ran_step = False
            if cuda_graph is not None:
                with torch.cuda.device(dev):
                    cuda_graph.replay()
                ran_step = True
            else:
                try:
                    # Capture on a dedicated non-default stream (required by PyTorch CUDAGraph API)
                    from ._opt_cuda import _get_driver
                    if _get_driver() is None or (cuda_att is None and edge_src.numel() > 0):
                        raise RuntimeError("CUDA graph unavailable")
                    with torch.cuda.device(dev):
                        g_pool, s_cap = _get_cuda_graph_ctx(dev)
                        s_cap.wait_stream(torch.cuda.current_stream(dev))
                        with torch.cuda.stream(s_cap):
                            _run_steady_phase_b_step()
                        torch.cuda.current_stream(dev).wait_stream(s_cap)
                        ran_step = True
                        g_cap = torch.cuda.CUDAGraph()
                        with torch.cuda.stream(s_cap):
                            g_cap.capture_begin(pool=g_pool)
                            try:
                                _run_steady_phase_b_step()
                            finally:
                                g_cap.capture_end()
                        cuda_graph = g_cap
                except RuntimeError:
                    graph_failed = True
                    cuda_graph = None
            if ran_step:
                if self_stop_tol > 0.0 and epoch >= stop_after and (epoch % 10) == 0:
                    if w_frac is not None:
                        v_rms = float(torch.sqrt((w_frac.squeeze(1) * (vel * vel).sum(dim=1)).sum()).item())
                        y_rms = max(float(torch.sqrt((w_frac.squeeze(1) * (Y * Y).sum(dim=1)).sum()).item()), 1e-6)
                    else:
                        v_rms = float(torch.sqrt((vel * vel).sum(dim=1).mean()).item())
                        y_rms = max(float(torch.sqrt((Y * Y).sum(dim=1).mean()).item()), 1e-6)
                    if (v_rms / y_rms) < self_stop_tol:
                        settled += 1
                        if settled >= 3:
                            break
                    else:
                        settled = 0
                continue

        # (a) Repulsion: exact O(N^2) GEMM for small N on CUDA, robust quantile FFT mesh above
        mesh_h3 = 0.0
        z_part3 = 1.0
        if out_dim == 2:
            G_cur = G_main_2d if phase_b else min(128, G_main_2d)
            grad_rep, _ = fft_cauchy_repulsion_2d(
                Y, grid_size=G_cur, beta_rep=1.0, return_grid=False,
                mass_pt=mass_pt, core=core, box_cache=box_cache, refresh_box=refresh,
                exact_small=True,
            )
        elif out_dim == 3:
            G_cur3 = grid_3d if phase_b else min(32, grid_3d)
            grad_rep, z_part3, mesh_h3, _ = _fft_cauchy_repulsion_3d_impl(
                Y, grid_size=G_cur3, beta_rep=1.0, return_grid=False,
                mass_pt=mass_pt, core=core, box_cache=box_cache, refresh_box=refresh,
                exact_small=True,
            )
        else:
            grad_rep, _ = rff_cauchy_repulsion_nd(
                Y, beta_rep=1.0, mass_pt=mass_pt, seed=seed, epoch=epoch,
            )

        # (b) Exact Student-t + coercive pseudo-Huber k-NN attraction (+ 3D Cauchy P3M correction)
        use_p3m_3d = (
            phase_b
            and out_dim == 3
            and not core
            and (isinstance(mesh_h3, torch.Tensor) or mesh_h3 > 0.0)
        )
        if edge_src.numel() == 0:
            grad_att = torch.zeros_like(Y)
        elif attraction is not None:
            if use_p3m_3d:
                p3m_scale = -4.0 / max(float(z_part3), 1e-6)
                grad_att, grad_p3m = attraction.with_cauchy_p3m_3d(
                    Y, att_scale, c_tail, p3m_scale, float(mesh_h3),
                )
                grad_rep = grad_rep + grad_p3m
            else:
                grad_att = attraction(Y, att_scale, c_tail=c_tail)
        elif cuda_att is not None:
            Y_c = Y.contiguous()
            if use_p3m_3d:
                z_den = z_part3.clamp_min(1e-6) if isinstance(z_part3, torch.Tensor) else torch.tensor(max(float(z_part3), 1e-6), device=dev, dtype=torch.float32)
                rsc_vec = (-4.0 / z_den).reshape(1).contiguous()
                h3_vec = mesh_h3.reshape(1).contiguous() if isinstance(mesh_h3, torch.Tensor) else torch.tensor([float(mesh_h3)], device=dev, dtype=torch.float32)
                ok_att = cuda_att.with_cauchy_p3m_3d(Y_c, att_scale, c_tail, rsc_vec, h3_vec, grad_att_buf, grad_rep)
            else:
                ok_att = cuda_att(Y_c, att_scale, grad_att_buf, c_tail=c_tail)
            if ok_att:
                grad_att = grad_att_buf
            else:
                diff_e = Y[edge_src] - Y[edge_dst]
                r2_e = (diff_e * diff_e).sum(dim=1, keepdim=True)
                inv_e = 1.0 / (1.0 + r2_e)
                f_e = (att_scale * edge_w.unsqueeze(1) * (inv_e + c_tail * torch.sqrt(inv_e))) * diff_e
                grad_att = torch.zeros_like(Y).index_add_(0, edge_src, f_e)
                if use_p3m_3d:
                    invh_e = 1.0 / (1.0 + mesh_h3 * mesh_h3 + r2_e)
                    z_den = z_part3.clamp_min(1e-6) if isinstance(z_part3, torch.Tensor) else max(float(z_part3), 1e-6)
                    grad_rep.index_add_(0, edge_src, ((-4.0 / z_den) * (inv_e * inv_e - invh_e * invh_e)) * diff_e)
        else:
            diff_e = Y[edge_src] - Y[edge_dst]
            r2_e = (diff_e * diff_e).sum(dim=1, keepdim=True)
            inv_e = 1.0 / (1.0 + r2_e)
            f_e = (att_scale * edge_w.unsqueeze(1) * (inv_e + c_tail * torch.sqrt(inv_e))) * diff_e
            grad_att = torch.zeros_like(Y).index_add_(0, edge_src, f_e)
            if use_p3m_3d:
                invh_e = 1.0 / (1.0 + mesh_h3 * mesh_h3 + r2_e)
                z_den = z_part3.clamp_min(1e-6) if isinstance(z_part3, torch.Tensor) else max(float(z_part3), 1e-6)
                grad_rep.index_add_(0, edge_src, ((-4.0 / z_den) * (inv_e * inv_e - invh_e * invh_e)) * diff_e)

        grad = grad_att + grad_rep
        if inv_mass_col is not None:
            # Exact Wasserstein-2 (mass-metric) natural-gradient preconditioning:
            # divides the local KL gradient (proportional to mass_pt) by mass_pt so dense
            # and rare atlas atoms share uniform O(1/A) step sizes under lr = A / 12.
            grad.mul_(inv_mass_col)

        # (c) Unified Coherent Point-to-Landmark & Mass-Weighted Patch-Centroid Correlation
        if phase_b and use_global:
            ramp = 1.0 if warm_start else min(1.0, float(epoch - n_early) / ramp_steps)
            Y_lm = Y[lm_pts].contiguous()
            if B_mask is not None:
                # Exact masked landmark correlation for disconnected precomputed graphs:
                # unreachable pairs are strictly excluded from mu_a, sig_a, r_c, and g_pt.
                diff_l = Y.unsqueeze(1) - Y_lm.unsqueeze(0)
                R_l = torch.sqrt((diff_l * diff_l).sum(dim=-1) + 1e-6)
                A_l = torch.sqrt(R_l + 1e-2)
                mf = B_mask.to(torch.float32)
                cnt_m = mf.sum().clamp_min(1.0)
                mu_a = (A_l * mf).sum() / cnt_m
                A_c = (A_l - mu_a) * mf
                sig_a = torch.sqrt((A_c * A_c).sum() / cnt_m + 1e-12)
                r_c = ((A_c * B_tgt).sum() / cnt_m) / sig_a
                w_l = (-(B_tgt - r_c * (A_c / sig_a)) * mf / cnt_m) / (2.0 * A_l * (R_l + 1e-2))
                g_pt = (w_l.unsqueeze(-1) * diff_l).sum(dim=1)
            elif is_cuda and g_pt_buf is not None and lmc_grad_bal_cuda(Y.contiguous(), Y_lm, B_tgt, sums3, g_pt_buf):
                g_pt = g_pt_buf
            elif dev.type == "cpu":
                g_pt = lmc_grad_bal_cpu(Y.contiguous(), Y_lm, B_tgt)
            else:
                diff_l = Y.unsqueeze(1) - Y_lm.unsqueeze(0)
                R_l = torch.sqrt((diff_l * diff_l).sum(dim=-1) + 1e-6)
                A_l = torch.sqrt(R_l + 1e-2)
                A_c = A_l - A_l.mean()
                sig_a = torch.sqrt((A_c * A_c).mean() + 1e-12)
                r_c = (A_c * B_tgt).mean() / sig_a
                w_l = (-(B_tgt - r_c * (A_c / sig_a)) / float(N * L)) / (2.0 * A_l * (R_l + 1e-2))
                g_pt = (w_l.unsqueeze(-1) * diff_l).sum(dim=1)

            if is_cuda:
                g_patch_b = bary_reduce_cuda(g_pt, lm_idx, B_vals_w, inv_lm_mass, g_patch_buf)
                if g_patch_b is None:
                    g_patch_b = _compute_barycenters(g_pt, lm_idx, B_vals_w, lm_mass)
                if bary_spread_cuda(g_patch_b, lm_idx, B_vals, g_pt, alpha_self=0.5, alpha_spread=0.5):
                    g_mac = g_pt
                else:
                    g_mac = 0.5 * g_pt + 0.5 * (B_vals.unsqueeze(2) * g_patch_b[lm_idx]).sum(dim=1)
            elif landmarks is not None and mass_pt is None:
                g_patch_b = landmarks.reduce(g_pt)
                g_mac = 0.5 * g_pt + 0.5 * landmarks.spread(g_patch_b)
            else:
                g_patch_b = _compute_barycenters(g_pt, lm_idx, B_vals_w, lm_mass)
                g_mac = 0.5 * g_pt + 0.5 * (B_vals.unsqueeze(2) * g_patch_b[lm_idx]).sum(dim=1)
            if w_frac is not None:
                g_mac.sub_((w_frac * g_mac).sum(dim=0, keepdim=True))
            else:
                g_mac.sub_(g_mac.mean(dim=0, keepdim=True))
            grad.add_(g_mac, alpha=w_glob_eff * (1.0 - comp) * ramp)

            if has_patch and W_p is not None and Bp_mat is not None and inv_m_norm is not None:
                if is_cuda:
                    Z_live = bary_reduce_cuda(Y, lm_idx, B_vals_w, inv_lm_mass, z_live_buf)
                    if Z_live is None:
                        Z_live = _compute_barycenters(Y, lm_idx, B_vals_w, lm_mass)
                elif landmarks is not None and mass_pt is None:
                    Z_live = landmarks.reduce(Y)
                else:
                    Z_live = _compute_barycenters(Y, lm_idx, B_vals_w, lm_mass)
                zn = (Z_live * Z_live).sum(dim=1)
                Rz = torch.sqrt((zn.unsqueeze(1) + zn.unsqueeze(0) - 2.0 * (Z_live @ Z_live.T)).clamp_min_(0.0) + 1e-6)
                Az = torch.sqrt(Rz + 1e-2)
                Az_c = Az - (W_p * Az).sum()
                sig_z = torch.sqrt((W_p * Az_c.square()).sum() + 1e-12)
                rz = (W_p * Az_c * Bp_mat).sum() / sig_z
                wz = (-W_p * (Bp_mat - rz * (Az_c / sig_z))) / (Az * (Rz + 1e-2))
                gZ = wz.sum(dim=1, keepdim=True) * Z_live - (wz @ Z_live)
                gZ_pt = gZ * inv_m_norm
                if is_cuda and bary_spread_cuda(gZ_pt, lm_idx, B_vals, grad, alpha_self=1.0, alpha_spread=w_patch_eff * ramp):
                    pass
                elif landmarks is not None:
                    grad.add_(landmarks.spread(gZ_pt), alpha=w_patch_eff * ramp)
                else:
                    grad.add_((B_vals.unsqueeze(2) * gZ_pt[lm_idx]).sum(dim=1), alpha=w_patch_eff * ramp)

                if comp > 0.0 and target_comp is not None and W_comp is not None:
                    g_mc, _ = _macro_cauchy_grad(Z_live, target_comp, W_comp)
                    g_mc_z = g_mc * inv_m_norm
                    if is_cuda and bary_spread_cuda(g_mc_z, lm_idx, B_vals, grad, alpha_self=1.0, alpha_spread=6.0 * comp * gamma_macro * ramp):
                        pass
                    elif landmarks is not None:
                        grad.add_(landmarks.spread(g_mc_z), alpha=6.0 * comp * gamma_macro * ramp)
                    else:
                        grad.add_((B_vals.unsqueeze(2) * g_mc_z[lm_idx]).sum(dim=1), alpha=6.0 * comp * gamma_macro * ramp)

        # (d) Exact Jacobs adaptive-gain momentum update
        lr_cur = (0.5 * lr) if not phase_b else lr
        if is_cuda:
            Y = Y.contiguous()
            if not jacobs_step_cuda(Y, vel, gains, grad.contiguous(), lr_cur, mom):
                same = (grad * vel) < 0.0
                gains = torch.where(same, gains + 0.2, gains * 0.8).clamp_min(0.01)
                vel = mom * vel - lr_cur * (gains * grad)
                Y = Y + vel
        elif dev.type == "cpu":
            jacobs_step_cpu(Y, vel, gains, grad, lr_cur, mom)
        else:
            same = (grad * vel) < 0.0
            gains = torch.where(same, gains + 0.2, gains * 0.8).clamp_min(0.01)
            vel = mom * vel - lr_cur * (gains * grad)
            Y = Y + vel
        if w_frac is not None:
            Y.sub_((w_frac * Y).sum(dim=0, keepdim=True))
        else:
            Y.sub_(Y.mean(dim=0, keepdim=True))

        # (e) Dimensionless self-stopping convergence test (checked every 10 epochs -> zero per-epoch sync)
        if self_stop_tol > 0.0 and epoch >= stop_after and (epoch % 10) == 0:
            if w_frac is not None:
                v_rms = float(torch.sqrt((w_frac.squeeze(1) * (vel * vel).sum(dim=1)).sum()).item())
                y_rms = max(float(torch.sqrt((w_frac.squeeze(1) * (Y * Y).sum(dim=1)).sum()).item()), 1e-6)
            else:
                v_rms = float(torch.sqrt((vel * vel).sum(dim=1).mean()).item())
                y_rms = max(float(torch.sqrt((Y * Y).sum(dim=1).mean()).item()), 1e-6)
            if (v_rms / y_rms) < self_stop_tol:
                settled += 1
                if settled >= 3:
                    break
            else:
                settled = 0

    if cuda_graph is not None:
        with torch.cuda.device(dev):
            cuda_graph.reset()
        cuda_graph = None
    return Y


class MERIDIAN:
    """MERIDIAN v0.9: Universal Multi-Scale Particle-Mesh Manifold Embedding."""

    def __init__(
        self,
        n_neighbors: int = 15,
        n_components: int = 2,
        n_macro: int | None = None,
        n_ivf: int = 1024,
        atlas_size: int = 200_000,
        core: bool = False,
        gamma_macro: float = 1.0,
        early_exag: float = 12.0,
        init_radius: float = 1.0,
        grid_size: int = 512,
        n_epochs: int = 700,
        init: str = "pca",
        n_probe: int = 32,
        alpha_seed: float = 0.5,
        use_geodesic: bool = True,
        metric: str = "euclidean",
        compression: float = 0.0,
        seed: int = 42,
        device: str = "auto",
    ):
        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")
        if isinstance(n_components, bool) or not isinstance(n_components, (int, np.integer)) or int(n_components) < 2:
            raise ValueError(f"n_components must be an integer >= 2, got {n_components!r}")
        if atlas_size < 4:
            raise ValueError(f"atlas_size must be >= 4, got {atlas_size}")
        if grid_size < 4:
            raise ValueError(f"grid_size must be >= 4, got {grid_size}")
        if not (0.0 <= float(compression) < 1.0):
            raise ValueError(f"compression must be in [0, 1), got {compression}")
        self.n_neighbors = n_neighbors
        self.n_components = int(n_components)
        self.n_macro = n_macro
        self.n_ivf = n_ivf
        self.atlas_size = int(atlas_size)
        self.core = core
        self.gamma_macro = gamma_macro
        self.early_exag = early_exag
        self.init_radius = init_radius
        self.grid_size = grid_size
        self.n_epochs = n_epochs
        self.init = init
        self.n_probe = n_probe
        self.alpha_seed = alpha_seed
        self.use_geodesic = use_geodesic
        self.metric = validate_metric(metric)
        self.compression = float(compression)
        self.seed = seed
        self.device_str = device

    @property
    def _shift_ref(self) -> torch.Tensor:
        """Lazily computed open-space offsets (only materialized on demand or for edgeless precomputed rows)."""
        val = self.__dict__.get("_shift_ref_cache")
        if val is None:
            dev = get_device(self.device_str)
            Y_ref = self._Y_ref.to(dev)
            assign = self.__dict__.get("_macro_assign_ref")
            if assign is not None:
                patch = assign.to(dev)
                n_patch = int(self._Z_ref.shape[0])
            elif hasattr(self, "_macro_centroids") and self._macro_centroids is not None and hasattr(self, "_X_ref") and self._X_ref is not None:
                X = self._X_ref.to(dev)
                mc = self._macro_centroids.to(dev)
                patch = torch.cat([torch.cdist(X[i:i + 8192], mc).argmin(1) for i in range(0, len(X), 8192)])
                n_patch = len(mc)
            else:
                patch = torch.zeros(len(Y_ref), device=dev, dtype=torch.long)
                n_patch = 1
            val = fit_open_space(Y_ref, patch, n_patch).detach().cpu()
            self.__dict__["_shift_ref_cache"] = val
        return val

    @_shift_ref.setter
    def _shift_ref(self, value: torch.Tensor | None) -> None:
        self.__dict__["_shift_ref_cache"] = value

    def fit(self, X) -> "MERIDIAN":
        from scipy import sparse

        metric = validate_metric(getattr(self, "metric", "euclidean"))
        if metric == "precomputed":
            return self._fit_reference(X, atlas=False)

        if sparse.issparse(X):
            if X.ndim != 2:
                raise ValueError(f"Expected 2D sparse matrix (N, D), got shape {X.shape}")
            if X.shape[0] < 4:
                raise ValueError(f"MERIDIAN requires at least 4 samples, got N={X.shape[0]}")
            if X.shape[1] < 1:
                raise ValueError("MERIDIAN requires at least one feature.")
            if X.shape[0] > self.atlas_size:
                from .megascale import fit_meridian_megascale
                return fit_meridian_megascale(self, X, atlas_size=self.atlas_size)
            return self._fit_reference(X, atlas=False)

        X_arr = np.asarray(X)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array (N, D), got shape {X_arr.shape}")
        if X_arr.shape[0] < 4:
            raise ValueError(f"MERIDIAN requires at least 4 samples, got N={X_arr.shape[0]}")
        if X_arr.shape[1] < 1:
            raise ValueError("MERIDIAN requires at least one feature.")
        if X_arr.shape[0] > self.atlas_size:
            from .megascale import fit_meridian_megascale
            return fit_meridian_megascale(self, X_arr, atlas_size=self.atlas_size)
        return self._fit_reference(X_arr, atlas=False)

    def _fit_reference(
        self,
        X_arr,
        *,
        atlas: bool,
        population_size: int | None = None,
        sample_weights=None,
        x_mean_override=None,
        x_scale_override: float | None = None,
    ):
        from scipy import sparse

        self._is_atlas = atlas
        out_dim = int(getattr(self, "n_components", 2))
        metric = getattr(self, "metric", "euclidean")
        dev = get_device(self.device_str)
        knn_valid = None
        is_cuda = dev.type == "cuda"
        mass_pt_t: torch.Tensor | None = None
        if sample_weights is not None:
            mass_pt_t = torch.as_tensor(sample_weights, device=dev, dtype=torch.float32).clamp_min(1e-6)

        if metric == "precomputed":
            pre = parse_precomputed_fit(X_arr, self.n_neighbors, self.n_macro, self.alpha_seed, self.seed, dev)
            N = pre["N"]
            k_eff = pre["k_eff"]
            M_macro = pre["M_macro"]
            knn_idx = pre["knn_idx"]
            knn_dists = pre["knn_dists"]
            knn_valid = pre["knn_valid"]
            macro_assign = pre["macro_assign"]
            lm_idx = pre["lm_idx"]
            B_vals = pre["B_vals"]
            lm_mass = pre["lm_mass"]
            D_macro = pre["D_macro"]
            X_t = None
            ivf_centroids = None
            ivf_assign = None
            macro_centroids = None
            self._x_mean = None
            self._x_scale = float(pre["d_scale"])
            self._k_eff = k_eff
            self._n_probe_eff = self.n_probe
            self._n_ref = N
            self._D_macro_ref = D_macro.detach().cpu()
            self._macro_assign_ref = macro_assign.detach().cpu()

            edge_src, edge_dst, edge_w, sigma = calibrate_hybrid_affinities(
                knn_idx, knn_dists, k_local=k_eff, valid=knn_valid
            )
            d_lb, w_2d = _intrinsic_dim_w2d(knn_dists, valid=knn_valid, n_components=out_dim)
            self.intrinsic_dim_ = float(d_lb)
            self._w_iso = float(w_2d)

            alpha_pt = None
            alpha_geo = 0.0
            geo_diag = {"alpha_geo": 0.0, "components": []}
            knn_idx_loc = knn_idx
            knn_dists_loc = knn_dists
        else:
            # Chunked float64 statistics + single float32 device/host buffer (6x lower RAM/VRAM on wide dense & sparse CSR!)
            is_sp = sparse.issparse(X_arr)
            if is_sp:
                N, D = int(X_arr.shape[0]), int(X_arr.shape[1])
                X_src = X_arr.tocsr() if not sparse.isspmatrix_csr(X_arr) else X_arr
            else:
                X_src = np.asarray(X_arr)
                if X_src.ndim != 2:
                    raise ValueError(f"Expected 2D array (N, D), got shape {X_src.shape}")
                N, D = int(X_src.shape[0]), int(X_src.shape[1])

            if is_cuda and not is_sp:
                # Chunked on-GPU float64 centering -> 65x faster than CPU NumPy AND <=128 MB transient VRAM!
                step_n = max(512, (1 << 24) // max(D, 1))
                X_t = torch.empty((N, D), device=dev, dtype=torch.float32)
                if metric == "euclidean" and x_mean_override is not None and x_scale_override is not None:
                    x_mean = np.asarray(x_mean_override, dtype=np.float64)
                    x_scale = float(x_scale_override)
                    x_mean_t = torch.as_tensor(x_mean, device=dev, dtype=torch.float64)
                    for a in range(0, N, step_n):
                        b = min(a + step_n, N)
                        t_blk = torch.as_tensor(np.ascontiguousarray(X_src[a:b]), device=dev)
                        t64 = t_blk.double()
                        if not bool(torch.isfinite(t64).all().item()):
                            raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
                        X_t[a:b] = ((t64 - x_mean_t.unsqueeze(0)) / x_scale).float()
                elif metric == "euclidean":
                    col_sum = torch.zeros(D, device=dev, dtype=torch.float64)
                    for a in range(0, N, step_n):
                        b = min(a + step_n, N)
                        t_blk = torch.as_tensor(np.ascontiguousarray(X_src[a:b]), device=dev)
                        t64 = t_blk.double()
                        if not bool(torch.isfinite(t64).all().item()):
                            raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
                        col_sum.add_(t64.sum(dim=0))
                    x_mean_t = col_sum / float(N)
                    sq_sum = torch.zeros((), device=dev, dtype=torch.float64)
                    for a in range(0, N, step_n):
                        b = min(a + step_n, N)
                        t_blk = torch.as_tensor(np.ascontiguousarray(X_src[a:b]), device=dev)
                        c64 = t_blk.double() - x_mean_t.unsqueeze(0)
                        sq_sum.add_((c64 * c64).sum())
                        X_t[a:b] = c64.float()
                    x_scale = math.sqrt(max(float(sq_sum.item()) / float(max(N * D, 1)), 0.0))
                    if not math.isfinite(x_scale) or x_scale == 0.0:
                        x_scale = 1.0
                    if x_scale < 1e-30 or x_scale > 1e30:
                        for a in range(0, N, step_n):
                            b = min(a + step_n, N)
                            t_blk = torch.as_tensor(np.ascontiguousarray(X_src[a:b]), device=dev)
                            X_t[a:b] = ((t_blk.double() - x_mean_t.unsqueeze(0)) / x_scale).float()
                    else:
                        X_t.div_(x_scale)
                    x_mean = x_mean_t.cpu().numpy().astype(np.float64)
                else:
                    for a in range(0, N, step_n):
                        b = min(a + step_n, N)
                        t_blk = torch.as_tensor(np.ascontiguousarray(X_src[a:b]), device=dev)
                        t64 = t_blk.double()
                        if not bool(torch.isfinite(t64).all().item()):
                            raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
                        if metric == "correlation":
                            t64 = t64 - t64.mean(dim=1, keepdim=True)
                        norms = t64.norm(dim=1, keepdim=True)
                        t64 = t64 / torch.where(norms > 0.0, norms, torch.ones_like(norms))
                        X_t[a:b] = t64.float()
                    x_mean, x_scale = None, 1.0
                self._x_mean = x_mean
                self._x_scale = x_scale
            else:
                if metric == "euclidean" and x_mean_override is not None and x_scale_override is not None:
                    x_mean = np.asarray(x_mean_override, dtype=np.float64)
                    x_scale = float(x_scale_override)
                else:
                    x_mean, x_scale = preprocess_fit_stats(X_src, metric)
                self._x_mean = x_mean
                self._x_scale = x_scale
                X_t = torch.empty((N, D), device=dev, dtype=torch.float32)
                step_n = max(256, (1 << 26) // max(D * 8, 1))
                for a in range(0, N, step_n):
                    b = min(a + step_n, N)
                    blk_f32 = normalize_rows_float32(X_src[a:b], metric, x_mean, x_scale)
                    X_t[a:b] = torch.as_tensor(blk_f32, device=dev, dtype=torch.float32)

            k_eff = min(self.n_neighbors, max(1, N - 1))
            k_shell = min(4 * k_eff, max(1, N - 1))
            self._k_eff = k_eff
            self._n_ref = N

            if self.n_macro is None:
                M_macro = min(384, max(48, int(round(1.5 * math.sqrt(N)))))
            else:
                M_macro = min(self.n_macro, max(8, N // 16))
            M_macro = min(M_macro, max(4, N // 2))
            M_ivf = min(self.n_ivf, max(4, N // 2))
            probes = max(self.n_probe, math.isqrt(M_ivf)) if not is_cuda else self.n_probe
            n_probe_eff = min(probes, M_ivf)
            self._n_probe_eff = n_probe_eff

            # 1. Multi-scale k-NN graph (4k shell -> 50/50 Shannon-Gaussian + sharp fuzzy local affinities)
            need_ivf = atlas or (not is_cuda)
            if not need_ivf:
                ivf_centroids = None
                ivf_assign = None
                knn_idx, knn_dists = ivf_knn(
                    X_t, None, None, k=k_shell, n_probe=n_probe_eff, exclude_self=True
                )
            else:
                ivf_centroids, ivf_assign, _ = density_tempered_seeding(
                    X_t, n_landmarks=M_ivf, alpha=self.alpha_seed, seed=self.seed, n_lloyd=2
                )
                knn_idx, knn_dists = ivf_knn(
                    X_t, ivf_centroids, ivf_assign, k=k_shell, n_probe=n_probe_eff, exclude_self=True
                )

            knn_idx_loc = knn_idx[:, :k_eff].contiguous()
            knn_dists_loc = knn_dists[:, :k_eff].contiguous()
            if mass_pt_t is not None:
                mass_pt_t = mass_pt_t * (float(N) / mass_pt_t.sum().clamp_min(1e-12))
            edge_src, edge_dst, edge_w, sigma = calibrate_hybrid_affinities(
                knn_idx, knn_dists, k_local=k_eff, perplexity=float(2 * k_eff), mix=0.5,
                mass_pt=mass_pt_t,
            )

            d_lb, w_2d = _intrinsic_dim_w2d(knn_dists_loc, n_components=out_dim)
            self.intrinsic_dim_ = float(d_lb)
            self._w_iso = float(w_2d)

            # 2. Unified density-tempered macro patches across CPU and GPU (closes backend centroid gap!)
            macro_centroids, macro_assign, _ = density_tempered_seeding(
                X_t, n_landmarks=M_macro, alpha=self.alpha_seed, seed=self.seed + 5, n_lloyd=3
            )
            lm_idx, B_vals, lm_mass = build_soft_barycenter_weights(
                X_t, macro_centroids, k_soft=4, mass_pt=mass_pt_t,
            )
            self._macro_assign_ref = macro_assign.detach().cpu()

            # 3. Single-pass developable-sheet Gauss metric (with exact algebraic short-circuit)
            alpha_pt = None
            if self.use_geodesic and out_dim == 2:
                D_macro, alpha_geo, geo_diag = compute_developable_macro_metric(
                    macro_centroids, macro_assign, knn_idx_loc, lm_mass, X=X_t
                )
                if alpha_geo > 0.0:
                    alpha_pt = (B_vals * geo_diag["alpha_patch"].to(dev)[lm_idx]).sum(dim=1)
            else:
                with torch.no_grad():
                    cn = (macro_centroids * macro_centroids).sum(dim=1)
                    D_macro = torch.sqrt(
                        torch.clamp(cn.unsqueeze(1) + cn.unsqueeze(0) - 2.0 * (macro_centroids @ macro_centroids.T), min=0.0)
                    )
                    D_macro.fill_diagonal_(0.0)
                alpha_geo = 0.0
                geo_diag = {"alpha_geo": 0.0, "components": []}

        self.alpha_geo_ = float(alpha_geo)
        self.geodesic_diag_ = geo_diag

        high_dim = (1.0 - w_2d) * (1.0 - alpha_geo)
        finite_macro = torch.isfinite(D_macro)
        off = D_macro[finite_macro & (D_macro > 1e-9)]
        med_d_macro = float(torch.median(off).item()) if off.numel() > 0 else 1.0
        m_tilde = torch.clamp(lm_mass, min=1.0)
        m_tilde = m_tilde / torch.clamp(m_tilde.mean(), min=1e-12)

        # 4. Globally unique rank-d Gram scaffold + convex-hull soft barycenter start (outlier-proof)
        R0_init = float(self.init_radius)
        comp = float(getattr(self, "compression", 0.0))
        D_init = torch.where(finite_macro, D_macro, torch.full_like(D_macro, med_d_macro))
        D_scaffold = D_init.clamp_min(0.0).pow(1.0 - comp) if comp > 0.0 else D_init
        if out_dim == 2:
            Z0 = burer_monteiro_init(
                D_scaffold, masses=lm_mass, init=self.init, seed=self.seed,
                n_steps=160, target_radius=R0_init,
            )
            # When geodesic.py replaced ambient distances with non-Euclidean geodesic distances
            # (alpha_geo > 0), classical MDS on D^2 can fold a sheet in the presence of far blobs;
            # 40 mass-weighted SMACOF steps on D_scaffold (M <= 384, ~2 ms) yield a metric-faithful start.
            if alpha_geo > 0.0 and self.init == "pca" and D_scaffold.shape[0] >= 4:
                with torch.no_grad():
                    M_s = D_scaffold.shape[0]
                    ws = lm_mass / lm_mass.sum().clamp_min(1e-12)
                    ws = ws.clamp_min(0.1 / M_s)
                    ws = (ws / ws.sum()).double()
                    cached_sm = geo_diag.get("smacof_Z") if comp == 0.0 else None
                    if cached_sm is not None and cached_sm.shape == (M_s, 2):
                        Z_sm = cached_sm.to(device=dev, dtype=torch.float32)
                    else:
                        Ws = ws[:, None] * ws[None, :]
                        Ws.fill_diagonal_(0.0)
                        Ds = D_scaffold.double()
                        Ls = torch.diag(Ws.sum(1)) - Ws + ws[:, None] * ws[None, :]
                        L_ch = torch.linalg.cholesky(Ls + 1e-10 * torch.eye(M_s, device=dev, dtype=torch.float64))
                        WDs = Ws * Ds
                        Z64 = Z0.double()
                        dz0 = torch.cdist(Z64, Z64)
                        Z64 = Z64 * float((Ws * Ds).sum() / (Ws * dz0).sum().clamp_min(1e-12))
                        for _ in range(40):
                            dz = torch.cdist(Z64, Z64)
                            B_off = torch.where(dz > 1e-12, -WDs / dz.clamp_min(1e-12), torch.zeros_like(WDs))
                            B_off.fill_diagonal_(0.0)
                            Bs = B_off + torch.diag(-B_off.sum(1))
                            Z_n = torch.cholesky_solve(Bs @ Z64, L_ch)
                            Z_n -= (ws[:, None] * Z_n).sum(0, keepdim=True)
                            if float(torch.norm(Z_n - Z64) / torch.norm(Z64).clamp_min(1e-12)) < 1e-4:
                                Z64 = Z_n
                                break
                            Z64 = Z_n
                        Z_sm = Z64.float()
                    zn0 = (Z_sm * Z_sm).sum(1)
                    zd0 = torch.sqrt((zn0[:, None] + zn0[None, :] - 2.0 * (Z_sm @ Z_sm.T)).clamp_min(0.0))
                    off0 = zd0[zd0 > 1e-6]
                    if off0.numel() > 0:
                        Z_sm = Z_sm * (R0_init / float(torch.median(off0).item()))
                    # Procrustes-align Z_sm onto Z0 and blend continuously with alpha_geo in [0, 1]
                    # so alpha_geo -> 0+ converges continuously to classical MDS with zero cliff.
                    ws_f = ws.float()[:, None]
                    Z_pca_c = Z0 - (ws_f * Z0).sum(0, keepdim=True)
                    Z_sm_c = Z_sm - (ws_f * Z_sm).sum(0, keepdim=True)
                    H_proc = (Z_sm_c * ws_f).T @ Z_pca_c
                    U_p, _, Vt_p = torch.linalg.svd(H_proc)
                    R_proc = U_p @ Vt_p
                    Z_sm_aligned = Z_sm_c @ R_proc
                    a_blend = float(max(0.0, min(1.0, alpha_geo)))
                    Z_blend = Z0 + a_blend * (Z_sm_aligned - Z_pca_c)
                    zn1 = (Z_blend * Z_blend).sum(1)
                    zd1 = torch.sqrt((zn1[:, None] + zn1[None, :] - 2.0 * (Z_blend @ Z_blend.T)).clamp_min(0.0))
                    off1 = zd1[zd1 > 1e-6]
                    if off1.numel() > 0:
                        Z0 = Z_blend * (1.0 + a_blend * (R0_init / float(torch.median(off1).item()) - 1.0))
                    else:
                        Z0 = Z_blend
        else:
            from ._nd import burer_monteiro_init_nd
            Z0 = burer_monteiro_init_nd(
                D_scaffold, out_dim, masses=lm_mass, init=self.init, seed=self.seed,
                n_steps=160, target_radius=R0_init,
            )

        with torch.no_grad():
            Y = (B_vals.unsqueeze(2) * Z0[lm_idx]).sum(dim=1)
            Y = Y - Y.mean(dim=0, keepdim=True)
            y_std = Y.std().clamp_min(1e-6)
            Y = Y * (R0_init / y_std)
            gen_cpu = torch.Generator(device="cpu").manual_seed(self.seed + 17)
            Y = Y + torch.randn((N, out_dim), generator=gen_cpu, dtype=torch.float32).to(dev) * (0.01 * R0_init)

            # 5. Prepare unified Gauss-developable point-to-landmark & patch-centroid targets
            use_global = float(self.gamma_macro) > 0.0 and N >= 8
            lm_pts = None
            B_tgt = None
            B_mask = None
            has_patch = False
            W_p = None
            Bp_mat = None
            inv_m_norm = None
            target_comp = None
            W_comp = None

            if use_global:
                L = min(64, N)
                lm_pts = torch.randperm(
                    N, generator=torch.Generator(device="cpu").manual_seed(self.seed + 23)
                )[:L].to(dev)
                if X_t is not None:
                    T_amb = torch.cdist(X_t, X_t[lm_pts], compute_mode="donot_use_mm_for_euclid_dist")
                    if alpha_pt is not None:
                        D_m_lm = (D_init[:, lm_idx[lm_pts]] * B_vals[lm_pts].unsqueeze(0)).sum(dim=2)
                        T_geo = (B_vals.unsqueeze(2) * D_m_lm[lm_idx]).sum(dim=1)
                        T_mat = (1.0 - alpha_pt.unsqueeze(1)) * T_amb + alpha_pt.unsqueeze(1) * T_geo
                    else:
                        T_mat = T_amb
                    fin_T = torch.ones_like(T_mat, dtype=torch.bool)
                else:
                    # Precomputed graph: mask unreachable (infinite) inter-component pairs cleanly!
                    D_fin_mask = finite_macro.to(torch.float32)
                    D_zero = torch.where(finite_macro, D_macro, torch.zeros_like(D_macro))
                    b_lm = B_vals[lm_pts]
                    reach_m_lm = (D_fin_mask[:, lm_idx[lm_pts]] * b_lm.unsqueeze(0)).sum(dim=2)
                    num_m_lm = (D_zero[:, lm_idx[lm_pts]] * b_lm.unsqueeze(0)).sum(dim=2)
                    d_m_lm = torch.where(reach_m_lm > 1e-6, num_m_lm / reach_m_lm.clamp_min(1e-6), torch.zeros_like(num_m_lm))
                    r_pt = (B_vals.unsqueeze(2) * (reach_m_lm > 1e-6).to(torch.float32)[lm_idx]).sum(dim=1)
                    t_num = (B_vals.unsqueeze(2) * d_m_lm[lm_idx]).sum(dim=1)
                    fin_T = r_pt > 1e-6
                    T_mat = torch.where(fin_T, t_num / r_pt.clamp_min(1e-6), torch.zeros_like(t_num))

                if bool(fin_T.all()):
                    flat = T_mat.reshape(-1)
                    order = torch.argsort(flat)
                    ranks = torch.empty_like(flat)
                    ranks[order] = torch.linspace(0.0, 1.0, flat.numel(), device=dev, dtype=torch.float32)
                    B_rk = ranks.view(N, L)
                    B_raw = torch.sqrt(T_mat + 1e-6)
                    B_rk = (B_rk - B_rk.mean()) / B_rk.std().clamp_min(1e-6)
                    B_raw = (B_raw - B_raw.mean()) / B_raw.std().clamp_min(1e-6)
                    hd_w = (1.0 - w_2d) * (1.0 - alpha_pt.unsqueeze(1)) if alpha_pt is not None else high_dim
                    B_tgt = (1.0 - hd_w) * B_raw + hd_w * B_rk
                    B_tgt = ((B_tgt - B_tgt.mean()) / B_tgt.std().clamp_min(1e-6)).contiguous()
                else:
                    # Disconnected precomputed graph: rank & standardize strictly over reachable finite pairs
                    B_mask = fin_T
                    idx_f = torch.nonzero(fin_T.reshape(-1), as_tuple=False).squeeze(1)
                    B_tgt = torch.zeros((N, L), device=dev, dtype=torch.float32)
                    if idx_f.numel() >= 4:
                        vals_f = T_mat.reshape(-1)[idx_f]
                        ord_f = torch.argsort(vals_f)
                        rk_f = torch.empty_like(vals_f)
                        rk_f[ord_f] = torch.linspace(0.0, 1.0, vals_f.numel(), device=dev, dtype=torch.float32)
                        rk_f = (rk_f - rk_f.mean()) / rk_f.std().clamp_min(1e-6)
                        raw_f = torch.sqrt(vals_f + 1e-6)
                        raw_f = (raw_f - raw_f.mean()) / raw_f.std().clamp_min(1e-6)
                        comb_f = (1.0 - high_dim) * raw_f + high_dim * rk_f
                        comb_f = (comb_f - comb_f.mean()) / comb_f.std().clamp_min(1e-6)
                        B_tgt.reshape(-1)[idx_f] = comb_f
                    B_tgt = B_tgt.contiguous()

                m_w = lm_mass / lm_mass.sum().clamp_min(1e-12)
                W_p = (m_w.unsqueeze(1) * m_w.unsqueeze(0)) * (1.0 - torch.eye(M_macro, device=dev, dtype=torch.float32)) * finite_macro.to(torch.float32)
                w_p_sum = W_p.sum()
                has_patch = bool((w_p_sum > 1e-12).item()) and M_macro >= 4
                if has_patch:
                    W_p = W_p / w_p_sum
                    D_p_safe = torch.where(finite_macro, D_macro, torch.zeros_like(D_macro))
                    Bp_lin = torch.sqrt(D_p_safe + 1e-6)
                    Bp_log = torch.log1p(torch.sqrt(D_p_safe / max(med_d_macro, 1e-6) + 1e-6))
                    mu_l = (W_p * Bp_lin).sum(); sig_l = torch.sqrt((W_p * (Bp_lin - mu_l).square()).sum() + 1e-12)
                    mu_g = (W_p * Bp_log).sum(); sig_g = torch.sqrt((W_p * (Bp_log - mu_g).square()).sum() + 1e-12)
                    Bp_comb = (1.0 - high_dim) * ((Bp_lin - mu_l) / sig_l) + high_dim * ((Bp_log - mu_g) / sig_g)
                    mu_bp = (W_p * Bp_comb).sum()
                    sig_bp = torch.sqrt((W_p * (Bp_comb - mu_bp).square()).sum() + 1e-12)
                    Bp_mat = (Bp_comb - mu_bp) / sig_bp
                    inv_m_norm = (1.0 / lm_mass.clamp_min(1.0)).unsqueeze(1)
                    if comp > 0.0:
                        target_comp = macro_target(D_macro, lm_mass, blend=high_dim, exponent=1.0 - comp, n_components=out_dim)
                        W_comp = (m_tilde.unsqueeze(1) * m_tilde.unsqueeze(0)) * finite_macro.to(torch.float32)
                        W_comp.fill_diagonal_(0.0)

            # 6. Unified Phase-A + dimensionless self-stopping Phase-B optimization
            n_total = max(int(self.n_epochs), 1)
            n_early = min(50, max(1, int(round(0.2 * n_total)))) if n_total < 250 else 50
            ramp_steps = min(50.0, max(5.0, 0.15 * max(1, n_total - n_early)))
            Y = _run_optimization(
                Y=Y, N=N, out_dim=out_dim, dev=dev,
                edge_src=edge_src, edge_dst=edge_dst, edge_w=edge_w,
                lm_idx=lm_idx, B_vals=B_vals, lm_mass=lm_mass,
                lm_pts=lm_pts, B_tgt=B_tgt,
                has_patch=has_patch, W_p=W_p, Bp_mat=Bp_mat, inv_m_norm=inv_m_norm,
                comp=comp, target_comp=target_comp, W_comp=W_comp,
                n_total=n_total, n_early=n_early, ramp_steps=ramp_steps,
                early_exag=float(self.early_exag), gamma_macro=float(self.gamma_macro),
                grid_size=int(self.grid_size), core=bool(self.core), seed=int(self.seed),
                warm_start=False, self_stop_tol=5e-4,
                mass_pt=mass_pt_t, B_mask=B_mask,
            )

            # 7. Unified per-chart local intrinsic-dimension overlapping Morton chart polish
            if not atlas and N >= 4 and X_t is not None:
                from ._charts import refine_on_device
                Y = refine_on_device(X_t, Y, k_eff, steps=None, w_iso=None)

            B_vals_zf = (B_vals * mass_pt_t.unsqueeze(1)) if mass_pt_t is not None else B_vals
            Z_final = _compute_barycenters(Y, lm_idx, B_vals_zf, lm_mass)
            zn = (Z_final * Z_final).sum(dim=1)
            zd = torch.sqrt(torch.clamp(zn.unsqueeze(1) + zn.unsqueeze(0) - 2.0 * (Z_final @ Z_final.T), min=0.0))
            R0_final = float(torch.median(zd[zd > 1e-6]).item()) if (zd > 1e-6).any() else R0_init

        self._list_links = None
        if atlas and X_t is not None:
            from ._atlas import fit_routes
            links, knn_idx_loc, knn_dists_loc = fit_routes(X_t, ivf_centroids, ivf_assign, knn_idx_loc, n_probe_eff)
            self._list_links = links.cpu()
        self._ood_state = fit_ood_state(knn_idx_loc, knn_dists_loc, valid=knn_valid)
        self.__dict__["_shift_ref_cache"] = None
        self.beta_eq_ = 1.0
        self.embedding_ = Y.detach().cpu().numpy().astype(np.float32)
        self._X_ref = None if X_t is None else X_t.detach().cpu()
        self._Y_ref = Y.detach().cpu()
        self._ivf_centroids = None if ivf_centroids is None else ivf_centroids.detach().cpu()
        self._ivf_assign = None if ivf_assign is None else ivf_assign.detach().cpu()
        self._macro_centroids = None if macro_centroids is None else macro_centroids.detach().cpu()
        self._Z_ref = Z_final.detach().cpu()
        self._m_tilde = m_tilde.detach().cpu()
        self._med_d_macro = med_d_macro
        self._R0 = R0_final
        self._dev_cache = None
        return self

    def _ensure_ivf(self, dev: torch.device | None = None, *, force: bool = False) -> None:
        """Build the IVF partition lazily only when CPU, atlas, or partial_fit actually needs it."""
        if getattr(self, "metric", "euclidean") == "precomputed" or getattr(self, "_X_ref", None) is None:
            return
        if self._ivf_centroids is not None:
            return
        if dev is None:
            dev = get_device(self.device_str)
        if not force and dev.type == "cuda" and not getattr(self, "_is_atlas", False):
            return
        X_t = self._X_ref.to(dev)
        M_ivf = min(self.n_ivf, max(4, len(X_t) // 2))
        ivf_centroids, ivf_assign, _ = density_tempered_seeding(
            X_t, n_landmarks=M_ivf, alpha=self.alpha_seed, seed=self.seed, n_lloyd=2
        )
        self._ivf_centroids = ivf_centroids.detach().cpu()
        self._ivf_assign = ivf_assign.detach().cpu()

    def _get_dev_state(self, dev: torch.device) -> dict:
        if self._dev_cache is not None and self._dev_cache["dev"] == dev:
            return self._dev_cache
        self._ensure_ivf(dev)
        if not hasattr(self, "_ood_state") or "null" not in self._ood_state:
            self._rebuild_query_state(dev)
        is_pre = getattr(self, "metric", "euclidean") == "precomputed"
        sr = self._shift_ref.to(dev) if is_pre else self.__dict__.get("_shift_ref_cache")
        if sr is not None and sr.device != dev:
            sr = sr.to(dev)
        st = {
            "dev": dev,
            "X_ref": None if self._X_ref is None else self._X_ref.to(dev),
            "Y_ref": self._Y_ref.to(dev),
            "ivf_c": None if self._ivf_centroids is None else self._ivf_centroids.to(dev),
            "ivf_a": None if self._ivf_assign is None else self._ivf_assign.to(dev),
            "mac_c": None if self._macro_centroids is None else self._macro_centroids.to(dev),
            "Z_ref": self._Z_ref.to(dev),
            "m_tilde": self._m_tilde.to(dev),
            "shift_ref": sr,
            "list_links": None if getattr(self, "_list_links", None) is None else self._list_links.to(dev),
            "D_macro": None if getattr(self, "_D_macro_ref", None) is None else self._D_macro_ref.to(dev),
            "macro_assign": None if getattr(self, "_macro_assign_ref", None) is None else self._macro_assign_ref.to(dev),
            "ood_state": {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in self._ood_state.items()},
        }
        self._dev_cache = st
        return st

    def fit_transform(self, X) -> np.ndarray:
        self.fit(X)
        return self.embedding_.copy()

    def transform_with_diagnostics(
        self,
        X_new,
        n_newton: int = 10,
        compute_ift: bool = True,
        return_diagnostics: bool = True,
        chunk_size: int = 4096,
    ) -> dict[str, np.ndarray]:
        """Zero-drift online local-mode projection, calibrated novelty, and distortion diagnostics."""
        from scipy import sparse

        if n_newton < 0 or chunk_size < 1:
            raise ValueError("Expected nonnegative n_newton and positive chunk_size")
        metric = getattr(self, "metric", "euclidean")
        dev = get_device(self.device_str)
        if metric == "precomputed":
            st = self._get_dev_state(dev)
            n_ref = int(getattr(self, "_n_ref", len(self._Y_ref)))
            k = getattr(self, "_k_eff", min(self.n_neighbors, n_ref))
            d_scale = float(getattr(self, "_x_scale", 1.0))
            q_idx, q_dists, q_valid = parse_precomputed_query(X_new, n_ref, k, dev, d_scale=d_scale)
            out = self._place_neighbors(None, q_idx, q_dists, st, n_newton, compute_ift,
                                        return_diagnostics, chunk_size=chunk_size, q_valid=q_valid)
            return {name: value.cpu().numpy() for name, value in out.items()}

        is_sp = sparse.issparse(X_new)
        if is_sp:
            if X_new.ndim != 2:
                raise ValueError(f"Expected 2D matrix (M, D), got shape {X_new.shape}")
            if X_new.shape[1] != self._X_ref.shape[1]:
                raise ValueError(f"Expected {self._X_ref.shape[1]} features, got {X_new.shape[1]}")
            if getattr(self, "_is_atlas", False):
                from .megascale import project_atlas
                return project_atlas(self, X_new, n_newton=n_newton, compute_ift=compute_ift, diagnostics=return_diagnostics)
            X_src = X_new.tocsr() if not sparse.isspmatrix_csr(X_new) else X_new
            M, D = int(X_src.shape[0]), int(X_src.shape[1])
        else:
            X_src = np.asarray(X_new)
            if X_src.ndim != 2:
                raise ValueError(f"Expected 2D array (M, D), got shape {X_src.shape}")
            if X_src.shape[1] != self._X_ref.shape[1]:
                raise ValueError(f"Expected {self._X_ref.shape[1]} features, got {X_src.shape[1]}")
            if getattr(self, "_is_atlas", False):
                from .megascale import project_atlas
                return project_atlas(self, X_src, n_newton=n_newton, compute_ift=compute_ift, diagnostics=return_diagnostics)
            M, D = int(X_src.shape[0]), int(X_src.shape[1])

        st = self._get_dev_state(dev)
        x_mean = getattr(self, "_x_mean", None)
        x_scale = float(getattr(self, "_x_scale", 1.0))
        k = getattr(self, "_k_eff", min(self.n_neighbors, st["X_ref"].shape[0]))
        n_probe_eff = getattr(self, "_n_probe_eff", self.n_probe)
        if M == 0:
            empty_q = torch.empty((0, D), device=dev, dtype=torch.float32)
            empty_idx = torch.empty((0, k), device=dev, dtype=torch.long)
            empty_d = torch.empty((0, k), device=dev, dtype=torch.float32)
            out = self._place_neighbors(empty_q, empty_idx, empty_d, st, n_newton, compute_ift,
                                        return_diagnostics, chunk_size=chunk_size)
            return {name: value.cpu().numpy() for name, value in out.items()}

        # Stream large/wide non-atlas query batches in memory-bounded chunks (never densify all at once!)
        q_chunk = min(M, max(64, min(chunk_size, (1 << 25) // max(D, 1))))
        if q_chunk >= M:
            X_proc = preprocess_transform(X_src, metric, x_mean, x_scale)
            X_q = torch.as_tensor(X_proc, device=dev, dtype=torch.float32)
            q_idx, q_dists = ivf_knn(
                st["X_ref"], st["ivf_c"], st["ivf_a"], k=k, n_probe=n_probe_eff, exclude_self=False, Q=X_q
            )
            out = self._place_neighbors(X_q, q_idx, q_dists, st, n_newton, compute_ift,
                                        return_diagnostics, chunk_size=chunk_size)
            return {name: value.cpu().numpy() for name, value in out.items()}

        out_dim = int(st["Y_ref"].shape[1])
        keys = ["Y"]
        if return_diagnostics:
            keys.extend(["novelty", "in_dist_support", "distortion_kl"])
            if compute_ift and st.get("X_ref") is not None:
                keys.extend(["crowding_anisotropy", "jacobian_norm"])
        res_np = {key: np.empty((M, out_dim) if key == "Y" else M, dtype=np.float32) for key in keys}
        for a in range(0, M, q_chunk):
            b = min(a + q_chunk, M)
            blk = normalize_rows_float32(X_src[a:b], metric, x_mean, x_scale)
            X_q = torch.as_tensor(blk, device=dev, dtype=torch.float32)
            q_idx, q_dists = ivf_knn(
                st["X_ref"], st["ivf_c"], st["ivf_a"], k=k, n_probe=n_probe_eff, exclude_self=False, Q=X_q
            )
            part = self._place_neighbors(X_q, q_idx, q_dists, st, n_newton, compute_ift,
                                         return_diagnostics, chunk_size=chunk_size)
            for key in keys:
                res_np[key][a:b] = part[key].cpu().numpy()
        return res_np

    def _place_neighbors(self, X_q, q_idx, q_dists, st, n_newton, compute_ift,
                         diagnostics, chunk_size=65536, q_valid=None):
        return place_queries_with_diagnostics(
            X_q=X_q,
            q_idx=q_idx,
            q_dists=q_dists,
            dev_state=st,
            ood_dev_state=st["ood_state"],
            med_d_macro=self._med_d_macro,
            R0=self._R0,
            n_newton=n_newton,
            compute_ift=compute_ift,
            return_diagnostics=diagnostics,
            chunk_size=chunk_size,
            q_valid=q_valid,
        )

    def partial_fit(
        self,
        X_new,
        *,
        freeze_reference: bool = True,
        n_update_epochs: int | None = None,
        atlas_size: int | None = None,
    ) -> "MERIDIAN":
        """Incrementally stream/append a new batch into the atlas.

        With ``freeze_reference=True`` (default), existing coordinates stay bit-for-bit
        unchanged (zero reference drift) while the living search index and novelty calibration
        absorb the new batch. With ``freeze_reference=False``, old and new points undergo
        warm-started Phase-B relaxation preserving global orientation.
        """
        from ._incremental import partial_fit_meridian
        return partial_fit_meridian(
            self,
            X_new,
            freeze_reference=freeze_reference,
            n_update_epochs=n_update_epochs,
            atlas_size=self.atlas_size if atlas_size is None else int(atlas_size),
        )

    def transform(self, X_new) -> np.ndarray:
        return self.transform_with_diagnostics(X_new, compute_ift=False, return_diagnostics=False)["Y"]

    def save(self, path: str) -> None:
        state = {k: v for k, v in self.__dict__.items() if k != "_dev_cache"}
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path: str) -> "MERIDIAN":
        obj = cls.__new__(cls)
        with open(path, "rb") as f:
            raw = pickle.load(f)
        # Backward compatibility for pre-v0.8 pickles storing "_shift_ref" directly in __dict__
        if "_shift_ref" in raw:
            raw["_shift_ref_cache"] = raw.pop("_shift_ref")
        obj.__dict__.update(raw)
        obj._dev_cache = None
        return obj

    def _rebuild_query_state(self, dev: torch.device) -> None:
        """Recompute novelty calibration for a model saved before v0.3."""
        with torch.no_grad():
            self._ensure_ivf(dev)
            X = self._X_ref.to(dev)
            cells = None if self._ivf_centroids is None else self._ivf_centroids.to(dev)
            cell_of = None if self._ivf_assign is None else self._ivf_assign.to(dev)
            k, n = self._k_eff, len(X)
            atlas = getattr(self, "_is_atlas", False) and getattr(self, "_list_links", None) is not None
            if atlas:
                from ._atlas import AtlasIndex
                routed = AtlasIndex(dict(X_ref=X, ivf_c=cells, ivf_a=cell_of, list_links=self._list_links.to(dev)),
                                    k + 1, self._n_probe_eff)
                ids, dist = routed(X)
                keep = ids != torch.arange(n, device=dev)[:, None]
                keep[:, -1] &= ~keep.all(1)
                ids, dist = ids[keep].view(n, k), dist[keep].view(n, k)
            else:
                k_sh = min(4 * k, max(1, n - 1))
                ids_all, dist_all = ivf_knn(X, cells, cell_of, k=k_sh, n_probe=self._n_probe_eff, exclude_self=True)
                ids, dist = ids_all[:, :k].contiguous(), dist_all[:, :k].contiguous()
            self._ood_state = fit_ood_state(ids, dist)
            self.__dict__["_shift_ref_cache"] = None
