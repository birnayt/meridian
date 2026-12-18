"""Reference-calibrated novelty and local projection, shared by both fit sizes."""
from __future__ import annotations
import torch

from .primitives import far_norm_threshold



def _robust_scale(v: torch.Tensor) -> tuple[float, float]:
    med = float(torch.median(v).item())
    mad = max(float((1.4826 * torch.median(torch.abs(v - med))).item()), 1e-6)
    return med, mad


def fit_ood_state(
    ref_knn_idx: torch.Tensor,
    ref_knn_dists: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> dict:
    """Calibrate novelty on the reference's own leave-one-out neighbour distances.

    Two statistics, both read off the neighbour graph that already exists:

        scale_i     = mean over i's neighbours j of d_j      (how sparse is the neighbourhood)
        isolation_i = d_i / scale_i                          (how far is i from it, relative to that)

    with d_i the mean distance from i to its k nearest reference rows. Their logarithms are
    close to uncorrelated across the reference (|r| < 0.2 on every benchmark), and their
    product is the plain k-NN distance d_i. Novelty standardizes each by its own reference
    median and spread and adds them, so that a sparse neighbourhood and a point standing
    apart from its neighbourhood count as two separate, equally weighted pieces of evidence;
    the plain distance instead weights each by how widely it happens to vary in the reference.
    """
    with torch.no_grad():
        if valid is None:
            d_ref = ref_knn_dists.mean(dim=1).clamp_min(1e-12)
            scale = d_ref[ref_knn_idx].mean(dim=1)
            d_near = ref_knn_dists.min(dim=1).values
        else:
            vf = valid.to(ref_knn_dists.dtype)
            cnt = vf.sum(dim=1)
            has = cnt > 0
            raw_mean = (ref_knn_dists * vf).sum(dim=1) / cnt.clamp_min(1.0)
            fallback = float(torch.median(raw_mean[has]).item()) if has.any() else 1.0
            d_ref = torch.where(has, raw_mean, torch.full_like(raw_mean, fallback)).clamp_min(1e-12)
            raw_scale = (d_ref[ref_knn_idx] * vf).sum(dim=1) / cnt.clamp_min(1.0)
            scale = torch.where(has, raw_scale, d_ref).clamp_min(1e-12)
            d_masked = torch.where(valid, ref_knn_dists, torch.full_like(ref_knn_dists, float("inf")))
            d_near_raw = d_masked.min(dim=1).values
            d_near = torch.where(has, d_near_raw, torch.zeros_like(d_near_raw))
        log_scale = torch.log(scale)
        log_iso = torch.log(d_ref / scale)
        st_s = _robust_scale(log_scale)
        st_i = _robust_scale(log_iso)
        nov_self = (log_scale - st_s[0]) / st_s[1] + (log_iso - st_i[0]) / st_i[1]
        return {
            "d_ref": d_ref.detach().cpu(),
            "d_near": d_near.detach().cpu(),
            "st_s": st_s,
            "st_i": st_i,
            "null": nov_self.sort().values.detach().cpu(),
            "spread": _robust_scale(nov_self)[1],
        }


def score_ood(
    q_idx: torch.Tensor,
    q_dists: torch.Tensor,
    ood_dev_state: dict,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Continuous novelty and rank-based support in [0, 1]."""
    with torch.no_grad():
        f_max = float(torch.finfo(q_dists.dtype).max)
        if valid is None:
            raw_dq = q_dists.mean(dim=1)
            bad = ~torch.isfinite(raw_dq)
            if bool(bad.any().item()):
                bad_ids = torch.nonzero(bad, as_tuple=False).squeeze(1)
                raw_dq = raw_dq.clone()
                raw_dq[bad_ids] = q_dists[bad_ids].double().mean(dim=1).clamp_max(f_max).to(q_dists.dtype)
            d_q = raw_dq.clamp_min(1e-12)
            scale = ood_dev_state["d_ref"][q_idx].mean(dim=1)
            k_pow: int | torch.Tensor = q_idx.shape[1]
        else:
            vf = valid.to(q_dists.dtype)
            cnt = vf.sum(dim=1)
            has = cnt > 0
            med_ref = float(torch.median(ood_dev_state["d_ref"]).item())
            raw_dq = (q_dists * vf).sum(dim=1) / cnt.clamp_min(1.0)
            bad = ~torch.isfinite(raw_dq)
            if bool(bad.any().item()):
                bad_ids = torch.nonzero(bad, as_tuple=False).squeeze(1)
                vb = valid[bad_ids]
                qd64 = torch.where(vb, q_dists[bad_ids].double(), 0.0)
                raw_dq = raw_dq.clone()
                raw_dq[bad_ids] = (qd64.sum(dim=1) / vb.double().sum(dim=1).clamp_min(1.0)).clamp_max(f_max).to(q_dists.dtype)
            d_q = torch.where(has, raw_dq, torch.full_like(raw_dq, med_ref)).clamp_min(1e-12)
            raw_sc = (ood_dev_state["d_ref"][q_idx] * vf).sum(dim=1) / cnt.clamp_min(1.0)
            scale = torch.where(has, raw_sc, torch.full_like(raw_sc, med_ref)).clamp_min(1e-12)
            k_pow = cnt.clamp_min(1.0)
        st_s, st_i = ood_dev_state["st_s"], ood_dev_state["st_i"]
        log_scale = torch.log(scale)
        ratio = d_q / scale
        log_iso = torch.where(
            torch.isfinite(ratio) & (ratio > 0),
            torch.log(ratio),
            torch.log(d_q) - log_scale,
        )
        novelty = (log_scale - st_s[0]) / st_s[1] + (log_iso - st_i[0]) / st_i[1]

        # Chance a score larger than k independent reference scores
        # would be at least this surprising. Averaged over a continuous
        # null, the unsupported fraction is 1/(k+1). Use a strict rank
        # for ties: a score equal to every reference is unexceptional.
        null = ood_dev_state["null"]
        cdf = torch.searchsorted(null, novelty) / len(null)
        s_in = 1.0 - cdf.pow(k_pow)
        if valid is not None and not bool(has.all()):
            # A precomputed query row with zero edges has no reference neighbors:
            # mark it strictly novel (above the entire reference null) with zero support.
            empty_nov = float(null[-1].item()) + 2.0 * max(float(ood_dev_state["spread"]), 1e-3)
            novelty = torch.where(has, novelty, torch.full_like(novelty, empty_nov))
            s_in = torch.where(has, s_in, torch.zeros_like(s_in))
        return novelty, s_in


def fit_open_space(Y_ref: torch.Tensor, patch: torch.Tensor, n_patch: int, grid: int = 256) -> torch.Tensor:
    """For every reference row, an open-space offset outside the fitted point cloud.

    The fitted map is rasterized; a Euclidean distance transform gives each empty cell its
    clearance from the nearest fitted point. Used as the open-space fallback for strictly
    edgeless precomputed query rows (zero graph neighbors) and preserved for legacy
    checkpoint compatibility.
    """
    if Y_ref.shape[1] != 2:
        from ._nd import fit_open_space_nd
        return fit_open_space_nd(Y_ref, patch, n_patch)
    from scipy.ndimage import distance_transform_edt

    dev = Y_ref.device
    with torch.no_grad():
        cnt = torch.bincount(patch, minlength=n_patch).to(Y_ref.dtype)
        center = torch.zeros(n_patch, 2, device=dev, dtype=Y_ref.dtype).index_add_(0, patch, Y_ref) / cnt.clamp_min(1)[:, None]
        # Median distance of a patch's rows from its center: its footprint on the map.
        dist = (Y_ref - center[patch]).norm(dim=1)
        order = torch.argsort(dist)
        order = order[torch.argsort(patch[order], stable=True)]
        first = torch.cumsum(cnt.long(), 0) - cnt.long()
        mid = (first + (cnt.long() // 2)).clamp_max(len(dist) - 1)
        radius = torch.where(cnt > 0, dist[order][mid], torch.zeros_like(cnt))
        lo = Y_ref.min(dim=0).values
        hi = Y_ref.max(dim=0).values
        span = float((hi - lo).max().clamp_min(1e-6))
        need = 2.0 * radius
        # Raster with room around the map for the largest clearance asked for.
        pad = 0.05 * span + float(need.max()) * 1.5
        cell = (span + 2.0 * pad) / grid
        origin = lo - pad
        ij = ((Y_ref - origin) / cell).long().clamp_(0, grid - 1)
        occ = torch.zeros(grid * grid, dtype=torch.bool, device=dev)
        occ[ij[:, 0] * grid + ij[:, 1]] = True
        clear = distance_transform_edt(~occ.view(grid, grid).cpu().numpy()) * cell
        clear = torch.as_tensor(clear, device=dev, dtype=Y_ref.dtype).reshape(-1)
        axis = (torch.arange(grid, device=dev, dtype=Y_ref.dtype) + 0.5) * cell
        cx = (origin[0] + axis).repeat_interleave(grid)
        cy = (origin[1] + axis).repeat(grid)
        target = center.clone()
        for a in range(0, n_patch, 64):
            b = min(a + 64, n_patch)
            d2 = (cx[None, :] - center[a:b, 0:1]).square() + (cy[None, :] - center[a:b, 1:2]).square()
            d2 = d2.masked_fill(clear[None, :] < need[a:b, None], float("inf"))
            best = d2.argmin(dim=1)
            ok = torch.isfinite(d2.gather(1, best[:, None])).flatten()
            target[a:b] = torch.where(ok[:, None], torch.stack([cx[best], cy[best]], 1), center[a:b])
        return (target - center)[patch]


def _distortion(x, y, state, input_scale, map_scale):
    """Mass-weighted Bernoulli KL over all landmark correspondences."""
    def prob(a, b, scale):
        if a.numel() == 0:
            return torch.empty((len(a), len(b)), device=a.device, dtype=a.dtype)
        s = max(float(scale), 1.e-6)
        far_norm = far_norm_threshold(a.dtype)
        far_sq = far_norm * far_norm
        a_sq = a.square().sum(1)
        far_rows = ~(a_sq <= far_sq)
        if bool(far_rows.any().item()):
            out = torch.empty((len(a), len(b)), device=a.device, dtype=a.dtype)
            near_ids = torch.nonzero(~far_rows, as_tuple=False).squeeze(1)
            far_ids = torch.nonzero(far_rows, as_tuple=False).squeeze(1)
            if near_ids.numel() > 0:
                an = a[near_ids]
                d2_n = torch.addmm(b.square().sum(1), an, b.T, alpha=-2)
                d2_n.add_(an.square().sum(1, keepdim=True)).clamp_min_(0)
                out[near_ids] = (1.0 + d2_n / max(s * s, 1.e-12)).reciprocal_()
            af64 = a[far_ids].double() / s
            b64 = b.double() / s
            d2_f = (af64.square().sum(1, keepdim=True) + b64.square().sum(1) - 2.0 * (af64 @ b64.T)).clamp_min_(0.0)
            out[far_ids] = (1.0 + d2_f).reciprocal_().to(a.dtype)
            return out
        d2 = torch.addmm(b.square().sum(1), a, b.T, alpha=-2)
        d2.add_(a_sq.unsqueeze(1)).clamp_min_(0)
        return (1.0 + d2 / max(s * s, 1.e-12)).reciprocal_()

    p = prob(x, state["mac_c"], input_scale)
    q = prob(y, state["Z_ref"], map_scale)
    eps = torch.finfo(p.dtype).eps
    loss = p * torch.log((p + eps) / (q + eps)) + (1-p) * torch.log(
        (1 - p + eps) / (1 - q + eps))
    mass = state["m_tilde"]
    return loss @ (mass / mass.sum().clamp_min(1.e-12))


def _local_sensitivity(x, features, delta, curvature, scale, d):
    """Gauss-Newton sensitivity of the local mode, not of the novelty rank.

    Treat neighbors, mode selection, widths and radial extrapolation as
    fixed. Never materialize a feature-by-feature matrix per query.
    """
    prod = scale * d
    far_norm = far_norm_threshold(x.dtype)
    bad_rows = (~torch.isfinite(prod)).any(dim=1)
    if x.numel() > 0:
        bad_rows = bad_rows | (x.abs().amax(dim=1) > far_norm)
    if bool(bad_rows.any().item()):
        near_ids = torch.nonzero(~bad_rows, as_tuple=False).squeeze(1)
        far_ids = torch.nonzero(bad_rows, as_tuple=False).squeeze(1)
        jac = x.new_empty((len(x), delta.shape[2], x.shape[1]))
        if near_ids.numel() > 0:
            w_n = curvature[near_ids] / prod[near_ids].clamp_min(1.e-8)
            jac[near_ids] = torch.bmm(
                (w_n[:, :, None] * delta[near_ids]).transpose(1, 2),
                x[near_ids, None] - features[near_ids],
            )
        denom64 = (scale[far_ids].double() * d[far_ids].double()).clamp_min(1.e-8)
        unit_f = ((x[far_ids, None].double() - features[far_ids].double()) / denom64[:, :, None]).to(x.dtype)
        jac[far_ids] = torch.bmm((curvature[far_ids, :, None] * delta[far_ids]).transpose(1, 2), unit_f)
    else:
        w = curvature / prod.clamp_min(1.e-8)
        jac = torch.bmm((w[:, :, None] * delta).transpose(1, 2), x[:, None] - features)
    jac /= (curvature.sum(1) + 0.15)[:, None, None]
    if jac.shape[1] == 2:
        a, b = jac.unbind(1)
        g00, g11, g01 = a.square().sum(1), b.square().sum(1), (a * b).sum(1)
        trace = g00 + g11
        gap = ((g00 - g11).square() + 4 * g01.square()).sqrt()
        s1 = ((trace + gap) * 0.5).clamp_min(1.e-12).sqrt()
        s2 = ((trace - gap) * 0.5).clamp_min(1.e-12).sqrt()
        return s1, torch.log(s1 / s2)
    gram = torch.bmm(jac, jac.transpose(1, 2))
    evals = torch.linalg.eigvalsh(gram).clamp_min(1.e-12).sqrt()
    s1 = evals[:, -1]
    s_min = evals[:, 0]
    return s1, torch.log(s1 / s_min)


def _distortion_from_dist(d_in, y, state, input_scale, map_scale):
    """Mass-weighted Bernoulli KL when input landmark distances are supplied directly."""
    p = (1.0 + (d_in / max(input_scale, 1.e-6)).square()).reciprocal_()
    b = state["Z_ref"]
    d2 = torch.addmm(b.square().sum(1), y, b.T, alpha=-2)
    d2.add_(y.square().sum(1, keepdim=True)).clamp_min_(0)
    q = (1.0 + d2 / max(map_scale * map_scale, 1.e-12)).reciprocal_()
    eps = torch.finfo(p.dtype).eps
    loss = p * torch.log((p + eps) / (q + eps)) + (1 - p) * torch.log(
        (1 - p + eps) / (1 - q + eps))
    mass = state["m_tilde"]
    return loss @ (mass / mass.sum().clamp_min(1.e-12))


@torch.no_grad()
def place_queries_with_diagnostics(
    X_q: torch.Tensor | None,
    q_idx: torch.Tensor,
    q_dists: torch.Tensor,
    dev_state: dict,
    ood_dev_state: dict,
    med_d_macro: float,
    R0: float,
    n_newton: int = 10,
    compute_ift: bool = False,
    return_diagnostics: bool = True,
    chunk_size: int = 4096,
    q_valid: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Project independent queries without changing any reference coordinates.

    Each connected query is initialized at its highest weighted-KDE neighbor,
    refined by Cauchy-IRLS on raw perplexity-calibrated weights, and projected
    via dual k x k kernel-ridge Moving Least Squares (lambda = tr(K) / k) with
    continuous OOD attenuation alpha_tan = 1 / (1 + d_min^2 / tr(K)), preserving
    local tangent geometry without displacing OOD clouds along shared 1D patch
    rays. Only strictly edgeless precomputed query rows
    (zero graph neighbors) fall back to an open-space site outside the reference
    cloud. Novelty, in-distribution support, macro distortion, and local
    sensitivity are returned as diagnostics without distorting map coordinates.
    """
    if n_newton < 0 or chunk_size < 1:
        raise ValueError("Expected nonnegative n_newton and positive chunk_size")
    n, k = q_idx.shape
    dim = X_q.shape[1] if X_q is not None else 1
    out_dim = dev_state["Y_ref"].shape[1]
    dev = q_dists.device
    has_features = X_q is not None and dev_state.get("X_ref") is not None
    result = {"Y": q_dists.new_empty(n, out_dim)}
    if return_diagnostics:
        for key in ("novelty", "in_dist_support", "distortion_kl"):
            result[key] = q_dists.new_empty(n)
        if compute_ift and has_features:
            result["crowding_anisotropy"] = q_dists.new_empty(n)
            result["jacobian_norm"] = q_dists.new_empty(n)
    if n == 0:
        return result
    # Bound neighbor feature gathers, the pairwise mode kernel and the
    # optional all-landmark comparison independently of the query count.
    chunk_size = min(chunk_size, max(1, (1 << 28) // max(k*dim, 2*k*k)))
    if return_diagnostics:
        chunk_size = min(chunk_size, max(1, (1 << 24) // len(dev_state["Z_ref"])))
    for start in range(0, n, chunk_size):
        sl = slice(start, start + chunk_size)
        x = X_q[sl] if X_q is not None else None
        idx, d = q_idx[sl], q_dists[sl]
        v_sl = q_valid[sl] if q_valid is not None else None
        novelty, support = score_ood(idx, d, ood_dev_state, valid=v_sl)
        nbr = dev_state["Y_ref"][idx]
        # Unified scale-invariant perplexity-calibrated Weiszfeld placement across all N
        from .primitives import calibrate_local_affinities
        _, sigma_q, weights = calibrate_local_affinities(d, valid=v_sl)
        width = sigma_q[:, None].clamp_min(1.e-6)
        empty_q = (v_sl.sum(dim=1) == 0) if v_sl is not None else None
        if v_sl is not None:
            weights = torch.where(v_sl, weights, torch.zeros_like(weights))

        r2 = (nbr[:, :, None] - nbr[:, None]).square().sum(3)
        if k > 1:
            r2_max = r2.amax(dim=(1, 2))
            tol = (r2_max * 1e-12).clamp_min(1e-24)[:, None, None]
            distinct_r2 = torch.where(r2 > tol, r2, torch.full_like(r2, float("inf")))
            nn_r2 = distinct_r2.min(dim=2).values
            fin_nn = torch.isfinite(nn_r2)
            cnt_nn = fin_nn.sum(dim=1)
            inv_sum = torch.where(fin_nn, 1.0 / nn_r2.clamp_min(1e-12), torch.zeros_like(nn_r2)).sum(dim=1)
            h2_hm = cnt_nn.clamp_min(1).to(r2.dtype) / inv_sum.clamp_min(1e-12)
            fallback = torch.where(r2_max > 1e-12, r2_max, torch.ones_like(r2_max))
            h2 = torch.where(cnt_nn > 0, h2_hm, fallback).clamp_min(1e-12)
        else:
            h2 = torch.ones(len(idx), device=dev, dtype=r2.dtype)

        # 1. Smooth weighted-KDE mode initialization (no discontinuous nbr[:, 0] anchor)
        kde = (weights[:, None, :] / (1.0 + r2 / h2[:, None, None])).sum(dim=2)
        if v_sl is not None:
            kde = torch.where(v_sl, kde, torch.full_like(kde, -1.0))
        j_star = kde.argmax(dim=1)
        y = nbr[torch.arange(len(idx), device=dev), j_star]
        del r2
        # 2. Cauchy-IRLS on raw weights (rejects torn-manifold outliers smoothly across bisectors)
        delta = y[:, None] - nbr
        gc = weights / (1.0 + delta.square().sum(2) / h2[:, None])
        for _ in range(n_newton):
            y = (gc[:, :, None] * nbr).sum(1) / gc.sum(1, keepdim=True).clamp_min(1.e-12)
            delta = y[:, None] - nbr
            gc = weights / (1.0 + delta.square().sum(2) / h2[:, None])
        delta = y[:, None] - nbr
        d2 = delta.square().sum(2)
        if v_sl is not None:
            d_fin = torch.where(v_sl, d, torch.full_like(d, float("inf")))
            near = d_fin.min(dim=1).values
            near = torch.where(torch.isfinite(near), near, torch.zeros_like(near))
        else:
            near = d.min(dim=1).values
        y_placed = y
        mls_gram = None

        # 3. Dual k x k kernel-ridge Moving Least Squares (1st-order local tangent projection)
        # with continuous 1-Lipschitz OOD attenuation alpha_tan = 1 / (1 + d_min^2 / tr(K)).
        if has_features and k >= 2:
            g_sum = gc.sum(dim=1, keepdim=True)
            g = gc / g_sum.clamp_min(1.e-12)
            x_nbr = dev_state["X_ref"][idx]
            x_bar = (g[:, :, None] * x_nbr).sum(dim=1)
            dX = x_nbr - x_bar[:, None]
            dY = nbr - y[:, None]
            sg = g.sqrt()
            Xw = sg[:, :, None] * dX
            Yw = sg[:, :, None] * dY
            K = torch.bmm(Xw, Xw.transpose(1, 2))
            trK = K.diagonal(dim1=1, dim2=2).sum(dim=1)
            lam = (trK / float(k)).clamp_min(1.e-12)
            eye_k = torch.eye(k, device=dev, dtype=K.dtype).unsqueeze(0)
            A_mat = K + lam[:, None, None] * eye_k
            far_norm = far_norm_threshold(x.dtype)
            far_mls = (near > far_norm) | (x.abs().amax(dim=1) > far_norm)
            far_ids = None
            if bool(far_mls.any().item()):
                near_ids = torch.nonzero(~far_mls, as_tuple=False).squeeze(1)
                far_ids = torch.nonzero(far_mls, as_tuple=False).squeeze(1)
                y_placed = y.clone()
                alpha_tan = y.new_empty(len(idx))
                ok_mls = torch.zeros(len(idx), device=dev, dtype=torch.bool)
                if near_ids.numel() > 0:
                    rhs_n = torch.bmm(Xw[near_ids], (x[near_ids] - x_bar[near_ids]).unsqueeze(-1))
                    coef_n = torch.linalg.solve(A_mat[near_ids], rhs_n)
                    dy_n = torch.bmm(Yw[near_ids].transpose(1, 2), coef_n).squeeze(-1)
                    at_n = 1.0 / (1.0 + near[near_ids].square() / trK[near_ids].clamp_min(1.e-12))
                    ok_n = (trK[near_ids] > 1.e-12) & (g_sum[near_ids].squeeze(1) > 1.e-12)
                    bad_n = ok_n & ~torch.isfinite(dy_n).all(dim=1)
                    if bool(bad_n.any().item()):
                        far_ids = torch.cat([far_ids, near_ids[bad_n]])
                        keep_n = ~bad_n
                        near_ids = near_ids[keep_n]
                        dy_n, at_n, ok_n = dy_n[keep_n], at_n[keep_n], ok_n[keep_n]
                    if near_ids.numel() > 0:
                        alpha_tan[near_ids] = at_n
                        ok_mls[near_ids] = ok_n
                        y_placed[near_ids] = torch.where(ok_n[:, None], y[near_ids] + at_n[:, None] * dy_n, y[near_ids])
            else:
                rhs = torch.bmm(Xw, (x - x_bar).unsqueeze(-1))
                coef = torch.linalg.solve(A_mat, rhs)
                dy = torch.bmm(Yw.transpose(1, 2), coef).squeeze(-1)
                alpha_tan = 1.0 / (1.0 + near.square() / trK.clamp_min(1.e-12))
                ok_mls = (trK > 1.e-12) & (g_sum.squeeze(1) > 1.e-12)
                y_placed = torch.where(ok_mls[:, None], y + alpha_tan[:, None] * dy, y)
                bad_post = ok_mls & ~torch.isfinite(dy).all(dim=1)
                if bool(bad_post.any().item()):
                    far_ids = torch.nonzero(bad_post, as_tuple=False).squeeze(1)
            if far_ids is not None:
                near_f = near[far_ids].double()
                trK_f = trK[far_ids].double().clamp_min(1.e-12)
                at64_f = 1.0 / (1.0 + (near_f * near_f) / trK_f)
                # Attenuate (x - x_bar) before solving only for overflow-risk rows.
                dx_att = (at64_f[:, None] * (x[far_ids].double() - x_bar[far_ids].double())).to(x.dtype)
                rhs_f = torch.bmm(Xw[far_ids], dx_att.unsqueeze(-1))
                coef_f = torch.linalg.solve(A_mat[far_ids], rhs_f)
                dy_f = torch.bmm(Yw[far_ids].transpose(1, 2), coef_f).squeeze(-1)
                ok_f = (trK[far_ids] > 1.e-12) & (g_sum[far_ids].squeeze(1) > 1.e-12) & torch.isfinite(dy_f).all(dim=1)
                alpha_tan[far_ids] = at64_f.to(y.dtype)
                ok_mls[far_ids] = ok_f
                y_placed[far_ids] = torch.where(ok_f[:, None], y[far_ids] + dy_f, y[far_ids])
            if return_diagnostics and compute_ift:
                # Exact local Jacobian Gram matrix J J^T = Yw^T A^{-1} K A^{-1} Yw (out_dim x out_dim)
                # without ever materializing a D x D or D x out_dim matrix.
                AY = torch.linalg.solve(A_mat, Yw)
                KAY = torch.bmm(K, AY)
                raw_gram = torch.bmm(AY.transpose(1, 2), KAY) * alpha_tan.square()[:, None, None]
                mls_gram = torch.where(ok_mls[:, None, None], raw_gram, torch.zeros_like(raw_gram))

        if empty_q is not None and bool(empty_q.any()):
            y_ref = dev_state["Y_ref"]
            y_mean = y_ref.mean(dim=0, keepdim=True)
            sr = dev_state.get("shift_ref")
            if sr is not None:
                open_sites = y_ref + sr
                open_pt = open_sites[(open_sites - y_mean).square().sum(dim=1).argmax()]
            else:
                patch = torch.zeros(len(y_ref), device=y_ref.device, dtype=torch.long)
                sr_lazy = fit_open_space(y_ref, patch, 1)
                open_sites = y_ref + sr_lazy
                open_pt = open_sites[(open_sites - y_mean).square().sum(dim=1).argmax()]
            y_placed = torch.where(empty_q[:, None], open_pt[None, :].expand_as(y_placed), y_placed)
        result["Y"][sl] = y_placed
        if return_diagnostics:
            result["novelty"][sl] = novelty
            result["in_dist_support"][sl] = support
            if x is not None and dev_state.get("mac_c") is not None:
                result["distortion_kl"][sl] = _distortion(x, result["Y"][sl], dev_state, med_d_macro, R0)
            elif dev_state.get("D_macro") is not None and dev_state.get("macro_assign") is not None:
                # Triangle bound from nearest reference patch to every landmark
                p_near = dev_state["macro_assign"][idx[:, 0]]
                d_in = dev_state["D_macro"][p_near] + near[:, None]
                if empty_q is not None and bool(empty_q.any()):
                    d_far = torch.full_like(d_in, max(float(med_d_macro), 1.0) * 10.0)
                    d_in = torch.where(empty_q[:, None], d_far, d_in)
                result["distortion_kl"][sl] = _distortion_from_dist(d_in, result["Y"][sl], dev_state, med_d_macro, R0)
            else:
                result["distortion_kl"][sl] = 0.0
            if compute_ift and has_features:
                if mls_gram is not None:
                    evals = torch.linalg.eigvalsh(mls_gram).clamp_min(1.e-12).sqrt()
                    s1 = evals[:, -1]
                    s_min = evals[:, 0]
                    result["jacobian_norm"][sl] = s1
                    result["crowding_anisotropy"][sl] = torch.log(s1 / s_min)
                else:
                    curv_denom = (h2[:, None] + d2) if h2 is not None else (1.0 + d2)
                    jac, ani = _local_sensitivity(x, dev_state["X_ref"][idx], delta,
                                                  2 * gc / curv_denom, width, d)
                    result["jacobian_norm"][sl] = jac
                    result["crowding_anisotropy"][sl] = ani
    return result
