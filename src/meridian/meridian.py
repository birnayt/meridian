"""Multi-scale particle-mesh manifold embedding with a frozen query map."""
from __future__ import annotations
import math
import pickle
import numpy as np
import torch

from .primitives import (
    get_device,
    density_tempered_seeding,
    build_soft_barycenter_weights,
    ivf_knn,
    calibrate_local_affinities,
    symmetrize_knn_edges,
    burer_monteiro_init,
    fft_cauchy_repulsion_2d,
)
from .geodesic import compute_developable_macro_metric
from ._macro import macro_target, pair_scale, pair_scale_tensor
from .ood import fit_ood_state, fit_open_space, place_queries_with_diagnostics
from ._metrics import (
    validate_metric,
    preprocess_fit,
    preprocess_transform,
    parse_precomputed_fit,
    parse_precomputed_query,
)


def _compute_barycenters(Y: torch.Tensor, lm_idx: torch.Tensor, B_vals: torch.Tensor, lm_mass: torch.Tensor) -> torch.Tensor:
    M0 = lm_mass.shape[0]
    out_dim = Y.shape[1]
    Z_num = torch.zeros((M0, out_dim), device=Y.device, dtype=torch.float32)
    idx_flat = lm_idx.reshape(-1)
    w_flat = B_vals.reshape(-1, 1)
    Y_exp = Y.unsqueeze(1).expand(-1, lm_idx.shape[1], -1).reshape(-1, out_dim) * w_flat
    Z_num.index_add_(0, idx_flat, Y_exp)
    return Z_num / torch.clamp(lm_mass.unsqueeze(1), min=1e-8)


def _macro_cauchy_grad(
    Z: torch.Tensor,
    d_hat: torch.Tensor,
    W_base: torch.Tensor,
    loss_type: str = "cauchy_kl",
    r0_override: torch.Tensor | None = None,
):
    """Raw macro gradient. Its scale mode is removed in the particle metric."""
    M0 = Z.shape[0]
    with torch.no_grad():
        z_norm = (Z * Z).sum(dim=1)
        r2 = torch.clamp(z_norm.unsqueeze(1) + z_norm.unsqueeze(0) - 2.0 * (Z @ Z.T), min=0.0)
        r2.fill_diagonal_(0.0)
        r = torch.sqrt(r2 + 1e-12)
        if Z.is_cuda:
            if r0_override is not None:
                R0 = r0_override.clamp_min(1e-4)
            else:
                step = 1 if M0 <= 512 else max(1, M0 // 256)
                R0 = pair_scale_tensor(r[::step, ::step], W_base[::step, ::step], floor=1e-6).clamp_min(1e-4)
        else:
            step = 1 if M0 <= 512 else max(1, M0 // 256)
            R0 = max(pair_scale(r[::step, ::step], W_base[::step, ::step], floor=1e-6), 1e-4)

        inv_R02 = 1.0 / (R0 * R0)
        r_hat2 = r2 * inv_R02
        d_hat2 = d_hat * d_hat
        W_sum = torch.clamp(W_base.sum(), min=1e-12)

        if loss_type == "cauchy_kl":
            coeff = (r_hat2 - d_hat2) / ((r_hat2 + 0.25) * (1.0 + r_hat2) * (1.0 + d_hat2))
            coeff = W_base * coeff * (4.0 * inv_R02 / W_sum)
        elif loss_type == "log_stress":
            eps = 1e-3
            diff = 0.5 * torch.log(r_hat2 + eps * eps) - torch.log(d_hat + eps)
            c_opt = (W_base * diff).sum() / W_sum
            res = diff - c_opt
            coeff = W_base * (res / (r_hat2 + eps * eps)) * (4.0 * inv_R02 / W_sum)
        else:
            raise ValueError(f"Unknown macro loss_type={loss_type}")

        row_s = coeff.sum(dim=1, keepdim=True)
        grad_Z = row_s * Z - (coeff @ Z)

    return grad_Z, R0


def _project_macro(z, force, mass_fraction):
    """Remove the translation and dilation seen by the particles.

    If B spreads patch vectors to particles, m = B.T @ 1 and
    m[:, None] * z = B.T @ Y. These identities give the particle-space
    moments of B @ force without building it. Project *after* the inverse
    mass scaling: dividing an unweighted radial correction by a small
    patch's mass would push its points far out of the map.
    """
    centered = z - (mass_fraction * z).sum(0)
    force = force - (mass_fraction * force).sum(0)
    weighted = mass_fraction * centered
    dilation = (weighted * force).sum() / (weighted * centered).sum().clamp_min(1.e-12)
    return force - dilation * centered


def _intrinsic_dim_w2d(
    knn_dists: torch.Tensor,
    valid: torch.Tensor | None = None,
    n_components: int = 2,
) -> tuple[float, float]:
    """MacKay-Ghahramani harmonic Levina-Bickel intrinsic dimension and smooth isometric weight."""
    d_target = float(n_components)
    if knn_dists.shape[1] < 2:
        return d_target, 1.0
    if valid is None:
        rk = knn_dists[:, -1:].clamp_min(1e-30)
        ri = knn_dists[:, :-1]
        # Exclude exact or near-exact duplicate neighbors so duplicate rows cannot bias d_lb downward
        distinct = ri > (2e-3 * rk)
    else:
        deg = valid.sum(dim=1)
        last_col = (deg - 1).clamp_min(0)
        rk = knn_dists.gather(1, last_col[:, None]).clamp_min(1e-30)
        cols = torch.arange(knn_dists.shape[1] - 1, device=knn_dists.device)[None, :]
        ri = knn_dists[:, :-1]
        distinct = (cols < (deg - 1)[:, None]) & valid[:, :-1] & (ri > (2e-3 * rk))
    n_dist = distinct.sum(dim=1)
    log_r = torch.where(distinct, torch.log(torch.clamp(rk / ri.clamp_min(1e-30), min=1.0)), torch.zeros_like(ri))
    inv_m = log_r.sum(dim=1) / n_dist.clamp_min(1).to(log_r.dtype)
    ok = (rk.squeeze(1) > 0.0) & (n_dist >= 2) & (inv_m > 1e-4)
    d_lb = float(1.0 / inv_m[ok].mean().item()) if ok.any() else d_target
    w_iso = min(1.0, (d_target / max(d_target, d_lb)) ** d_target)
    return d_lb, w_iso


def _heat_virial_operator(
    mac_assign: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    edge_w: torch.Tensor,
    M_macro: int,
    tau: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mass-conserving macro graph heat kernel for smooth local virial centering.

    H = M^{-1/2} exp(-(tau / rate) * M^{-1/2} (D - S) M^{-1/2}) M^{1/2} has exact
    stationary distribution proportional to patch mass on every connected component
    while damping weak cross-cluster bridges smoothly with zero cutoffs.
    """
    dev = mac_assign.device
    hard_mass = torch.bincount(mac_assign, minlength=M_macro).float().clamp_min(1.0)
    if M_macro <= 1 or edge_src.numel() == 0:
        return torch.eye(M_macro, device=dev, dtype=torch.float32), hard_mass

    au = mac_assign[edge_src]
    av = mac_assign[edge_dst]
    S = torch.zeros(M_macro * M_macro, device=dev, dtype=torch.float32)
    S.scatter_add_(0, au * M_macro + av, edge_w * edge_w)
    S = S.view(M_macro, M_macro)
    S = 0.5 * (S + S.T)
    S.fill_diagonal_(0.0)
    deg = S.sum(dim=1)
    rates = deg / hard_mass
    pos = rates > 1e-6
    if not pos.any():
        return torch.eye(M_macro, device=dev, dtype=torch.float32), hard_mass

    inv_sqrt_m = torch.rsqrt(hard_mass)
    sqrt_m = torch.sqrt(hard_mass)
    L_sym = (torch.diag(deg) - S) * (inv_sqrt_m.unsqueeze(1) * inv_sqrt_m.unsqueeze(0))
    L_sym = 0.5 * (L_sym + L_sym.T)
    rate_scale = max(float(torch.median(rates[pos]).item()), 1e-6)
    H = inv_sqrt_m.unsqueeze(1) * torch.linalg.matrix_exp(-(tau / rate_scale) * L_sym) * sqrt_m.unsqueeze(0)
    return H, hard_mass


def _extend_landmarks(x, centers, z, mass, ids, weights, blend, radius):
    """Linear least-squares extension for ambient geometry, local for intrinsic.

    Solve on the smaller side of the weighted landmark design, so there is
    no features-by-features matrix for a wide input. The dual form has the
    same regularized least-squares solution as the primal.
    """
    w = (mass.double() / mass.double().sum().clamp_min(1e-12))[:, None]
    origin = (w * centers).sum(0)
    a = w.sqrt() * (centers - origin)
    b = w.sqrt() * (z - (w * z).sum(0))
    dual = a.shape[1] > a.shape[0]
    g = a @ a.T if dual else a.T @ a
    g.diagonal().add_(1e-9 * g.trace().clamp_min(1e-30) / a.shape[1])
    coef = a.T @ torch.linalg.solve(g, b) if dual else torch.linalg.solve(g, a.T @ b)
    linear = (x - origin.float()) @ coef.float()
    linear *= radius / linear.square().sum(1).mean().sqrt().clamp_min(1e-12)
    if blend is not None:
        # Unrolled components start from their chart, the rest from the linear view.
        local = (weights.unsqueeze(2) * z[ids]).sum(dim=1)
        linear = torch.lerp(linear, local, blend.unsqueeze(1))
    return linear


def _macro_force_function(d_hat, weights, loss_type, n_components: int = 2):
    if n_components in (2, 3) and d_hat.device.type == "cpu" and loss_type == "cauchy_kl" and len(weights) <= 512:
        from ._cpu import MacroForce
        return MacroForce(d_hat, weights)
    return lambda z: _macro_cauchy_grad(z, d_hat, weights, loss_type)


def _compute_patch_density_mass(
    knn_dists: torch.Tensor,
    lm_idx: torch.Tensor,
    B_vals: torch.Tensor,
    lm_mass: torch.Tensor,
    mac_assign: torch.Tensor,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    edge_w: torch.Tensor,
    M_macro: int,
    alpha_dens: float,
    alpha_geo: torch.Tensor | None,
) -> torch.Tensor:
    """Compute smooth patch-diffused ambient-spread repulsion masses m_i for density preservation."""
    N = knn_dists.shape[0]
    dev = knn_dists.device
    # alpha_geo: None (nothing unrolled) or the per-point unrolling weight.
    a_eff = alpha_dens if alpha_geo is None else alpha_dens * (1.0 - alpha_geo).clamp_min(0.0)
    if alpha_dens <= 1e-6 or M_macro < 4:
        return torch.ones(N, device=dev, dtype=torch.float32)

    with torch.no_grad():
        k_start = min(4, max(0, knn_dists.shape[1] - 1))
        d_loc = knn_dists[:, k_start:].mean(dim=1)
        log_d = torch.log(torch.clamp(d_loc, min=1e-6))

        patch_ld = torch.zeros(M_macro, device=dev, dtype=torch.float32)
        patch_ld.scatter_add_(0, lm_idx.reshape(-1), (B_vals * log_d.unsqueeze(1)).reshape(-1))
        patch_ld = patch_ld / torch.clamp(lm_mass, min=1e-6)

        au = mac_assign[edge_src]
        av = mac_assign[edge_dst]
        C_p = torch.zeros(M_macro * M_macro, device=dev, dtype=torch.float32)
        C_p.scatter_add_(0, au * M_macro + av, edge_w)
        C_p = C_p.view(M_macro, M_macro)
        deg_p = torch.clamp(C_p.sum(dim=1, keepdim=True), min=1e-6)
        P_lazy = 0.5 * torch.eye(M_macro, device=dev) + 0.5 * (C_p / deg_p)
        for _ in range(8):
            patch_ld = P_lazy @ patch_ld

        pt_ld = (B_vals * patch_ld[lm_idx]).sum(dim=1)
        d_ratio = torch.clamp(torch.exp(pt_ld - torch.median(pt_ld)), 0.45, 2.2)
        mass_pt = torch.pow(d_ratio, a_eff)
        return mass_pt / torch.clamp(mass_pt.mean(), min=1e-6)


class MERIDIAN:
    """MERIDIAN v0.6: Multi-Scale Particle-Mesh Manifold Embedding."""

    def __init__(
        self,
        n_neighbors: int = 15,
        n_components: int = 2,
        n_macro: int | None = None,
        n_ivf: int = 1024,
        atlas_size: int = 200_000,
        delta_res: float = 0.195,
        core: bool = True,
        alpha_dens: float = 1.0,
        gamma_macro: float = 0.65,
        early_exag: float = 7.0,
        init_radius: float = 1.0,
        macro_loss: str = "cauchy_kl",
        grid_size: int = 512,
        n_epochs: int = 260,
        init: str = "pca",
        n_probe: int = 32,
        alpha_seed: float = 0.5,
        use_geodesic: bool = True,
        metric: str = "euclidean",
        compression: float = 0.0,
        seed: int = 42,
        device: str = "auto",
    ):
        if not isinstance(n_components, int) or isinstance(n_components, bool) or n_components < 2:
            raise ValueError(f"n_components must be an integer >= 2, got {n_components!r}")
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.n_macro = n_macro
        self.n_ivf = n_ivf
        self.atlas_size = max(16, int(atlas_size))
        self.delta_res = delta_res
        self.core = core
        self.alpha_dens = alpha_dens
        self.gamma_macro = gamma_macro
        self.early_exag = early_exag
        self.init_radius = init_radius
        self.macro_loss = macro_loss
        self.grid_size = grid_size
        self.n_epochs = n_epochs
        self.init = init
        self.n_probe = n_probe
        self.alpha_seed = alpha_seed
        self.use_geodesic = use_geodesic
        self.metric = validate_metric(metric)
        if not 0.0 <= compression < 1.0:
            raise ValueError(f"compression must lie in [0, 1), got {compression}")
        self.compression = compression
        self.seed = seed
        self.device_str = device

    def fit_transform(self, X) -> np.ndarray:
        self.fit(X)
        return self.embedding_.copy()

    def fit(self, X) -> "MERIDIAN":
        from scipy import sparse

        metric = validate_metric(getattr(self, "metric", "euclidean"))
        self.metric = metric
        if metric == "precomputed":
            return self._fit_reference(X, atlas=False)
        if sparse.issparse(X):
            if X.ndim != 2:
                raise ValueError(f"Expected 2D matrix (N, D), got shape {X.shape}")
            N_in, D_in = X.shape
            if N_in < 4:
                raise ValueError(f"MERIDIAN requires at least 4 samples, got N={N_in}")
            if D_in < 1:
                raise ValueError("MERIDIAN requires at least one feature")
            if N_in > self.atlas_size:
                raise ValueError(f"Megascale streaming (N > atlas_size={self.atlas_size}) requires a dense array or metric='precomputed'.")
            return self._fit_reference(X, atlas=False)
        X_arr = np.asarray(X)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array (N, D), got shape {X_arr.shape}")
        N_in, D_in = X_arr.shape
        if N_in < 4:
            raise ValueError(f"MERIDIAN requires at least 4 samples, got N={N_in}")
        if D_in < 1:
            raise ValueError("MERIDIAN requires at least one feature")
        if N_in > self.atlas_size:
            # The streaming projector validates every chunk, not just the head.
            from .megascale import fit_meridian_megascale
            return fit_meridian_megascale(self, X_arr, atlas_size=self.atlas_size)
        return self._fit_reference(X_arr, atlas=False)

    def _fit_reference(self, X_arr, *, atlas, population_size: int | None = None):
        self._is_atlas = atlas
        out_dim = int(getattr(self, "n_components", 2))
        metric = getattr(self, "metric", "euclidean")
        dev = get_device(self.device_str)
        knn_valid = None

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
            self._x_scale = 1.0
            self._k_eff = k_eff
            self._n_probe_eff = self.n_probe
            self._n_ref = N
            self._D_macro_ref = D_macro.detach().cpu()
            self._macro_assign_ref = macro_assign.detach().cpu()

            _, sigma, p_dir = calibrate_local_affinities(knn_dists, valid=knn_valid)
            edge_src, edge_dst, edge_w = symmetrize_knn_edges(knn_idx, p_dir, valid=knn_valid)

            attraction = None
            if dev.type == "cpu" and out_dim in (2, 3):
                from ._cpu import Attraction
                attraction = Attraction(N, edge_src, edge_dst, edge_w)

            d_lb, w_2d = _intrinsic_dim_w2d(knn_dists, valid=knn_valid, n_components=out_dim)
            self.intrinsic_dim_ = float(d_lb)

            alpha_pt = None
            alpha_geo = 0.0
            geo_diag = {"alpha_geo": 0.0, "components": []}
        else:
            X_centered, x_mean, x_scale = preprocess_fit(X_arr, metric)
            self._x_mean = x_mean
            self._x_scale = x_scale
            X_t = torch.as_tensor(X_centered, device=dev, dtype=torch.float32)
            N, D = X_t.shape
            self._n_ref = N
            self._D_macro_ref = None
            self._macro_assign_ref = None
            k_eff = min(self.n_neighbors, max(1, N - 1))
            self._k_eff = k_eff

            if self.n_macro is None:
                M_macro = min(384, max(48, int(round(1.5 * math.sqrt(N)))))
            else:
                M_macro = min(self.n_macro, max(8, N // 16))
            M_macro = min(M_macro, max(4, N // 2))

            M_ivf = min(self.n_ivf, max(4, N // 2))
            # Probe at least sqrt(M) cells per CPU query. For the default index
            # this retains 32 probes but no longer caps the codebook at 256 cells.
            probes = max(self.n_probe, math.isqrt(M_ivf)) if dev.type == "cpu" else self.n_probe
            n_probe_eff = min(probes, M_ivf)
            self._n_probe_eff = n_probe_eff

            # 1. k-NN + fuzzy local manifold affinities
            # On CUDA, non-atlas fit uses exact blocked GEMM k-NN and builds the IVF
            # index lazily on first transform()/save() (pure runtime speedup).
            if dev.type == "cuda" and not atlas:
                ivf_centroids = None
                ivf_assign = None
                knn_idx, knn_dists = ivf_knn(
                    X_t, None, None, k=k_eff, n_probe=n_probe_eff, exclude_self=True
                )
            else:
                ivf_centroids, ivf_assign, _ = density_tempered_seeding(
                    X_t, n_landmarks=M_ivf, alpha=self.alpha_seed, seed=self.seed, n_lloyd=2
                )
                knn_idx, knn_dists = ivf_knn(
                    X_t, ivf_centroids, ivf_assign, k=k_eff, n_probe=n_probe_eff, exclude_self=True
                )
            _, sigma, p_dir = calibrate_local_affinities(knn_dists)
            edge_src, edge_dst, edge_w = symmetrize_knn_edges(knn_idx, p_dir)

            attraction = None
            if dev.type == "cpu" and out_dim in (2, 3):
                from ._cpu import Attraction
                attraction = Attraction(N, edge_src, edge_dst, edge_w)

            d_lb, w_2d = _intrinsic_dim_w2d(knn_dists, n_components=out_dim)
            self.intrinsic_dim_ = float(d_lb)

            # 2. Macro patches & soft barycenter weights
            if ivf_centroids is None:
                macro_centroids, macro_assign, _ = density_tempered_seeding(
                    X_t, n_landmarks=M_macro, alpha=self.alpha_seed, seed=self.seed + 5, n_lloyd=3
                )
            elif M_ivf > M_macro * 1.2:
                macro_centroids, _, _ = density_tempered_seeding(
                    ivf_centroids, n_landmarks=M_macro, alpha=self.alpha_seed, seed=self.seed + 5, n_lloyd=5
                )
                with torch.no_grad():
                    mc_norm = (macro_centroids * macro_centroids).sum(dim=1)
                    macro_assign = torch.empty(N, device=dev, dtype=torch.long)
                    bs = 65536 if dev.type == "cuda" else 8192
                    for i in range(0, N, bs):
                        xb = X_t[i:i + bs]
                        d2 = (xb * xb).sum(1, keepdim=True) + mc_norm.unsqueeze(0) - 2.0 * (xb @ macro_centroids.T)
                        macro_assign[i:i + bs] = d2.argmin(dim=1)
            else:
                macro_centroids = ivf_centroids
                macro_assign = ivf_assign
                M_macro = M_ivf

            lm_idx, B_vals, lm_mass = build_soft_barycenter_weights(X_t, macro_centroids, k_soft=4)

            # 3. Macro distances, with every flat-chartable component unrolled (2D only)
            alpha_pt = None
            if self.use_geodesic and out_dim == 2:
                D_macro, alpha_geo, geo_diag = compute_developable_macro_metric(
                    macro_centroids, macro_assign, knn_idx, lm_mass, X=X_t
                )
                if alpha_geo > 0.0:
                    # Per-point unrolling weight: each component decides on its own.
                    alpha_pt = (B_vals * geo_diag["alpha_patch"].to(dev)[lm_idx]).sum(dim=1)
            else:
                with torch.no_grad():
                    cn = (macro_centroids * macro_centroids).sum(dim=1)
                    D_macro = torch.sqrt(torch.clamp(cn.unsqueeze(1) + cn.unsqueeze(0) - 2.0 * (macro_centroids @ macro_centroids.T), min=0.0))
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
        d_hat = macro_target(D_macro, m_tilde, 1.0, high_dim,
                             1.0 - float(getattr(self, "compression", 0.0)))
        W_full = (m_tilde.unsqueeze(1) * m_tilde.unsqueeze(0)) * (1.0 - torch.eye(M_macro, device=dev, dtype=torch.float32)) * finite_macro.to(torch.float32)

        # 4. Smooth patch-diffused ambient-spread density masses (attenuated on 2D surfaces)
        alpha_dens_eff = float(self.alpha_dens) * (1.0 - w_2d)
        mass_pt = _compute_patch_density_mass(
            knn_dists, lm_idx, B_vals, lm_mass, macro_assign,
            edge_src, edge_dst, edge_w, M_macro, alpha_dens_eff, alpha_pt,
        )
        H_vir, hard_mass = _heat_virial_operator(
            macro_assign, edge_src, edge_dst, edge_w, M_macro, tau=math.log(max(M_macro, 2)),
        )
        pop_n = N if population_size is None else max(N, int(population_size))
        obs_frac = float(N) / float(pop_n)
        lam_rms = 1.0 - obs_frac * (1.0 - w_2d)

        # 5. Globally unique rank-d Gram scaffold + primal/dual linear start (blended by alpha_geo)
        R0_init = self.init_radius
        D_init = torch.where(finite_macro, D_macro, torch.full_like(D_macro, med_d_macro))
        if out_dim == 2:
            Z0 = burer_monteiro_init(
                D_init, masses=lm_mass, init=self.init, seed=self.seed,
                n_steps=160, target_radius=R0_init,
            )
        else:
            from ._nd import (
                burer_monteiro_init_nd,
                fft_cauchy_repulsion_3d,
                _fft_cauchy_repulsion_3d_impl,
                rff_cauchy_repulsion_nd,
            )
            Z0 = burer_monteiro_init_nd(
                D_init, out_dim, masses=lm_mass, init=self.init, seed=self.seed,
                n_steps=160, target_radius=R0_init,
            )
        R0 = R0_init

        # 6. Particle-mesh optimization (both-phase 1/r core, whole-Phase-B ramp, heat-kernel virial)
        with torch.no_grad():
            if X_t is None:
                Y = (B_vals.unsqueeze(2) * Z0[lm_idx]).sum(dim=1)
                Y = Y - Y.mean(dim=0, keepdim=True)
                Y = Y * (R0_init / Y.square().sum(1).mean().sqrt().clamp_min(1e-12))
            else:
                Y = _extend_landmarks(X_t, macro_centroids, Z0, lm_mass, lm_idx, B_vals, alpha_pt, R0_init)
            gen_cpu = torch.Generator(device="cpu").manual_seed(self.seed + 17)
            Y = Y + torch.randn((N, out_dim), generator=gen_cpu, dtype=torch.float32).to(dev) * (0.01 * R0_init)

            P_sum = float(torch.clamp(edge_w.sum(), min=1e-6).item())
            att_norm = 4.0 * N / P_sum
            inv_m = torch.clamp(float(N) / torch.clamp(lm_mass, min=1.0), max=5.0 * float(N) / max(M_macro, 1))
            mass_fraction = (lm_mass / lm_mass.sum())[:, None]
            m1 = torch.zeros_like(Y)
            v1 = torch.zeros_like(Y)
            b1, b2, eps = 0.85, 0.99, 1e-8
            exag_end = int(0.25 * self.n_epochs)
            n_ramp = max(1, self.n_epochs - exag_end)
            lr_phaseA = max(0.18, 0.08 * R0_init)
            surf_gain = math.sqrt((out_dim + 2.0) / float(out_dim)) - 1.0
            delta_eff = float(self.delta_res) * (1.0 + surf_gain * w_2d)
            if out_dim == 2:
                rms_target = max(6.0, delta_eff * math.sqrt(float(N) / math.pi))
            elif out_dim == 3:
                rms_target = max(6.0, 2.0 * delta_eff * (float(N) ** (1.0 / 3.0)))
            else:
                rms_target = max(6.0, 2.0 * math.sqrt(float(out_dim)) * (float(N) ** (1.0 / float(out_dim))))
            beta_dyn = 0.25
            beta_cap = 0.65
            is_cuda = dev.type == "cuda"
            beta_t = torch.tensor(beta_dyn, device=dev, dtype=torch.float32) if is_cuda else None
            vir_out4 = torch.empty(4, device=dev, dtype=torch.float32) if is_cuda else None
            use_cuda_opt = is_cuda and out_dim <= 8
            cuda_att = None
            grad_att_buf = None
            if use_cuda_opt:
                from ._opt_cuda import CudaAttraction, virial_moments_cuda, fused_adam_cuda
                if out_dim in (2, 3) and edge_src.numel() > 0:
                    cuda_att = CudaAttraction(N, edge_src, edge_dst, edge_w)
                    grad_att_buf = torch.empty_like(Y)
            macro_force = _macro_force_function(d_hat, W_full, self.macro_loss, n_components=out_dim)
            landmarks = None
            use_cpu_fast = dev.type == "cpu" and out_dim in (2, 3)
            if use_cpu_fast:
                from ._cpu import Landmarks, adam_step, pressure
                landmarks = Landmarks(lm_idx, B_vals, lm_mass)
            grid_3d = min(int(self.grid_size), 80)
            step_b_base = 0.04
            r_rms_est = float(R0_init)

            for epoch in range(1, self.n_epochs + 1):
                phase_b = epoch > exag_end
                if epoch == exag_end + 1:
                    m1.zero_()
                    v1.zero_()

                if not phase_b:
                    att_mult = self.early_exag
                    mac_mult = 1.2
                    b_use = 0.25
                    m_use = None
                else:
                    ramp = min(1.0, (epoch - exag_end) / max(15.0, 0.10 * self.n_epochs))
                    att_mult = 1.5 * (1.0 - ramp) + 1.0 * ramp
                    mac_mult = 1.0 * (1.0 - ramp) + 0.85 * ramp
                    b_use = beta_t if (is_cuda and out_dim in (2, 3)) else (float(beta_t.item()) if is_cuda else beta_dyn)
                    m_use = ((1.0 - ramp) + ramp * mass_pt) if alpha_dens_eff > 1e-6 else None

                t_phase = epoch if not phase_b else (epoch - exag_end)
                if is_cuda:
                    r_rms_t = torch.sqrt((Y * Y).sum(dim=1).mean())
                    if not phase_b:
                        prog_a = (epoch - 1) / max(exag_end - 1, 1)
                        lr_f = lr_phaseA * (0.3 + 0.7 * 0.5 * (1.0 + math.cos(math.pi * prog_a)))
                        lr_t = lr_f
                        step_cap_t = 0.25 * max(R0_init, 1.5)
                        prog_b = 0.0
                    else:
                        prog_b = (epoch - exag_end - 1) / max(n_ramp - 1, 1)
                        cos_b = 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog_b))
                        lr_t = (step_b_base * cos_b) * r_rms_t.clamp_min(1.0)
                        step_cap_t = 0.25 * r_rms_t.clamp_min(R0_init)
                        # Approximate step size for dyadic grid level without forcing a CUDA sync every epoch
                        r_rms_est = r_rms_est * ((rms_target / max(r_rms_est, 0.5)) ** (1.0 / max(1, n_ramp - (epoch - exag_end) + 1)))
                        lr_f = step_b_base * max(r_rms_est, 1.0) * cos_b
                else:
                    R_rms = float(torch.sqrt((Y * Y).sum(dim=1).mean()).item())
                    if not phase_b:
                        prog_a = (epoch - 1) / max(exag_end - 1, 1)
                        lr = lr_phaseA * (0.3 + 0.7 * 0.5 * (1.0 + math.cos(math.pi * prog_a)))
                        step_cap = 0.25 * max(R0_init, 1.5)
                        prog_b = 0.0
                    else:
                        prog_b = (epoch - exag_end - 1) / max(n_ramp - 1, 1)
                        lr = step_b_base * max(R_rms, 1.0) * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog_b)))
                        step_cap = 0.25 * max(R_rms, R0_init)
                    lr_f = lr

                # (b) Both-phase mesh-spacing Particle-Mesh (2D/3D) or Exact Sampled Cauchy (d>3) Repulsion
                mesh_h3 = 0.0
                z_part3 = 1.0
                if out_dim == 2:
                    grad_rep_raw, _ = fft_cauchy_repulsion_2d(
                        Y, grid_size=self.grid_size, beta_rep=b_use, return_grid=False,
                        mass_pt=m_use, core=self.core, step_size=lr_f,
                        width_hint=(3.5 * max(r_rms_est, 1.0)) if is_cuda else None,
                    )
                elif out_dim == 3:
                    grad_rep_raw, z_part3, mesh_h3, _ = _fft_cauchy_repulsion_3d_impl(
                        Y, grid_size=grid_3d, beta_rep=b_use, return_grid=False,
                        mass_pt=m_use, core=self.core, step_size=lr_f,
                        width_hint=(3.2 * max(r_rms_est, 1.0)) if is_cuda else None,
                    )
                else:
                    grad_rep_raw, _ = rff_cauchy_repulsion_nd(
                        Y, beta_rep=b_use, mass_pt=m_use, seed=self.seed, epoch=epoch,
                    )
                grad_rep = grad_rep_raw * float(N)

                # (a) Local k-NN Cauchy attraction + coercive pseudo-Huber tail
                #     (+ smooth sub-voxel 3D Coulomb P3M correction in Phase B)
                use_p3m_3d = out_dim == 3 and self.core and phase_b and prog_b > 0.0 and (isinstance(mesh_h3, torch.Tensor) or mesh_h3 > 0.0)
                if attraction is not None:
                    if use_p3m_3d:
                        p3m_scale = (-4.0 * b_use * float(N) / max(z_part3, 1e-6)) * (prog_b * prog_b)
                        grad_att, grad_p3m = attraction.with_p3m_3d(
                            Y, att_mult * att_norm, p3m_scale, mesh_h3, mesh_h3 / 2.5, m_use,
                        )
                        grad_rep = grad_rep + grad_p3m
                    else:
                        grad_att = attraction(Y, att_mult * att_norm)
                elif cuda_att is not None:
                    Y_c = Y.contiguous()
                    if use_p3m_3d:
                        z_den = z_part3.clamp_min(1e-6) if isinstance(z_part3, torch.Tensor) else torch.tensor(max(z_part3, 1e-6), device=dev, dtype=torch.float32)
                        p3m_sc_t = (-4.0 * b_use * float(N) / z_den) * (prog_b * prog_b)
                        if not isinstance(p3m_sc_t, torch.Tensor):
                            p3m_sc_t = torch.tensor(p3m_sc_t, device=dev, dtype=torch.float32)
                        h3_t = mesh_h3 if isinstance(mesh_h3, torch.Tensor) else torch.tensor(mesh_h3, device=dev, dtype=torch.float32)
                        ok_att = cuda_att.with_p3m_3d(Y_c, att_mult * att_norm, p3m_sc_t, h3_t, m_use, grad_att_buf, grad_rep)
                    else:
                        ok_att = cuda_att(Y_c, att_mult * att_norm, grad_att_buf)
                    if ok_att:
                        grad_att = grad_att_buf
                    else:
                        diff_e = Y[edge_src] - Y[edge_dst]
                        r2_e = (diff_e * diff_e).sum(dim=1, keepdim=True)
                        inv_e = 1.0 / (1.0 + r2_e); sq_inv_e = torch.sqrt(inv_e)
                        f_e = (att_mult * att_norm * edge_w.unsqueeze(1) * (inv_e + 0.01 * sq_inv_e)) * diff_e
                        grad_att = torch.zeros_like(Y).index_add_(0, edge_src, f_e)
                        if use_p3m_3d:
                            eps_sub = mesh_h3 / 2.5
                            k_sub = sq_inv_e * (torch.pow(eps_sub * eps_sub + r2_e, -1.5) - torch.pow(mesh_h3 * mesh_h3 + r2_e, -1.5))
                            if m_use is not None:
                                k_sub = k_sub * (m_use[edge_src] * m_use[edge_dst]).unsqueeze(1)
                            z_den = z_part3.clamp_min(1e-6) if isinstance(z_part3, torch.Tensor) else max(z_part3, 1e-6)
                            grad_rep.index_add_(0, edge_src, (((-4.0 * b_use * float(N) / z_den) * (prog_b * prog_b)) * k_sub) * diff_e)
                else:
                    diff_e = Y[edge_src] - Y[edge_dst]
                    r2_e = (diff_e * diff_e).sum(dim=1, keepdim=True)
                    inv_e = 1.0 / (1.0 + r2_e)
                    sq_inv_e = torch.sqrt(inv_e)
                    coercive_fac = inv_e + 0.01 * sq_inv_e
                    f_e = (att_mult * att_norm * edge_w.unsqueeze(1) * coercive_fac) * diff_e
                    grad_att = torch.zeros_like(Y)
                    grad_att.index_add_(0, edge_src, f_e)
                    if use_p3m_3d:
                        eps_sub = mesh_h3 / 2.5
                        k_sub = sq_inv_e * (
                            torch.pow(eps_sub * eps_sub + r2_e, -1.5)
                            - torch.pow(mesh_h3 * mesh_h3 + r2_e, -1.5)
                        )
                        if m_use is not None:
                            k_sub = k_sub * (m_use[edge_src] * m_use[edge_dst]).unsqueeze(1)
                        z_den = z_part3.clamp_min(1e-6) if isinstance(z_part3, torch.Tensor) else max(z_part3, 1e-6)
                        p3m_scale = (-4.0 * b_use * float(N) / z_den) * (prog_b * prog_b)
                        grad_rep.index_add_(0, edge_src, (p3m_scale * k_sub) * diff_e)

                # (c) Live Empirical Barycenter Macro Coupling
                if self.gamma_macro > 0.0:
                    Z_live = (landmarks.reduce(Y) if landmarks is not None
                              else _compute_barycenters(Y, lm_idx, B_vals, lm_mass))
                    if is_cuda and (epoch > 1) and ((epoch - 1) % 8 != 0) and (epoch != exag_end + 1):
                        z_rms_now = torch.sqrt((Z_live * Z_live).sum(dim=1).mean()).clamp_min(1e-6)
                        r0_est = r0_anchor * (z_rms_now / z_rms_anchor)
                        grad_Z, R0 = _macro_cauchy_grad(Z_live, d_hat, W_full, self.macro_loss, r0_override=r0_est)
                    else:
                        grad_Z, R0 = macro_force(Z_live)
                        if is_cuda:
                            r0_anchor = R0
                            z_rms_anchor = torch.sqrt((Z_live * Z_live).sum(dim=1).mean()).clamp_min(1e-6)
                    gZ_pt = (grad_Z * R0) * inv_m.unsqueeze(1)
                    gZ_pt = _project_macro(Z_live, gZ_pt, mass_fraction)
                    grad_mac = (landmarks.spread(gZ_pt) if landmarks is not None
                                else (B_vals.unsqueeze(2) * gZ_pt[lm_idx]).sum(dim=1))
                else:
                    grad_mac = torch.zeros_like(Y)

                # Synchronized mass-conserving heat-kernel virial BEFORE coordinate update
                vir_scale = 0.0
                vir_scale_t = None
                if phase_b:
                    if use_cpu_fast:
                        vir_heat, vir_rms = pressure(
                            Y, macro_assign, hard_mass, H_vir, grad_att, grad_rep,
                        )
                        vir_scale = max(-0.8, min(0.8, vir_heat))
                        vir_beta = max(-0.8, min(0.8, (1.0 - lam_rms) * vir_heat + lam_rms * vir_rms))
                        beta_dyn = max(0.005, min(beta_cap, beta_dyn * math.exp(0.12 * vir_beta)))
                    elif is_cuda:
                        Z_hard = Y.new_zeros(M_macro, out_dim).index_add_(0, macro_assign, Y) / hard_mass.unsqueeze(1)
                        Z_sm = (H_vir @ Z_hard).contiguous()
                        if use_cuda_opt and virial_moments_cuda(Y.contiguous(), macro_assign, Z_sm, grad_att.contiguous(), grad_rep.contiguous(), vir_out4):
                            vh_t = vir_out4[0] / (vir_out4[1] + 1e-8)
                            vr_t = vir_out4[2] / (vir_out4[3] + 1e-8)
                        else:
                            g_local = grad_att + grad_rep
                            Y_rel = Y - Z_sm[macro_assign]
                            local_norm = torch.norm(g_local, dim=1)
                            f_diff = grad_att - grad_rep
                            vh_t = (Y_rel * g_local).sum() / ((torch.norm(Y_rel, dim=1) * local_norm).sum() + 1e-8)
                            vr_t = (f_diff * g_local).sum() / ((torch.norm(f_diff, dim=1) * local_norm).sum() + 1e-8)
                        vir_scale_t = vh_t.clamp(-0.8, 0.8)
                        vb_t = ((1.0 - lam_rms) * vh_t + lam_rms * vr_t).clamp(-0.8, 0.8)
                        beta_t = (beta_t * torch.exp(0.12 * vb_t)).clamp(0.005, beta_cap)
                    else:
                        g_local = grad_att + grad_rep
                        Z_hard = Y.new_zeros(M_macro, out_dim).index_add_(0, macro_assign, Y) / hard_mass.unsqueeze(1)
                        Y_rel = Y - (H_vir @ Z_hard)[macro_assign]
                        local_norm = torch.norm(g_local, dim=1)
                        f_diff = grad_att - grad_rep
                        vir_heat = float((Y_rel * g_local).sum().item()) / (
                            float((torch.norm(Y_rel, dim=1) * local_norm).sum().item()) + 1e-8)
                        vir_rms = float((f_diff * g_local).sum().item()) / (
                            float((torch.norm(f_diff, dim=1) * local_norm).sum().item()) + 1e-8)
                        vir_scale = max(-0.8, min(0.8, vir_heat))
                        vir_beta = max(-0.8, min(0.8, (1.0 - lam_rms) * vir_heat + lam_rms * vir_rms))
                        beta_dyn = max(0.005, min(beta_cap, beta_dyn * math.exp(0.12 * vir_beta)))

                if use_cpu_fast:
                    g_tot = grad_att + grad_rep + (mac_mult * self.gamma_macro) * grad_mac
                    adam_step(Y, g_tot, m1, v1, b1, b2, t_phase, lr, step_cap, eps)
                elif use_cuda_opt:
                    lr_vec = lr_t if isinstance(lr_t, torch.Tensor) else torch.tensor(lr_t, device=dev, dtype=torch.float32)
                    cap_vec = step_cap_t if isinstance(step_cap_t, torch.Tensor) else torch.tensor(step_cap_t, device=dev, dtype=torch.float32)
                    if not fused_adam_cuda(
                        Y, grad_att, grad_rep, grad_mac, m1, v1, lr_vec, cap_vec,
                        float(mac_mult * self.gamma_macro), b1, b2,
                        1.0 / (1.0 - b1 ** t_phase), 1.0 / (1.0 - b2 ** t_phase), eps,
                    ):
                        g_tot = grad_att + grad_rep + (mac_mult * self.gamma_macro) * grad_mac
                        gn = torch.norm(g_tot, dim=1, keepdim=True)
                        g_tot = torch.where(gn > 50.0, g_tot * (50.0 / torch.clamp(gn, min=1e-6)), g_tot)
                        m1.mul_(b1).add_(g_tot, alpha=1.0 - b1)
                        v1.mul_(b2).addcmul_(g_tot, g_tot, value=1.0 - b2)
                        m_hat = m1 / (1.0 - b1 ** t_phase)
                        v_hat = v1 / (1.0 - b2 ** t_phase)
                        step_vec = lr_vec * m_hat / (torch.sqrt(v_hat) + eps)
                        snorm = torch.norm(step_vec, dim=1, keepdim=True)
                        step_vec = torch.where(snorm > cap_vec, step_vec * (cap_vec / torch.clamp(snorm, min=1e-6)), step_vec)
                        Y = Y - step_vec
                else:
                    g_tot = grad_att + grad_rep + (mac_mult * self.gamma_macro) * grad_mac
                    gn = torch.norm(g_tot, dim=1, keepdim=True)
                    g_tot = torch.where(gn > 50.0, g_tot * (50.0 / torch.clamp(gn, min=1e-6)), g_tot)
                    m1.mul_(b1).add_(g_tot, alpha=1.0 - b1)
                    v1.mul_(b2).addcmul_(g_tot, g_tot, value=1.0 - b2)
                    m_hat = m1 / (1.0 - b1 ** t_phase)
                    v_hat = v1 / (1.0 - b2 ** t_phase)
                    lr_use = lr_t if is_cuda else lr
                    cap_use = step_cap_t if is_cuda else step_cap
                    step_vec = lr_use * m_hat / (torch.sqrt(v_hat) + eps)
                    snorm = torch.norm(step_vec, dim=1, keepdim=True)
                    step_vec = torch.where(snorm > cap_use, step_vec * (cap_use / torch.clamp(snorm, min=1e-6)), step_vec)
                    Y = Y - step_vec

                # Smooth whole-Phase-B geometric resolution ramp with continuous saturation damping
                if phase_b:
                    k_left = max(1, n_ramp - (epoch - exag_end) + 1)
                    if is_cuda:
                        rms_now_t = torch.sqrt((Y * Y).sum(dim=1).mean()).clamp_min(0.5)
                        w_ramp = 1.0 - vir_scale_t.clamp_min(0.0) * (beta_t / beta_cap).pow(4)
                        Y = Y * (rms_target / rms_now_t).pow(w_ramp / float(k_left))
                    else:
                        rms_now = max(0.5, float(torch.sqrt((Y * Y).sum(dim=1).mean()).item()))
                        w_ramp = 1.0 - max(0.0, vir_scale) * ((beta_dyn / beta_cap) ** 4)
                        Y = Y * ((rms_target / rms_now) ** (w_ramp / float(k_left)))
                Y = Y - Y.mean(dim=0, keepdim=True)

            if is_cuda:
                beta_dyn = float(beta_t.item())
                if isinstance(R0, torch.Tensor):
                    R0 = float(R0.item())

            # Unified fine-scale local chart refinement: identical 512-pt width and 20 steps
            # across CPU and CUDA, all dataset sizes N >= 4, and all output dimensions.
            if not atlas and N >= 4 and X_t is not None:
                from ._charts import refine_on_device
                Y = refine_on_device(X_t, Y, k_eff, 20)

            # Finalize frozen reference state & repulsive potential grid (2D/3D)
            Z_final = _compute_barycenters(Y, lm_idx, B_vals, lm_mass)
            if out_dim == 2:
                _, _, grid_state = fft_cauchy_repulsion_2d(
                    Y, grid_size=self.grid_size, beta_rep=beta_dyn, return_grid=True,
                    mass_pt=mass_pt if alpha_dens_eff > 1e-6 else None,
                    core=self.core,
                )
            elif out_dim == 3:
                _, _, grid_state = fft_cauchy_repulsion_3d(
                    Y, grid_size=grid_3d, beta_rep=beta_dyn, return_grid=True,
                    mass_pt=mass_pt if alpha_dens_eff > 1e-6 else None,
                    core=self.core,
                )
            else:
                grid_state = {"dim": out_dim}
            zn = (Z_final * Z_final).sum(dim=1)
            zd = torch.sqrt(torch.clamp(zn.unsqueeze(1) + zn.unsqueeze(0) - 2.0 * (Z_final @ Z_final.T), min=0.0))
            R0_final = float(torch.median(zd[zd > 1e-6]).item()) if (zd > 1e-6).any() else R0

        # Match the null distribution to the index actually used for queries.
        # Calibrating an approximate search against exact distances marks
        # ordinary high-dimensional noise as novel.
        self._list_links = None
        if atlas:
            from ._atlas import fit_routes
            links, knn_idx, knn_dists = fit_routes(
                X_t, ivf_centroids, ivf_assign, knn_idx, n_probe_eff)
            self._list_links = links.cpu()
        self._ood_state = fit_ood_state(knn_idx, knn_dists, valid=knn_valid)
        self._shift_ref = fit_open_space(Y, macro_assign, M_macro).detach().cpu()
        self._patch_size = N / M_macro

        self.beta_eq_ = float(beta_dyn)
        self.embedding_ = Y.detach().cpu().numpy().astype(np.float32)
        self._X_ref = X_t.detach().cpu() if X_t is not None else None
        self._Y_ref = Y.detach().cpu()
        self._ivf_centroids = ivf_centroids.detach().cpu() if ivf_centroids is not None else None
        self._ivf_assign = ivf_assign.detach().cpu() if ivf_assign is not None else None
        self._macro_centroids = macro_centroids.detach().cpu() if macro_centroids is not None else None
        self._Z_ref = Z_final.detach().cpu()
        self._sigma_ref = sigma.detach().cpu()
        self._m_tilde = m_tilde.detach().cpu()
        self._med_d_macro = med_d_macro
        self._R0 = R0_final
        self._grid_state = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in grid_state.items()}
        self._dev_cache = None
        return self

    def _ensure_ivf(self, dev: torch.device | None = None) -> None:
        if getattr(self, "_X_ref", None) is not None and getattr(self, "_ivf_centroids", None) is None:
            d_use = get_device(self.device_str) if dev is None else dev
            X_t = self._X_ref.to(d_use)
            N = len(X_t)
            M_ivf = min(self.n_ivf, max(4, N // 2))
            ic, ia, _ = density_tempered_seeding(
                X_t, n_landmarks=M_ivf, alpha=self.alpha_seed, seed=self.seed, n_lloyd=2
            )
            self._ivf_centroids = ic.detach().cpu()
            self._ivf_assign = ia.detach().cpu()

    def _get_dev_state(self, dev: torch.device) -> dict:
        if self._dev_cache is not None and self._dev_cache["dev"] == dev:
            return self._dev_cache
        self._ensure_ivf(dev)
        if not hasattr(self, "_shift_ref"):
            # A model saved before v0.3: rebuilt on first use, on the device now in force.
            self._rebuild_query_state(dev)
        ood_dev = {
            k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
            for k, v in self._ood_state.items()
        }
        self._dev_cache = {
            "dev": dev,
            "X_ref": self._X_ref.to(dev) if self._X_ref is not None else None,
            "Y_ref": self._Y_ref.to(dev),
            "ivf_c": self._ivf_centroids.to(dev) if self._ivf_centroids is not None else None,
            "ivf_a": self._ivf_assign.to(dev) if self._ivf_assign is not None else None,
            "list_links": self._list_links.to(dev) if getattr(self, "_list_links", None) is not None else None,
            "mac_c": self._macro_centroids.to(dev) if self._macro_centroids is not None else None,
            "D_macro": self._D_macro_ref.to(dev) if getattr(self, "_D_macro_ref", None) is not None else None,
            "macro_assign": self._macro_assign_ref.to(dev) if getattr(self, "_macro_assign_ref", None) is not None else None,
            "Z_ref": self._Z_ref.to(dev),
            "sigma_ref": self._sigma_ref.to(dev),
            "shift_ref": self._shift_ref.to(dev),
            "patch_size": self._patch_size,
            "m_tilde": self._m_tilde.to(dev),
            "grid_state": {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in self._grid_state.items()},
            "ood_state": ood_dev,
            "beta_eq": float(getattr(self, "beta_eq_", 0.25)),
        }
        return self._dev_cache

    def transform_with_diagnostics(
        self,
        X_new,
        n_newton: int = 10,
        compute_ift: bool = True,
        return_diagnostics: bool = True,
        chunk_size: int = 4096,
    ) -> dict[str, np.ndarray]:
        """Zero-drift online projection, calibrated novelty and open-space placement of unsupported rows."""
        from scipy import sparse

        if n_newton < 0 or chunk_size < 1:
            raise ValueError("Expected nonnegative n_newton and positive chunk_size")
        metric = getattr(self, "metric", "euclidean")
        dev = get_device(self.device_str)
        if metric == "precomputed":
            st = self._get_dev_state(dev)
            n_ref = int(getattr(self, "_n_ref", len(self._Y_ref)))
            k = getattr(self, "_k_eff", min(self.n_neighbors, n_ref))
            q_idx, q_dists, q_valid = parse_precomputed_query(X_new, n_ref, k, dev)
            out = self._place_neighbors(None, q_idx, q_dists, st, n_newton, compute_ift,
                                        return_diagnostics, chunk_size=chunk_size, q_valid=q_valid)
            return {name: value.cpu().numpy() for name, value in out.items()}

        if sparse.issparse(X_new):
            if X_new.ndim != 2:
                raise ValueError(f"Expected 2D matrix (M, D), got shape {X_new.shape}")
            if X_new.shape[1] != self._X_ref.shape[1]:
                raise ValueError(f"Expected {self._X_ref.shape[1]} features, got {X_new.shape[1]}")
            if getattr(self, "_is_atlas", False):
                from .megascale import project_atlas
                return project_atlas(self, X_new, n_newton=n_newton, compute_ift=compute_ift, diagnostics=return_diagnostics)
            X_in = X_new
        else:
            X_arr = np.asarray(X_new)
            if X_arr.ndim != 2:
                raise ValueError(f"Expected 2D array (M, D), got shape {X_arr.shape}")
            if X_arr.shape[1] != self._X_ref.shape[1]:
                raise ValueError(f"Expected {self._X_ref.shape[1]} features, got {X_arr.shape[1]}")
            if getattr(self, "_is_atlas", False):
                from .megascale import project_atlas
                return project_atlas(self, X_arr, n_newton=n_newton, compute_ift=compute_ift, diagnostics=return_diagnostics)
            X_in = X_arr

        st = self._get_dev_state(dev)
        x_mean = getattr(self, "_x_mean", None)
        x_scale = float(getattr(self, "_x_scale", 1.0))
        X_proc = preprocess_transform(X_in, metric, x_mean, x_scale)
        X_q = torch.as_tensor(X_proc, device=dev, dtype=torch.float32)
        if len(X_q) == 0:
            k = getattr(self, "_k_eff", min(self.n_neighbors, st["X_ref"].shape[0]))
            empty_idx = torch.empty((0, k), device=dev, dtype=torch.long)
            empty_d = torch.empty((0, k), device=dev, dtype=torch.float32)
            out = self._place_neighbors(X_q, empty_idx, empty_d, st, n_newton, compute_ift,
                                        return_diagnostics, chunk_size=chunk_size)
            return {name: value.cpu().numpy() for name, value in out.items()}
        k = getattr(self, "_k_eff", min(self.n_neighbors, st["X_ref"].shape[0]))
        n_probe_eff = getattr(self, "_n_probe_eff", self.n_probe)

        q_idx, q_dists = ivf_knn(
            st["X_ref"], st["ivf_c"], st["ivf_a"], k=k, n_probe=n_probe_eff, exclude_self=False, Q=X_q
        )

        out = self._place_neighbors(X_q, q_idx, q_dists, st, n_newton, compute_ift,
                                    return_diagnostics, chunk_size=chunk_size)
        return {name: value.cpu().numpy() for name, value in out.items()}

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
        unchanged (zero reference drift) while the living search index, novelty calibration,
        and open-space layout absorb the new batch. With ``freeze_reference=False``, old and
        new points undergo warm-started Phase-B relaxation preserving global orientation.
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
        self._ensure_ivf()
        state = {k: v for k, v in self.__dict__.items() if k != "_dev_cache"}
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path: str) -> "MERIDIAN":
        obj = cls.__new__(cls)
        with open(path, "rb") as f:
            obj.__dict__.update(pickle.load(f))
        obj._dev_cache = None
        return obj

    def _rebuild_query_state(self, dev: torch.device) -> None:
        """Recompute novelty calibration and open-space moves for a model saved before v0.3.

        Both derive from what such a file already holds (reference rows, their map
        coordinates, the search index and the macro centroids); the map itself is untouched.
        """
        with torch.no_grad():
            X = self._X_ref.to(dev)
            cells, cell_of = self._ivf_centroids.to(dev), self._ivf_assign.to(dev)
            k, n = self._k_eff, len(X)
            atlas = getattr(self, "_is_atlas", False) and getattr(self, "_list_links", None) is not None
            if atlas:
                # Leave one out through the same routed search the queries use.
                from ._atlas import AtlasIndex
                routed = AtlasIndex(dict(X_ref=X, ivf_c=cells, ivf_a=cell_of, list_links=self._list_links.to(dev)),
                                    k + 1, self._n_probe_eff)
                ids, dist = routed(X)
                keep = ids != torch.arange(n, device=dev)[:, None]
                keep[:, -1] &= ~keep.all(1)
                ids, dist = ids[keep].view(n, k), dist[keep].view(n, k)
            else:
                ids, dist = ivf_knn(X, cells, cell_of, k=k, n_probe=self._n_probe_eff, exclude_self=True)
            macro = self._macro_centroids.to(dev)
            if len(macro) == len(cells):
                patch = cell_of
            else:
                patch = torch.cat([torch.cdist(X[i:i + 8192], macro).argmin(1) for i in range(0, n, 8192)])
            self._ood_state = fit_ood_state(ids, dist)
            self._shift_ref = fit_open_space(self._Y_ref.to(dev), patch, len(macro)).cpu()
            self._patch_size = n / len(macro)
            # A streaming fit from before v0.3 did not record the largest novelty among its
            # rows: without that bar no later row is sent all the way to open space.
