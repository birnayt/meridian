"""Regression tests for MERIDIAN v0.9.0 breakthroughs and numerical fixes."""
import math
import numpy as np
import pytest
import torch
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from meridian import MERIDIAN


def test_v090_ht_weights_and_welford_exact():
    """Post-stratified Horvitz-Thompson weights sum to atlas_size; Welford stats match exact."""
    from meridian.megascale import _choose_atlas_weighted

    rng = np.random.default_rng(123)
    # 50:1 imbalanced 2-cluster + rare niche
    c0 = rng.normal(0.0, 1.0, (2500, 12))
    c1 = rng.normal(15.0, 1.0, (50, 12))
    c2 = rng.normal(-20.0, 0.5, (10, 12))
    X = np.vstack([c0, c1, c2]).astype(np.float32)
    sample, pick, w_tilde, mean_w, scale_w = _choose_atlas_weighted(
        X, size=400, device=torch.device("cpu"), seed=0, metric="euclidean"
    )
    assert sample.shape == (400, 12)
    assert pick.shape == (400,) and len(np.unique(pick)) == 400
    assert w_tilde is not None and w_tilde.shape == (400,)
    assert abs(float(w_tilde.sum()) - 400.0) < 1e-2
    assert (w_tilde > 0.0).all()
    exact_mean = X.astype(np.float64).mean(axis=0)
    exact_scale = math.sqrt(float(((X.astype(np.float64) - exact_mean) ** 2).mean()))
    np.testing.assert_allclose(mean_w, exact_mean, atol=1e-4, rtol=1e-4)
    assert abs(scale_w - exact_scale) / exact_scale < 1e-4

    # Sparse CSR path
    Xsp = sparse.random(1200, 32, density=0.1, format="csr", dtype=np.float32, random_state=7)
    _, _, w_sp, mean_sp, scale_sp = _choose_atlas_weighted(
        Xsp, size=200, device=torch.device("cpu"), seed=1, metric="euclidean"
    )
    assert abs(float(w_sp.sum()) - 200.0) < 1e-2
    Xd = Xsp.toarray().astype(np.float64)
    np.testing.assert_allclose(mean_sp, Xd.mean(axis=0), atol=1e-4, rtol=1e-4)
    assert abs(scale_sp - math.sqrt(float(((Xd - Xd.mean(axis=0)) ** 2).mean()))) < 1e-4

    # End-to-end imbalanced megascale fit + transform
    m = MERIDIAN(device="cpu", n_epochs=40, atlas_size=300, seed=0).fit(X)
    assert m.embedding_.shape == (len(X), 2) and np.isfinite(m.embedding_).all()
    Y0 = m.embedding_.copy()
    res = m.transform_with_diagnostics(X[:15], compute_ift=True)
    assert np.isfinite(res["Y"]).all() and np.isfinite(res["jacobian_norm"]).all()
    np.testing.assert_array_equal(m.embedding_, Y0)


def test_v090_dual_mls_continuity_and_zero_ood_rays():
    """Smooth KDE + dual 1st-order MLS eliminates Voronoi jumps and keeps OOD bounded."""
    from meridian.ood import fit_ood_state, place_queries_with_diagnostics
    from meridian.primitives import ivf_knn

    dev = torch.device("cpu")
    x_ref = torch.arange(100, dtype=torch.float32, device=dev)[:, None]
    y_ref = torch.stack([torch.arange(100, dtype=torch.float32, device=dev), torch.zeros(100)], dim=1)
    ki, kd = ivf_knn(x_ref, None, None, k=15, n_probe=1, exclude_self=True)
    ood_st = fit_ood_state(ki, kd)
    dev_st = {"X_ref": x_ref, "Y_ref": y_ref, "Z_ref": y_ref[:4], "mac_c": x_ref[:4], "m_tilde": torch.ones(4)}

    q_pts = np.concatenate([
        np.array([0.0, 50.499, 50.501], dtype=np.float32),
        np.linspace(10.0, 90.0, 400, dtype=np.float32),
        np.array([500.0, -500.0], dtype=np.float32),
    ])[:, None]
    Qt = torch.as_tensor(q_pts, device=dev)
    qi, qd = ivf_knn(x_ref, None, None, k=15, n_probe=1, exclude_self=False, Q=Qt)
    res = place_queries_with_diagnostics(Qt, qi, qd, dev_st, ood_st, 1.0, 1.0, compute_ift=True)
    yp = res["Y"][:, 0].numpy()

    assert abs(yp[0]) < 0.15, f"boundary error {yp[0]}"
    assert abs(yp[2] - yp[1]) < 0.02, f"Voronoi jump {abs(yp[2] - yp[1])}"
    interior = yp[3:403]
    true_int = q_pts[3:403, 0]
    assert float(np.mean(np.abs(interior - true_int))) < 0.02
    assert float(np.mean(np.abs(interior - np.round(interior)) < 0.05)) < 0.15
    # Far OOD points must remain inside/near reference bounds (no laser rays)
    assert -5.0 <= yp[404] <= 105.0 and -5.0 <= yp[403] <= 105.0
    assert torch.isfinite(res["jacobian_norm"]).all() and (res["jacobian_norm"] >= 0).all()
    assert torch.isfinite(res["crowding_anisotropy"]).all()


def test_v090_dball_macro_target_and_disconnected_mask():
    """Exact d-ball CDF tables for d >= 2 and exact disconnected-graph landmark masking."""
    from meridian._macro import _ball_cdf_table, macro_target

    meds = []
    for d in (2, 3, 4, 8):
        cdf, med = _ball_cdf_table(d)
        assert cdf[0] == 0.0 and cdf[-1] == 1.0
        assert np.all(np.diff(cdf) >= 0.0)
        assert 0.5 < med < 2.0
        meds.append(med)
    assert all(meds[i] < meds[i + 1] for i in range(len(meds) - 1)), meds

    D = torch.tensor([[0.0, 1.0, 2.0, 3.0],
                      [1.0, 0.0, 1.5, 2.5],
                      [2.0, 1.5, 0.0, 1.0],
                      [3.0, 2.5, 1.0, 0.0]])
    mass = torch.ones(4)
    t3 = macro_target(D, mass, blend=1.0, n_components=3)
    t8 = macro_target(D, mass, blend=1.0, n_components=8)
    assert torch.isfinite(t3).all() and torch.isfinite(t8).all()

    # Disconnected 2-component precomputed graph must stay cleanly separated
    rng = np.random.default_rng(19)
    a = rng.normal(0.0, 1.0, (80, 6)).astype(np.float32)
    b = rng.normal(0.0, 1.0, (80, 6)).astype(np.float32)
    D_full = np.full((160, 160), np.inf, dtype=np.float32)
    D_full[:80, :80] = cdist(a, a)
    D_full[80:, 80:] = cdist(b, b)
    np.fill_diagonal(D_full, 0.0)
    Y = MERIDIAN(metric="precomputed", device="cpu", n_epochs=120, seed=0).fit_transform(D_full)
    assert np.isfinite(Y).all()
    sep = float(np.linalg.norm(Y[:80].mean(0) - Y[80:].mean(0)))
    r_in = 0.5 * (
        float(np.linalg.norm(Y[:80] - Y[:80].mean(0), axis=1).mean())
        + float(np.linalg.norm(Y[80:] - Y[80:].mean(0), axis=1).mean())
    )
    assert sep / max(r_in, 1e-6) > 2.5


def test_v090_cached_kernel_and_weighted_self_energy():
    """Cached kernel spectra match refreshed spectra and self-energy subtraction fixes weighted Z."""
    from meridian.primitives import fft_cauchy_repulsion_2d

    rng = np.random.default_rng(5)
    Y = torch.tensor(rng.normal(0.0, 15.0, (1200, 2)).astype(np.float32))
    m = torch.tensor(np.exp(rng.normal(0.0, 1.2, 1200)).astype(np.float32))
    m = m / m.mean()

    cache = {}
    g1, z1 = fft_cauchy_repulsion_2d(Y, grid_size=256, mass_pt=m, box_cache=cache, refresh_box=True)
    g2, z2 = fft_cauchy_repulsion_2d(Y, grid_size=256, mass_pt=m, box_cache=cache, refresh_box=False)
    torch.testing.assert_close(g2, g1, atol=1e-6, rtol=1e-5)
    assert abs(float(z2) - float(z1)) / max(float(z1), 1e-6) < 1e-6

    diff = Y.unsqueeze(1) - Y.unsqueeze(0)
    r2 = (diff * diff).sum(dim=2)
    K = 1.0 / (1.0 + r2)
    K.fill_diagonal_(0.0)
    z_exact = float((K * (m[:, None] * m[None, :])).sum().item())
    assert abs(float(z1) - z_exact) / z_exact < 0.05


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_v090_cuda_graph_parity_and_bary_reduce():
    """Fused bary_reduce_cuda matches reference and CUDA-graph Phase B matches eager."""
    from meridian._opt_cuda import bary_reduce_cuda
    from meridian.meridian import _compute_barycenters

    torch.manual_seed(9)
    N, M, K = 2048, 64, 4
    Y = torch.randn((N, 2), device="cuda")
    lm_idx = torch.randint(0, M, (N, K), device="cuda", dtype=torch.long)
    B = torch.softmax(torch.randn((N, K), device="cuda"), dim=1)
    mass = torch.zeros(M, device="cuda").scatter_add_(0, lm_idx.reshape(-1), B.reshape(-1))
    inv_mass = 1.0 / mass.clamp_min(1e-8)
    Z_ref = _compute_barycenters(Y, lm_idx, B, mass)
    Z_got = bary_reduce_cuda(Y, lm_idx, B, inv_mass)
    assert Z_got is not None
    torch.testing.assert_close(Z_got, Z_ref, atol=1e-4, rtol=1e-4)

    rng = np.random.default_rng(17)
    ctrs = rng.normal(0.0, 10.0, (8, 16)).astype(np.float32) * np.linspace(0.5, 2.0, 8, dtype=np.float32)[:, None]
    X = np.vstack([c + rng.normal(0.0, 0.5, (150, 16)).astype(np.float32) for c in ctrs])
    Yg = MERIDIAN(device="cuda", n_epochs=180, seed=0).fit_transform(X)
    orig = torch.cuda.is_current_stream_capturing
    torch.cuda.is_current_stream_capturing = lambda *a, **k: True
    try:
        Ye1 = MERIDIAN(device="cuda", n_epochs=180, seed=0).fit_transform(X)
        Ye2 = MERIDIAN(device="cuda", n_epochs=180, seed=0).fit_transform(X)
    finally:
        torch.cuda.is_current_stream_capturing = orig
    i, j = rng.integers(0, len(X), 10000), rng.integers(0, len(X), 10000)
    sp_ge = float(spearmanr(np.linalg.norm(Yg[i] - Yg[j], axis=1), np.linalg.norm(Ye1[i] - Ye1[j], axis=1)).statistic)
    sp_ee = float(spearmanr(np.linalg.norm(Ye1[i] - Ye1[j], axis=1), np.linalg.norm(Ye2[i] - Ye2[j], axis=1)).statistic)
    assert sp_ge > 0.90 and abs(sp_ge - sp_ee) < 0.08, f"sp_ge={sp_ge:.4f} sp_ee={sp_ee:.4f}"


def test_v090_hybrid_affinity_entropy_scale_invariance():
    """Gaussian branch in calibrate_hybrid_affinities hits target entropy across 1e-6..1e6 scaling."""
    from meridian.primitives import calibrate_hybrid_affinities, ivf_knn

    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, (600, 40)).astype(np.float32)
    Xt = torch.as_tensor(X)
    ki, kd = ivf_knn(Xt, None, None, k=60, n_probe=1, exclude_self=True)
    _, _, ew1, _ = calibrate_hybrid_affinities(ki, kd, k_local=15, perplexity=30.0, mix=0.0)
    _, _, ew_hi, _ = calibrate_hybrid_affinities(ki, kd * 1e6, k_local=15, perplexity=30.0, mix=0.0)
    _, _, ew_lo, _ = calibrate_hybrid_affinities(ki, kd * 1e-6, k_local=15, perplexity=30.0, mix=0.0)
    torch.testing.assert_close(ew_hi, ew1, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(ew_lo, ew1, atol=1e-6, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_v090_cuda_graph_mesh_parity_and_multigpu():
    """CUDA-graph Phase B matches eager on the FFT/CIC mesh path (N > exact_small=3072) and works on cuda:1."""
    rng = np.random.default_rng(23)
    ctrs = rng.normal(0.0, 8.0, (8, 16)).astype(np.float32)
    X = np.vstack([c + rng.normal(0.0, 0.8, (512, 16)).astype(np.float32) for c in ctrs])
    Yg = MERIDIAN(device="cuda", n_epochs=180, seed=0).fit_transform(X)
    orig = torch.cuda.is_current_stream_capturing
    torch.cuda.is_current_stream_capturing = lambda *a, **k: True
    try:
        Ye = MERIDIAN(device="cuda", n_epochs=180, seed=0).fit_transform(X)
    finally:
        torch.cuda.is_current_stream_capturing = orig
    i, j = rng.integers(0, len(X), 15000), rng.integers(0, len(X), 15000)
    sp = float(spearmanr(np.linalg.norm(Yg[i] - Yg[j], axis=1), np.linalg.norm(Ye[i] - Ye[j], axis=1)).statistic)
    assert sp > 0.95, f"CUDA graph mesh parity Spearman={sp}"

    if torch.cuda.device_count() > 1:
        Y1 = MERIDIAN(device="cuda:1", n_epochs=160, seed=0).fit_transform(X[:1000])
        assert Y1.shape == (1000, 2) and np.isfinite(Y1).all()


def test_v090_ood_n_newton_zero_and_alpha_tan_jacobian():
    """n_newton=0 runs zero IRLS steps and jacobian_norm is attenuated by alpha_tan for far OOD."""
    rng = np.random.default_rng(31)
    X = rng.normal(0.0, 1.0, (300, 8)).astype(np.float32)
    m = MERIDIAN(device="cpu", n_epochs=40, seed=0).fit(X)
    r0 = m.transform_with_diagnostics(X[:10], n_newton=0, compute_ift=True)
    r_far = m.transform_with_diagnostics(X[:10] + 1e4, n_newton=5, compute_ift=True)
    assert np.isfinite(r0["Y"]).all() and np.isfinite(r0["jacobian_norm"]).all()
    assert float(r_far["jacobian_norm"].mean()) < float(r0["jacobian_norm"].mean()) * 1e-2


@pytest.mark.parametrize("mode,device", [
    ("exact_gemm", "cpu"),
    ("cpu_ivf", "cpu"),
    ("megascale_atlas", "cpu"),
    pytest.param("exact_gemm", "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param("megascale_atlas", "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_extreme_finite_ood_transform_stays_finite_and_preserves_direction(mode, device):
    """Extreme finite float32 OOD queries must not lose directional ranking (>=1e8) or return NaN (>=1e20)."""
    rng = np.random.default_rng(42)
    centers = rng.normal(0.0, 5.0, size=(6, 16))
    if mode == "exact_gemm":
        n_per, atlas_size = 50, 2000
    elif mode == "cpu_ivf":
        n_per, atlas_size = 350, 5000
    else:
        n_per, atlas_size = 150, 250
    X = np.vstack([c + 0.7 * rng.normal(size=(n_per, 16)) for c in centers]).astype(np.float32)
    m = MERIDIAN(device=device, n_epochs=35, atlas_size=atlas_size, seed=42).fit(X)

    # Point along the LAST cluster (index 5) so arbitrary fallback to row 0..14 lands in the wrong cluster
    u = (centers[-1] / np.linalg.norm(centers[-1])).astype(np.float32)
    scales = [1e2, 1e6, 1e10, 1e20, 1e30, 1e35]
    Q_far = np.vstack([u * np.float32(s) for s in scales])
    Q_mix = np.vstack([X[:8], Q_far])

    r_normal = m.transform_with_diagnostics(X[:8], compute_ift=True)
    r_mix = m.transform_with_diagnostics(Q_mix, compute_ift=True)
    for key in ("Y", "novelty", "in_dist_support", "distortion_kl", "jacobian_norm", "crowding_anisotropy"):
        assert np.isfinite(r_mix[key]).all(), f"{mode}: non-finite {key}"
        np.testing.assert_allclose(r_mix[key][:8], r_normal[key], atol=1e-6, rtol=1e-6)

    Y_far = r_mix["Y"][8:]
    nov_far = r_mix["novelty"][8:]
    cluster_means = np.vstack([m.embedding_[c * n_per:(c + 1) * n_per].mean(0) for c in range(6)])
    # Directional ranking preserved across all scales: every far query lands on cluster 5 (never teleports to cluster 0)
    for idx_s, sc in enumerate(scales):
        nearest_c = int(np.argmin(np.linalg.norm(cluster_means - Y_far[idx_s], axis=1)))
        assert nearest_c == 5, f"{mode}: scale={sc:.0e} landed in cluster {nearest_c}, expected 5"
    # Asymptotic far-field placements 1e10..1e35 are mutually consistent
    for idx_s in range(3, len(scales)):
        assert float(np.linalg.norm(Y_far[idx_s] - Y_far[2])) < 1e-3
    # Novelty strictly increases with OOD scale and support drops to 0
    assert all(nov_far[i] < nov_far[i + 1] for i in range(len(scales) - 1)), nov_far
    assert float(r_mix["in_dist_support"][8:].max()) < 0.01

    # Opposing extreme finite queries (1e25, -1e25, 1e35) stay finite and distinct
    Q_opp = np.vstack([u * np.float32(1e25), -u * np.float32(1e25), u * np.float32(1e35)])
    r_opp = m.transform_with_diagnostics(Q_opp, compute_ift=True)
    for key, val in r_opp.items():
        assert np.isfinite(val).all(), f"{mode}: non-finite opp {key}"
    assert float(np.linalg.norm(r_opp["Y"][0] - r_opp["Y"][1])) > 1e-2
    assert float(r_opp["novelty"][2]) > float(r_opp["novelty"][0])

    # Continuity across the unified finfo-derived near/far transition (0.99 vs 1.01 vs 0.97..0.99 slope)
    from meridian.primitives import far_norm_threshold
    dev = torch.device(device)
    st = m._get_dev_state(dev)
    x_ref = st["X_ref"].detach().cpu().numpy().astype(np.float64)
    scale_x = float(m._x_scale)
    far_t = far_norm_threshold(np.float32)
    q_pre = (m._x_mean + (u.astype(np.float64) * (0.97 * far_t) * scale_x)).astype(np.float32)
    q_lo = (m._x_mean + (u.astype(np.float64) * (0.99 * far_t) * scale_x)).astype(np.float32)
    q_hi = (m._x_mean + (u.astype(np.float64) * (1.01 * far_t) * scale_x)).astype(np.float32)
    r_straddle = m.transform_with_diagnostics(np.vstack([q_pre, q_lo, q_hi]), compute_ift=True)
    assert float(np.linalg.norm(r_straddle["Y"][2] - r_straddle["Y"][1])) < 1e-2
    base_dnov = max(abs(float(r_straddle["novelty"][1] - r_straddle["novelty"][0])), 1e-3)
    cross_dnov = abs(float(r_straddle["novelty"][2] - r_straddle["novelty"][1]))
    assert cross_dnov < 2.0 * base_dnov + 0.05

    # Exact float64 distance accuracy on far queries vs brute-force reference distances
    if mode in ("exact_gemm", "cpu_ivf"):
        q_normed = ((Q_far.astype(np.float64) - m._x_mean[None, :]) / scale_x).astype(np.float32)
        q_t = torch.from_numpy(q_normed).to(dev)
        if mode == "exact_gemm":
            from meridian.primitives import ivf_knn
            idx_k, dist_k = ivf_knn(st["X_ref"], k=15, Q=q_t)
            # All-far batch exercises the in-place addcmul_ path without near rows
            idx_only, dist_only = ivf_knn(st["X_ref"], k=15, Q=q_t[-3:])
            assert torch.equal(idx_only, idx_k[-3:])
            assert torch.equal(dist_only, dist_k[-3:])
        else:
            from meridian._cpu import ivf_knn as cpu_ivf_knn
            idx_k, dist_k = cpu_ivf_knn(
                st["X_ref"], m._ivf_centroids, m._ivf_assign, q_t, 15, 32, False
            )
        bf_d = np.linalg.norm(q_normed[:, None, :].astype(np.float64) - x_ref[idx_k.cpu().numpy()], axis=-1)
        np.testing.assert_allclose(dist_k.cpu().numpy(), np.minimum(bf_d, np.finfo(np.float32).max), rtol=1e-5, atol=1e-5)

    # float64 query overflowing float32 normalized range raises ValueError consistently across all paths
    Q_over = (u[None, :].astype(np.float64) * 1e40)
    with pytest.raises(ValueError, match="NaN, Inf or values outside"):
        m.transform(Q_over)


def test_extreme_ood_k1_ift_and_calibrate_local_affinities_scale_invariance():
    """k=1 IFT, near-duplicate Jacobian continuity, and calibrate_local_affinities stay finite across scales."""
    from meridian.primitives import calibrate_local_affinities

    rng = np.random.default_rng(7)
    X = rng.normal(size=(30, 8)).astype(np.float32)
    m = MERIDIAN(n_neighbors=1, device="cpu", n_epochs=20, seed=42).fit(X)
    Q = np.vstack([X[:3], np.full((2, 8), 1e20, dtype=np.float32), np.full((2, 8), 1e35, dtype=np.float32)])
    res = m.transform_with_diagnostics(Q, compute_ift=True)
    for key, val in res.items():
        assert np.isfinite(val).all(), f"k=1 non-finite {key}"

    # Near-duplicate query at d=1e-9 preserves smooth product-clamp Jacobian continuity (no spike)
    from meridian.ood import _local_sensitivity
    x0 = torch.zeros((1, 4), dtype=torch.float32)
    feats = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    delta = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)
    curv = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
    sc = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
    jn0, _ = _local_sensitivity(x0, feats, delta, curv, sc, torch.tensor([[0.0, 1.0]]))
    x_tiny = torch.tensor([[1e-9, 0.0, 0.0, 0.0]], dtype=torch.float32)
    jn_tiny, _ = _local_sensitivity(x_tiny, feats, delta, curv, sc, torch.tensor([[1e-9, 1.0]]))
    x_smaller = torch.tensor([[1e-11, 0.0, 0.0, 0.0]], dtype=torch.float32)
    jn_smaller, _ = _local_sensitivity(x_smaller, feats, delta, curv, sc, torch.tensor([[1e-11, 1.0]]))
    # Exact product-clamp decays smoothly as O(d / 1e-8) -> 0 (no unit jump when scale * d < 1e-8)
    assert abs(float(jn_tiny[0] - jn0[0])) < 0.01
    assert abs(float(jn_smaller[0] - jn0[0])) < 1e-4

    d_base = torch.tensor([[0.1, 0.2, 0.4, 0.8, 1.5], [1.0, 1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
    _, s_base, p_base = calibrate_local_affinities(d_base)
    _, s_lo, p_lo = calibrate_local_affinities(d_base * 1e-12)
    _, s_hi, p_hi = calibrate_local_affinities(d_base * 1e35)
    assert torch.isfinite(s_lo).all() and torch.isfinite(s_hi).all()
    assert float(s_base[1]) >= 1e-30  # preserves original 1e-30 lo floor on tied distances
    torch.testing.assert_close(p_lo, p_base, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(p_hi, p_base, atol=1e-6, rtol=1e-5)

    # Per-row fallback isolation: mixing an overflowing row never shifts an in-range row by even 1 ULP
    from meridian.ood import score_ood
    st_ood = m._get_dev_state(torch.device("cpu"))["ood_state"]
    q_idx = torch.zeros((2, 2), dtype=torch.long)
    d_near = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
    d_mix = torch.tensor([[0.5, 0.5], [3.0e38, 3.0e38]], dtype=torch.float32)
    nov_n, sup_n = score_ood(q_idx[:1], d_near, st_ood)
    nov_m, sup_m = score_ood(q_idx, d_mix, st_ood)
    assert torch.isfinite(nov_m).all() and torch.isfinite(sup_m).all()
    assert torch.equal(nov_m[:1], nov_n) and torch.equal(sup_m[:1], sup_n)

    # Same per-row isolation in score_ood(valid=...) even when an invalid slot on the overflowing row is inf
    v_mix = torch.tensor([[True, False], [True, False]])
    d_near2 = torch.tensor([[0.5, 0.0]], dtype=torch.float32)
    d_mix2 = torch.tensor([[0.5, 0.0], [3.0e38, float("inf")]], dtype=torch.float32)
    nov_v_n, sup_v_n = score_ood(q_idx[:1], d_near2, st_ood, valid=v_mix[:1])
    nov_v_m, sup_v_m = score_ood(q_idx, d_mix2, st_ood, valid=v_mix)
    assert torch.isfinite(nov_v_m).all() and torch.isfinite(sup_v_m).all()
    assert torch.equal(nov_v_m[:1], nov_v_n) and torch.equal(sup_v_m[:1], sup_v_n)

    # Same per-row isolation in _local_sensitivity
    x_mix = torch.tensor([[1e-9, 0.0, 0.0, 0.0], [1e35, 0.0, 0.0, 0.0]], dtype=torch.float32)
    feats_mix = feats.expand(2, -1, -1).contiguous()
    delta_mix = delta.expand(2, -1, -1).contiguous()
    curv_mix = curv.expand(2, -1).contiguous()
    sc_mix = torch.tensor([[1.0, 1.0], [1e10, 1e10]], dtype=torch.float32)
    d_sens = torch.tensor([[1e-9, 1.0], [1e35, 1e35]], dtype=torch.float32)
    jn_m, an_m = _local_sensitivity(x_mix, feats_mix, delta_mix, curv_mix, sc_mix, d_sens)
    assert torch.isfinite(jn_m).all() and torch.isfinite(an_m).all()
    assert torch.equal(jn_m[:1], jn_tiny)
