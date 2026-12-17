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
