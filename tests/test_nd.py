"""Tests for native 3D particle-mesh, general d>3 embeddings, and 3D megascale."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import kneighbors_graph
import torch

from meridian import MERIDIAN, embed_anndata
from meridian._charts import _graph, _optimize
from meridian._nd import burer_monteiro_init_nd, fft_cauchy_repulsion_3d, rff_cauchy_repulsion_nd
from meridian.megascale import fit_meridian_megascale


def _procrustes_r2(A: np.ndarray, B: np.ndarray) -> float:
    A = A.astype(np.float64) - A.mean(0, keepdims=True)
    B = B.astype(np.float64) - B.mean(0, keepdims=True)
    A /= max(np.linalg.norm(A), 1e-12)
    B /= max(np.linalg.norm(B), 1e-12)
    R, _ = orthogonal_procrustes(B, A)
    return float(max(0.0, 1.0 - np.sum((A - B @ R) ** 2)))


def _make_clusters(n_clusters=6, pts_per=130, d=20, seed=17):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 6.0, size=(n_clusters, d))
    Xs, ys = [], []
    for c in range(n_clusters):
        Xs.append((centers[c] + 0.7 * rng.normal(size=(pts_per, d))).astype(np.float32))
        ys.append(np.full(pts_per, c, dtype=np.int32))
    return np.vstack(Xs), np.concatenate(ys)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_3d_fft_cauchy_matches_exact_on2(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(0)
    Y = torch.tensor(rng.normal(0.0, 4.0, size=(500, 3)).astype(np.float32), device=device)
    diff = Y.unsqueeze(1) - Y.unsqueeze(0)
    r2 = (diff * diff).sum(dim=2)
    inv1 = 1.0 / (1.0 + r2)
    inv1.fill_diagonal_(0.0)
    Z_ex = float(inv1.sum().item())
    g_ex = (-4.0 / Z_ex) * (diff * (inv1 * inv1).unsqueeze(2)).sum(dim=1)
    g_fft, Z_fft = fft_cauchy_repulsion_3d(Y, grid_size=64, beta_rep=1.0, core=False)
    assert abs(Z_fft - Z_ex) / Z_ex < 0.015
    cos = float((g_fft * g_ex).sum() / (torch.norm(g_fft) * torch.norm(g_ex)))
    assert cos > 0.997


@pytest.mark.parametrize("dim", [10, 32])
def test_nd_sampled_cauchy_matches_exact_on2(dim):
    rng = np.random.default_rng(3)
    Y = torch.tensor(rng.normal(0.0, 1.5, size=(1500, dim)).astype(np.float32))
    yn = (Y * Y).sum(dim=1)
    r2 = torch.clamp(yn[:, None] + yn[None, :] - 2.0 * (Y @ Y.T), min=0.0)
    K = 1.0 / (1.0 + r2)
    Z_ex = float(K.sum().item())
    W = K * K
    g_ex = (-4.0 / Z_ex) * (W.sum(dim=1, keepdim=True) * Y - W @ Y)
    g_s, Z_s = rff_cauchy_repulsion_nd(Y, beta_rep=1.0, n_samples=512, seed=42, epoch=1, exact_threshold=0)
    assert abs(Z_s - Z_ex) / Z_ex < 0.03
    cos = float((g_s * g_ex).sum() / (torch.norm(g_s) * torch.norm(g_ex)))
    assert cos > 0.99


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_3d_chart_kernel_matches_reference():
    from meridian._charts_cuda import optimize_cuda_3d

    gen = torch.Generator().manual_seed(77)
    x = torch.randn(2, 512, 12, generator=gen).cuda()
    y = x[:, :, :3].contiguous()
    y -= y.mean(1, keepdim=True)
    idx, weights = _graph(x, 15)
    expected = _optimize(y, idx, weights, 2)
    actual = y.clone()
    if not optimize_cuda_3d(actual, idx, weights, 2):
        pytest.skip("optional CUDA bindings unavailable")
    assert torch.mean(torch.abs(actual - y)) > 1e-3
    assert torch.mean(torch.abs(actual - expected)) < 1e-5
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("n_components", [3, 10])
def test_burer_monteiro_nd_random_init_invariance(n_components):
    rng = np.random.default_rng(7)
    C = torch.tensor(rng.normal(0.0, 6.0, size=(140, 25)).astype(np.float32))
    D = torch.cdist(C, C).fill_diagonal_(0.0)
    masses = torch.ones(140)
    Z_pca = burer_monteiro_init_nd(D, n_components, masses=masses, init="pca", seed=42).numpy()
    Z_rnd = burer_monteiro_init_nd(D, n_components, masses=masses, init="random", seed=999).numpy()
    assert Z_pca.shape == (140, n_components)
    assert _procrustes_r2(Z_pca, Z_rnd) > 0.995


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("n_components", [3, 10])
def test_nd_fit_transform_ood_save_load_and_partial_fit(device, n_components, tmp_path):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    X, y = _make_clusters(n_clusters=6, pts_per=120, d=20, seed=29)
    X_tr, y_tr = X[y < 5], y[y < 5]
    X_ood = X[y == 5]
    rng = np.random.default_rng(5)
    X_in = X_tr[::10] + rng.normal(0.0, 0.15, size=X_tr[::10].shape).astype(np.float32)

    m = MERIDIAN(n_components=n_components, n_epochs=60, seed=42, device=device).fit(X_tr)
    Y_tr = m.embedding_
    assert Y_tr.shape == (len(X_tr), n_components) and np.isfinite(Y_tr).all()
    assert m.alpha_geo_ == 0.0

    # Zero-drift transform + diagnostics + OOD separation
    Y_before = Y_tr.copy()
    ri = m.transform_with_diagnostics(X_in, compute_ift=True)
    ro = m.transform_with_diagnostics(X_ood, compute_ift=False)
    assert np.array_equal(m.embedding_, Y_before)
    assert ri["Y"].shape == (len(X_in), n_components)
    for k_name in ("Y", "novelty", "in_dist_support", "distortion_kl", "crowding_anisotropy", "jacobian_norm"):
        assert k_name in ri and np.isfinite(ri[k_name]).all()
    auroc = roc_auc_score(
        np.concatenate([np.zeros(len(X_in)), np.ones(len(X_ood))]),
        np.concatenate([ri["novelty"], ro["novelty"]]),
    )
    assert auroc >= 0.95, f"n_components={n_components} OOD AUROC={auroc:.4f}"

    # Save & load roundtrip
    p = tmp_path / f"m_{n_components}d_{device}.meridian"
    m.save(str(p))
    m2 = MERIDIAN.load(str(p))
    np.testing.assert_allclose(m2.transform(X_in), ri["Y"], atol=1e-5, rtol=1e-5)

    # Incremental partial_fit (frozen zero-drift + joint) works in 3D & 10D
    m2.partial_fit(X_ood[:60], freeze_reference=True, n_update_epochs=25)
    assert m2.embedding_.shape == (len(X_tr) + 60, n_components)
    assert np.array_equal(m2.embedding_[:len(X_tr)], Y_before)
    m2.partial_fit(X_ood[60:], freeze_reference=False, n_update_epochs=25)
    assert m2.embedding_.shape == (len(X_tr) + len(X_ood), n_components)
    assert np.isfinite(m2.embedding_).all()


def test_3d_metric_precomputed_anndata_and_megascale(tmp_path):
    X, _ = _make_clusters(n_clusters=5, pts_per=180, d=14, seed=53)
    # 1. 3D with metric='cosine' and precomputed CSR
    Y_cos = MERIDIAN(n_components=3, metric="cosine", n_epochs=45, seed=42, device="cpu").fit_transform(X[:300])
    assert Y_cos.shape == (300, 3) and np.isfinite(Y_cos).all()
    G = kneighbors_graph(X[:200], n_neighbors=12, mode="distance", include_self=False).tocsr()
    Y_pre = MERIDIAN(n_components=3, metric="precomputed", n_neighbors=12, n_epochs=45, seed=42, device="cpu").fit_transform(G)
    assert Y_pre.shape == (200, 3) and np.isfinite(Y_pre).all()

    # 2. 3D megascale fit + zero-drift batch-independent transform + save/load
    m = MERIDIAN(n_components=3, seed=42, device="cpu", n_ivf=24, n_macro=12, n_epochs=35)
    fit_meridian_megascale(m, X, atlas_size=300, n_polish_epochs=6, chunk_size=300)
    assert m.embedding_.shape == (len(X), 3) and np.isfinite(m.embedding_).all()
    Y0 = m.embedding_.copy()
    Yb = m.transform(X[:20])
    Ys = m.transform(X[5:6])
    assert np.array_equal(m.embedding_, Y0)
    np.testing.assert_allclose(Ys, Yb[5:6], atol=1e-5, rtol=1e-5)
    p = tmp_path / "mega3d.meridian"
    m.save(str(p))
    m_ld = MERIDIAN.load(str(p))
    np.testing.assert_allclose(m_ld.transform(X[:20]), Yb, atol=1e-5, rtol=1e-5)

    # 3. Validation errors for invalid n_components
    for bad in (0, 1, -3, True, 2.5):
        with pytest.raises(ValueError):
            MERIDIAN(n_components=bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dim", [6, 10, 16])
def test_fused_nd_chart_kernel_matches_reference(dim):
    from meridian._charts_cuda import optimize_cuda_nd

    gen = torch.Generator().manual_seed(77 + dim)
    x = torch.randn(2, 512, max(16, dim), generator=gen).cuda()
    y = x[:, :, :dim].contiguous()
    y -= y.mean(1, keepdim=True)
    idx, weights = _graph(x, 15)
    expected = _optimize(y, idx, weights, 3)
    actual = y.clone()
    if not optimize_cuda_nd(actual, idx, weights, 3):
        pytest.skip("optional CUDA bindings unavailable")
    assert torch.mean(torch.abs(actual - y)) > 1e-3
    assert torch.mean(torch.abs(actual - expected)) < 1e-4
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-4)


def test_megascale_10d_refinement_and_zero_drift_transform(tmp_path):
    X, _ = _make_clusters(n_clusters=5, pts_per=180, d=18, seed=61)
    m = MERIDIAN(n_components=10, seed=42, device="cpu", n_ivf=24, n_macro=12, n_epochs=30)
    fit_meridian_megascale(m, X, atlas_size=300, n_polish_epochs=6, chunk_size=300)
    assert m.embedding_.shape == (len(X), 10) and np.isfinite(m.embedding_).all()
    Y0 = m.embedding_.copy()
    Yq = m.transform(X[:20])
    assert Yq.shape == (20, 10) and np.isfinite(Yq).all()
    assert np.array_equal(m.embedding_, Y0)
    p = tmp_path / "mega10d.meridian"
    m.save(str(p))
    m_ld = MERIDIAN.load(str(p))
    np.testing.assert_allclose(m_ld.transform(X[:20]), Yq, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_parseval_symmetry_fft_matches_explicit():
    from meridian.primitives import fft_cauchy_repulsion_2d

    gen = torch.Generator().manual_seed(733)
    y2 = torch.randn((3000, 2), generator=gen).cuda()
    y2[42] *= 50.0
    mass = (0.2 + torch.rand(len(y2), generator=gen)).cuda()
    for core, m in ((True, mass), (False, None)):
        ref, z_ref, _ = fft_cauchy_repulsion_2d(y2, grid_size=128, beta_rep=0.3, mass_pt=m, core=core, return_grid=True)
        got, z_got = fft_cauchy_repulsion_2d(y2, grid_size=128, beta_rep=0.3, mass_pt=m, core=core, return_grid=False)
        z_v = float(z_got.item()) if isinstance(z_got, torch.Tensor) else float(z_got)
        assert abs(z_v - z_ref) / z_ref < 5e-6
        assert float(torch.norm(got - ref) / torch.norm(ref)) < 5e-6

    y3 = torch.randn((3000, 3), generator=gen).cuda()
    y3[42] *= 50.0
    for core, m in ((True, mass), (False, None)):
        ref, z_ref, _ = fft_cauchy_repulsion_3d(y3, grid_size=48, beta_rep=0.3, mass_pt=m, core=core, return_grid=True)
        got, z_got = fft_cauchy_repulsion_3d(y3, grid_size=48, beta_rep=0.3, mass_pt=m, core=core, return_grid=False)
        assert abs(z_got - z_ref) / z_ref < 5e-6
        assert float(torch.norm(got - ref) / torch.norm(ref)) < 5e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_refine_on_device_bounds_vram_for_high_dim_fallback():
    """Regression test: refine_on_device must chunk high-d PyTorch fallback to keep peak VRAM low."""
    from meridian._charts import refine_on_device

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    u = torch.randn((32_768, 48), device="cuda", dtype=torch.float32)
    v = torch.randn((32_768, 33), device="cuda", dtype=torch.float32)
    out = refine_on_device(u, v, 15, 2)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    assert out.shape == v.shape and torch.isfinite(out).all()
    assert peak_gb < 2.0, f"refine_on_device VRAM blew up to {peak_gb:.2f} GB"
