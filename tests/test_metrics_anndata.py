"""Tests for cosine, correlation, precomputed CSR metrics and AnnData helper."""
from __future__ import annotations

import os
import tempfile
import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import kneighbors_graph
import torch

import meridian
from meridian import MERIDIAN, embed_anndata
from meridian.megascale import fit_meridian_megascale


def _procrustes_r2(A: np.ndarray, B: np.ndarray) -> float:
    A = A.astype(np.float64) - A.mean(0, keepdims=True)
    B = B.astype(np.float64) - B.mean(0, keepdims=True)
    A /= max(np.linalg.norm(A), 1e-12)
    B /= max(np.linalg.norm(B), 1e-12)
    R, _ = orthogonal_procrustes(B, A)
    return float(max(0.0, 1.0 - np.sum((A - B @ R) ** 2)))


def _make_directional_clusters(n_clusters=6, pts_per=150, d=24, seed=13):
    """Clusters on distinct directions with wide per-row norm variation."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n_clusters, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    Xs, ys = [], []
    for c in range(n_clusters):
        u = dirs[c] + 0.14 * rng.normal(size=(pts_per, d))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        # Wide radial scale variation [0.2, 50] that Euclidean confuses but cosine ignores
        radii = np.exp(rng.uniform(np.log(0.2), np.log(50.0), size=(pts_per, 1)))
        Xs.append((u * radii).astype(np.float32))
        ys.append(np.full(pts_per, c, dtype=np.int32))
    return np.vstack(Xs), np.concatenate(ys)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cosine_scale_invariance_transform_ood_and_save_load(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    X, y = _make_directional_clusters(n_clusters=6, pts_per=140, d=24, seed=17)
    X_tr, y_tr = X[y < 5], y[y < 5]
    X_ood = X[y == 5]
    rng = np.random.default_rng(3)
    scales = rng.uniform(0.05, 500.0, size=(len(X_tr), 1)).astype(np.float32)

    m1 = MERIDIAN(metric="cosine", n_epochs=90, seed=42, device=device).fit(X_tr)
    m2 = MERIDIAN(metric="cosine", n_epochs=90, seed=42, device=device).fit(X_tr * scales)
    assert _procrustes_r2(m1.embedding_, m2.embedding_) > 0.999

    # Zero-norm row must not produce NaN
    X_zero = X_tr.copy()
    X_zero[0] = 0.0
    Yz = MERIDIAN(metric="cosine", n_epochs=40, seed=42, device=device).fit_transform(X_zero)
    assert np.isfinite(Yz).all()

    # Zero-drift transform + OOD + save/load
    Y_before = m1.embedding_.copy()
    X_in = X_tr[::7] * rng.uniform(0.1, 20.0, size=(len(X_tr[::7]), 1)).astype(np.float32)
    ri = m1.transform_with_diagnostics(X_in, compute_ift=True)
    ro = m1.transform_with_diagnostics(X_ood, compute_ift=False)
    assert np.array_equal(m1.embedding_, Y_before)
    for v in ri.values():
        assert np.isfinite(v).all()
    auroc = roc_auc_score(
        np.concatenate([np.zeros(len(X_in)), np.ones(len(X_ood))]),
        np.concatenate([ri["novelty"], ro["novelty"]]),
    )
    assert auroc >= 0.95, f"Cosine OOD AUROC={auroc:.4f}"

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "cos.meridian")
        m1.save(p)
        loaded = MERIDIAN.load(p)
        np.testing.assert_allclose(loaded.transform(X_in), ri["Y"], atol=1e-5, rtol=1e-5)

    # Sparse CSR feature matrix with metric='cosine' matches dense
    m_sp = MERIDIAN(metric="cosine", n_epochs=90, seed=42, device=device).fit(sparse.csr_matrix(X_tr))
    assert _procrustes_r2(m1.embedding_, m_sp.embedding_) > 0.999


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_correlation_affine_invariance_and_constant_row(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    X, y = _make_directional_clusters(n_clusters=5, pts_per=120, d=20, seed=29)
    rng = np.random.default_rng(5)
    shifts = rng.uniform(-50.0, 50.0, size=(len(X), 1)).astype(np.float32)
    scales = rng.uniform(0.1, 100.0, size=(len(X), 1)).astype(np.float32)
    X_aff = X * scales + shifts

    m1 = MERIDIAN(metric="correlation", n_epochs=80, seed=42, device=device).fit(X)
    m2 = MERIDIAN(metric="correlation", n_epochs=80, seed=42, device=device).fit(X_aff)
    assert _procrustes_r2(m1.embedding_, m2.embedding_) > 0.999

    # Transform must also be invariant to per-row shift and positive scale
    q = X[:40]
    q_aff = q * scales[:40] + shifts[:40]
    np.testing.assert_allclose(m1.transform(q), m1.transform(q_aff), atol=1e-3, rtol=5e-4)

    # Constant row stays finite
    X_const = X.copy()
    X_const[3] = 7.0
    Yc = MERIDIAN(metric="correlation", n_epochs=40, seed=42, device=device).fit_transform(X_const)
    assert np.isfinite(Yc).all()


@pytest.mark.parametrize("metric", ["cosine", "correlation"])
def test_megascale_cosine_and_correlation_roundtrip(tmp_path, metric):
    X, _ = _make_directional_clusters(n_clusters=6, pts_per=220, d=16, seed=41)
    m = MERIDIAN(metric=metric, seed=42, device="cpu", n_ivf=24, n_macro=12, n_epochs=30)
    fit_meridian_megascale(m, X, atlas_size=300, n_polish_epochs=6, chunk_size=256)
    assert np.isfinite(m.embedding_).all()
    Y_before = m.embedding_.copy()
    Y_q = m.transform(X[:60])
    assert np.isfinite(Y_q).all()
    assert np.array_equal(m.embedding_, Y_before)
    p = tmp_path / f"{metric}.meridian"
    m.save(str(p))
    m2 = MERIDIAN.load(str(p))
    np.testing.assert_allclose(m2.transform(X[:60]), Y_q, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_precomputed_sparse_csr_and_dense_fit_transform_save_load(device, tmp_path):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(71)
    centers = rng.normal(0.0, 6.0, size=(6, 16))
    X = np.vstack([centers[c] + 0.7 * rng.normal(size=(130, 16)) for c in range(6)]).astype(np.float32)
    y = np.repeat(np.arange(6, dtype=np.int32), 130)
    X_tr, y_tr = X[y < 5], y[y < 5]
    X_in = X_tr[::10] + 0.1 * rng.normal(size=X_tr[::10].shape).astype(np.float32)
    X_ood = X[y == 5]

    # Build sparse CSR k-NN distance graph (as Scanpy produces)
    G_tr = kneighbors_graph(X_tr, n_neighbors=15, mode="distance", include_self=False).tocsr()
    m_sp = MERIDIAN(metric="precomputed", n_neighbors=15, n_epochs=90, seed=42, device=device).fit(G_tr)
    Y_sp = m_sp.embedding_
    assert Y_sp.shape == (len(X_tr), 2) and np.isfinite(Y_sp).all()

    # Check cluster purity in 2D
    dY = cdist(Y_sp, Y_sp)
    np.fill_diagonal(dY, np.inf)
    nn_y = np.argsort(dY, axis=1)[:, :15]
    purity = float((y_tr[:, None] == y_tr[nn_y]).mean())
    assert purity > 0.96, f"Precomputed CSR purity too low: {purity:.4f}"

    # Sparse CSR query-to-ref transform + diagnostics + OOD + save/load
    Y_before = m_sp.embedding_.copy()
    D_in_full = cdist(X_in, X_tr)
    D_ood_full = cdist(X_ood, X_tr)
    # Keep top-15 entries per query row in sparse CSR
    def topk_csr(D, k=15):
        rows, cols, vals = [], [], []
        idx = np.argpartition(D, k - 1, axis=1)[:, :k]
        for i in range(len(D)):
            rows.extend([i] * k)
            cols.extend(idx[i].tolist())
            vals.extend(D[i, idx[i]].tolist())
        return sparse.csr_matrix((vals, (rows, cols)), shape=D.shape, dtype=np.float32)

    G_in = topk_csr(D_in_full, 15)
    G_ood = topk_csr(D_ood_full, 15)
    ri = m_sp.transform_with_diagnostics(G_in, compute_ift=True)
    ro = m_sp.transform_with_diagnostics(G_ood, compute_ift=False)
    assert np.array_equal(m_sp.embedding_, Y_before)
    for k_name in ("Y", "novelty", "in_dist_support", "distortion_kl"):
        assert k_name in ri and np.isfinite(ri[k_name]).all()
    auroc = roc_auc_score(
        np.concatenate([np.zeros(len(X_in)), np.ones(len(X_ood))]),
        np.concatenate([ri["novelty"], ro["novelty"]]),
    )
    assert auroc >= 0.95, f"Precomputed OOD AUROC={auroc:.4f}"

    p = tmp_path / "precomp.meridian"
    m_sp.save(str(p))
    m_ld = MERIDIAN.load(str(p))
    np.testing.assert_allclose(m_ld.transform(G_in), ri["Y"], atol=1e-5, rtol=1e-5)

    # Dense (N, N) distance matrix also works cleanly
    D_dense = cdist(X_tr[:200], X_tr[:200]).astype(np.float32)
    m_dn = MERIDIAN(metric="precomputed", n_neighbors=12, n_epochs=60, seed=42, device=device).fit(D_dense)
    assert m_dn.embedding_.shape == (200, 2) and np.isfinite(m_dn.embedding_).all()
    Yq_dn = m_dn.transform(cdist(X_in[:10], X_tr[:200]).astype(np.float32))
    assert Yq_dn.shape == (10, 2) and np.isfinite(Yq_dn).all()


def test_precomputed_disconnected_ragged_zeros_and_validation():
    rng = np.random.default_rng(101)
    X1 = rng.normal(0.0, 1.0, size=(80, 6))
    X2 = rng.normal(20.0, 1.0, size=(80, 6))
    G1 = kneighbors_graph(X1, n_neighbors=10, mode="distance", include_self=False)
    G2 = kneighbors_graph(X2, n_neighbors=10, mode="distance", include_self=False)
    # Disconnected block-diagonal CSR + 1 isolated node + explicit zero-distance edge + self-loop
    G_blk = sparse.block_diag([G1, G2, sparse.csr_matrix((1, 1))], format="lil")
    G_blk[0, 1] = 0.0  # explicit zero distance
    G_blk[0, 0] = 0.0  # explicit self-loop
    G_csr = G_blk.tocsr()
    # Preserve explicit zero
    m = MERIDIAN(metric="precomputed", n_neighbors=12, n_epochs=60, seed=42, device="cpu").fit(G_csr)
    Y = m.embedding_
    assert Y.shape == (161, 2) and np.isfinite(Y).all()
    # Two disconnected components remain well separated
    c1, c2 = Y[:80].mean(0), Y[80:160].mean(0)
    r1 = np.linalg.norm(Y[:80] - c1, axis=1).mean()
    assert np.linalg.norm(c1 - c2) > 1.5 * r1

    # Validation errors
    with pytest.raises(ValueError):
        MERIDIAN(metric="bogus")
    with pytest.raises(ValueError):
        MERIDIAN(metric="precomputed", device="cpu").fit(sparse.csr_matrix((10, 12)))
    bad = G_csr.copy()
    bad.data[0] = -1.0
    with pytest.raises(ValueError):
        MERIDIAN(metric="precomputed", device="cpu").fit(bad)
    with pytest.raises(ValueError):
        m.transform(sparse.csr_matrix((5, 50)))


def test_embed_anndata_real_and_ducktyped(tmp_path):
    anndata = pytest.importorskip("anndata")
    X, y = _make_directional_clusters(n_clusters=5, pts_per=80, d=16, seed=55)
    ad = anndata.AnnData(X=X)
    ad.obsm["X_pca"] = X[:, :12].copy()
    ad.obsp["distances"] = kneighbors_graph(X, n_neighbors=12, mode="distance", include_self=False).tocsr()
    ad.uns["neighbors"] = {"distances_key": "distances"}

    # 1. Default auto-detect X_pca + cosine + return_model
    ad_copy, model = embed_anndata(
        ad, metric="cosine", copy=True, return_model=True, n_epochs=50, seed=42, device="cpu"
    )
    assert "X_meridian" not in ad.obsm
    assert ad_copy.obsm["X_meridian"].shape == (len(X), 2)
    assert np.isfinite(ad_copy.obsm["X_meridian"]).all()
    assert ad_copy.uns["meridian"]["params"]["metric"] == "cosine"
    # Verify HDF5 write/read roundtrip
    h5 = tmp_path / "test.h5ad"
    ad_copy.write_h5ad(h5)
    reloaded = anndata.read_h5ad(h5)
    np.testing.assert_allclose(reloaded.obsm["X_meridian"], ad_copy.obsm["X_meridian"])

    # 2. Precomputed Scanpy neighbors_key
    embed_anndata(ad, neighbors_key="neighbors", key_added="X_meridian_graph", n_epochs=50, seed=42, device="cpu")
    assert ad.obsm["X_meridian_graph"].shape == (len(X), 2)
    assert ad.uns["X_meridian_graph_params"]["params"]["metric"] == "precomputed"

    # 3. Zero-drift query projection with diagnostics written to .obs
    ad_q = anndata.AnnData(X=X[:30])
    ad_q.obsm["X_pca"] = X[:30, :12].copy()
    embed_anndata(ad_q, model=model, use_rep="X_pca", diagnostics_prefix="meridian_")
    assert ad_q.obsm["X_meridian"].shape == (30, 2)
    for col in ("meridian_novelty", "meridian_in_dist_support", "meridian_distortion_kl"):
        assert col in ad_q.obs and np.isfinite(ad_q.obs[col].to_numpy()).all()

    # 4. Duck-typed object works without importing anndata
    class _Duck:
        def __init__(self, X_):
            self.X = X_
            self.obsm = {"X_pca": X_}
            self.uns = {}

    duck = _Duck(X[:60])
    embed_anndata(duck, n_epochs=30, seed=42, device="cpu")
    assert duck.obsm["X_meridian"].shape == (60, 2)


def test_precomputed_empty_query_row_is_novel_and_open_space():
    rng = np.random.default_rng(2026)
    centers = rng.normal(0.0, 5.0, size=(4, 10))
    X = np.vstack([centers[c] + 0.5 * rng.normal(size=(60, 10)) for c in range(4)]).astype(np.float32)
    G = kneighbors_graph(X, n_neighbors=12, mode="distance", include_self=False).tocsr()
    m = MERIDIAN(metric="precomputed", n_neighbors=12, n_epochs=50, seed=42, device="cpu").fit(G)

    # Sparse CSR query: row 0 is in-distribution, row 1 is completely empty (zero edges)
    q_sparse = sparse.vstack([G[5:6], sparse.csr_matrix((1, len(X)), dtype=np.float32)]).tocsr()
    out_sp = m.transform_with_diagnostics(q_sparse, compute_ift=False)
    for k_name in ("Y", "novelty", "in_dist_support", "distortion_kl"):
        assert np.isfinite(out_sp[k_name]).all()
    assert out_sp["in_dist_support"][1] == 0.0
    assert out_sp["novelty"][1] > out_sp["novelty"][0]
    assert out_sp["novelty"][1] > float(m._ood_state["null"][-1].item())
    # Must NOT collapse onto reference row 0
    assert np.linalg.norm(out_sp["Y"][1] - m.embedding_[0]) > 1.0
    # Must sit strictly outside the reference cloud radius
    y_mean = m.embedding_.mean(0)
    y_rad = np.linalg.norm(m.embedding_ - y_mean, axis=1).max()
    assert np.linalg.norm(out_sp["Y"][1] - y_mean) > y_rad

    # Dense all-inf query row behaves identically to sparse empty row
    q_dense = np.full((1, len(X)), np.inf, dtype=np.float32)
    out_dn = m.transform_with_diagnostics(q_dense, compute_ift=False)
    assert out_dn["in_dist_support"][0] == 0.0
    np.testing.assert_allclose(out_dn["Y"][0], out_sp["Y"][1], atol=1e-5)
    np.testing.assert_allclose(out_dn["novelty"][0], out_sp["novelty"][1], atol=1e-5)


def test_sparse_float32_preprocess_fit_stats_exact_float64_and_perm_invariant():
    """Sparse float32 column sums must accumulate in float64 to match dense stats and row permutations."""
    from meridian._metrics import normalize_rows_float32, preprocess_fit_stats

    rng = np.random.default_rng(2026)
    N, D = 30_000, 16
    Xd = (1e5 + rng.normal(0.0, 0.01, size=(N, D))).astype(np.float32)
    X_csr = sparse.csr_matrix(Xd)
    X_csc = sparse.csc_matrix(Xd)
    perm = rng.permutation(N)

    mean_dense, scale_dense = preprocess_fit_stats(Xd, "euclidean")
    mean_csr, scale_csr = preprocess_fit_stats(X_csr, "euclidean")
    mean_csc, scale_csc = preprocess_fit_stats(X_csc, "euclidean")
    mean_perm, scale_perm = preprocess_fit_stats(X_csr[perm], "euclidean")

    np.testing.assert_allclose(mean_csr, mean_dense, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(mean_csc, mean_dense, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(mean_perm, mean_csr, rtol=0.0, atol=1e-10)
    assert abs(scale_csr - scale_dense) / max(scale_dense, 1e-12) < 1e-9
    assert abs(scale_csc - scale_dense) / max(scale_dense, 1e-12) < 1e-9
    assert abs(scale_perm - scale_csr) / max(scale_csr, 1e-12) < 1e-9

    # Normalized rows match between dense and sparse inputs
    norm_dn = normalize_rows_float32(Xd[:500], "euclidean", mean_dense, scale_dense)
    norm_sp = normalize_rows_float32(X_csr[:500], "euclidean", mean_csr, scale_csr)
    np.testing.assert_allclose(norm_sp, norm_dn, rtol=1e-6, atol=1e-6)

    # Chunked accumulation path (small chunk_bytes) and empty sparse matrix
    mean_chunked, scale_chunked = preprocess_fit_stats(X_csr, "euclidean", chunk_bytes=4096)
    np.testing.assert_allclose(mean_chunked, mean_dense, rtol=0.0, atol=1e-10)
    assert abs(scale_chunked - scale_dense) / max(scale_dense, 1e-12) < 1e-9

    mean_zero, scale_zero = preprocess_fit_stats(sparse.csr_matrix((20, 8), dtype=np.float32), "euclidean")
    np.testing.assert_array_equal(mean_zero, np.zeros(8, dtype=np.float64))
    assert scale_zero == 1.0

    # Genuinely uncanonicalized CSR with duplicate (row, col) entries (bypassing COO auto-summing)
    data = np.array([2.5, 1.5, 4.0, -3.0, 2.0], dtype=np.float32)
    indices = np.array([1, 1, 0, 2, 1], dtype=np.int32)
    indptr = np.array([0, 2, 3, 4, 5], dtype=np.int32)
    X_dup = sparse.csr_matrix((data, indices, indptr), shape=(4, 3))
    assert not X_dup.has_canonical_format
    m_dup, s_dup = preprocess_fit_stats(X_dup, "euclidean")
    m_dup_d, s_dup_d = preprocess_fit_stats(X_dup.toarray(), "euclidean")
    np.testing.assert_allclose(m_dup, m_dup_d, rtol=0.0, atol=1e-12)
    assert abs(s_dup - s_dup_d) < 1e-12

    # End-to-end shifted float32 sparse CSR fit matches dense embedding
    centers = rng.normal(0.0, 0.05, size=(4, 12))
    Xc = np.vstack([1e5 + centers[c] + 0.005 * rng.normal(size=(1000, 12)) for c in range(4)]).astype(np.float32)
    Y_dn = MERIDIAN(n_epochs=40, seed=42, device="cpu").fit_transform(Xc)
    Y_sp = MERIDIAN(n_epochs=40, seed=42, device="cpu").fit_transform(sparse.csr_matrix(Xc))
    assert _procrustes_r2(Y_dn, Y_sp) > 0.999
