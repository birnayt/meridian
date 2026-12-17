"""Developable-sheet macro metric via Gauss's Theorema Egregium.

A two-dimensional sheet coiled or folded in higher-dimensional space has zero
intrinsic Gaussian curvature: its graph geodesics admit a low-distortion
isometric chart in R^2 while diverging strongly from ambient Euclidean chords.
Curved non-developable surfaces (spheres, tori, saddles) and higher-dimensional
clouds incur intrinsic distortion whenever flattened into R^2.

For each connected component of the symmetric mutual-kNN patch graph, this
module fits one 2D isometric chart Z by stress majorization on shortest-path
distances G and measures four dimensionless RMS length ratios:

  e_chart : ||D(Z) - G|| / ||G||         (global geodesic-to-chart distortion)
  e_edge  : ||D_E(Z) - D_E(X)|| / ||D_E|| (local edge-length distortion)
  e_thick : median_u sqrt(E_{>2} / E_all) (local out-of-2D-tangent-plane ratio)
  e_bend  : ||G - D(X)|| / ||G||          (extrinsic bending vs ambient chords)

The continuous developability weight is simply:

    alpha = sqrt(max(0, 1 - (e_chart + e_edge + e_thick) / e_bend))

with minimal structural connectivity guards (MIN_MUTUAL = 2, >= 6 patches, >= 4 neighbors) and zero retry ladders:
whenever flattening into R^2 costs at least as much intrinsic distortion as the
extrinsic bending it removes, alpha is exactly 0 and ambient distances are kept
unchanged.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

MIN_MUTUAL = 2


def _pairdist(X: np.ndarray) -> np.ndarray:
    s = (X * X).sum(1)
    d2 = np.maximum(s[:, None] + s[None, :] - 2.0 * (X @ X.T), 0.0)
    np.fill_diagonal(d2, 0.0)
    return np.sqrt(d2)


def _classical_mds2(G: np.ndarray, m: np.ndarray) -> np.ndarray:
    w = m / max(m.sum(), 1e-12)
    D2 = G * G
    row = D2 @ w
    B = -0.5 * (D2 - row[:, None] - row[None, :] + float(w @ row))
    sw = np.sqrt(w)
    vals, vecs = np.linalg.eigh((sw[:, None] * B) * sw[None, :])
    top = np.argsort(vals)[::-1][:2]
    lam = np.maximum(vals[top], 0.0)
    return (vecs[:, top] / np.maximum(sw[:, None], 1e-12)) * np.sqrt(lam)[None, :]


def _smacof(G: np.ndarray, W: np.ndarray, Z0: np.ndarray, steps: int = 80) -> np.ndarray:
    n = G.shape[0]
    Z = Z0.astype(np.float64, copy=True)
    deg = W.sum(1)
    L = np.diag(deg) - W
    L_pinv = np.linalg.pinv(L)
    WG = W * G
    for _ in range(steps):
        D = _pairdist(Z)
        with np.errstate(divide="ignore", invalid="ignore"):
            B_off = np.where(D > 1e-12, -WG / D, 0.0)
        np.fill_diagonal(B_off, 0.0)
        B = B_off + np.diag(-B_off.sum(1))
        Z_new = L_pinv @ (B @ Z)
        Z_new -= Z_new.mean(0, keepdims=True)
        if np.linalg.norm(Z_new - Z) <= 1e-6 * max(np.linalg.norm(Z), 1.0):
            Z = Z_new
            break
        Z = Z_new
    return Z


def _mutual_patch_counts(nb: torch.Tensor, assign: torch.Tensor, M: int) -> np.ndarray:
    """Count mutual k-NN edges between every pair of patches."""
    N, k = nb.shape
    dev = nb.device
    src = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(1).expand(N, k).reshape(-1)
    dst = nb.reshape(-1).long()
    keys = torch.minimum(src, dst) * N + torch.maximum(src, dst)
    order = torch.argsort(keys)
    ks = keys[order]
    same = ks[1:] == ks[:-1]
    u = assign[src[order[:-1]][same]]
    v = assign[dst[order[:-1]][same]]
    diff = u != v
    u, v = u[diff], v[diff]
    a, b = torch.minimum(u, v), torch.maximum(u, v)
    flat = a * M + b
    counts = torch.bincount(flat, minlength=M * M).reshape(M, M)
    counts = counts + counts.T
    return counts.cpu().numpy()


def compute_developable_macro_metric(
    centroids: torch.Tensor,
    assign: torch.Tensor,
    knn_idx: torch.Tensor,
    mass: torch.Tensor,
    X: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, dict]:
    """Single-pass continuous developable-isometry macro distance matrix.

    Returns (D_macro, alpha_effective, diagnostics) with minimal structural connectivity
    guards (MIN_MUTUAL = 2, >= 6 patches, >= 4 neighbors) and zero retry ladders.
    """
    dev = centroids.device
    dtype = centroids.dtype
    C = centroids.detach().cpu().double().numpy()
    M = C.shape[0]
    m = np.maximum(mass.detach().cpu().double().numpy(), 1.0)
    D_amb = _pairdist(C)

    if M < 6 or knn_idx is None or assign is None:
        return torch.as_tensor(D_amb, device=dev, dtype=dtype), 0.0, {"alpha_geo": 0.0, "components": []}

    counts = _mutual_patch_counts(knn_idx, assign, M)
    # Scale-invariant conductance floor: at least MIN_MUTUAL mutual edges and >= 1% of the
    # smaller endpoint patch's total mutual boundary degree (prevents single noisy bridges at large N).
    deg_patch = counts.sum(axis=1)
    min_req = np.maximum(MIN_MUTUAL, np.ceil(0.01 * np.minimum(deg_patch[:, None], deg_patch[None, :])).astype(np.int64))
    u_e, v_e = np.where((counts >= min_req) & (np.arange(M)[:, None] < np.arange(M)[None, :]))
    if len(u_e) == 0:
        return torch.as_tensor(D_amb, device=dev, dtype=dtype), 0.0, {"alpha_geo": 0.0, "components": []}

    w_e = D_amb[u_e, v_e]
    A = csr_matrix(
        (np.concatenate([w_e, w_e]), (np.concatenate([u_e, v_e]), np.concatenate([v_e, u_e]))),
        shape=(M, M),
    )
    n_comp, labels = connected_components(A, directed=False)

    D_out = D_amb.copy()
    alpha_patch = np.zeros(M, dtype=np.float64)
    comp_diags: list[dict] = []
    full_smacof_Z: np.ndarray | None = None

    for c in range(n_comp):
        ii = np.where(labels == c)[0]
        if len(ii) < 6:
            continue
        sub = A[ii][:, ii]
        G_geo = shortest_path(sub, directed=False)
        if not np.isfinite(G_geo).all():
            continue
        D_sub = D_amb[np.ix_(ii, ii)]
        m_sub = m[ii]
        W_sub = m_sub[:, None] * m_sub[None, :]
        np.fill_diagonal(W_sub, 0.0)

        # Out-of-2D-tangent-plane RMS thickness ratio on each patch's graph neighborhood
        thick = []
        for u in range(len(ii)):
            nb = sub[u].indices
            if len(nb) >= 4:
                pts = C[ii[nb]] - C[ii[u]]
                sv = np.linalg.svd(pts, compute_uv=False)
                tot = float(np.sum(sv * sv))
                rest = float(np.sum(sv[2:] * sv[2:])) if len(sv) > 2 else 0.0
                thick.append(math.sqrt(rest / max(tot, 1e-12)))
        e_thick = float(np.median(thick)) if thick else 1.0

        iu = np.triu_indices(len(ii), 1)
        g_u = G_geo[iu]
        da_u = D_sub[iu]
        g_norm2 = max(float(np.sum(g_u * g_u)), 1e-12)
        e_bend = math.sqrt(float(np.sum((g_u - da_u) ** 2)) / g_norm2)

        # Exact algebraic short-circuit: since e_chart >= 0 and e_edge >= 0 identically,
        # e_thick >= e_bend guarantees 1 - (e_chart + e_edge + e_thick) / e_bend <= 0 -> a == 0.
        if e_thick >= e_bend or e_bend <= 1e-12:
            e_chart = 0.0
            e_edge = 0.0
            a = 0.0
        else:
            Z = _smacof(G_geo, W_sub, _classical_mds2(G_geo, m_sub))
            Dz = _pairdist(Z)
            dz_u = Dz[iu]
            e_chart = math.sqrt(float(np.sum((dz_u - g_u) ** 2)) / g_norm2)

            eu, ev = sub.nonzero()
            keep = eu < ev
            eu, ev = eu[keep], ev[keep]
            if len(eu) > 0:
                de_x = D_sub[eu, ev]
                de_z = Dz[eu, ev]
                e_edge = math.sqrt(float(np.sum((de_z - de_x) ** 2)) / max(float(np.sum(de_x * de_x)), 1e-12))
            else:
                e_edge = 1.0

            # Single zero-constant Gauss developability weight in [0, 1]
            a = math.sqrt(max(0.0, 1.0 - (e_chart + e_edge + e_thick) / max(e_bend, 1e-12)))
        alpha_patch[ii] = a
        if a > 0.0:
            D_out[np.ix_(ii, ii)] = (1.0 - a) * D_sub + a * Dz
            if len(ii) == M:
                z_full = np.empty((M, 2), dtype=np.float64)
                z_full[ii] = Z
                full_smacof_Z = z_full

        comp_diags.append({
            "n": int(len(ii)),
            "mass": round(float(m_sub.sum() / m.sum()), 4),
            "e_chart": round(e_chart, 4),
            "e_edge": round(e_edge, 4),
            "e_thick": round(e_thick, 4),
            "e_bend": round(e_bend, 4),
            "alpha": round(a, 4),
        })

    alpha_eff = float((alpha_patch * m).sum() / max(m.sum(), 1e-12))
    diag = {
        "alpha_geo": round(alpha_eff, 4),
        "alpha_patch": torch.as_tensor(alpha_patch, dtype=torch.float32),
        "components": sorted(comp_diags, key=lambda d: -d["mass"])[:6],
    }
    if full_smacof_Z is not None:
        diag["smacof_Z"] = torch.as_tensor(full_smacof_Z, dtype=torch.float32)
    return torch.as_tensor(D_out, device=dev, dtype=dtype), alpha_eff, diag
