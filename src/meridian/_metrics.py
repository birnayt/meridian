"""Input metric preprocessing and sparse precomputed k-NN graph primitives."""
from __future__ import annotations

import math
import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads
from scipy import sparse
from scipy.sparse.csgraph import connected_components
import torch

VALID_METRICS = ("euclidean", "cosine", "correlation", "precomputed")


def validate_metric(metric: str) -> str:
    if not isinstance(metric, str) or metric not in VALID_METRICS:
        raise ValueError(f"Unknown metric={metric!r}; expected one of {VALID_METRICS}")
    return metric


def _validate_2d(X, name: str = "X") -> tuple[int, int, bool]:
    is_sp = sparse.issparse(X)
    if is_sp:
        if X.ndim != 2:
            raise ValueError(f"Expected 2D matrix (N, D), got shape {X.shape}")
        if not np.isfinite(X.data).all():
            raise ValueError(f"Input sparse matrix {name} contains NaN or Inf values.")
        return int(X.shape[0]), int(X.shape[1]), True
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N, D), got shape {arr.shape}")
    return int(arr.shape[0]), int(arr.shape[1]), False


def preprocess_fit_stats(X, metric: str, chunk_bytes: int = 1 << 26) -> tuple[np.ndarray | None, float]:
    """Stream exact float64 centering mean and RMS scale over dense or sparse CSR without full densification."""
    metric = validate_metric(metric)
    if metric == "precomputed":
        raise ValueError("preprocess_fit_stats does not apply to metric='precomputed'")
    N, D, is_sp = _validate_2d(X, "X")
    if N == 0 or D == 0:
        return (np.zeros(D, dtype=np.float64) if metric == "euclidean" else None), 1.0

    if metric != "euclidean":
        if not is_sp:
            arr = np.asarray(X)
            step = max(1, chunk_bytes // max(D * 8, 1))
            for a in range(0, N, step):
                if not np.isfinite(arr[a:a + step]).all():
                    raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
        return None, 1.0

    if is_sp:
        X_csr = X if X.format == "csr" else X.tocsr()
        col_sum = np.zeros(D, dtype=np.float64)
        nnz = int(X_csr.nnz)
        step_nnz = max(1, chunk_bytes // 16)
        for p in range(0, nnz, step_nnz):
            q = min(p + step_nnz, nnz)
            col_sum += np.bincount(
                X_csr.indices[p:q],
                weights=np.asarray(X_csr.data[p:q], dtype=np.float64),
                minlength=D,
            )
        x_mean = col_sum / float(N)
        # Exact variance via E[X^2] - E[X]^2 with chunked shifted accumulation for numerical safety
        sq_sum = 0.0
        step = max(256, chunk_bytes // max(D * 8, 1))
        for a in range(0, N, step):
            blk = X_csr[a:a + step].toarray().astype(np.float64, copy=False)
            blk -= x_mean[None, :]
            sq_sum += float(np.sum(blk * blk))
        x_scale = math.sqrt(max(sq_sum / float(N * D), 0.0))
        if not math.isfinite(x_scale) or x_scale == 0.0:
            x_scale = 1.0
        return x_mean, x_scale

    arr = np.asarray(X)
    step = max(256, chunk_bytes // max(D * 8, 1))
    col_sum = np.zeros(D, dtype=np.float64)
    for a in range(0, N, step):
        blk = arr[a:a + step].astype(np.float64, copy=False)
        if not np.isfinite(blk).all():
            raise ValueError("Input X contains NaN or Inf values; clean or impute before calling fit().")
        col_sum += blk.sum(axis=0, dtype=np.float64)
    x_mean = col_sum / float(N)
    sq_sum = 0.0
    for a in range(0, N, step):
        blk = arr[a:a + step].astype(np.float64, copy=False) - x_mean[None, :]
        sq_sum += float(np.sum(blk * blk))
    x_scale = math.sqrt(max(sq_sum / float(N * D), 0.0))
    if not math.isfinite(x_scale) or x_scale == 0.0:
        x_scale = 1.0
    return x_mean, x_scale


def normalize_rows_float32(
    X_slice,
    metric: str,
    x_mean: np.ndarray | None,
    x_scale: float,
) -> np.ndarray:
    """Normalize one bounded dense or sparse slice in float64 precision into a float32 array."""
    if sparse.issparse(X_slice):
        if not np.isfinite(X_slice.data).all():
            raise ValueError("Input sparse matrix contains NaN or Inf values.")
        blk = X_slice.toarray().astype(np.float64, copy=False)
    else:
        blk = np.asarray(X_slice).astype(np.float64, copy=False)
        if not np.isfinite(blk).all():
            raise ValueError("Input contains NaN or Inf values; clean or impute before calling fit/transform().")
    if metric == "euclidean":
        s = x_scale if x_scale > 0.0 else 1.0
        if x_mean is not None:
            blk = blk - x_mean[None, :]
        scaled = blk / s
        f32_max = float(np.finfo(np.float32).max)
        if scaled.size > 0 and not (float(np.abs(scaled).max()) <= f32_max):
            raise ValueError("Input contains NaN, Inf or values outside the normalized range.")
        return scaled.astype(np.float32)
    if metric == "correlation":
        blk = blk - np.mean(blk, axis=1, keepdims=True, dtype=np.float64)
    norms = np.linalg.norm(blk, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return (blk / safe).astype(np.float32)


def preprocess_fit(X, metric: str) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Normalize feature matrix X according to metric in bounded float64 chunks into one float32 array.

    Peak transient memory is bounded by ~64 MB regardless of N * D, avoiding 3x float64 densification.
    """
    metric = validate_metric(metric)
    if metric == "precomputed":
        raise ValueError("preprocess_fit does not apply to metric='precomputed'")
    N, D, is_sp = _validate_2d(X, "X")
    x_mean, x_scale = preprocess_fit_stats(X, metric)
    out = np.empty((N, D), dtype=np.float32)
    if N == 0 or D == 0:
        return out, x_mean, x_scale
    src = (X.tocsr() if not sparse.isspmatrix_csr(X) else X) if is_sp else np.asarray(X)
    step = max(256, (1 << 26) // max(D * 8, 1))
    for a in range(0, N, step):
        b = min(a + step, N)
        out[a:b] = normalize_rows_float32(src[a:b], metric, x_mean, x_scale)
    return out, x_mean, x_scale


def preprocess_transform(
    X_new,
    metric: str,
    x_mean: np.ndarray | None,
    x_scale: float,
) -> np.ndarray:
    """Normalize query feature matrix X_new in bounded float64 chunks consistently with fit()."""
    metric = validate_metric(metric)
    if metric == "precomputed":
        raise ValueError("preprocess_transform does not apply to metric='precomputed'")
    M, D, is_sp = _validate_2d(X_new, "X_new")
    out = np.empty((M, D), dtype=np.float32)
    if M == 0 or D == 0:
        return out
    src = (X_new.tocsr() if not sparse.isspmatrix_csr(X_new) else X_new) if is_sp else np.asarray(X_new)
    step = max(256, (1 << 26) // max(D * 8, 1))
    for a in range(0, M, step):
        b = min(a + step, M)
        out[a:b] = normalize_rows_float32(src[a:b], metric, x_mean, x_scale)
    return out


def normalize_chunk_torch(
    chunk: torch.Tensor,
    metric: str,
    mean: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Device-side float64 chunk normalization bounded in transient VRAM for wide D."""
    N, D = chunk.shape
    if N == 0 or D == 0:
        return chunk.float()
    # Cap float64 temporary to ~64 MB even when D is 30,000+
    max_rows = max(64, (1 << 23) // max(D, 1))
    if N <= max_rows:
        q64 = chunk.double()
        if not torch.isfinite(q64).all():
            raise ValueError("Input contains NaN, Inf or values outside the normalized range.")
        if metric == "euclidean":
            s = scale if scale > 0.0 else 1.0
            q = ((q64 - mean) / s).float() if mean is not None else (q64 / s).float()
        else:
            if metric == "correlation":
                q64 = q64 - q64.mean(dim=1, keepdim=True)
            norms = q64.norm(dim=1, keepdim=True)
            safe = torch.where(norms > 0.0, norms, torch.ones_like(norms))
            q = (q64 / safe).float()
        if not torch.isfinite(q).all():
            raise ValueError("Input contains NaN, Inf or values outside the normalized range.")
        return q
    out = torch.empty((N, D), device=chunk.device, dtype=torch.float32)
    for a in range(0, N, max_rows):
        b = min(a + max_rows, N)
        out[a:b] = normalize_chunk_torch(chunk[a:b], metric, mean, scale)
    return out


# ---------------------------------------------------------------------------
# Precomputed sparse CSR / dense distance graph support
# ---------------------------------------------------------------------------

def _run_numba(kernel, *args):
    from ._cpu import _compute
    return _compute(kernel, *args)


@njit(cache=True)
def _extract_csr_topk(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    k: int,
    exclude_diag: bool,
):
    """Extract up to k smallest-distance neighbors per row from a CSR matrix.

    Preserves explicit zero-distance edges, deduplicates repeated column indices
    in a row by keeping the minimum distance, and skips self-loops if requested.
    """
    n = len(indptr) - 1
    out_idx = np.zeros((n, k), dtype=np.int64)
    out_dist = np.zeros((n, k), dtype=np.float64)
    out_valid = np.zeros((n, k), dtype=np.bool_)

    for i in range(n):
        start = indptr[i]
        stop = indptr[i + 1]
        m = stop - start
        if m == 0:
            continue
        # Collect non-self entries for row i
        cols = np.empty(m, dtype=np.int64)
        vals = np.empty(m, dtype=np.float64)
        cnt = 0
        for p in range(start, stop):
            j = indices[p]
            if exclude_diag and j == i:
                continue
            v = data[p]
            if not np.isfinite(v):
                continue
            cols[cnt] = j
            vals[cnt] = v if v > 0.0 else 0.0
            cnt += 1
        if cnt == 0:
            continue
        # Sort by (col, val) to deduplicate duplicate edges keeping min distance
        if cnt > 1:
            order_c = np.argsort(cols[:cnt])
            u_cols = np.empty(cnt, dtype=np.int64)
            u_vals = np.empty(cnt, dtype=np.float64)
            uc = 0
            for t in range(cnt):
                c = cols[order_c[t]]
                v = vals[order_c[t]]
                if uc > 0 and u_cols[uc - 1] == c:
                    if v < u_vals[uc - 1]:
                        u_vals[uc - 1] = v
                else:
                    u_cols[uc] = c
                    u_vals[uc] = v
                    uc += 1
            cols = u_cols[:uc]
            vals = u_vals[:uc]
            cnt = uc
        else:
            cols = cols[:1]
            vals = vals[:1]

        order_v = np.argsort(vals)
        take = k if cnt >= k else cnt
        for t in range(take):
            pos = order_v[t]
            out_idx[i, t] = cols[pos]
            out_dist[i, t] = vals[pos]
            out_valid[i, t] = True
        if take < k:
            last_idx = out_idx[i, take - 1]
            last_d = out_dist[i, take - 1]
            for t in range(take, k):
                out_idx[i, t] = last_idx
                out_dist[i, t] = last_d
    return out_idx, out_dist, out_valid


@njit(cache=True)
def _heap_push(heap_d, heap_v, size, d, v):
    i = size
    heap_d[i] = d
    heap_v[i] = v
    while i > 0:
        p = (i - 1) >> 1
        if heap_d[p] <= heap_d[i]:
            break
        heap_d[p], heap_d[i] = heap_d[i], heap_d[p]
        heap_v[p], heap_v[i] = heap_v[i], heap_v[p]
        i = p
    return size + 1


@njit(cache=True)
def _heap_pop(heap_d, heap_v, size):
    d0 = heap_d[0]
    v0 = heap_v[0]
    size -= 1
    if size > 0:
        heap_d[0] = heap_d[size]
        heap_v[0] = heap_v[size]
        i = 0
        while True:
            l = (i << 1) + 1
            if l >= size:
                break
            r = l + 1
            best = r if (r < size and heap_d[r] < heap_d[l]) else l
            if heap_d[i] <= heap_d[best]:
                break
            heap_d[i], heap_d[best] = heap_d[best], heap_d[i]
            heap_v[i], heap_v[best] = heap_v[best], heap_v[i]
            i = best
    return d0, v0, size


@njit(cache=True)
def _incremental_dijkstra_update(indptr, indices, data, source, min_dist, heap_d, heap_v):
    """Early-stopped Dijkstra from `source` that only relaxes nodes improving `min_dist`."""
    if 0.0 >= min_dist[source]:
        return
    min_dist[source] = 0.0
    hsize = _heap_push(heap_d, heap_v, 0, 0.0, source)
    cap = len(heap_d)
    while hsize > 0:
        du, u, hsize = _heap_pop(heap_d, heap_v, hsize)
        if du > min_dist[u]:
            continue
        start = indptr[u]
        stop = indptr[u + 1]
        for p in range(start, stop):
            v = indices[p]
            nd = du + data[p]
            if nd < min_dist[v]:
                min_dist[v] = nd
                if hsize < cap:
                    hsize = _heap_push(heap_d, heap_v, hsize, nd, v)


@njit(cache=True)
def _seed_graph_landmarks(indptr, indices, data, comp_labels, n_comp, n_macro, alpha, seed_order, uniforms):
    """Density-tempered D^alpha landmark seeding on a sparse CSR graph in O(N log M)."""
    n = len(indptr) - 1
    chosen = np.empty(n_macro, dtype=np.int64)
    is_chosen = np.zeros(n, dtype=np.bool_)
    min_dist = np.full(n, np.inf, dtype=np.float64)
    # Allocate heap generously (edge count can cause re-pushes)
    cap = max(4 * n, len(indices) + n + 16)
    heap_d = np.empty(cap, dtype=np.float64)
    heap_v = np.empty(cap, dtype=np.int64)

    count = 0
    # Seed 1 landmark per connected component (largest components first)
    comp_seen = np.zeros(n_comp, dtype=np.bool_)
    for t in range(len(seed_order)):
        if count >= n_macro:
            break
        u = seed_order[t]
        c = comp_labels[u]
        if not comp_seen[c]:
            comp_seen[c] = True
            chosen[count] = u
            is_chosen[u] = True
            count += 1
            _incremental_dijkstra_update(indptr, indices, data, u, min_dist, heap_d, heap_v)

    # Fill remaining landmarks by density-tempered D^alpha sampling on finite min_dist
    u_idx = 0
    while count < n_macro:
        max_d = 0.0
        for i in range(n):
            if (not is_chosen[i]) and np.isfinite(min_dist[i]) and min_dist[i] > max_d:
                max_d = min_dist[i]
        if max_d <= 1e-15:
            # Pick first unchosen finite or unvisited node deterministically
            picked = -1
            for t in range(len(seed_order)):
                u = seed_order[t]
                if not is_chosen[u]:
                    picked = u
                    break
            if picked < 0:
                break
        else:
            total = 0.0
            for i in range(n):
                if (not is_chosen[i]) and np.isfinite(min_dist[i]) and min_dist[i] > 0.0:
                    w = (min_dist[i] / max_d) ** (2.0 * alpha)
                    total += w
            if total <= 1e-30:
                picked = -1
                for t in range(len(seed_order)):
                    u = seed_order[t]
                    if not is_chosen[u]:
                        picked = u
                        break
                if picked < 0:
                    break
            else:
                target = uniforms[u_idx % len(uniforms)] * total
                u_idx += 1
                acc = 0.0
                picked = -1
                for i in range(n):
                    if (not is_chosen[i]) and np.isfinite(min_dist[i]) and min_dist[i] > 0.0:
                        acc += (min_dist[i] / max_d) ** (2.0 * alpha)
                        if acc >= target:
                            picked = i
                            break
                if picked < 0:
                    for i in range(n - 1, -1, -1):
                        if not is_chosen[i]:
                            picked = i
                            break
        chosen[count] = picked
        is_chosen[picked] = True
        count += 1
        _incremental_dijkstra_update(indptr, indices, data, picked, min_dist, heap_d, heap_v)

    return chosen[:count]


@njit(cache=True, parallel=True)
def _parallel_dijkstra_chunk(indptr, indices, data, sources):
    """Exact single-source Dijkstra in parallel over a chunk of landmark sources."""
    n = len(indptr) - 1
    m = len(sources)
    dists = np.full((m, n), np.inf, dtype=np.float32)
    cap = max(4 * n, len(indices) + n + 16)
    for b in prange(m):
        src = sources[b]
        d_row = np.full(n, np.inf, dtype=np.float64)
        heap_d = np.empty(cap, dtype=np.float64)
        heap_v = np.empty(cap, dtype=np.int64)
        d_row[src] = 0.0
        hsize = _heap_push(heap_d, heap_v, 0, 0.0, src)
        while hsize > 0:
            du, u, hsize = _heap_pop(heap_d, heap_v, hsize)
            if du > d_row[u]:
                continue
            start = indptr[u]
            stop = indptr[u + 1]
            for p in range(start, stop):
                v = indices[p]
                nd = du + data[p]
                if nd < d_row[v]:
                    d_row[v] = nd
                    if hsize < cap:
                        hsize = _heap_push(heap_d, heap_v, hsize, nd, v)
        for i in range(n):
            dists[b, i] = np.float32(d_row[i])
    return dists


def _build_sym_distance_csr(G_csr: sparse.csr_matrix) -> sparse.csr_matrix:
    """Build an undirected symmetrized distance CSR graph using min(w_ij, w_ji)."""
    n = G_csr.shape[0]
    coo = G_csr.tocoo()
    mask = (coo.row != coo.col) & np.isfinite(coo.data)
    r = coo.row[mask].astype(np.int64, copy=False)
    c = coo.col[mask].astype(np.int64, copy=False)
    w = np.maximum(coo.data[mask].astype(np.float64, copy=False), 1e-9)
    if len(r) == 0:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    # Canonical undirected edges (u < v), keeping minimum distance across duplicates
    u = np.minimum(r, c)
    v = np.maximum(r, c)
    keys = u * np.int64(n) + v
    order = np.lexsort((w, keys))
    keys_s = keys[order]
    keep = np.empty(len(keys_s), dtype=np.bool_)
    keep[0] = True
    if len(keys_s) > 1:
        keep[1:] = keys_s[1:] != keys_s[:-1]
    u_u = u[order[keep]]
    v_u = v[order[keep]]
    w_u = w[order[keep]]
    rows = np.concatenate([u_u, v_u])
    cols = np.concatenate([v_u, u_u])
    vals = np.concatenate([w_u, w_u])
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def parse_precomputed_fit(
    X,
    n_neighbors: int,
    n_macro: int | None,
    alpha_seed: float,
    seed: int,
    device: torch.device,
) -> dict:
    """Parse a precomputed sparse CSR k-NN graph or dense (N, N) distance matrix.

    Returns tensors needed by MERIDIAN._fit_reference without ever densifying a
    sparse (N, N) graph.
    """
    is_sp = sparse.issparse(X)
    if is_sp:
        if X.ndim != 2 or X.shape[0] != X.shape[1]:
            raise ValueError(f"Expected square (N, N) precomputed sparse distance matrix, got shape {X.shape}")
        G = X.tocsr()
        N = G.shape[0]
        if N < 4:
            raise ValueError(f"MERIDIAN requires at least 4 samples, got N={N}")
        if G.nnz == 0:
            raise ValueError("Precomputed sparse distance matrix has no edges.")
        if not np.isfinite(G.data).all():
            raise ValueError("Precomputed sparse distance matrix contains NaN or Inf values.")
        if float(G.data.min()) < -1e-7:
            raise ValueError("Precomputed distance matrix contains negative distances.")

        # Determine effective k from row degrees (excluding self-loops)
        k_req = min(n_neighbors, max(1, N - 1))
        # Peek max non-self degree
        row_nnz = np.diff(G.indptr)
        max_deg = int(row_nnz.max()) if len(row_nnz) else 0
        k_eff = min(k_req, max(1, max_deg))
        knn_idx_np, knn_dists_np, knn_valid_np = _extract_csr_topk(
            G.indptr.astype(np.int64, copy=False),
            G.indices.astype(np.int64, copy=False),
            G.data.astype(np.float64, copy=False),
            k_eff,
            True,
        )
        if not knn_valid_np.any():
            raise ValueError("Precomputed sparse distance matrix has no off-diagonal edges.")
        # Trim trailing all-False columns if every row had self-loops reducing degree below k_eff
        last_valid_col = int(np.where(knn_valid_np.any(axis=0))[0][-1]) + 1
        if last_valid_col < k_eff:
            k_eff = last_valid_col
            knn_idx_np = knn_idx_np[:, :k_eff]
            knn_dists_np = knn_dists_np[:, :k_eff]
            knn_valid_np = knn_valid_np[:, :k_eff]
        # Unit-scale invariance: normalize all finite distances by median finite neighbor distance
        fin_kn = knn_dists_np[knn_valid_np]
        pos_kn = fin_kn[fin_kn > 0.0]
        d_scale = float(np.median(pos_kn)) if len(pos_kn) > 0 else 1.0
        if not math.isfinite(d_scale) or d_scale <= 0.0:
            d_scale = 1.0
        knn_dists_np = (knn_dists_np / d_scale).astype(np.float32)
        G_scaled = sparse.csr_matrix(
            (G.data.astype(np.float64, copy=False) / d_scale, G.indices, G.indptr),
            shape=G.shape,
        )
        G_sym = _build_sym_distance_csr(G_scaled)
    else:
        D_arr = np.asarray(X, dtype=np.float64)
        if D_arr.ndim != 2 or D_arr.shape[0] != D_arr.shape[1]:
            raise ValueError(f"Expected square (N, N) precomputed distance matrix, got shape {D_arr.shape}")
        N = D_arr.shape[0]
        if N < 4:
            raise ValueError(f"MERIDIAN requires at least 4 samples, got N={N}")
        if np.isnan(D_arr).any():
            raise ValueError("Precomputed distance matrix contains NaN values.")
        finite_mask = np.isfinite(D_arr)
        if finite_mask.any() and float(D_arr[finite_mask].min()) < -1e-7:
            raise ValueError("Precomputed distance matrix contains negative distances.")
        D_work = np.where(finite_mask, np.maximum(D_arr, 0.0), np.inf)
        np.fill_diagonal(D_work, np.inf)
        k_eff = min(n_neighbors, max(1, N - 1))
        part_idx = np.argpartition(D_work, kth=min(k_eff, N - 1) - 1, axis=1)[:, :k_eff]
        part_d = np.take_along_axis(D_work, part_idx, axis=1)
        order = np.argsort(part_d, axis=1)
        knn_idx_np = np.take_along_axis(part_idx, order, axis=1).astype(np.int64)
        knn_dists_np = np.take_along_axis(part_d, order, axis=1)
        knn_valid_np = np.isfinite(knn_dists_np)
        if not knn_valid_np.any():
            raise ValueError("Precomputed distance matrix has no finite off-diagonal distances.")
        # Clean non-finite entries in knn_dists_np
        for i in range(N):
            v_cnt = int(knn_valid_np[i].sum())
            if 0 < v_cnt < k_eff:
                knn_idx_np[i, v_cnt:] = knn_idx_np[i, v_cnt - 1]
                knn_dists_np[i, v_cnt:] = knn_dists_np[i, v_cnt - 1]
            elif v_cnt == 0:
                knn_idx_np[i, :] = i
                knn_dists_np[i, :] = 0.0
        fin_kn = knn_dists_np[knn_valid_np]
        pos_kn = fin_kn[fin_kn > 0.0]
        d_scale = float(np.median(pos_kn)) if len(pos_kn) > 0 else 1.0
        if not math.isfinite(d_scale) or d_scale <= 0.0:
            d_scale = 1.0
        knn_dists_np = (knn_dists_np / d_scale).astype(np.float32)
        D_work = D_work / d_scale

    if n_macro is None:
        M_macro = min(384, max(48, int(round(1.5 * math.sqrt(N)))))
    else:
        M_macro = min(n_macro, max(8, N // 16))
    M_macro = min(M_macro, max(4, N // 2))

    # Build landmarks, macro_assign, soft barycenters, and D_macro
    rng = np.random.default_rng(seed)
    k_soft = min(4, M_macro)

    if is_sp:
        n_comp, comp_labels = connected_components(G_sym, directed=False)
        # Prioritize larger components when seeding initial component representatives
        comp_sizes = np.bincount(comp_labels, minlength=n_comp)
        perm = rng.permutation(N).astype(np.int64)
        # Stable sort so nodes from larger components appear first
        seed_order = perm[np.argsort(-comp_sizes[comp_labels[perm]], kind="stable")]
        uniforms = rng.random(M_macro * 2 + 16, dtype=np.float64)
        landmarks = _seed_graph_landmarks(
            G_sym.indptr.astype(np.int64, copy=False),
            G_sym.indices.astype(np.int64, copy=False),
            G_sym.data.astype(np.float64, copy=False),
            comp_labels.astype(np.int64, copy=False),
            int(n_comp),
            int(M_macro),
            float(alpha_seed),
            seed_order,
            uniforms,
        )
        M_macro = len(landmarks)
        k_soft = min(4, M_macro)

        # Chunked parallel Dijkstra to avoid O(M * N) peak RAM when N is large
        D_macro_np = np.full((M_macro, M_macro), np.inf, dtype=np.float32)
        best_d = np.full((N, k_soft), np.inf, dtype=np.float32)
        best_m = np.zeros((N, k_soft), dtype=np.int64)
        bytes_per_heap = 16 * max(4 * N, G_sym.nnz + N + 16)
        chunk_m = max(1, min(64, int((1 << 30) // max(bytes_per_heap, 1))))
        indptr64 = G_sym.indptr.astype(np.int64, copy=False)
        indices64 = G_sym.indices.astype(np.int64, copy=False)
        data64 = G_sym.data.astype(np.float64, copy=False)
        for start in range(0, M_macro, chunk_m):
            stop = min(start + chunk_m, M_macro)
            d_chunk = _run_numba(_parallel_dijkstra_chunk, indptr64, indices64, data64, landmarks[start:stop])
            D_macro_np[start:stop, :] = d_chunk[:, landmarks]
            # Merge chunk (c, N) into top-k_soft per node
            c_len = stop - start
            cand_d = np.concatenate([best_d, d_chunk.T], axis=1)
            cand_m = np.concatenate([
                best_m,
                np.broadcast_to(np.arange(start, stop, dtype=np.int64)[None, :], (N, c_len)),
            ], axis=1)
            sel = np.argpartition(cand_d, kth=k_soft - 1, axis=1)[:, :k_soft]
            best_d = np.take_along_axis(cand_d, sel, axis=1)
            best_m = np.take_along_axis(cand_m, sel, axis=1)
        # Sort top-k_soft ascending per row
        ord_s = np.argsort(best_d, axis=1)
        best_d = np.take_along_axis(best_d, ord_s, axis=1)
        best_m = np.take_along_axis(best_m, ord_s, axis=1)
        D_macro_np = 0.5 * (D_macro_np + D_macro_np.T)
        np.fill_diagonal(D_macro_np, 0.0)
    else:
        # Dense (N, N) precomputed distance matrix: fast D^alpha seeding directly on D_work
        D_sym = 0.5 * (D_work + D_work.T)
        np.fill_diagonal(D_sym, 0.0)
        chosen = [int(rng.integers(0, N))]
        nearest = D_sym[chosen[0]].copy()
        is_chosen = np.zeros(N, dtype=np.bool_)
        is_chosen[chosen[0]] = True
        while len(chosen) < M_macro:
            finite = np.isfinite(nearest) & (~is_chosen)
            if finite.any():
                max_d = float(nearest[finite].max())
                if max_d > 1e-12:
                    w = np.zeros(N, dtype=np.float64)
                    w[finite] = (nearest[finite] / max_d) ** (2.0 * alpha_seed)
                    s = float(w.sum())
                    nxt = int(rng.choice(N, p=w / s)) if s > 0 else int(np.flatnonzero(~is_chosen)[0])
                else:
                    nxt = int(np.flatnonzero(~is_chosen)[0])
            else:
                nxt = int(np.flatnonzero(~is_chosen)[0])
            chosen.append(nxt)
            is_chosen[nxt] = True
            nearest = np.minimum(nearest, D_sym[nxt])
        landmarks = np.asarray(chosen, dtype=np.int64)
        D_macro_np = D_sym[np.ix_(landmarks, landmarks)].astype(np.float32)
        D_to_lm = D_sym[:, landmarks].astype(np.float32)
        sel = np.argpartition(D_to_lm, kth=k_soft - 1, axis=1)[:, :k_soft]
        best_d = np.take_along_axis(D_to_lm, sel, axis=1)
        best_m = sel.astype(np.int64)
        ord_s = np.argsort(best_d, axis=1)
        best_d = np.take_along_axis(best_d, ord_s, axis=1)
        best_m = np.take_along_axis(best_m, ord_s, axis=1)

    # Keep infinite inter-component distances as inf so disconnected components
    # receive zero macro weight instead of a fabricated inter-component distance.
    D_macro_np = np.minimum(D_macro_np, D_macro_np.T)
    np.fill_diagonal(D_macro_np, 0.0)

    # Soft barycenter weights (zero weight for unreachable inf landmarks)
    macro_assign_np = best_m[:, 0].copy()
    fin_b = np.isfinite(best_d)
    d0 = np.where(fin_b[:, 0:1], best_d[:, 0:1], 0.0)
    # Find farthest finite distance per row for bandwidth sigma
    d_fin_vals = np.where(fin_b, best_d, -1.0)
    d_max_row = np.maximum(d_fin_vals.max(axis=1, keepdims=True), d0)
    sigma_b = np.maximum(d_max_row - d0, 1e-6)
    safe_diff = np.where(fin_b, np.maximum(best_d - d0, 0.0), 0.0)
    w_b = np.where(fin_b, np.exp(-(safe_diff / sigma_b) * 2.0), 0.0).astype(np.float32)
    # Isolated nodes with no finite landmark distances keep zero barycenter weight
    # (no artificial gluing to landmark 0).
    row_sum = w_b.sum(axis=1, keepdims=True)
    w_b = np.where(row_sum > 1e-12, w_b / np.maximum(row_sum, 1e-12), 0.0).astype(np.float32)

    lm_mass_np = np.zeros(M_macro, dtype=np.float32)
    np.add.at(lm_mass_np, best_m.reshape(-1), w_b.reshape(-1))

    all_valid = bool(knn_valid_np.all())
    return {
        "N": N,
        "k_eff": k_eff,
        "M_macro": M_macro,
        "knn_idx": torch.as_tensor(knn_idx_np, device=device, dtype=torch.long),
        "knn_dists": torch.as_tensor(knn_dists_np, device=device, dtype=torch.float32),
        "knn_valid": None if all_valid else torch.as_tensor(knn_valid_np, device=device, dtype=torch.bool),
        "macro_assign": torch.as_tensor(macro_assign_np, device=device, dtype=torch.long),
        "lm_idx": torch.as_tensor(best_m, device=device, dtype=torch.long),
        "B_vals": torch.as_tensor(w_b, device=device, dtype=torch.float32),
        "lm_mass": torch.as_tensor(lm_mass_np, device=device, dtype=torch.float32),
        "D_macro": torch.as_tensor(D_macro_np, device=device, dtype=torch.float32),
        "landmarks": torch.as_tensor(landmarks, dtype=torch.long),
        "d_scale": d_scale,
    }


def parse_precomputed_query(
    X_new,
    n_ref: int,
    k_eff: int,
    device: torch.device,
    d_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Parse an (M, N_ref) sparse CSR or dense query-to-reference distance matrix."""
    if sparse.issparse(X_new):
        if X_new.ndim != 2 or X_new.shape[1] != n_ref:
            raise ValueError(f"Expected 2D sparse matrix (M, {n_ref}), got shape {X_new.shape}")
        G = X_new.tocsr()
        M = G.shape[0]
        if M == 0:
            return (
                torch.empty((0, k_eff), device=device, dtype=torch.long),
                torch.empty((0, k_eff), device=device, dtype=torch.float32),
                None,
            )
        if G.nnz > 0:
            if not np.isfinite(G.data).all():
                raise ValueError("Input sparse query distance matrix contains NaN or Inf values.")
            if float(G.data.min()) < -1e-7:
                raise ValueError("Input sparse query distance matrix contains negative distances.")
        q_idx_np, q_dists_np, q_valid_np = _extract_csr_topk(
            G.indptr.astype(np.int64, copy=False),
            G.indices.astype(np.int64, copy=False),
            G.data.astype(np.float64, copy=False),
            k_eff,
            False,
        )
        s_inv = 1.0 / d_scale if (d_scale > 0.0 and math.isfinite(d_scale)) else 1.0
        q_dists_np = (q_dists_np * s_inv).astype(np.float32)
        all_valid = bool(q_valid_np.all())
        return (
            torch.as_tensor(q_idx_np, device=device, dtype=torch.long),
            torch.as_tensor(q_dists_np, device=device, dtype=torch.float32),
            None if all_valid else torch.as_tensor(q_valid_np, device=device, dtype=torch.bool),
        )

    D_arr = np.asarray(X_new, dtype=np.float64)
    if D_arr.ndim != 2 or D_arr.shape[1] != n_ref:
        raise ValueError(f"Expected 2D array (M, {n_ref}), got shape {D_arr.shape}")
    M = D_arr.shape[0]
    if M == 0:
        return (
            torch.empty((0, k_eff), device=device, dtype=torch.long),
            torch.empty((0, k_eff), device=device, dtype=torch.float32),
            None,
        )
    if np.isnan(D_arr).any():
        raise ValueError("Input query distance matrix contains NaN values.")
    fin = np.isfinite(D_arr)
    if fin.any() and float(D_arr[fin].min()) < -1e-7:
        raise ValueError("Input query distance matrix contains negative distances.")
    D_work = np.where(fin, np.maximum(D_arr, 0.0), np.inf)
    k_use = min(k_eff, n_ref)
    part_idx = np.argpartition(D_work, kth=k_use - 1, axis=1)[:, :k_use]
    part_d = np.take_along_axis(D_work, part_idx, axis=1)
    order = np.argsort(part_d, axis=1)
    q_idx_np = np.take_along_axis(part_idx, order, axis=1).astype(np.int64)
    q_dists_np = np.take_along_axis(part_d, order, axis=1)
    q_valid_np = np.isfinite(q_dists_np)
    for i in range(M):
        vc = int(q_valid_np[i].sum())
        if 0 < vc < k_use:
            q_idx_np[i, vc:] = q_idx_np[i, vc - 1]
            q_dists_np[i, vc:] = q_dists_np[i, vc - 1]
        elif vc == 0:
            q_idx_np[i, :] = 0
            q_dists_np[i, :] = 0.0
    s_inv = 1.0 / d_scale if (d_scale > 0.0 and math.isfinite(d_scale)) else 1.0
    if s_inv != 1.0:
        q_dists_np = q_dists_np * s_inv
    all_valid = bool(q_valid_np.all())
    return (
        torch.as_tensor(q_idx_np, device=device, dtype=torch.long),
        torch.as_tensor(q_dists_np.astype(np.float32), device=device, dtype=torch.float32),
        None if all_valid else torch.as_tensor(q_valid_np, device=device, dtype=torch.bool),
    )
