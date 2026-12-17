"""A coarse MERIDIAN atlas and a local, all-row graph on its projected charts.

Only the atlas is used for out-of-sample placement. The second level orders
nearby points using actual high-dimensional distances, without storing the
full reference or an n-by-k graph. It does not promise exact re-projection.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch

from ._atlas import AtlasIndex
from .primitives import density_tempered_seeding, get_device


def _choose_atlas_with_indices(x, size, device, seed, metric="euclidean"):
    """A density-tempered sample without replacement and its row indices in x."""
    if len(x) <= size:
        return x, np.arange(len(x), dtype=np.int64)
    rng = np.random.default_rng(seed)
    if len(x) > 1_500_000:
        ids = np.sort(rng.choice(len(x), 1_500_000, replace=False))
        x_sub = x[ids]
    else:
        ids = None
        x_sub = x
    if not np.isfinite(x_sub).all():
        raise ValueError("Input X contains NaN or Inf values.")
    from ._metrics import preprocess_fit
    u, _, _ = preprocess_fit(x_sub, metric)
    points = torch.as_tensor(u, device=device, dtype=torch.float32)
    # A square-root codebook balances centers and points per cell. Each
    # point's exponential clock runs at the inverse square root of its cell's
    # population. Selecting the first 'size' arrivals weights a cell as sqrt(n)
    # before depletion; there are no minimum quotas or truncation/fill steps.
    _, cells, _ = density_tempered_seeding(
        points, math.isqrt(len(x_sub)), seed=seed, n_lloyd=2, subsample_cap=65536,
    )
    cells = cells.cpu().numpy()
    times = rng.standard_exponential(len(x_sub)) * np.sqrt(np.bincount(cells)[cells])
    pick = np.argpartition(times, size - 1)[:size]
    orig_idx = pick if ids is None else ids[pick]
    return x_sub[pick], orig_idx.astype(np.int64, copy=False)


def _choose_atlas(x, size, device, seed, metric="euclidean"):
    """A density-tempered sample without replacement, not a coverage guarantee."""
    return _choose_atlas_with_indices(x, size, device, seed, metric=metric)[0]


@torch.no_grad()
def project_atlas(model, x, *, n_newton=10, compute_ift=False, diagnostics=True,
                  chunk_size=262144):
    """The same frozen-neighbor placement for the training stream and new rows."""
    dev = get_device(model.device_str)
    state = model._get_dev_state(dev)
    d = state["X_ref"].shape[1]
    if x.ndim != 2 or x.shape[1] != d:
        raise ValueError(f"Expected 2D input with {d} features, got {x.shape}")
    metric = getattr(model, "metric", "euclidean")
    mean = torch.as_tensor(model._x_mean, device=dev, dtype=torch.float64) if model._x_mean is not None else None
    k = model._k_eff
    index = state.get("atlas_index")
    if index is None:
        index = AtlasIndex(state, k, model._n_probe_eff)
        state["atlas_index"] = index
    # Bound the rows-by-centers and rows-by-k-by-k temporaries separately.
    chunk = min(chunk_size, max(1, (1 << 28) // max(len(index.centers), d, k)))
    # Returning coordinates alone does not construct the dense diagnostic
    # matrix for supported rows. Avoid a device synchronization per small
    # batch; the k-neighbor feature gather and pairwise mode distances are
    # still bounded independently of the number of observations.
    inner = min(chunk, max(1, (1 << 28) // max(d*k, 2*k*k, 1)))
    keys = ["Y"]
    if diagnostics:
        keys.extend(["novelty", "in_dist_support", "distortion_kl"])
        if compute_ift:
            keys.extend(["crowding_anisotropy", "jacobian_norm"])
    from scipy import sparse as _sp
    is_sp = _sp.issparse(x)
    x_src = x.tocsr() if is_sp and not _sp.isspmatrix_csr(x) else x
    n_rows = int(x_src.shape[0])
    out_dim = int(state["Y_ref"].shape[1])
    result = {key: np.empty((n_rows, out_dim) if key == "Y" else n_rows, dtype=np.float32)
              for key in keys}
    for start in range(0, n_rows, chunk):
        from ._metrics import normalize_chunk_torch
        part_raw = x_src[start:start + chunk]
        part = np.ascontiguousarray(part_raw.toarray() if is_sp else part_raw)
        q = normalize_chunk_torch(torch.as_tensor(part, device=dev), metric, mean, model._x_scale)
        ids, dist = index(q)
        for i in range(0, len(q), inner):
            local = slice(i, i + inner)
            rows = slice(start + i, start + min(i + inner, len(q)))
            placed = model._place_neighbors(q[local], ids[local], dist[local], state,
                                            n_newton, compute_ift, diagnostics, chunk_size=inner)
            for key, dest in result.items():
                dest[rows] = placed[key].cpu().numpy()
    return result


@torch.no_grad()
def fit_meridian_megascale(model, X_np: np.ndarray, atlas_size: int = 200_000,
                          n_polish_epochs: int = 20, chunk_size: int = 262144,
                          verbose: bool = False):
    """Fit a density-tempered atlas, project every row, then refine in local charts."""
    from ._charts import refine

    if atlas_size < 4:
        raise ValueError("atlas_size must be in >= 4")
    if n_polish_epochs < 0 or chunk_size < 1:
        raise ValueError("Expected nonnegative n_polish_epochs and positive chunk_size")
    dev = get_device(model.device_str)
    times = [time.perf_counter()]
    metric = getattr(model, "metric", "euclidean")
    sample, atlas_idx = _choose_atlas_with_indices(X_np, atlas_size, dev, model.seed, metric=metric)
    times.append(time.perf_counter())
    # Fit a separate instance so a failed streaming pass cannot leave a
    # partially fitted estimator or references to a stale device cache.
    atlas = copy.copy(model)._fit_reference(sample, atlas=True, population_size=len(X_np))
    del sample
    times.append(time.perf_counter())
    # Project training rows onto the atlas with the exact same placement & novelty law as transform().
    y = project_atlas(atlas, X_np, chunk_size=chunk_size, diagnostics=False)["Y"]
    # Refinement reorders the whole map but never consults the frozen atlas.
    # Release its device mirror before allocating the stable-sort workspace.
    atlas._dev_cache = None
    times.append(time.perf_counter())
    if n_polish_epochs:
        y = refine(X_np, y, atlas._k_eff, n_polish_epochs, dev, atlas._x_mean, atlas._x_scale, metric=metric, w_iso=getattr(atlas, '_w_iso', 0.0))
        # Synchronize the frozen atlas coordinates with the post-refinement local
        # chart frame so transform() queries inherit refined fine-scale geometry
        # while keeping the discrete open-space rays (_shift_ref) consistent with y_proj.
        atlas._Y_ref = torch.from_numpy(y[atlas_idx].copy())
        atlas._dev_cache = None
    times.append(time.perf_counter())
    if verbose:
        print("MERIDIAN (s):", dict(zip(("sampling", "atlas", "projection", "charts"),
                                          np.diff(times).round(3).tolist())), flush=True)
    atlas.embedding_ = y
    model.__dict__.update(vars(atlas))
    return model
