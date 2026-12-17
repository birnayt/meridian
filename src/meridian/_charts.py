"""All-row, fine-resolution graph optimization in overlapping map charts.

Each 512-point chart estimates its own local intrinsic dimension d_hat_c directly from
its exact within-chart k-NN distances, yielding a resolution-matched local kernel
exponent nu_c = 1 + w_iso_c in [1, 2] where w_iso_c = (d / max(d, d_hat_c))^d:
heavy-tailed Student-t (nu = 1) in locally high-dimensional clouds, smoothly sharpening
to the quartic non-crowding kernel (nu = 2) on locally isometric manifolds.
"""
from __future__ import annotations

import math
import os
import numpy as np
from scipy import sparse
import torch

from ._cuda import squared_topk


_WIDTH = 512


def _interleave(x):
    x = (x | (x << 16)) & 0x0000FFFF0000FFFF
    x = (x | (x << 8)) & 0x00FF00FF00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F0F0F0F0F
    x = (x | (x << 2)) & 0x3333333333333333
    return (x | (x << 1)) & 0x5555555555555555


def _interleave_3d(x):
    x = x & 0x1FFFFF
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x << 8)) & 0x100F00F00F00F00F
    x = (x | (x << 4)) & 0x10C30C30C30C30C3
    return (x | (x << 2)) & 0x1249249249249249


def _morton(y):
    """Locality-preserving Morton Z-order keys clamped to the robust bulk quantile box."""
    from .primitives import robust_quantile_bounds

    dim = y.shape[1]
    n = len(y)
    if dim == 2:
        low, high = robust_quantile_bounds(y, q=0.002)
        unit = ((1 << 24) - 1) / (high - low).amax().clamp_min(1e-12)
        keys = torch.empty(n, device=y.device, dtype=torch.long)
        for first in range(0, n, 1 << 20):
            sl = slice(first, first + (1 << 20))
            xy = ((y[sl] - low) * unit).long().clamp_(0, (1 << 24) - 1)
            keys[sl] = _interleave(xy[:, 0]) | (_interleave(xy[:, 1]) << 1)
        return keys
    y3 = y[:, :3]
    low, high = robust_quantile_bounds(y3, q=0.002)
    unit = ((1 << 21) - 1) / (high - low).amax().clamp_min(1e-12)
    keys = torch.empty(n, device=y.device, dtype=torch.long)
    for first in range(0, n, 1 << 20):
        sl = slice(first, first + (1 << 20))
        xyz = ((y3[sl] - low) * unit).long().clamp_(0, (1 << 21) - 1)
        keys[sl] = _interleave_3d(xyz[:, 0]) | (_interleave_3d(xyz[:, 1]) << 1) | (_interleave_3d(xyz[:, 2]) << 2)
    return keys


def _local_w_iso(d: torch.Tensor, out_dim: int) -> torch.Tensor:
    """Per-chart Levina-Bickel isometry weight w_iso_c in [0, 1] from exact chart k-NN distances."""
    groups, _, k = d.shape
    if k < 3:
        return torch.zeros(groups, device=d.device, dtype=torch.float32)
    rk = d[:, :, -1:].clamp_min(1e-12)
    dup_cut = 2e-3 * rk
    d_pos = d[:, :, :-1]
    valid = (d_pos > dup_cut) & (rk > 1e-12)
    log_rat = torch.where(valid, torch.log((rk / d_pos.clamp_min(1e-12)).clamp_min(1.0)), torch.zeros_like(d_pos))
    cnt = valid.sum(dim=2).clamp_min(1).to(d.dtype)
    has_any = valid.any(dim=2)
    # Per-point inverse dimension estimate; take median across non-degenerate points in each chart
    inv_d_pt = torch.where(has_any, log_rat.sum(dim=2) / cnt, torch.full((groups, d.shape[1]), float("nan"), device=d.device, dtype=d.dtype))
    inv_d_med = torch.nanmedian(inv_d_pt, dim=1).values
    inv_d_med = torch.where(torch.isfinite(inv_d_med) & (inv_d_med > 1e-6), inv_d_med, torch.full_like(inv_d_med, 1.0 / 200.0))
    d_hat = (1.0 / inv_d_med).clamp(1.0, 200.0)
    od = float(out_dim)
    return (od / d_hat.clamp_min(od)).pow(od).clamp(0.0, 1.0).to(torch.float32)


def _graph(x, k, w_iso=0.0, *, out_dim: int | None = None, return_w_iso: bool = False):
    """Exact k-NN within each chart; weights blend sharp fuzzy (high-D) to softmax (isometric)."""
    x = x - x.mean(1, keepdim=True)
    norms = x.square().sum(-1)
    dots = torch.bmm(x, x.transpose(1, 2))
    d2, idx = squared_topk(dots, norms, norms, k, diagonal=True)
    d2 = d2.clamp_min_(0)
    d = d2.sqrt()
    groups = d.shape[0]
    if w_iso is None:
        w_vec = _local_w_iso(d, 2 if out_dim is None else int(out_dim))
    elif isinstance(w_iso, torch.Tensor):
        w_vec = w_iso.to(device=d.device, dtype=torch.float32).clamp(0.0, 1.0)
    else:
        w_vec = torch.full((groups,), max(0.0, min(1.0, float(w_iso))), device=d.device, dtype=torch.float32)

    d_shift = d - d[:, :, :1]
    w_soft = torch.softmax(-d_shift / d_shift.mean(2, keepdim=True).clamp_min(1e-9), 2)
    if bool((w_vec >= 0.9999).all().item()):
        return (idx, w_soft, w_vec) if return_w_iso else (idx, w_soft)
    target_s = math.log2(max(k, 2))
    log_target = math.log(target_s)
    d_max = d_shift[:, :, -1:].clamp_min(1e-24)
    # 6-step log-space Newton on log(sum_j exp(-d_j / sigma)) = log(target_s);
    # eliminates the 1.95e-3 * d_max floor of 12-step linear bisection on sharp subclusters.
    log_lo = torch.log((d_max * 1e-12).clamp_min(1e-30))
    log_hi = torch.log(d_max * 8.0)
    log_sig = torch.log(d_shift.mean(dim=2, keepdim=True).clamp_min(1e-30)).clamp(log_lo, log_hi)
    for _ in range(6):
        z = d_shift * torch.exp(-log_sig)
        e = torch.exp(-z)
        f = e.sum(dim=2, keepdim=True).clamp_min(1e-12)
        err = log_target - torch.log(f)
        fp = (e * z).sum(dim=2, keepdim=True) / f
        step = (err / fp.clamp_min(1e-4)).clamp(-3.0, 3.0)
        log_sig = (log_sig + step).clamp(log_lo, log_hi)
    w_raw = torch.exp(-d_shift * torch.exp(-log_sig))
    w_fuzzy = w_raw / w_raw.sum(dim=2, keepdim=True).clamp_min(1e-12)
    wc = w_vec[:, None, None]
    weights = (1.0 - wc) * w_fuzzy + wc * w_soft
    return (idx, weights, w_vec) if return_w_iso else (idx, weights)


def _squared_distance(u, v):
    return (u[:, :, None, :] - v[:, None, :, :]).square().sum(-1)


def _field(weights, q, sources):
    return q * weights.sum(2, keepdim=True) - torch.bmm(weights, sources)


def _optimize(y, idx, weights, steps, w_iso=0.0):
    """Portable reference of the fused per-chart continuous-nu accelerator in _charts_cuda."""
    groups, size, k = idx.shape
    out_dim = y.shape[-1]
    dev = y.device
    if isinstance(w_iso, torch.Tensor):
        w_vec = w_iso.to(device=dev, dtype=y.dtype).clamp(0.0, 1.0)
    else:
        w_vec = torch.full((groups,), max(0.0, min(1.0, float(w_iso))), device=dev, dtype=y.dtype)
    if isinstance(steps, torch.Tensor):
        s_vec = steps.to(device=dev, dtype=torch.int32)
    else:
        s_vec = torch.full((groups,), int(steps), device=dev, dtype=torch.int32)
    max_steps = int(s_vec.max().item()) if groups > 0 else 0
    if max_steps <= 0:
        return y.clone()

    wc = w_vec[:, None, None]
    nu = 1.0 + wc
    t_floor = 0.35 * (1.0 - wc)
    lr_base = 0.15 + 0.35 * wc
    att_mult = 1.0 - 0.5 * wc

    d2 = _squared_distance(y, y)
    log_h2 = torch.log(
        (y.square().sum(2).mean(1) * ((k / size) ** (2.0 / float(out_dim)))).clamp_min(1e-12)
    )[:, None, None]
    log_k = math.log(float(k))
    for t in range(6):
        inv_h2 = torch.exp(-log_h2)
        r = d2 * inv_h2
        r_nu = r.clamp_min(1e-12).pow(nu)
        q = (1.0 + r_nu).reciprocal_()
        q.diagonal(dim1=1, dim2=2).zero_()
        count = q.sum(2).mean(1)[:, None, None].clamp_min(1e-6)
        err_h = log_k - torch.log(count)
        if bool((err_h.abs() < 0.02).all()):
            break
        if t < 5:
            deriv = (nu * (q * (1.0 - q)).sum(2).mean(1)[:, None, None] / count).clamp_min(0.15)
            step_h = torch.where(err_h.abs() < 0.02, torch.zeros_like(err_h), torch.clamp(err_h / deriv, -2.5, 2.5))
            log_h2 = log_h2 + step_h
    h = torch.exp(0.5 * log_h2).clamp_min(1e-6)
    edge_mass = q.gather(2, idx).mean(2, keepdim=True)
    excess = (edge_mass * (size - 1) / count - 1.0).clamp_min_(0.0)
    tether_raw = (k / size) / (excess.square() + k / size)
    tether = t_floor + (1.0 - t_floor) * tether_raw
    del d2, q

    z0 = y / h
    z = z0
    ids = idx + torch.arange(groups, device=dev)[:, None, None] * size
    m = torch.zeros_like(z)
    v = torch.zeros((groups, size, 1), device=dev, dtype=y.dtype)
    s_f = s_vec.to(y.dtype).clamp_min(1.0)[:, None, None]
    for t in range(max_steps):
        active = (t < s_vec)[:, None, None]
        delta = z[:, :, None] - z.reshape(-1, out_dim)[ids]
        r_e = delta.square().sum(-1)
        rp_e = r_e.clamp_min(1e-12).pow(nu - 1.0)
        q_e = 1.0 / (1.0 + r_e * rp_e)
        edge = (att_mult * weights * rp_e * q_e)[..., None] * delta
        graph = edge.sum(2)
        graph.view(-1, out_dim).index_add_(0, ids.flatten(), -edge.view(-1, out_dim))

        r, s = _squared_distance(z, z), _squared_distance(z, z0)
        rp = r.clamp_min(1e-12).pow(nu - 1.0)
        q_mat = 1.0 / (1.0 + r * rp)
        q_mat.diagonal(dim1=1, dim2=2).zero_()
        z_mean = (q_mat.sum(dim=(1, 2), keepdim=True) / float(size)).clamp_min(1e-6)
        denom = (1.0 - wc) * z_mean + wc * count
        rep = _field(rp * q_mat * q_mat, z, z) * ((2.0 - wc) / denom)
        ed = (_field(0.25 / (1.0 + r), z, z) - _field(0.25 / (1.0 + s), z, z0)) / count
        force = graph - rep - ed + tether * (z - z0)
        m_new = 0.8 * m + 0.2 * force
        v_new = 0.95 * v + 0.05 * force.square().sum(-1, keepdim=True)
        z_new = z - lr_base * (1.0 - (float(t) / s_f) ** 2) * m_new / (v_new.sqrt() + 1e-6)
        m = torch.where(active, m_new, m)
        v = torch.where(active, v_new, v)
        z = torch.where(active, z_new, z)
    return z * h


def _solve(x, y, k, steps, w_iso=None):
    out_dim = int(y.shape[2])
    idx, weights, w_vec = _graph(x, k, w_iso=w_iso, out_dim=out_dim, return_w_iso=True)
    if steps is None:
        s_vec = torch.round(8.0 + 12.0 * w_vec).to(torch.int32)
    elif isinstance(steps, torch.Tensor):
        s_vec = steps.to(device=y.device, dtype=torch.int32)
    else:
        s_vec = torch.full((len(y),), int(steps), device=y.device, dtype=torch.int32)
    center = y.mean(1, keepdim=True)
    z = (y - center).contiguous()
    if y.is_cuda and torch.version.cuda and z.size(1) == _WIDTH:
        if z.size(2) == 2:
            from ._charts_cuda import optimize_cuda
            if optimize_cuda(z, idx, weights, s_vec, w_iso=w_vec):
                return z + center
        elif z.size(2) == 3:
            from ._charts_cuda import optimize_cuda_3d
            if optimize_cuda_3d(z, idx, weights, s_vec, w_iso=w_vec):
                return z + center
        elif 4 <= z.size(2) <= 32:
            from ._charts_cuda import optimize_cuda_nd
            if optimize_cuda_nd(z, idx, weights, s_vec, w_iso=w_vec):
                return z + center
    if not y.is_cuda and z.dtype == torch.float32:
        from ._cpu import optimize_cpu_charts
        return optimize_cpu_charts(z, idx, weights, s_vec, w_iso=w_vec) + center
    return _optimize(z, idx, weights, s_vec, w_iso=w_vec) + center


def _rotations_for_dim(out_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if out_dim == 2:
        c, s = np.cos(np.pi / 8), np.sin(np.pi / 8)
        return torch.tensor(
            [[[1.0, 1.0], [-1.0, 1.0]], [[c, s], [-s, c]], [[c, -s], [s, c]]],
            device=device, dtype=dtype,
        )
    if out_dim == 3:
        a = np.cos(np.pi / 4)
        rz = np.array([[a, -a, 0.0], [a, a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, a, -a], [0.0, a, a]], dtype=np.float32)
        ry = np.array([[a, 0.0, a], [0.0, 1.0, 0.0], [-a, 0.0, a]], dtype=np.float32)
        return torch.as_tensor(np.stack([rz, rx, ry], axis=0), device=device, dtype=dtype)
    rng_q = np.random.default_rng(out_dim)
    mats = [np.linalg.qr(rng_q.normal(size=(out_dim, out_dim)))[0].astype(np.float32) for _ in range(3)]
    return torch.as_tensor(np.stack(mats, axis=0), device=device, dtype=dtype)


def refine(x, y, k, steps, device, mean, scale, metric="euclidean", w_iso=None):
    """Solve overlapping charts at four angles, streaming dense or sparse CSR features."""
    n = int(x.shape[0])
    d_in = int(x.shape[1])
    size = min(_WIDTH, n)
    k = min(k, size - 1)
    if size < 4 or (steps is not None and int(steps) <= 0):
        return y
    host_y = torch.from_numpy(y)
    keys = _morton(host_y.to(device))
    order = keys.argsort(stable=True).cpu()
    del keys
    out = torch.empty_like(host_y)
    is_sp = sparse.issparse(x)
    x_src = (x.tocsr() if not sparse.isspmatrix_csr(x) else x) if is_sp else x
    host_x = None if is_sp else (torch.from_numpy(x) if min(x.strides) >= 0 and x.flags.writeable else None)
    shift = torch.as_tensor(mean, device=device, dtype=torch.float64) if mean is not None else None
    out_dim = int(host_y.shape[1])
    rotations = _rotations_for_dim(out_dim, device, host_y.dtype)

    # D-aware group sizing: cap feature batch memory to <= ~256 MB on GPU (or ~128 MB on CPU),
    # while feeding at least max(16, cpu_count) charts on CPU so all cores stay busy!
    if device.type == "cuda":
        hw_groups = 128 if out_dim <= 3 else (64 if out_dim <= 32 else 16)
        mem_groups = max(1, (1 << 26) // max(size * max(d_in, 1), 1))
        groups_per_batch = max(1, min(hw_groups, mem_groups))
    else:
        hw_groups = 16
        mem_groups = max(1, (1 << 25) // max(size * max(d_in, 1), 1))
        groups_per_batch = max(1, min(hw_groups, mem_groups))
    limit = groups_per_batch * size

    def _gather_feats(ids_t: torch.Tensor) -> torch.Tensor:
        if is_sp:
            return torch.from_numpy(x_src[ids_t.numpy()].toarray())
        if host_x is not None:
            return host_x.index_select(0, ids_t)
        return torch.from_numpy(np.ascontiguousarray(x_src[ids_t.numpy()]))

    full = (n // size) * size
    for start in range(0, full, limit):
        ids = order[start:min(start + limit, full)]
        feats = _gather_feats(ids)
        coords = host_y.index_select(0, ids)
        refined = _refine_group(feats, coords, shift, scale, k, steps, size, rotations, device, metric, w_iso=w_iso)
        out.index_copy_(0, ids, refined)
    if full < n:
        ids = order[-size:]
        feats = _gather_feats(ids)
        tail = _refine_group(feats, host_y[ids], shift, scale, k, steps, size, rotations, device, metric, w_iso=w_iso)
        out[order[full:]] = tail[full - n:]
    return out.numpy()


def _refine_group(x, y, shift, scale, k, steps, size, rotations, device, metric="euclidean", w_iso=None):
    from ._metrics import normalize_chunk_torch

    out_dim = y.shape[1]
    u = normalize_chunk_torch(x.to(device), metric, shift, scale)
    v = y.to(device)
    v = _solve(u.view(-1, size, u.shape[1]), v.view(-1, size, out_dim), k, steps, w_iso=w_iso).reshape(-1, out_dim)
    for rotation in rotations:
        order = _morton(v @ rotation).argsort(stable=True)
        updated = _solve(u[order].view(-1, size, u.shape[1]), v[order].view(-1, size, out_dim), k, steps, w_iso=w_iso)
        v[order] = updated.view(-1, out_dim)
    return v.cpu()


@torch.no_grad()
def refine_on_device(
    u: torch.Tensor,
    v: torch.Tensor,
    k: int,
    steps=None,
    *,
    chart_width: int | None = None,
    w_iso=None,
) -> torch.Tensor:
    """Zero-copy on-device overlapping Morton local chart refinement for already-normalized X_t and Y_t."""
    n = len(u)
    width = _WIDTH if chart_width is None else int(chart_width)
    size = min(width, n)
    k = min(k, size - 1)
    if size < 4 or (steps is not None and int(steps) <= 0):
        return v
    dev = v.device
    out_dim = int(v.shape[1])
    d_in = int(u.shape[1])
    rotations = _rotations_for_dim(out_dim, dev, v.dtype)

    has_cuda_kernel = False
    if dev.type == "cuda" and out_dim <= 32:
        try:
            from cuda.bindings import driver as _drv  # noqa: F401
            has_cuda_kernel = True
        except ImportError:
            has_cuda_kernel = False
    if dev.type == "cuda":
        hw_groups = (128 if out_dim <= 3 else 32) if has_cuda_kernel else max(1, min(16, int(24 // max(1, out_dim))))
        mem_groups = max(1, (1 << 26) // max(size * max(d_in, 1), 1))
        max_groups = max(1, min(hw_groups, mem_groups))
    else:
        max_groups = 16
    limit = max_groups * size

    full = (n // size) * size
    out = v.clone()
    for rot in (None, rotations[0], rotations[1], rotations[2]):
        keys = _morton(out if rot is None else (out @ rot))
        order = keys.argsort(stable=True)
        for start in range(0, full, limit):
            ids = order[start:min(start + limit, full)]
            upd = _solve(u[ids].view(-1, size, d_in), out[ids].view(-1, size, out_dim), k, steps, w_iso=w_iso)
            out[ids] = upd.view(-1, out_dim)
        if full < n:
            ids = order[-size:]
            tail = _solve(u[ids].view(1, size, d_in), out[ids].view(1, size, out_dim), k, steps, w_iso=w_iso).view(size, out_dim)
            out[order[full:]] = tail[full - n:]
    return out - out.mean(dim=0, keepdim=True)
