"""All-row, fine-resolution graph optimization in overlapping map charts.

A chart's local kernel is the continuous family q_nu(r) = 1 / (1 + r^nu) with
r = ||z_i - z_j||^2 / h^2 and nu = 1 + w_iso in [1, 2]: heavy-tailed Student-t
(nu = 1) in high dimensions where crowding is active, smoothly sharpening to the
quartic neighborhood kernel (nu = 2) on isometric low-dimensional manifolds.
"""
from __future__ import annotations

import math
import numpy as np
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


def _graph(x, k, w_iso: float = 0.0):
    """Exact k-NN within each chart; weights smoothly blend sharp fuzzy (high-D) to Cauchy (isometric)."""
    x = x - x.mean(1, keepdim=True)
    norms = x.square().sum(-1)
    dots = torch.bmm(x, x.transpose(1, 2))
    d2, idx = squared_topk(dots, norms, norms, k, diagonal=True)
    d2 = d2.clamp_min_(0)
    w_c = max(0.0, min(1.0, float(w_iso)))
    d = d2.sqrt()
    d_shift = d - d[:, :, :1]
    w_soft = torch.softmax(-d_shift / d_shift.mean(2, keepdim=True).clamp_min(1e-9), 2)
    if w_c >= 0.9999:
        return idx, w_soft
    target_s = math.log2(max(k, 2))
    lo = torch.full((d.shape[0], d.shape[1], 1), 1e-6, device=d.device, dtype=torch.float32)
    hi = d_shift[:, :, -1:].clamp_min(1e-3) * 8.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        val = torch.exp(-d_shift / mid).sum(dim=2, keepdim=True)
        lo = torch.where(val < target_s, mid, lo)
        hi = torch.where(val >= target_s, mid, hi)
    w_raw = torch.exp(-d_shift / (0.5 * (lo + hi)).clamp_min(1e-6))
    w_fuzzy = w_raw / w_raw.sum(dim=2, keepdim=True).clamp_min(1e-12)
    return idx, (1.0 - w_c) * w_fuzzy + w_c * w_soft


def _squared_distance(u, v):
    return (u[:, :, None, :] - v[:, None, :, :]).square().sum(-1)


def _field(weights, q, sources):
    return q * weights.sum(2, keepdim=True) - torch.bmm(weights, sources)


def _optimize(y, idx, weights, steps, w_iso: float = 0.0):
    """Portable reference of the fused continuous-nu accelerator in _charts_cuda."""
    groups, size, k = idx.shape
    out_dim = y.shape[-1]
    w_iso_c = max(0.0, min(1.0, float(w_iso)))
    nu = 1.0 + w_iso_c
    t_floor = 0.35 * (1.0 - w_iso_c)
    lr_base = 0.15 + 0.35 * w_iso_c
    att_mult = 1.0 - 0.5 * w_iso_c
    d2 = _squared_distance(y, y)
    log_h2 = torch.log(
        (y.square().sum(2).mean(1) * ((k / size) ** (2.0 / float(out_dim)))).clamp_min(1e-12)
    )[:, None, None]
    log_k = math.log(float(k))
    for t in range(6):
        inv_h2 = torch.exp(-log_h2)
        r = d2 * inv_h2
        r_nu = r if nu == 1.0 else (r * r if nu == 2.0 else r.clamp_min(1e-12).pow(nu))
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
    ids = idx + torch.arange(groups, device=y.device)[:, None, None] * size
    m = v = 0.0
    for t in range(steps):
        delta = z[:, :, None] - z.reshape(-1, out_dim)[ids]
        r_e = delta.square().sum(-1)
        rp_e = torch.ones_like(r_e) if nu == 1.0 else (r_e if nu == 2.0 else r_e.clamp_min(1e-12).pow(nu - 1.0))
        q_e = 1.0 / (1.0 + r_e * rp_e)
        edge = (att_mult * weights * rp_e * q_e)[..., None] * delta
        graph = edge.sum(2)
        graph.view(-1, out_dim).index_add_(0, ids.flatten(), -edge.view(-1, out_dim))

        r, s = _squared_distance(z, z), _squared_distance(z, z0)
        rp = torch.ones_like(r) if nu == 1.0 else (r if nu == 2.0 else r.clamp_min(1e-12).pow(nu - 1.0))
        q_mat = 1.0 / (1.0 + r * rp)
        q_mat.diagonal(dim1=1, dim2=2).zero_()
        z_mean = (q_mat.sum(dim=(1, 2), keepdim=True) / float(size)).clamp_min(1e-6)
        denom = (1.0 - w_iso_c) * z_mean + w_iso_c * count
        rep = _field(rp * q_mat * q_mat, z, z) * ((2.0 - w_iso_c) / denom)
        ed = (_field(0.25 / (1.0 + r), z, z) - _field(0.25 / (1.0 + s), z, z0)) / count
        force = graph - rep - ed + tether * (z - z0)
        m = 0.8 * m + 0.2 * force
        v = 0.95 * v + 0.05 * force.square().sum(-1, keepdim=True)
        z = z - lr_base * (1.0 - (t / steps) ** 2) * m / (v.sqrt() + 1e-6)
    return z * h


def _solve(x, y, k, steps, w_iso: float = 0.0):
    idx, weights = _graph(x, k, w_iso=w_iso)
    center = y.mean(1, keepdim=True)
    z = (y - center).contiguous()
    if y.is_cuda and torch.version.cuda and z.size(1) == _WIDTH:
        if z.size(2) == 2:
            from ._charts_cuda import optimize_cuda
            if optimize_cuda(z, idx, weights, steps, w_iso=w_iso):
                return z + center
        elif z.size(2) == 3:
            from ._charts_cuda import optimize_cuda_3d
            if optimize_cuda_3d(z, idx, weights, steps, w_iso=w_iso):
                return z + center
        elif 4 <= z.size(2) <= 32:
            from ._charts_cuda import optimize_cuda_nd
            if optimize_cuda_nd(z, idx, weights, steps, w_iso=w_iso):
                return z + center
    if not y.is_cuda and z.size(2) in (2, 3) and z.dtype == torch.float32:
        from ._cpu import optimize_cpu_charts
        return optimize_cpu_charts(z, idx, weights, steps, w_iso=w_iso) + center
    return _optimize(z, idx, weights, steps, w_iso=w_iso) + center


def refine(x, y, k, steps, device, mean, scale, metric="euclidean", w_iso: float = 0.0):
    """Solve overlapping charts at four angles, reading each feature block once."""
    size = min(_WIDTH, len(x))
    k = min(k, size - 1)
    n = len(x)
    host_y = torch.from_numpy(y)
    keys = _morton(host_y.to(device))
    order = keys.argsort(stable=True).cpu()
    del keys
    out = torch.empty_like(host_y)
    host_x = torch.from_numpy(x) if min(x.strides) >= 0 and x.flags.writeable else None
    shift = torch.as_tensor(mean, device=device, dtype=torch.float64) if mean is not None else None
    out_dim = host_y.shape[1]
    if out_dim == 2:
        c, s = np.cos(np.pi / 8), np.sin(np.pi / 8)
        rotations = torch.tensor([[[1., 1.], [-1., 1.]],
                                  [[c, s], [-s, c]],
                                  [[c, -s], [s, c]]], device=device, dtype=host_y.dtype)
    else:
        a = np.cos(np.pi / 4)
        rz = np.array([[a, -a, 0.0], [a, a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, a, -a], [0.0, a, a]], dtype=np.float32)
        ry = np.array([[a, 0.0, a], [0.0, 1.0, 0.0], [-a, 0.0, a]], dtype=np.float32)
        if out_dim == 3:
            rotations = torch.as_tensor(np.stack([rz, rx, ry], axis=0), device=device, dtype=host_y.dtype)
        else:
            rng_q = np.random.default_rng(out_dim)
            mats = [np.linalg.qr(rng_q.normal(size=(out_dim, out_dim)))[0].astype(np.float32) for _ in range(3)]
            rotations = torch.as_tensor(np.stack(mats, axis=0), device=device, dtype=host_y.dtype)
    limit = ((128 if out_dim <= 3 else (64 if out_dim <= 32 else 16)) if device.type == "cuda" else 4) * size
    full = n // size * size
    for start in range(0, full, limit):
        ids = order[start:min(start + limit, full)]
        feats = host_x.index_select(0, ids) if host_x is not None else torch.from_numpy(x[ids.numpy()])
        coords = host_y.index_select(0, ids)
        refined = _refine_group(feats, coords, shift, scale, k, steps, size, rotations, device, metric, w_iso=w_iso)
        out.index_copy_(0, ids, refined)
    if full < n:
        ids = order[-size:]
        feats = torch.from_numpy(x[ids.numpy()])
        tail = _refine_group(feats, host_y[ids], shift, scale, k, steps, size, rotations, device, metric, w_iso=w_iso)
        out[order[full:]] = tail[full - n:]
    return out.numpy()


def _refine_group(x, y, shift, scale, k, steps, size, rotations, device, metric="euclidean", w_iso: float = 0.0):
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
    steps: int,
    *,
    chart_width: int | None = None,
    w_iso: float = 0.0,
) -> torch.Tensor:
    """Zero-copy on-device overlapping Morton local chart refinement for already-normalized X_t and Y_t."""
    n = len(u)
    width = _WIDTH if chart_width is None else int(chart_width)
    size = min(width, n)
    k = min(k, size - 1)
    if size < 4 or steps <= 0:
        return v
    dev = v.device
    out_dim = v.shape[1]
    if out_dim == 2:
        c, s = np.cos(np.pi / 8), np.sin(np.pi / 8)
        rotations = torch.tensor(
            [[[1.0, 1.0], [-1.0, 1.0]], [[c, s], [-s, c]], [[c, -s], [s, c]]],
            device=dev, dtype=v.dtype,
        )
    elif out_dim == 3:
        a = np.cos(np.pi / 4)
        rz = np.array([[a, -a, 0.0], [a, a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, a, -a], [0.0, a, a]], dtype=np.float32)
        ry = np.array([[a, 0.0, a], [0.0, 1.0, 0.0], [-a, 0.0, a]], dtype=np.float32)
        rotations = torch.as_tensor(np.stack([rz, rx, ry], axis=0), device=dev, dtype=v.dtype)
    else:
        rng_q = np.random.default_rng(out_dim)
        mats = [np.linalg.qr(rng_q.normal(size=(out_dim, out_dim)))[0].astype(np.float32) for _ in range(3)]
        rotations = torch.as_tensor(np.stack(mats, axis=0), device=dev, dtype=v.dtype)

    has_cuda_kernel = False
    if dev.type == "cuda" and out_dim <= 32:
        try:
            from cuda.bindings import driver as _drv  # noqa: F401
            has_cuda_kernel = True
        except ImportError:
            has_cuda_kernel = False
    if dev.type == "cuda":
        if has_cuda_kernel:
            max_groups = 128 if out_dim <= 3 else 32
        else:
            max_groups = max(1, min(16, int(24 // max(1, out_dim))))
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
            upd = _solve(u[ids].view(-1, size, u.shape[1]), out[ids].view(-1, size, out_dim), k, steps, w_iso=w_iso)
            out[ids] = upd.view(-1, out_dim)
        if full < n:
            ids = order[-size:]
            tail = _solve(u[ids].view(1, size, u.shape[1]), out[ids].view(1, size, out_dim), k, steps, w_iso=w_iso).view(size, out_dim)
            out[order[full:]] = tail[full - n:]
    return out - out.mean(dim=0, keepdim=True)
