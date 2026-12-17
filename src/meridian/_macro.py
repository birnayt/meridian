"""Macro target distances and the scale they are read in.

The macro force compares distances between patch barycenters on the map with target
distances between patch centroids in the input:

1. Scale. Both sides are divided by their mass-weighted median over finite patch pairs,
   each pair weighted by the product of its patch masses.

2. Shape. In high dimensions distances concentrate around their median. A uniformly filled
   disc has an exact analytical law of pair distances, and a pair's mass-weighted rank
   assigns it a distance under that law. Blending the plain input distance (on surfaces)
   into the disc-law target (in high dimensions) restores contrast monotonically with zero
   empirical contrast exponent.

``exponent`` below one compresses the calibrated target sub-linearly.
"""
from __future__ import annotations
import numpy as np
import torch

_S = np.linspace(0.0, 2.0, 2049)
_CDF = (
    1.0
    + (2.0 / np.pi) * (_S * _S - 1.0) * np.arccos(np.clip(_S / 2.0, -1.0, 1.0))
    - (_S / np.pi) * (1.0 + _S * _S / 2.0) * np.sqrt(np.clip(1.0 - _S * _S / 4.0, 0.0, None))
)
_CDF[0], _CDF[-1] = 0.0, 1.0
_DISC_MEDIAN = float(np.interp(0.5, _CDF, _S))
_BALL_CDF_CACHE: dict[int, tuple[np.ndarray, float]] = {2: (_CDF, _DISC_MEDIAN)}


def _ball_cdf_table(dim: int) -> tuple[np.ndarray, float]:
    """Exact pairwise-distance CDF and median for two i.i.d. uniform points in the unit d-ball."""
    d = max(2, int(dim))
    cached = _BALL_CDF_CACHE.get(d)
    if cached is not None:
        return cached
    if d == 3:
        cdf = _S ** 3 - (9.0 / 16.0) * (_S ** 4) + (1.0 / 32.0) * (_S ** 6)
    else:
        from scipy.special import betainc
        # Tu & Fischbach (2002): f_d(s) = d * s^(d-1) * I_{1 - s^2/4}((d+1)/2, 1/2) on [0, 2].
        # Compute in log-domain for s^(d-1) to avoid overflow at high d.
        x = np.clip(1.0 - 0.25 * _S * _S, 0.0, 1.0)
        ib = betainc(0.5 * (d + 1), 0.5, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_pdf = np.log(float(d)) + (d - 1) * np.log(np.maximum(_S, 1e-300)) + np.log(np.maximum(ib, 1e-300))
        log_pdf = np.where((_S > 0.0) & (ib > 0.0), log_pdf, -np.inf)
        m_log = float(np.max(log_pdf))
        pdf = np.exp(log_pdf - m_log) if np.isfinite(m_log) else np.ones_like(_S)
        cdf = np.zeros_like(_S)
        cdf[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(_S))
        cdf = cdf / max(float(cdf[-1]), 1e-300)
    cdf = np.clip(cdf, 0.0, 1.0)
    cdf[0], cdf[-1] = 0.0, 1.0
    med = float(np.interp(0.5, cdf, _S))
    _BALL_CDF_CACHE[d] = (cdf, med)
    return cdf, med

_TRIU_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def weighted_median(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Smallest value at which the cumulative weight reaches half the total."""
    order = torch.argsort(values)
    cum = torch.cumsum(weights[order].double(), 0)
    k = torch.searchsorted(cum, 0.5 * cum[-1]).clamp_max(len(order) - 1)
    return values[order[k]]


def pair_scale_tensor(dist: torch.Tensor, pair_weight: torch.Tensor, floor: float = 1e-9) -> torch.Tensor:
    """Weighted median of finite upper-triangle entries above ``floor`` (no device sync)."""
    m = dist.shape[0]
    if m < 2:
        return dist.new_ones(())
    key = (m, str(dist.device))
    iu = _TRIU_CACHE.get(key)
    if iu is None:
        idx = torch.triu_indices(m, m, 1, device=dist.device)
        iu = (idx[0], idx[1])
        _TRIU_CACHE[key] = iu
    d_flat = dist[iu[0], iu[1]]
    finite = torch.isfinite(d_flat) & (d_flat > floor)
    d_safe = torch.where(finite, d_flat, torch.zeros_like(d_flat))
    w_flat = pair_weight[iu[0], iu[1]] * finite.to(pair_weight.dtype)
    d_sorted, order = torch.sort(d_safe)
    cum = torch.cumsum(w_flat[order], 0)
    tot = cum[-1]
    k = torch.searchsorted(cum, 0.5 * tot).clamp_max(len(d_sorted) - 1)
    med = d_sorted[k]
    return torch.where(tot > 0.0, med, torch.ones_like(med))


def pair_scale(dist: torch.Tensor, pair_weight: torch.Tensor, floor: float = 1e-9) -> float:
    """Weighted median of finite entries of a distance matrix above ``floor``."""
    finite = torch.isfinite(dist) & (dist > floor)
    w = pair_weight * finite.to(pair_weight.dtype)
    if not bool((w > 0).any()):
        return 1.0
    d_safe = torch.where(finite, dist, torch.zeros_like(dist))
    return float(weighted_median(d_safe.reshape(-1), w.reshape(-1)))


def macro_target(
    D: torch.Tensor,
    mass: torch.Tensor,
    power: float = 1.0,
    blend: float = 1.0,
    exponent: float = 1.0,
    n_components: int = 2,
) -> torch.Tensor:
    """Target distances in units of their mass-weighted median over finite pairs.

    Disconnected (infinite) pairs remain 0 in the target and receive zero weight
    in the macro objective so inter-component distances are never fabricated.
    """
    M = D.shape[0]
    m = mass / mass.mean().clamp_min(1e-12)
    finite = torch.isfinite(D)
    W = (m[:, None] * m[None, :]) * finite.to(D.dtype)
    W = W - torch.diag(torch.diagonal(W))
    D_safe = torch.where(finite, D, torch.zeros_like(D))
    scale = max(pair_scale(D_safe, W), 1e-6)
    x = (D_safe / scale).fill_diagonal_(0.0)
    if blend <= 0.0 or M < 3:
        return x if exponent == 1.0 else (x ** exponent)
    iu = torch.triu_indices(M, M, 1, device=D.device)
    d_all = x[iu[0], iu[1]]
    w_all = W[iu[0], iu[1]].double()
    f_all = finite[iu[0], iu[1]]
    if not bool(f_all.any()):
        return x
    idx_f = torch.where(f_all)[0]
    d = d_all[idx_f]
    w = w_all[idx_f]
    order = torch.argsort(d, stable=True)
    ws = w[order]
    cum = torch.cumsum(ws, 0)
    rank = ((cum - 0.5 * ws) / cum[-1].clamp_min(1e-300)).cpu().numpy()
    cdf_d, med_d = _ball_cdf_table(n_components)
    law = torch.as_tensor(np.interp(rank, cdf_d, _S) / max(med_d, 1e-12), device=D.device, dtype=D.dtype)
    disc = torch.zeros_like(x)
    pos = idx_f[order]
    disc[iu[0][pos], iu[1][pos]] = law
    disc = disc + disc.T
    out = disc if exponent == 1.0 else (disc ** exponent)
    x_exp = x if exponent == 1.0 else (x ** exponent)
    return ((1.0 - blend) * x_exp + blend * out) * finite.to(D.dtype)
