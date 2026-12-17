# Design Constants & Zero-Creep Architecture (v0.7.1)

`MERIDIAN()` requires **zero dataset-specific tuning knobs**: every benchmark number in
`README.md` comes from the same default call. Every conditional in `src/meridian/` is
either a legitimate hardware/memory scaling dispatch, an exact algebraic short-circuit,
a smooth continuous function of geometric invariants (`w_2d`, `alpha_pt`), a uniform
numerical domain rule applied across all datasets, or an explicit user option (`compression`).

## Unified Continuous Rules (Zero Bespoke Branches)

- **Developable-sheet macro metric (`geodesic.py`)**: One single pass on the symmetric
  mutual-kNN patch graph (`MIN_MUTUAL = 2`) computes four dimensionless RMS length ratios
  per connected component (`>= 6` patches, `>= 4`-neighbor coplanarity): global chart
  distortion `e_chart`, local edge distortion `e_edge`, out-of-2D-tangent-plane thickness
  `e_thick`, and extrinsic bending `e_bend`. The blend weight is one zero-constant equation:
  `alpha = sqrt(max(0, 1 - (e_chart + e_edge + e_thick) / e_bend))`, with an exact
  algebraic short-circuit when `e_thick >= e_bend` (since `e_chart, e_edge >= 0` identically).
- **Robust quantile particle-mesh FFT (`primitives.py`, `_nd.py`, `_opt_cuda.py`, `_cpu.py`)**:
  Across all datasets (`N >= 16`; exact `[min, max]` for `N < 16`), the 2D/3D particle-mesh
  FFT grid spans the robust bulk order-statistic domain `[q_0.001, q_0.999]` (computed via
  linear-interpolated `torch.kthvalue` / compiled CPU tail heaps, avoiding `torch.quantile`'s
  16.7M limit) with `14%` (2D) / `10%` (3D) margin. Rare out-of-box points are excluded from
  grid deposition and receive smooth `C⁰` far-field damping `(1 + d_out²)^(-3/2)`. Pure
  runtime scaling dispatches exact `O(N²)` CUDA GEMM for `N <= 3,072` (2D) / `2,048` (3D),
  coarser Phase-A grids (`128²` 2D / `32³` 3D), `G = 256` for `N <= 16,384` vs `512` above
  in 2D, and `G = 64` with near-field k-NN sub-voxel Cauchy P3M correction in 3D.
- **Multi-scale hybrid affinities & unified global correlation (`primitives.py`, `meridian.py`, `_incremental.py`)**:
  Local attraction uses a 50/50 blend of a Shannon-entropy Gaussian kernel (`perplexity = 2k`)
  over the `6k` shell and a sharp fuzzy exponential over the nearest `k` neighbors,
  symmetrized to `sum P_ij = 1`. Global geometry combines scale-balanced point-to-landmark
  Pearson correlation (`L = min(64, N)` landmarks) with mass-weighted patch-centroid
  correlation (`W_p = m_a m_b`), smoothly interpolating ambient vs geodesic targets via `alpha_pt`
  and metric vs rank contrast via `(1 - w_2d) * (1 - alpha_pt)`.
- **Continuous-$\nu$ local chart refinement (`_charts.py`, `_charts_cuda.py`, `_cpu.py`)**:
  Overlapping `512`-point Morton charts (bounded to `[q_0.002, q_0.998]`) run the continuous
  kernel family `q_nu(r) = 1 / (1 + r^nu)` with `nu = 1 + w_2d`, `t_floor = 0.35 * (1 - w_2d)`,
  `lr_base = 0.15 + 0.35 * w_2d`, `att_mult = 1 - 0.5 * w_2d`, and `round(8 + 12 * w_2d)` steps,
  numerically matched across PyTorch, fused CUDA (2D/3D/nD, `<= 1e-3`), and compiled Numba CPU (`<= 5e-3`).
- **Unified ray-free online placement & novelty (`ood.py`, `megascale.py`)**: One scale-invariant
  perplexity-calibrated Cauchy Weiszfeld mode solver and one reference-null rank novelty law run
  identically from `N = 4` to `100M+` with zero reference drift (`0.0`) and zero 1D shared-patch
  ray displacement on connected queries (open-space fallback applies only to strictly edgeless
  precomputed query rows).

## Principal Fixed Dimensionless Constants (v0.7.1)

Every principal fixed dimensionless constant in `MERIDIAN v0.7.1` is documented below (numerical underflow guards such as `1e-12` / `1e-30` live directly in source):

| Constant | Value | Role |
|---|---:|---|
| `n_neighbors` (`k`) | `15` | Local k-NN graph size |
| Multi-scale shell / perplexity / mix | `6k` (`90`) / `2k` (`30`) / `0.5` | Hybrid Shannon-Gaussian + sharp fuzzy affinity graph |
| Macro patch count (`M_macro`) / `k_soft` | `min(384, max(48, round(1.5 * sqrt(N))))` / `4` | Density-tempered macro patches & soft barycenter weights |
| Burer-Monteiro init / init jitter | `160` steps, `target_radius = 1.0`, `0.01 * init_scale` noise | Convex-hull soft-barycenter initial layout |
| `n_epochs` / `n_early` / `ramp_steps` | `700` / `50` (`round(0.2*n)` if `<250`) / `min(50, max(5, 0.15 * n_main))` | Phase-A early exaggeration + Phase-B optimization schedule |
| `early_exag` / Phase-A lr | `12.0` / `0.5 * lr` | Phase-A local attraction multiplier and step scale |
| Learning rate / Jacobs gains / momentum | `max(N/12, 1)` / `+0.2, *0.8` (min `0.01`) / `0.5 -> 0.8` at `n_early + 25` | Scale-invariant Student-t KL Jacobs momentum optimizer |
| Coercive pseudo-Huber tail (`c_tail`) | `0.010` | Phase-B long-range continuity tail on k-NN attraction |
| Landmarks (`L`) / `w_glob` / `w_patch` | `min(64, N)` / `4.8 * gamma_macro` / `1.5 * gamma_macro` | Scale-balanced landmark & mass-weighted patch-centroid coupling |
| Point/patch gradient smoothing | `0.5 / 0.5` | Soft barycenter coherence filter on landmark gradients |
| Distance smoothing (`R`, `A`) | `1e-6`, `1e-2` | Smooth non-singular derivatives in `sqrt(R + 1e-2)` |
| Compression coupling (`compression > 0`) | `6.0 * comp * gamma_macro` | Opt-in sub-linear radial compression via `macro_target` |
| Robust FFT box quantiles & margins | `[0.001, 0.999]`, `14%` (2D) / `10%` (3D) | Outlier-safe bulk particle-mesh domain (`N >= 16`) |
| Runtime FFT grids & refresh cadence | Phase A `128²`/`32³`; Phase B `256²` (`N<=16384`)/`512²`, `64³`; refresh every `8` epochs after `n_early + 60` | Pure runtime/VRAM scaling dispatch |
| Exact CUDA GEMM repulsion cutoffs | `N <= 3,072` (2D) / `2,048` (3D) | Exact `O(N²)` CUDA fast path below mesh threshold |
| Local charts (`width`, `steps`, `Morton q`) | `512`, `round(8 + 12 * w_2d)`, `[0.002, 0.998]` | Continuous-`nu = 1 + w_2d` overlapping Morton chart polish |
| Chart optimizer internals | `0.8/0.2` momentum, `0.95/0.05` RMS, `0.25` energy-dist weight; log-Newton `0.02` tol / `0.15` deriv floor / `±2.5` clamp | Internal chart bandwidth solver & RMS momentum step |
| Megascale polish default / `atlas_size` | `n_polish_epochs = 20` / `200,000` | Mega-scale streaming atlas size and chart polish steps |
| Joint `partial_fit` warm schedule | `max(40, min(160, n_epochs // 4))` steps, `mom = 0.5 -> 0.8` after `min(15, n_steps // 3)`, refresh every `8` after `20` | Warm-started Phase-B relaxation for `freeze_reference=False` |
| `n_probe` (CPU IVF) | `32` (`max(32, isqrt(M_ivf))` on CPU) | Inverted lists probed on CPU when `M_ivf > n_probe` |
