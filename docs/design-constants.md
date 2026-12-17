# Principal Fixed Dimensionless Constants (MERIDIAN v0.8.0)

MERIDIAN has **zero dataset-specific tuning knobs** (every dataset runs the same default call `MERIDIAN().fit_transform(X)`). Like every practical numerical algorithm, it retains a small set of fixed dimensionless structural and numerical constants. Below is an explicit audit of the principal fixed constants in `v0.8.0`.

## 1. Multi-Scale Local Affinities (`primitives.py`, `meridian.py`, `_metrics.py`)
- `k_local = 15` (`n_neighbors` default): standard local neighborhood scale.
- `k_shell = 4 * k_eff` (60 neighbors at default `k = 15`): mesoscale shell width for the Shannon-Gaussian perplexity branch (tightened from `6k` in `v0.7.x`, cutting graph edges and CPU attraction work by 33%).
- `perplexity = 2 * k_eff` (30 at default `k = 15`), `mix = 0.5`: 50/50 blend of Shannon-Gaussian shell affinities and sharp fuzzy local affinities.
- `calibrate_local_affinities` / `calibrate_hybrid_affinities`: scale-relative bisection bounds (`lo = 1e-12 * d_max`, `hi = 10 * d_max`, floor `1e-30`).
- `parse_precomputed_fit`: normalizes all finite precomputed distances by their median finite neighbor distance `d_scale` at parse time (applying the same `d_scale` in `parse_precomputed_query`), ensuring unit-scale invariance.
- `duplicate_cut = 2e-3 * r_k`, `d_hat` clamp `[1.0, 200.0]`: duplicate exclusion and upper bound inside the Levina-Bickel intrinsic-dimension estimator (global estimator uses the harmonic mean over non-degenerate rows; per-chart local estimator uses the median over within-chart rows).

## 2. Macro Patches, Developability & Initialization (`meridian.py`, `geodesic.py`, `primitives.py`, `_metrics.py`)
- `M_macro = min(384, max(48, round(1.5 * sqrt(N))))` (bounded by `max(8, N // 16)` when explicitly set, and `max(4, N // 2)`): density-tempered macro patch count, seeded uniformly from `X_t` across both CPU and GPU (`alpha_seed = 0.5`, `n_lloyd = 3`).
- `k_soft = 4`, kernel decay `-2.0`: soft barycentric membership of each point to its 4 nearest macro centroids.
- `MIN_MUTUAL = 2`, minimum component size `6` patches, minimum neighbor count `4` for local SVD thickness: minimal structural connectivity guards in `geodesic.py`.
- `init_radius = 1.0`, initialization jitter `0.01 * init_radius`: normalized mass-weighted classical MDS (`PCA`) scaffold. When `alpha_geo > 0` (`geodesic.py` has blended non-Euclidean geodesic distances into `D_macro`), `Z0` blends continuously via a Procrustes-aligned homotopy `Z0 = Z_pca + alpha_geo * (Z_smacof_aligned - Z_pca_c)` using up to 40 mass-weighted SMACOF steps (weight floor `0.1 / M`, convergence tol `1e-4`), reducing identically to `Z_pca` as `alpha_geo -> 0+`.

## 3. Unified Phase-A / Phase-B Optimizer (`meridian.py`, `_incremental.py`)
- `n_epochs = 700` maximum budget (`n_early = 50`, or `0.2 * n_epochs` for `n_epochs < 250`; `early_exag = 12.0`).
- `lr = max(N / 12, 1.0)` (Belkina et al. 2019), `0.5 * lr` during Phase A; Jacobs adaptive gains `+0.2` / `*0.8` (floor `0.01`, reset to `vel = 0, gains = 1` at the Phase-A -> Phase-B transition); momentum `0.5 -> 0.8` at `n_early + 25` (`min(15, n_steps // 3)` in warm-started joint `partial_fit`).
- **Dimensionless self-stopping (`self_stop_tol = 5e-4`):** Checked every 10 epochs after `n_early + max(100, ramp_steps + 50)` (`rms(vel) / max(rms(Y), 1e-6) < 5e-4` for 3 consecutive checks).
- `c_tail = 0.010`: coercive pseudo-Huber tail attraction weight in Phase B.
- `L = min(64, N)` global correlation landmarks; `w_glob = 4.8 * gamma_macro`, `w_patch = 1.5 * gamma_macro`; ramp `min(50, max(5, 0.15 * n_main))`; `0.5 / 0.5` point-to-patch gradient smoothing; distance smoothing `1e-6` / `1e-2`; opt-in compression coupling `6.0 * comp * gamma_macro`. Unreachable pairs in disconnected precomputed graphs are excluded from target standardization (set to standardized `0.0`).
- Warm-started joint `partial_fit` runs the exact same `_run_optimization` engine (`n_steps = clamp(n_epochs // 4, 40, 160)`, `warm_start=True`).

## 4. Particle-Mesh FFT & Hardware Scaling Controls (`primitives.py`, `_nd.py`, `megascale.py`)
- Robust quantile FFT box `[q_0.001, q_0.999]` (`N >= 16`; exact `min/max` for `N < 16`) via exact `torch.kthvalue` linear interpolation (`robust_quantile_bounds`), with `14%` (2D) / `10%` (3D) padding, smooth `C^0` `(1 + d_out^2)^(-3/2)` far-field decay, and box refresh every `8` epochs after `n_early + 60`.
- Exact CUDA `O(N^2)` repulsion for `N <= 3,072` (2D) / `2,048` (3D); constant-spacing mesh `G = 256` (`N <= 16,384`) / `512` (2D), `64^3` (3D, with near-field k-NN Cauchy P3M correction in Phase B), Phase-A `128^2` / `32^3`; `n_samples = 512` (`exact <= 1,024`) for `d > 3`.
- Megascale atlas (`N > atlas_size`, default `200,000`): bounded codebook fit (`cb_cap <= 200,000`, `n_cb = min(2048, isqrt(min(N, 1.5M)))`, `subsample_cap <= 65,536`), followed by full-corpus streaming assignment across all `N` rows (in-memory for `N <= 20M`, streaming top-`atlas_size` above `20M`), frozen-atlas `project_atlas`, and all-row Morton chart refinement.

## 5. Per-Chart Local Intrinsic-Dimension Refinement (`_charts.py`, `_charts_cuda.py`, `_cpu.py`)
- Chart width `512`, Morton quantile box `[q_0.002, q_0.998]`, 4 orientations (`0°, 45°, ±22.5°` in 2D; 3 axis rotations in 3D; deterministic QR orthogonal frames in `d > 3`), deterministic `16`-chart CPU batching (bounded dynamically by `D`).
- Each chart estimates its own local isometry weight `w_iso_c = min(1, (d / max(d, d_hat_c))^d)` from its exact within-chart `k-NN` distances (note: within-chart distances reflect local spatial neighborhoods and can read slightly lower dimension than the global graph estimator), driving `nu_c = 1 + w_iso_c`, `steps_c = round(8 + 12 * w_iso_c)`, `t_floor = 0.35 * (1 - w_iso_c)`, `lr_base = 0.15 + 0.35 * w_iso_c`, and `att_mult = 1 - 0.5 * w_iso_c` identically on direct fits and megascale fits.
- Chart optimizer internals: log-Newton bandwidth solver (6 iterations, tol `0.02`, deriv floor `0.15`, step clamp `±2.5`), energy-distance weight `0.25`, momentum `0.8/0.2`, RMS `0.95/0.05`, quadratic step decay `1 - (t / steps_c)^2`.

## 6. Online `transform()` & OOD Diagnostics (`ood.py`)
- Perplexity-calibrated local Cauchy Weiszfeld mode (`n_newton = 10`, IFT regularizer `0.15`), zero open-space ray displacement on connected queries (`y_placed = y`), lazy open-space fallback reserved strictly for edgeless `metric="precomputed"` query rows.
