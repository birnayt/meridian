# Changelog

All notable changes to MERIDIAN (`meridian-embed`). Benchmarks for each release are in the [README](README.md).

## v0.9.0 (2026-12-17)

- 2.03x faster median GPU fit on the 71-dataset suite (`1.085 s -> 0.535 s`, faster on 64/71 datasets; `#1` overall rank `3.909`, local rank `4.232 -> 4.194`) via steady-state Phase-B CUDA graphs with thread-local per-device anchored memory pools (flat `1,178 MiB` reserved VRAM across repeated fits), fused `bary_reduce_cuda`, and cached 2D/3D kernel spectra.
- Added Chan/Welford bounded-chunk Euclidean stats, Hájek-normalized Horvitz–Thompson atlas weights, exact expected CIC diagonal self-energy subtraction (`-0.59%` weighted 2D error), dual `k x k` kernel-ridge MLS + Cauchy-IRLS OOD placement (`108x` smaller 1D jump, `38.5x` lower MAE), and exact disconnected-graph `B_mask` masking (`2.78 -> 6.19` separation).
- Added 24-step log-space bisection for dense hybrid affinity, `int64` indexing + `float64` variance in `lmc_stats`/`jacobs_step`, and `torch.cuda.device(dev)` multi-GPU guards.
- Kept default `sqrt(D) / log1p(sqrt(D/med))` macro patch target (reverted experimental uniform `d`-ball quantile target after 3D high-D blob collapse and disc compression).

## v0.8.0 — 2026-12-16

Universal scale and canonical upgrade.

### Scale

- **Native sparse CSR above `atlas_size`.** `fit()` and `transform()` stream sparse CSR chunks through atlas selection, projection and local chart refinement instead of refusing. Verified on 300,000 × 2,000 sparse CSR with 30M nonzeros: 12.28 s, 3.88 GB peak VRAM, 6.07 GB peak RSS.
- **Wide dense data.** Triple float64 host/GPU centering copies were replaced by bounded chunked normalization (50,000 × 10,000 dense in 8.01 s at 7.94 GB peak VRAM), with `D`-aware batching in `refine()` and `transform()`.
- **Full-corpus atlas streaming.** Removed the 1.5M `atlas_size` crash: `_choose_atlas_with_indices` selects 1,600,000 atlas rows from 2M × 32 in 0.42 s. CUDA kernel row, edge and landmark offsets are now `int64`.

### Method

- **Per-chart local intrinsic dimension.** Each 512-point chart estimates its own intrinsic dimension from its exact within-chart k-NN distances. This sets the kernel exponent `nu_c = 1 + w_iso_c` and the polish budget `round(8 + 12 * w_iso_c)`, identically for direct and megascale fits.
- **Dimensionless self-stopping.** Phase B stops when `rms(vel) / rms(Y) < 5e-4`.
- **Leaner mesoscale shell.** Tightened from 6k to 4k neighbors (33% fewer edges).
- **Continuous geodesic scaffold.** A Procrustes-aligned SMACOF homotopy weighted by `alpha_geo`, identical to classical MDS at `alpha_geo = 0`.
- **Unit-scale-invariant precomputed input.** Precomputed graph distances are normalized by their median finite neighbor distance `d_scale` (Spearman > 0.9999 across 1e-8 to 1e6 unit rescaling). Unreachable inter-component pairs are excluded from point-to-landmark target standardization.
- **One optimization engine.** `fit()` and joint `partial_fit()` share `_run_optimization`. Silent no-op constructor arguments (`delta_res`, `alpha_dens`, `macro_loss`) were removed.

### Speed

- **CPU charts.** A float64 `pow` bottleneck in `_r_pow_m1_cpu` became vectorized float32 `exp((nu - 1) * log(r))`, and deterministic CPU chart batching rose from 4 to 16 charts per call (40.0 ms for 4 charts and 85.7 ms for 16 charts, 5.36 ms per chart at `nu = 1.0625`).
- **Compiled `d >= 4` CPU kernel** (Numba).

### Results

- Overall 15-method rank on AnchorMap's 71-dataset suite improves from 4.001 (v0.7.0) to 3.881 (#1); warm GPU median time drops from 1.03 s to 0.94 s.

## v0.7.1

- Connected queries in `transform()` and megascale projection now stay at their nearest local mode with no shared-vector displacement, removing 1D smears on high-dimensional out-of-distribution clouds. OOD diagnostics are unchanged (MNIST OOD AUROC 0.9016, exact 0.0 reference drift).

## v0.7.0

- #1 overall of 15 methods on AnchorMap's 71-dataset suite (mean rank 4.001).
- Outlier FFT grid collapse fixed on all five heavy-tailed datasets.
- Native 3D (Mammoth) and exact 0.0-drift `transform()`.
