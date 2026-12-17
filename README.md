# MERIDIAN (`meridian-embed` v0.8.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds high-dimensional tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or arbitrary `d`-dimensional maps using one default call (`MERIDIAN().fit_transform(X)`) with zero per-dataset tuning knobs, streaming dense and sparse CSR megascale support (`10M × 50` verified on a single 80 GB H100 GPU; `120M × 50` projected from memory arithmetic at `~28 GB` host RAM and `<10 GB` VRAM, not run end-to-end), compiled multi-core CPU kernels (2D, 3D, and `d >= 4`), and zero-drift inductive `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Honest note on scope & constants:** MERIDIAN has **zero dataset-specific tuning knobs**, not zero constants. Fixed dimensionless structural and numerical constants are documented openly in [`docs/design-constants.md`](docs/design-constants.md). Above `atlas_size` (default `200,000`), MERIDIAN switches from full all-row optimization to a streaming landmark-atlas projection plus all-row 512-point local chart refinement.

---

## What Changed in `v0.8.0` (Universal Scale & Canonical Upgrade)

1. **Native Sparse CSR & Wide-Dense Scaling:** Removed the `N > atlas_size` sparse CSR refusal (`fit()` and `transform()` now stream sparse CSR chunks directly through atlas selection, projection, and local chart refinement — verified on `300,000 × 2,000` sparse CSR with `30M` nonzeros in `12.28 s`, `3.88 GB` peak VRAM, `6.07 GB` peak RSS). Replaced triple float64 host/GPU centering copies with bounded chunked normalization (`50,000 × 10,000` dense in `8.01 s`, `7.94 GB` peak VRAM) and `D`-aware batching in `refine()` and `transform()`.
2. **Per-Chart Local Intrinsic Dimension (`nu_c = 1 + w_iso,c`):** Every 512-point chart estimates its own local intrinsic dimension directly from its exact within-chart `k-NN` distances, driving both its kernel exponent `nu_c` and polish budget `round(8 + 12 * w_iso_c)` identically across direct fits and megascale fits.
3. **Dimensionless Self-Stopping, `4k` Hybrid Shell & Continuous Geodesic Scaffold:** Tightened the mesoscale shell from `6k` to `4k` (33% fewer edges), added dimensionless Phase-B convergence stopping (`rms(vel) / rms(Y) < 5e-4`), and added a continuous Procrustes-aligned SMACOF scaffold homotopy weighted by `alpha_geo` (identical to classical MDS at `alpha_geo = 0`). Overall 15-method rank on AnchorMap's 71-dataset suite improves from `4.001` (`v0.7.0`) to **`3.881` (#1)** with warm GPU median time dropping `1.03 s -> 0.94 s`.
4. **CPU Chart Speedup & Compiled `d >= 4` CPU Kernels:** Replaced a float64 `pow` bottleneck in `_r_pow_m1_cpu` with vectorized float32 `exp((nu - 1) * log(r))`, raised deterministic CPU chart batching from `4` to `16` charts/call (`40.0 ms` for 4 charts and `85.7 ms` for 16 charts = `5.36 ms/chart` at `nu = 1.0625`), and added a compiled Numba `d >= 4` CPU chart kernel.
5. **Precomputed Unit-Scale Invariance, `int64` Kernels & Full-Corpus Atlas Streaming:** Normalized precomputed graph distances by their median finite neighbor distance `d_scale` (`Spearman > 0.9999` across `1e-8..1e6` unit rescaling), excluded unreachable inter-component pairs from point-to-landmark target standardization, promoted CUDA kernel row/edge/landmark offsets to `int64`, removed the `1.5M` `atlas_size` crash (`_choose_atlas_with_indices` verified selecting `1,600,000` atlas rows from `2M × 32` in `0.42 s`), unified `fit()` and joint `partial_fit()` onto one shared `_run_optimization` engine, and removed silent no-op constructor kwargs (`delta_res`, `alpha_dens`, `macro_loss`).

---

## Benchmark Summary (71-Dataset Suite, 15 Methods, 1× NVIDIA H100 80GB)

Evaluated across AnchorMap's exact 71-dataset benchmark suite (`N = 178` to `70,000`, single default call `MERIDIAN(device="cuda", seed=0)`):

| Method | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Spearman | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Median Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN v0.8.0** | **3.881 (#1)** | 4.197 | **3.461 (#1)** | **0.4867 (#1 rk)** | 0.4757 | **0.4776** | **0.9576** | **0.9614** | 0.7684 **(#1 rk)** | **0.7365 (#1 rk)** | **0.8610 (#1 rk)** | 0.3387 | 0.1250 | 0.94 s |
| MERIDIAN v0.7.0/0.7.1 | 4.001 | 4.356 | 3.528 | **0.4869** | 0.4752 | 0.4766 | 0.9574 | 0.9609 | **0.7693** | 0.7358 | 0.8601 | 0.3391 | 0.1208 | 1.03 s |
| AnchorMap v0.2.0 | 4.253 (#2) | 4.299 | 4.192 | 0.4830 | **0.4765** | 0.4735 | **0.9575** | 0.9607 | 0.7691 | 0.7215 | 0.8449 | **0.3433** | **0.1289** | **0.28 s** |
| NCVis+ | 5.279 (#3) | 6.132 | 4.141 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS | 5.758 (#4) | 4.873 | 6.937 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE | 6.331 (#5) | **3.437 (#1)** | 10.191 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP | 7.570 (#6) | 6.498 | 9.000 | — | — | — | — | — | — | — | — | — | — | — |

*(Note: Mean accuracy margins between `v0.8.0` and `v0.7.0` are small (`<= 0.004`); the substantive improvements in `v0.8.0` are 15-method overall rank (`4.001 -> 3.881`), local rank now ahead of AnchorMap (`4.197` vs `4.299`), suite runtime (`1.03 s -> 0.94 s`), and the new sparse/wide/CPU/precomputed production scale capabilities.)*

- **Swiss Roll (`N = 20,000`):** `DEMaP = 0.9942`, `LCMC@10 = 0.8570` (vs AnchorMap `0.389` / `0.787`).
- **Heavy-Tailed Outlier Stability (All 5 Previously Collapsed Sets):** `emnist` (`Sp = 0.6923`, `LCMC = 0.3387`, `rad = 37.2×`), `cnae9` (`Sp = 0.6209`, `LCMC = 0.3264`), `bioresponse` (`Sp = 0.8468`, `LCMC = 0.5343`), `spambase` (`Sp = 0.8125`, `LCMC = 0.5120`), `eeg` (`Sp = 0.9114`, `LCMC = 0.5432`).

### Production Scale, Native 3D, Real scRNA-seq Atlases, Blind Held-Out & Zero-Drift `transform()` (1× NVIDIA H100 80GB / 8-Core CPU)

| Benchmark | Setting | Wall Time | Peak VRAM / RSS | Key Quality Metrics |
|---|---|---:|---:|---|
| **Sparse CSR 300k × 2,000 (30M nnz)** | GPU (`atlas=100k`) | **12.28 s** | **3.88 GB VRAM / 6.07 GB RSS** | Finite fit + `transform()` (previously refused) |
| **Wide Dense 50k × 10,000 (1.86 GB)** | GPU direct | **8.01 s** | **7.94 GB VRAM** | Chunked float64 stats -> single float32 tensor |
| **Megascale 1M × 50 (20 blobs)** | GPU (`atlas=200k`) | **3.98 s** | **6.47 GB VRAM** | `GSp = 0.7232`, `R15 = 0.0575` |
| **Megascale 10M × 50 (20 blobs)** | GPU (`atlas=200k`) | **10.69 s** | **6.47 GB VRAM** | `GSp = 0.7195`, `R15 = 0.0087` |
| **Real Heart 60k Atlas Trade-off** | Direct / `20k` / `6k` | 1.27 / 1.31 / 1.04 s | — | `GSp = 0.798 / 0.792 / 0.770`, `R15 = 0.341 / 0.295 / 0.256` |
| **Mammoth 3D (`n_components=3`)** | GPU / 8-CPU | **1.13 s / 15.26 s** | — | GPU `R15 = 0.856, GSp = 0.997`; 8-CPU `R15 = 0.858, GSp = 0.997` |
| **5 Real scRNA-seq Atlases (GPU)** | PBMC 3k -> Heart 60k | **0.61–1.31 s** | — | PBMC `R15 0.198 / GSp 0.824`, Pancreas `0.387 / 0.915`, Hydra `0.407 / 0.928`, Immune `0.284 / 0.947`, Heart `0.339 / 0.797` |
| **Blind Held-Out 3 Sets (GPU)** | Mixed 2D+15D / Heavy-t / Breast | 1.05 / 0.87 / 0.63 s | — | `GSp = 0.978 / 0.847 / 0.896` |
| **OOD `transform()` (MNIST 70k)** | Zero-drift inductive (5k queries) | **0.021 s** | — | Exact `0.0` drift, OOD `AUROC = 0.9016` |

---

## Honest Trade-Offs & Limitations

- **Warm GPU latency on `<= 70k` datasets:** `MERIDIAN v0.8.0` runs at `0.94 s` median on H100 (improved from `1.03 s` in `v0.7.0`), still slower than AnchorMap v0.2.0 (`0.28 s`). On Core-13 (`<= 60k`), H100 times (`0.61–1.34 s`) are faster than `v0.7.0` on 10 of 13 sets (cluster_tree `1.09 s` vs `1.05 s`, immune `1.21 s` vs `1.18 s`, and heart `1.31 s` vs `1.27 s` are slightly slower), while `10M × 50` takes `10.69 s` on H100 vs `10.40 s` in `v0.7.0` (measured on H200).
- **8-core CPU fits vs `v0.6.0` and GPU:** Direct 8-core CPU fits (`4.74–15.26 s` on Core-13) are faster than `v0.7.0` on Pancreas (`6.06 s` vs `8.52 s`) and Swiss Roll (`6.30 s` vs `8.58 s`), slightly slower on PBMC (`4.74 s` vs `4.16 s`) and Mammoth 3D (`15.26 s` vs `15.12 s`), and remain slower than `v0.6.0` (`1.7–5.6 s`). On `Pancreas 16k`, single-seed 8-CPU centroid Spearman (`0.725`, down from `0.769` in `v0.7.0`) still trails GPU (`0.846`).
- **`K-means ARI`, `Silhouette`, and `CNAE-9`:** `ARI` (`0.3387`) and `Silhouette` (`0.1250`) sit near AnchorMap (`0.3433` / `0.1289`), still below `v0.6.0`'s cluster-inflated `core=True` (`0.388` / `0.162`). `CNAE-9` global Spearman is `0.621` (down from `0.630` in `v0.7.0`, below AnchorMap's `0.726`).
- **Landmark-atlas trade-off above `atlas_size`:** Past `atlas_size` (`200,000`), only the atlas is jointly optimized while remaining rows are placed by frozen-atlas local mode and refined in 512-point charts; local `R15` decreases at smaller atlas fractions (shown explicitly on Heart 60k above), and very rare populations below frequency `~1e-5` require raising `atlas_size` (now supported past `1.5M`).
- **Novel connected queries in `transform()`:** Since `v0.7.1`, connected queries stay at their nearest local mode (`y_placed = y`) with zero map-scale open-space ray displacement; separate novel populations using `novelty` / `in_dist_support` diagnostics or `partial_fit(freeze_reference=True)`.
- **Numeric parity across backends:** PyTorch reference, fused CUDA 2D/3D/nD (`<= 1e-3`), and Numba CPU (`<= 5e-3`) chart kernels are numerically matched within stated tolerances (not bit-identical across hardware).

---

## Quick Start

```bash
pip install meridian-embed
```

```python
from meridian import MERIDIAN

# Dense array, sparse CSR matrix (including N > atlas_size), or cosine/correlation/precomputed
model = MERIDIAN(metric="euclidean", n_components=2)
Y = model.fit_transform(X)

# Zero-drift inductive projection + calibrated OOD novelty diagnostics
res = model.transform_with_diagnostics(X_query, compute_ift=False)
Y_query, novelty = res["Y"], res["novelty"]

# Drop-in AnnData helper (zero hard scanpy/anndata dependency)
from meridian import embed_anndata
embed_anndata(adata, use_rep="X_pca", key_added="X_meridian")
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
