# MERIDIAN (`meridian-embed` v0.8.0)

**Multi-scale particle-mesh manifold embedding with zero dataset-specific tuning knobs.**

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)

https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

MERIDIAN embeds high-dimensional tabular, single-cell, genomic and metric-graph data into 2D, 3D or any d-dimensional map with one default call: `MERIDIAN().fit_transform(X)`.

It runs on GPU or on compiled multi-core CPU kernels, streams dense and sparse CSR data at megascale, and places new points with zero drift plus calibrated out-of-distribution (OOD) diagnostics.

- **#1 of 15 methods** on AnchorMap's 71-dataset benchmark suite (mean overall rank 3.881).
- **10M × 50 points in 10.69 s** on one 80 GB H100, at 6.47 GB peak VRAM.
- **Exact 0.0 drift** when new points are projected with `transform()`.

![MERIDIAN benchmark plate](docs/meridian-v070-benchmarks.png)

*Benchmark plate rendered on v0.7.0 (overall rank 4.001 at that release). The v0.8.0 numbers are in the tables below.*

## Install and quick start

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

## What's new in v0.8.0

- **Sparse CSR at any size:** 300,000 × 2,000 sparse data (30M nonzeros) now fits in 12.28 s at 3.88 GB peak VRAM instead of being refused.
- **Per-chart intrinsic dimension:** every 512-point chart sets its own kernel exponent and polish budget from its local geometry.
- **Self-stopping optimizer:** a dimensionless stopping rule, a 33% leaner mesoscale shell and a geodesic scaffold lift overall rank from 4.001 to 3.881 and cut median time from 1.03 s to 0.94 s.
- **Faster CPU:** chart polish runs at 5.36 ms per chart, with compiled CPU kernels for d ≥ 4.
- **Scale fixes:** unit-invariant precomputed distances, int64 GPU offsets, and atlas sizes past 1.5M rows.

Full release notes: [CHANGELOG.md](CHANGELOG.md).

## Benchmarks

**71-dataset suite, 15 methods, one H100** (N = 178 to 70,000; single default call `MERIDIAN(device="cuda", seed=0)`). Best value in bold.

| Method | Overall rank | Local rank | Global rank | LCMC@10 | Trust@10 | Global Spearman | DEMaP | Median time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN v0.8.0** | **3.881** | 4.197 | **3.461** | 0.4867 | **0.9576** | 0.7684 | **0.7365** | 0.94 s |
| MERIDIAN v0.7.0/0.7.1 | 4.001 | 4.356 | 3.528 | **0.4869** | 0.9574 | **0.7693** | 0.7358 | 1.03 s |
| AnchorMap v0.2.0 | 4.253 | 4.299 | 4.192 | 0.4830 | 0.9575 | 0.7691 | 0.7215 | **0.28 s** |
| NCVis+ | 5.279 | 6.132 | 4.141 | — | — | — | — | — |
| DREAMS | 5.758 | 4.873 | 6.937 | — | — | — | — | — |
| t-SNE | 6.331 | **3.437** | 10.191 | — | — | — | — | — |
| TorchDR UMAP | 7.570 | 6.498 | 9.000 | — | — | — | — | — |

Mean accuracy differences between v0.8.0 and v0.7.0 are small (≤ 0.004). The real gains are overall rank, a local rank now ahead of AnchorMap (4.197 vs 4.299), runtime, and the new production-scale paths.

<details><summary>All 13 metrics for the top three methods</summary>

| Method | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Spearman | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN v0.8.0 | 0.4867 | 0.4757 | **0.4776** | **0.9576** | **0.9614** | 0.7684 | **0.7365** | **0.8610** | 0.3387 | 0.1250 |
| MERIDIAN v0.7.0/0.7.1 | **0.4869** | 0.4752 | 0.4766 | 0.9574 | 0.9609 | **0.7693** | 0.7358 | 0.8601 | 0.3391 | 0.1208 |
| AnchorMap v0.2.0 | 0.4830 | **0.4765** | 0.4735 | 0.9575 | 0.9607 | 0.7691 | 0.7215 | 0.8449 | **0.3433** | **0.1289** |

Ranked per dataset, MERIDIAN v0.8.0 is #1 on LCMC@10, global Spearman, DEMaP and centroid Spearman.

</details>

- **Swiss roll (N = 20,000):** DEMaP 0.9942 and LCMC@10 0.8570, vs AnchorMap 0.389 / 0.787.
- **Heavy-tailed outliers:** all five sets that used to collapse now hold their global layout (global Spearman 0.6923 on emnist, 0.6209 cnae9, 0.8468 bioresponse, 0.8125 spambase, 0.9114 eeg).

**Production scale, 3D, real atlases and `transform()`** (one H100 80 GB or an 8-core CPU):

| Benchmark | Setting | Wall time | Peak memory | Quality |
|---|---|---:|---:|---|
| Sparse CSR 300k × 2,000 (30M nnz) | GPU, atlas 100k | 12.28 s | 3.88 GB VRAM / 6.07 GB RSS | Finite fit + `transform()` (previously refused) |
| Wide dense 50k × 10,000 (1.86 GB) | GPU direct | 8.01 s | 7.94 GB VRAM | Chunked float64 stats into one float32 tensor |
| Megascale 1M × 50 (20 blobs) | GPU, atlas 200k | 3.98 s | 6.47 GB VRAM | GSp 0.7232, R15 0.0575 |
| Megascale 10M × 50 (20 blobs) | GPU, atlas 200k | 10.69 s | 6.47 GB VRAM | GSp 0.7195, R15 0.0087 |
| Heart 60k atlas trade-off | Direct / 20k / 6k | 1.27 / 1.31 / 1.04 s | — | GSp 0.798 / 0.792 / 0.770; R15 0.341 / 0.295 / 0.256 |
| Mammoth 3D | GPU / 8 CPU cores | 1.13 s / 15.26 s | — | R15 0.856 / 0.858; GSp 0.997 on both |
| 5 real scRNA-seq atlases | GPU, PBMC 3k to Heart 60k | 0.61–1.31 s | — | R15 / GSp: PBMC 0.198 / 0.824, Pancreas 0.387 / 0.915, Hydra 0.407 / 0.928, Immune 0.284 / 0.947, Heart 0.339 / 0.797 |
| 3 blind held-out sets | Mixed 2D+15D / heavy-t / breast | 1.05 / 0.87 / 0.63 s | — | GSp 0.978 / 0.847 / 0.896 |
| OOD `transform()`, MNIST 70k | 5k queries | 0.021 s | — | Exact 0.0 drift, OOD AUROC 0.9016 |

A 120M × 50 run is projected from memory arithmetic at ~28 GB host RAM and <10 GB VRAM; it has not been run end to end.

![MERIDIAN gallery against UMAP and PaCMAP](docs/meridian-fig1-gallery.png)

*Gallery rendered on v0.6.0: the same six datasets embedded by UMAP, PaCMAP and MERIDIAN.*

## Limitations

- **Slower than AnchorMap on small data:** median warm GPU time is 0.94 s vs 0.28 s on datasets of ≤ 70k points.
- **CPU fits are slower than v0.6.0:** 4.74–15.26 s on the 13 core datasets, vs 1.7–5.6 s for v0.6.0.
- **Cluster scores trail slightly:** K-means ARI 0.3387 and silhouette 0.1250 vs AnchorMap's 0.3433 / 0.1289; CNAE-9 global Spearman is 0.621 vs 0.726.
- **Landmark atlas above 200,000 rows:** local R15 drops at smaller atlas fractions, and populations rarer than ~1e-5 need a larger `atlas_size`.
- **Novel connected queries** stay at their nearest local mode in `transform()`; use the `novelty` diagnostics or `partial_fit(freeze_reference=True)` to separate them.

<details><summary>Full trade-off details</summary>

- **GPU latency:** On the 13 core datasets (≤ 60k points), H100 times of 0.61–1.34 s beat v0.7.0 on 10 of 13 sets; cluster_tree (1.09 s vs 1.05 s), immune (1.21 s vs 1.18 s) and heart (1.31 s vs 1.27 s) are slightly slower. 10M × 50 takes 10.69 s on H100 vs 10.40 s for v0.7.0 (measured on H200).
- **8-core CPU:** faster than v0.7.0 on Pancreas (6.06 s vs 8.52 s) and Swiss roll (6.30 s vs 8.58 s), slightly slower on PBMC (4.74 s vs 4.16 s) and Mammoth 3D (15.26 s vs 15.12 s). On Pancreas 16k, single-seed CPU centroid Spearman (0.725, down from 0.769 in v0.7.0) trails GPU (0.846).
- **Clustering:** ARI and silhouette remain below v0.6.0's cluster-inflated `core=True` mode (0.388 / 0.162). CNAE-9 global Spearman fell from 0.630 in v0.7.0 to 0.621.
- **Atlas mode:** past `atlas_size` (default 200,000), only the atlas is jointly optimized; other rows are placed by frozen-atlas local mode and refined in 512-point charts. `atlas_size` is now supported past 1.5M.
- **`transform()`:** since v0.7.1, connected queries stay at their nearest local mode (`y_placed = y`) with no open-space displacement.
- **Backend parity:** the PyTorch reference, fused CUDA 2D/3D/nD (≤ 1e-3) and Numba CPU (≤ 5e-3) chart kernels match within these tolerances; they are not bit-identical across hardware.

</details>

<details><summary>Fixed internal constants</summary>

MERIDIAN has zero dataset-specific tuning knobs, not zero constants. Its fixed dimensionless structural and numerical constants are listed in [docs/design-constants.md](docs/design-constants.md).

</details>

## Citation

```bibtex
@software{tarashansky2026meridian,
  author  = {Tarashansky, Alexander},
  title   = {MERIDIAN: Multi-Scale Particle-Mesh Manifold Embedding},
  year    = {2026},
  version = {0.8.0},
  url     = {https://github.com/openevidence/meridian},
  license = {MIT}
}
```

See also [CITATION.cff](CITATION.cff).

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
