# MERIDIAN (meridian-embed 0.9.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds high-dimensional tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or arbitrary d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`). It supports streaming dense and sparse CSR datasets, compiled multi-core CPU kernels, and zero-drift inductive `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants. Fixed dimensionless constants are listed in [`docs/design-constants.md`](docs/design-constants.md). Above `atlas_size` (default 200,000), it switches from all-row optimization to streaming landmark-atlas projection followed by all-row 512-point local chart refinement.

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*In panel D, the grey line is a pre-release build before anchoring the CUDA-graph memory pool, not 0.8.0 (whose reserved memory stays flat).*

---

## Highlights in 0.9.0

- **2.03× faster warm GPU runtime:** Capturing steady-state optimization steps in a CUDA graph with a thread-local anchored memory pool and caching kernel spectra cuts median runtime across 71 datasets from 1.085 s to 0.535 s on one NVIDIA H200 (faster on 64 of 71). Reserved memory stays flat at 1,178 MiB across six consecutive 30k fits (515 replays per fit).
- **Measure-preserving megascale atlas:** Streaming atlas selection computes exact full-corpus Chan/Welford mean and scale (Euclidean, in float64 sub-chunks up to 64 MB) and post-stratified Horvitz–Thompson weights in the existing pass. The atlas optimizes the weighted Student-t KL objective with inverse-mass Wasserstein-2 preconditioning on the local force.
- **First-order dual MLS projection:** Out-of-sample `transform()` and atlas placement use a weighted-KDE mode start, Cauchy-IRLS on raw perplexity weights, and dual k×k kernel-ridge Moving Least Squares with continuous OOD attenuation. On a 1D isometric line (k = 15), the midpoint jump drops from 0.687 to 0.006 (108×) and interior MAE drops from 0.184 to 0.005 (38.5×).
- **Disconnected-graph masking and CIC self-energy:** Unreachable pairs in disconnected precomputed graphs are excluded from landmark correlation moments, raising the two-component separation ratio from 2.78 to 6.19. Subtracting exact expected CIC diagonal self-energy lowers weighted 2D partition-sum error to −0.59% on 100:1 log-normal weights while preserving exact zero self-force.
- **Numerical precision and multi-GPU safety:** The dense hybrid-affinity branch now uses 24-step log-space bisection on shifted, span-normalized distances (max weight drift 1.7×10⁻¹⁰ across 10⁻⁶ to 10⁶ scaling), and local charts use 6-step log-space Newton.
  Remaining 32-bit kernel indices are 64-bit with float64 variance accumulation, non-default GPUs (`cuda:1`, `cuda:2`) are guarded cleanly, and opt-in compression uses exact unit d-ball quantile tables.

---

## 71-Dataset Benchmark (15 Methods, NVIDIA H200)

MERIDIAN 0.8.0 and 0.9.0 were evaluated side by side on one NVIDIA H200 GPU across AnchorMap's 71-dataset suite (N = 350 to 100,000, default call `MERIDIAN(device="cuda", seed=0)`). Centroid Spearman is averaged over the exact 55 non-null datasets in AnchorMap's published 15-method pool.

| Method | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Median Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN 0.9.0 | 3.909 (#1) | **4.194** | 3.529 (#1) | **0.4861** | 0.4751 | **0.4766** | **0.9576** | 0.9612 | 0.7689 | 0.7364 | 0.8577 | 0.3357 | 0.1233 | 0.535 s |
| MERIDIAN 0.8.0 | **3.880** | 4.232 | **3.410** | 0.4853 | 0.4744 | 0.4764 | 0.9575 | **0.9616** | 0.7689 | **0.7369** | **0.8642** | 0.3382 | 0.1243 | 1.085 s |
| AnchorMap 0.2.0 (pub.) | 4.256 (#2) | 4.313 | 4.180 | 0.4830 | **0.4765** | 0.4735 | 0.9575 | 0.9607 | **0.7691** | 0.7215 | 0.8449 | **0.3433** | **0.1289** | **0.282 s** |
| NCVis+ (pub.) | 5.276 (#3) | 6.132 | 4.135 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.754 (#4) | 4.863 | 6.941 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.332 (#5) | **3.447 (#1)** | 10.179 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.564 (#6) | 6.488 | 8.999 | — | — | — | — | — | — | — | — | — | — | — |

On the 71-dataset suite, 0.8.0 has slightly better overall (3.880 vs 3.909) and global (3.410 vs 3.529) mean rank—mainly centroid Spearman (0.8577 vs 0.8642; lower on 30 datasets, higher on 14)—while 0.9.0 has slightly better local rank (4.194 vs 4.232) and cuts median warm GPU time in half (1.085 s to 0.535 s; mean 1.200 s to 0.732 s).
Against the 15-method pool, 0.9.0 ranks first overall and leads AnchorMap 0.2.0 on 6 of 7 ranking metrics by mean rank (kNN@10 mean rank is slightly behind AnchorMap).

- **Swiss Roll (N = 20,000):** DEMaP 0.9938 and LCMC@10 0.8558 in 1.25 s (vs 1.51 s for 0.8.0; AnchorMap 0.389 / 0.787).
- **Heavy-tailed outlier sets (H200, 0.9.0 vs 0.8.0):** EMNIST (Sp 0.6956 vs 0.6959, LCMC 0.3379, 1.29 s vs 1.59 s), CNAE-9 (Sp 0.6495 vs 0.6316 on H200 and 0.6221 on H100; centroid Sp −0.163, ARI −0.116, R15 −0.007; 0.31 s vs 0.72 s), Bioresponse (Sp 0.8463 vs 0.8479, 0.42 s vs 0.99 s), Spambase (Sp 0.8110 vs 0.8107, 0.38 s vs 1.45 s), EEG (Sp 0.9104 vs 0.9102, 0.50 s vs 1.10 s).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

---

## Megascale, Projection, 3D, and OOD Benchmarks (NVIDIA H100)

*Note: the H100 wall times below for Heart 60k, imbalanced 20k, and Mammoth 3D were recorded on the pre-anchor build whose CUDA graph captured only on the first fit; accuracy numbers are same optimization math, only GPU memory pooling differs to the anchored release.*

| Benchmark | Setting | Wall Time | Peak VRAM | Key Metrics (0.9.0 vs 0.8.0) |
|---|---|---:|---:|---|
| 1D isometric line (k = 15) | `transform()` | — | — | Jump 0.006 vs 0.687; MAE 0.005 vs 0.184; boundary 0.080 vs 0.266 |
| Swiss Roll 15k (atlas 2k) | Pre / post polish | — | — | R15 0.636 / 0.833 (vs 0.572 / 0.812) |
| Real Heart 60k | Direct / 20k / 6k | 1.89 / 1.92 / 1.33 s (0.8.0: 1.73 / 1.64 / 1.47 s) | — | GSp 0.797 / 0.791 / 0.772; R15 0.341 / 0.300 / 0.260 (vs 0.340 / 0.295 / 0.256) |
| Imbalanced 20k × 32 (60:1) | Direct / 2k / 5k | — / 0.97 / 1.21 s | — | GSp 0.856 / 0.844 / 0.846 (0.8.0: 0.881 / 0.852 / 0.847); rare R15 0.849 / 0.889 (vs 0.869 / 0.864); overall R15 0.111 / 0.135 (vs 0.124 / 0.143) |
| Megascale 1M × 50 (20 blobs) | Atlas 200k | 4.73 s | 6.87 GB | GSp 0.7656, R15 0.0424, T15 0.9781, C15 0.9799 (0.8.0 pub.: 3.98 s, 6.47 GB, R15 0.0575) |
| Megascale 10M × 50 (20 blobs) | Atlas 200k | 13.58 s | 6.87 GB | GSp 0.7587, R15 0.0390, T15 0.9776, C15 0.9789 (0.8.0 pub.: 10.69 s, 6.47 GB, R15 0.0087) |
| Sparse CSR 300k × 2,000 | Atlas 100k, uniform noise | 58.23 s | 4.16 GB | Finite fit + `transform()` (0.8.0 pub.: 12.28 s, 3.88 GB) |
| Mammoth 3D (`n_components=3`) | GPU | 1.44 s (0.8.0: 1.99 s) | — | R15 0.857, GSp 0.997 |
| MNIST 70k OOD `transform()` | 5k queries (zero drift) | 0.023 s | — | Exact 0.0 drift, AUROC 0.8971, max novel radius 1.061× ref p99 |

---

## Honest Trade-Offs and Limitations

- **Wide and megascale projection overhead:** First-order dual k×k Moving Least Squares adds per-query neighbor gathers and solves during `project_atlas`. On H100, 10M × 50 takes 13.58 s (vs 10.69 s in 0.8.0), 1M × 50 takes 4.73 s (vs 3.98 s; R15 0.0424 vs 0.0575; peak VRAM 6.87 GB vs 6.47 GB), and uniform random sparse CSR 300k × 2,000 takes 58.23 s (vs 12.28 s; 4.16 GB VRAM).
- **Imbalanced 20k × 32 benchmark:** Atlas global Spearman is slightly lower than 0.8.0 (0.844 vs 0.852 at 2k; 0.846 vs 0.847 at 5k), and direct-fit global Spearman also fell (0.856 vs 0.881). At 5k, rare-niche R15 (0.889 vs 0.864) and area-per-cell CV (0.349 vs 0.365) improved; overall R15 is slightly lower (0.111 vs 0.124 at 2k; 0.135 vs 0.143 at 5k) and 2k area-per-cell CV is higher (0.481 vs 0.403).
- **Centroid Spearman dip on the 71-dataset suite:** Centroid Spearman dropped on 30 datasets vs rising on 14 (mean 0.8577 vs 0.8642), including drops on `llm_emotion` (−0.168), `cnae9` (−0.163), and `micromass` (lower on all metrics). K-means ARI (0.3357) and Silhouette (0.1233) remain near 0.8.0 (0.3382 / 0.1243) and AnchorMap (0.3433 / 0.1289).
- **Warm GPU latency vs AnchorMap:** Median time across the 71-dataset suite is 0.535 s on H200 (2.03× faster than 0.8.0), still slower than AnchorMap 0.2.0 (0.282 s) due to exact multi-scale k-NN and early refresh epochs.
- **Masked hybrid-affinity branch:** The 24-step log-space bisection covers the dense branch; the masked branch (for precomputed graphs with missing edges) still uses the 20-step linear bisection.
- **Novel connected queries:** Connected queries are placed by the weighted-KDE + dual MLS step (with OOD attenuation reverting far queries to their local mode, zero open-space ray displacement). Use `novelty` / `in_dist_support` diagnostics or `partial_fit(freeze_reference=True)` to separate novel populations.
- **Numeric parity:** PyTorch reference, fused CUDA, and Numba CPU kernels agree within stated tolerances rather than bit-for-bit across hardware; CUDA-graph replay matches eager execution on `har` (10k) with pairwise distance Spearman 0.9992.

<details>
<summary>Previous release notes (0.8.0) and ideas reverted in 0.9.0</summary>

### Ideas tested and reverted in 0.9.0
- **Pure patch-subspace global force (without point-to-landmark coupling):** Removing the point-to-landmark term caused heavy-tailed sparse datasets (such as CNAE-9) to lose global structure as outliers drifted under repulsion, so the point-to-landmark term was retained (with exact disconnected-graph masking).
- **Unit d-ball quantile law as default patch target:** Replacing the default `sqrt(D)` / `log1p(sqrt(D / med))` patch target with the unit d-ball quantile law triggered bimodal 3D recall collapse on high-dimensional blobs and circular disc compression on multi-cluster atlases. The default target remains unchanged; the generalized d-ball tables stay in `_macro.py` for opt-in `compression > 0`.
- **Deconvolved cubic SPME repulsion:** On heavily weighted 100:1 atlases, discrete deconvolution introduced a mass-squared self-force that degraded force accuracy. MERIDIAN keeps self-force-free CIC with cached kernel spectra and exact expected diagonal self-energy subtraction.

### 0.8.0 summary
- Native sparse CSR megascale streaming (`fit` and `transform`), chunked float64 normalization for wide dense matrices, and removal of the 1.5M `atlas_size` ceiling.
- Per-chart local intrinsic dimension, tightened 4k hybrid shell, dimensionless self-stopping, and continuous Procrustes-aligned SMACOF scaffold homotopy.
- Float32 CPU chart speedup, compiled `d >= 4` Numba chart kernel, precomputed unit-scale invariance, and unified optimization shared by `fit()` and joint `partial_fit()`.

</details>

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
