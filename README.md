# MERIDIAN — Multi-Scale Particle-Mesh Manifold Embedding

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)
[![PyPI version](https://img.shields.io/pypi/v/meridian-embed.svg)](https://pypi.org/project/meridian-embed/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://pypi.org/project/meridian-embed/)

**MERIDIAN** is a zero-tuning PyTorch + Numba manifold embedding library (no dataset-specific tuning knobs) built from one unified continuous formulation that balances **local neighborhood fidelity** with **long-range global geometry** in **2D, 3D, or arbitrary dimensions**, supports **Euclidean, cosine, correlation, precomputed sparse graphs, and `AnnData`**, runs in **~0.7–1.4 s on GPU (1k–70k in 2D and 3D)** with compiled multi-core CPU accuracy parity, provides **zero-drift online `transform()` and incremental `partial_fit()`**, and scales on a single GPU to **10M points in ~10.4 s (`6.37 GB` peak allocated VRAM)**.

https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

*MERIDIAN v0.4.0 — The Other Tusk (4:49 explainer; [full 1080p60 master MP4](https://github.com/openevidence/meridian/releases/download/v0.6.0/MERIDIAN_v040_explainer_1080p60.mp4)).*

```bash
pip install meridian-embed
```

## Benchmarks at a Glance (v0.7.0)

One single default `MERIDIAN()` with **zero dataset-specific tuning knobs** and **zero multi-tier heuristic rescue ladders**, evaluated on **AnchorMap's exact 71-public-dataset benchmark suite** (15-method leaderboard on NVIDIA H200), our **13-dataset zero-subsampling core + native 3D + 8-core CPU suite**, zero-drift `transform()`, and **10M-point single-GPU scaling**:

| Benchmark / Metric | MERIDIAN v0.7.0 | AnchorMap v0.2.0 | MERIDIAN v0.6.0 | Takeaway |
|---|---:|---:|---:|---|
| **71-Dataset Overall Rank** (15 methods, 1 = best) | **4.001 (#1)** | 4.222 (#2) | — | **#1 overall** (`-0.221` ranks ahead of #2) |
| **71-Dataset Global Rank** (Spearman · DEMaP · Centroid) | **3.528 (#1)** | 4.184 (#2) | — | **#1** on all three global metrics |
| **71-Dataset `LCMC@10`** (local neighbor overlap) | **0.4869 (#1)** | 0.4830 (#2) | 0.4615 | **#1 of 15 methods** (rank `2.408` vs `2.465`) |
| **71-Dataset `15-NN Recall` (`R15`)** | **0.4766** | 0.4735 | 0.4749 | Beats AnchorMap (`+0.0031`) and v0.6.0 |
| **71-Dataset `Global Spearman`** | **0.7693** (rank #1) | 0.7691 | 0.6577 | Tied on mean (`+0.112` over v0.6.0) · **#1 by rank** (`2.451` vs `3.070`) |
| **71-Dataset `DEMaP`** (geodesic corr.) | **0.7358 (#1)** | 0.7215 | 0.6962 | **`+0.014` over AnchorMap** · Swiss Roll `0.994` vs `0.389` |
| **71-Dataset `Centroid Spearman`** (55 labeled sets) | **0.8601 (#1)** | 0.8449 | 0.8305 | **`+0.015` over AnchorMap** · rank `4.964` vs `5.609` |
| **71-Dataset `K-means ARI` / `Silhouette`** | 0.3391 / 0.1208 | 0.3433 / 0.1289 | **0.3878 / 0.1618** | Trade-off: below v0.6.0 & slightly below AnchorMap |
| **5 Heavy-Tailed Outlier Sets** (mean Spearman) | **0.780** | 0.775 | 0.473 | **Zero FFT box collapse** (`+0.307` over v0.6.0) |
| **71-Dataset Warm GPU Median Time** (H200) | 1.03 s | **0.28 s** | 0.64 s | Trade-off: slower than v0.6.0 & AnchorMap on `<=70k` |
| **Native 3D Mammoth (`n_components=3`)** | **0.856** GPU · **0.855** 8-CPU | 0.771 GPU · 0.461 8-CPU | 0.855 GPU | **`+0.085–0.394` higher R15** · `GSp = 0.997` |
| **10M × 50 Single-GPU Scaling** (H200) | **10.40 s** (`6.37 GB` VRAM) | 155 s (`46.1 GB` alloc / `109.7 GB` res) | **7.6 s** (`6.6 GB`) | **15× faster, 7.2× less VRAM than AnchorMap** (fits 80 GB H100) |
| **Zero-Drift Online `transform()`** | **0.0 drift** (`0.11–0.12 s`) | Not supported (must refit) | **0.0 drift** | Inductive placement + OOD novelty (`0.902` MNIST AUROC) |

![MERIDIAN v0.7.0 comprehensive benchmarks across 71 datasets, 3D Mammoth, 5 scRNA-seq atlases, and 10M scaling](docs/meridian-v070-benchmarks.png)

![MERIDIAN v0.7.0 zero-subsampling 2D embedding showcase](docs/meridian-v070-embeddings.png)

## What Is New in v0.7.1

- **Ray-free `transform()` and megascale projection (`ood.py`, `megascale.py`):** Removed the map-scale 1D patch open-space displacement (`_shift_ref`) applied to connected queries during `place_queries_with_diagnostics()`, which smeared held-out biological species and rare megascale cells whose support spanned `(0, 1)` into straight-line 1D rays across crowded atlases. Connected queries now stay strictly on their scale-invariant Cauchy Weiszfeld local mode (`0.0` open-space ray displacement, `0.0` reference drift; fully novel connected queries sit at their nearest local neighborhood mode and are separated via the diagnostic scores rather than geometric displacement). `transform_with_diagnostics()` keeps bit-identical `novelty`, `in_dist_support`, `jacobian_norm`, and `crowding_anisotropy`, and preserves the same `distortion_kl` definition evaluated at the placed coordinates (while strictly edgeless precomputed query rows retain their open-space fallback).

## What Is New in v0.7.0

**v0.7.0** resolves the heavy-tailed FFT bounding-box collapse observed on z-scored datasets in `v0.6.0` and introduces a unified, scale-invariant multi-scale landmark and patch-centroid metric coupling while maintaining zero benchmark-sculpted branch creep:

1. **Outlier-Safe Robust Quantile Particle-Mesh FFT (`primitives.py`, `_nd.py`, `_opt_cuda.py`, `_cpu.py`):**
   - Defines the 2D/3D particle-mesh FFT grid over the robust bulk order-statistic domain `[q_0.001, q_0.999]` (computed via linear-interpolated `torch.kthvalue` / compiled CPU tail heaps, avoiding `torch.quantile`'s 16.7M-element limit on PyTorch 2.1, with exact `[min, max]` for `N < 16`) with `14%` (2D) / `10%` (3D) margin.
   - Rare tail points outside the bulk box are excluded from grid density deposition (preventing artificial boundary pileup and extreme-outlier grid crushing such as `7,271×` on EMNIST) and receive smooth `C⁰` far-field damping `(1 + d_out²)^(-3/2)`.
   - Uses pure Student-t Cauchy repulsion (`core=False`) by default with exact `O(N²)` CUDA GEMM for `N <= 3,072` (2D) / `2,048` (3D), runtime grid scaling (`256²` for `N <= 16,384`, `512²` above; `64³` with near-field k-NN sub-voxel Cauchy P3M correction in 3D), and exact Parseval partition sums.
2. **Multi-Scale Hybrid Local Affinities & Unified Gauss-Developable Global Correlation (`primitives.py`, `meridian.py`, `_opt_cuda.py`, `_cpu.py`, `_incremental.py`):**
   - Replaces single-scale 15-NN affinities with a 50/50 hybrid of a Shannon-entropy Gaussian kernel over the `6k` (`90-NN`) shell and a sharp fuzzy exponential over the nearest `k` (`15-NN`) neighbors, symmetrized to an exact joint probability matrix (`sum P_ij = 1`).
   - Couples exact Student-t KL with a single scale-balanced point-to-landmark Pearson correlation term (`L = min(64, N)` landmarks, fused CUDA & Numba kernels) plus mass-weighted patch-centroid correlation (`W_p = m_a m_b`), using MERIDIAN's zero-constant Gauss developability weight `alpha_pt` so flat coiled sheets unroll cleanly (`Swiss Roll DEMaP = 0.994`) while high-dimensional datasets preserve global metric geometry (`Global Spearman = 0.769`, `Centroid Spearman = 0.860`).
   - Uses convex-hull soft-barycenter initialization from the rank-`d` Burer-Monteiro scaffold (eliminating ill-conditioned linear extrapolation blowups on heavy-tailed features) and exact Jacobs adaptive-gain momentum (`lr = max(N / 12, 1)`, `0.5 * lr` in Phase A).
3. **Continuous-$\nu$ Local Chart Refinement & Algebraic Geodesic Short-Circuit (`_charts.py`, `_charts_cuda.py`, `_cpu.py`, `geodesic.py`):**
   - Local overlapping Morton charts (with robust `[q_0.002, q_0.998]` Z-order bounds) use the continuous kernel family `q_nu(r) = 1 / (1 + r^nu)` with `nu = 1 + w_2d` in `[1, 2]`: exact heavy-tailed Student-t KL (`nu = 1`) in high dimensions smoothly sharpening to the quartic non-crowding kernel (`nu = 2`) on isometric 2D/3D manifolds, numerically matched across PyTorch, fused CUDA 2D/3D/nD (`<= 1e-3`), and Numba CPU (`<= 5e-3`).
   - Adds an exact algebraic short-circuit in `geodesic.py` (`e_thick >= e_bend => alpha == 0` identically, skipping unnecessary SMACOF iterations on non-sheet high-dimensional datasets).
   - Includes PR #3 (`844cba0`) fixing CUDA `R0` indexing on datasets with duplicate/collapsed landmarks.

## Installation & Setup (CPU & GPU)

Requires Python `>= 3.10` (macOS, Linux, or Windows). `MERIDIAN(device="auto")` automatically uses CUDA if available and falls back cleanly to compiled multi-core CPU kernels in both 2D and 3D.

```bash
pip install meridian-embed              # CPU (macOS, Linux, Windows) & portable PyTorch GPU
pip install "meridian-embed[cuda]"      # adds optional fused CUDA NVRTC kernels on NVIDIA GPUs
```

## Quickstart

```python
import numpy as np
from meridian import MERIDIAN, embed_anndata

model = MERIDIAN(n_components=2, metric="cosine", device="auto", seed=42)
Y_train = model.fit_transform(X_train)

# Native 3D (or arbitrary d-D) embedding
Y_3d = MERIDIAN(n_components=3, device="auto", seed=42).fit_transform(X_train)

# Zero-drift online projection + built-in per-point diagnostics
out = model.transform_with_diagnostics(X_new)
Y_new, novelty, distortion = out["Y"], out["novelty"], out["distortion_kl"]

# Incremental living-atlas append (freeze_reference=True guarantees 0.0 reference drift)
model.partial_fit(X_batch2, freeze_reference=True)

# Drop-in AnnData / Scanpy helper
embed_anndata(adata, use_rep="X_pca", metric="cosine", key_added="X_meridian")

# Save and reload cleanly (portable across CPU and CUDA)
model.save("atlas.meridian")
loaded = MERIDIAN.load("atlas.meridian")
```

<a id="benchmarks"></a>

## Detailed Benchmarks (v0.7.0)

### Official 15-Method Leaderboard on AnchorMap's 71-Dataset Suite (Mean Rank, 1 = Best)

| Rank | Method | Overall Rank | Local Rank | Global Rank | `LCMC@10` Rank | `Spearman` Rank | `DEMaP` Rank | `Centroid` Rank |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **MERIDIAN v0.7.0** | **4.001** | 4.356 | **3.528** | **2.408** | **2.451** | **3.169** | **4.964** |
| 2 | AnchorMap v0.2.0 | 4.222 | 4.250 | 4.184 | 2.465 | 3.070 | 3.873 | 5.609 |
| 3 | NCVis+ | 5.267 | 6.111 | 4.141 | 5.690 | 2.634 | 4.197 | 5.591 |
| 4 | DREAMS | 5.738 | 4.835 | 6.943 | 3.866 | 7.056 | 8.408 | 5.364 |
| 5 | t-SNE | 6.324 | **3.433** | 10.179 | 2.486 | 10.704 | 9.986 | 9.845 |
| 6 | UMAP (TorchDR) | 7.558 | 6.477 | 9.000 | 6.803 | 10.254 | 8.028 | 8.718 |

### Zero-Subsampling Core 13 + Native 3D + 5 Real scRNA-seq Atlases (1× NVIDIA H200)

| Dataset (`N`, `d`) | `15-NN Recall` | `LCMC@10` | `Trust@15` | `Cont@10` | `Global r` | `Centroid r` | GPU Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Swiss Roll** (15k, 2D) | **0.876** | **0.860** | **1.000** | **1.000** | 0.382 (`DEMaP 0.994`) | — | 1.09 s |
| **S-Curve** (10k, 2D) | **0.787** | **0.755** | **1.000** | **1.000** | **0.911** | — | 1.05 s |
| **Mammoth** (10k, 2D) | **0.802** | **0.800** | **0.999** | **0.999** | **0.979** | **0.994** | 1.04 s |
| **Mammoth 3D** (10k, 3D) | **0.856** (`0.855` 8-CPU) | **0.845** | **1.000** | **1.000** | **0.997** | **0.997** | 1.21 s |
| **Cluster Tree** (30k, 2D) | 0.175 | 0.185 | **0.995** | **0.995** | **0.975** | **0.975** | 1.05 s |
| **Digits** (1.8k, 2D) | **0.588** | **0.580** | **0.987** | **0.984** | 0.636 | 0.764 | 0.79 s |
| **MNIST PCA-50** (70k, 2D) | **0.382** | **0.405** | **0.974** | **0.958** | **0.659** | **0.752** | 1.37 s |
| **Fashion-MNIST PCA-50** (70k, 2D) | **0.396** | **0.410** | **0.989** | **0.978** | **0.889** | **0.964** | 1.31 s |
| **PBMC 3k** (2.6k, scRNA-seq) | **0.196** | **0.201** | 0.892 | 0.922 | **0.823** | **0.917** | 0.71 s |
| **Human Pancreas** (16.4k, scRNA-seq) | **0.387** | **0.386** | **0.993** | **0.990** | **0.915** | **0.842** | 1.07 s |
| **Hydra Atlas** (22.7k, scRNA-seq) | **0.409** | **0.409** | **0.990** | **0.986** | **0.928** | **0.830** | 1.10 s |
| **Human Immune** (33.5k, scRNA-seq) | **0.284** | **0.288** | **0.990** | **0.989** | **0.946** | **0.902** | 1.18 s |
| **Human Heart** (60.7k, scRNA-seq) | **0.341** | **0.344** | **0.993** | **0.985** | **0.798** | **0.797** | 1.27 s |

- **8-core CPU accuracy parity (trade-off: `2.5×–4.1×` slower than `v0.6.0` due to 700 epochs + 90-NN shell):** `Mammoth 3D` **0.855** R15 (`15.1 s` vs `5.6 s` in v0.6.0), `Swiss Roll 15k` **0.875** R15 (`8.6 s` vs `2.1 s`), `Pancreas 16k` **0.379** R15 (`8.5 s` vs `2.3 s`), `PBMC 3k` **0.194** R15 (`4.2 s` vs `1.7 s`).
- **10M × 50 single-GPU scaling (1× NVIDIA H200):** **`10.40 s`** (`6.37 GB` peak allocated VRAM) vs `7.6 s` (`6.6 GB`) in `v0.6.0` and `155 s` (`46.1 GB` allocated / `109.7 GB` reserved) for AnchorMap v0.2.0.

## Honest Trade-offs & Known Limitations

- **Clustering compactness (`ARI` & `Silhouette`) vs `v0.6.0`:** Replacing `v0.6.0`'s `core=True` short-range repulsion and virial compression with exact Student-t KL + global landmark/patch correlation gains `+0.112` Global Spearman, `+0.040` DEMaP, `+0.030` Centroid Spearman, and `+0.025` LCMC@10 on the 71-dataset suite, at the cost of lower K-means ARI (`0.339` vs `0.388` in v0.6.0; AnchorMap `0.343`) and Silhouette (`0.121` vs `0.162` in v0.6.0; AnchorMap `0.129`).
- **Runtime vs `v0.6.0` and AnchorMap on `<= 70k` datasets:** Running `700` Jacobs epochs on a `90-NN` hybrid graph increases warm median GPU fit time on the 71-dataset suite from `0.64 s` (v0.6.0) to `1.03 s` (vs `0.28 s` for AnchorMap v0.2.0) and increases 8-core CPU fit times by `2.5×–4.1×` over v0.6.0 (`4.2–15.1 s` vs `1.7–5.6 s`), while maintaining `~15×` faster runtime and `7.2×` lower allocated VRAM than AnchorMap at 10M points (`10.4 s` / `6.37 GB` vs `155 s` / `46.1 GB`).
- **Extreme sparse-text outliers (`CNAE-9`):** Robust quantile FFT bounding lifted `CNAE-9` Global Spearman from `-0.075` (v0.6.0) to `0.630` (v0.7.0, with `LCMC = 0.321` ahead of AnchorMap's `0.291`), though AnchorMap remains higher on `CNAE-9` Global Spearman (`0.726`).
- **Single-pass developable unrolling:** Under the zero-ladder Gauss Theorema Egregium law, coiled sheets with heavy ambient noise or extreme aspect ratios can remain partially unrolled rather than risking false unrolling on non-sheets.
- **Design constants:** See [`docs/design-constants.md`](docs/design-constants.md) for the zero-creep architecture and fixed-constant inventory.

## Citation

```bibtex
@software{tarashansky2026meridian,
  author  = {Tarashansky, Alexander},
  title   = {{MERIDIAN}: Multi-Scale Particle-Mesh Manifold Embedding},
  year    = {2026},
  version = {0.7.1},
  url     = {https://github.com/openevidence/meridian}
}
```

## License

MIT License — see [LICENSE](LICENSE).
