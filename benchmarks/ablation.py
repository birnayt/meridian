"""One-component-off ablation of the default MERIDIAN configuration.

    python benchmarks/ablation.py mnist_70k_pca50.npz swiss_roll_15k.npz --out ablation.json

Each .npz holds ``X`` (n, d) and integer labels ``y`` (n,); a continuous
``t`` (n,) is used, when present, to score how well a rolled sheet is laid flat.
Every row of the table is one fresh fit of ``MERIDIAN(seed=...)`` with a single
component switched off and everything else at its default. Metrics are those of
``benchmarks/metrics.py`` plus ``pieces``: the mean number of separate 2-D
pieces (each holding at least 2 % of the class) that a class is drawn in.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import evaluate_embedding  # noqa: E402

from meridian import MERIDIAN  # noqa: E402

VARIANTS = {
    "default": {},
    "no landmark coupling": {"gamma_macro": 0.0},
    "with 1/r near-field core": {"core": True},
    "no intrinsic (geodesic) landmark distances": {"use_geodesic": False},
}
COLUMNS = ["trust15", "knn15_recall", "knn15_purity", "global_spearman", "centroid_spearman",
           "silhouette_2d", "pieces", "sheet_spearman"]


def pieces_per_class(Y: np.ndarray, y: np.ndarray) -> float:
    """Mean number of connected 2-D pieces per class.

    Two points of a class are linked when closer than four times the map's
    median 15th-neighbor distance; pieces smaller than 2 % of the class are
    ignored, so stray points do not count.
    """
    radius = 4.0 * float(np.median(cKDTree(Y).query(Y, k=16)[0][:, -1]))
    counts = []
    for label in np.unique(y):
        rows = np.flatnonzero(y == label)
        pairs = cKDTree(Y[rows]).query_pairs(radius, output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(rows),) * 2)
        sizes = np.bincount(connected_components(graph, directed=False)[1])
        counts.append(int((sizes >= 0.02 * len(rows)).sum()))
    return float(np.mean(counts))


def sheet_spearman(Y: np.ndarray, t: np.ndarray) -> float:
    """|Spearman| between a sheet's own coordinate and the map's first principal axis."""
    centered = Y - Y.mean(0)
    axis = np.linalg.svd(centered, full_matrices=False)[2][0]
    return abs(float(spearmanr(t, centered @ axis).statistic))


def score(X, Y, y, t, device):
    row = evaluate_embedding(X, Y, y, device=device)
    if y is not None and len(np.unique(y)) <= 200:
        row["pieces"] = pieces_per_class(Y, y)
    if t is not None:
        row["sheet_spearman"] = sheet_spearman(Y, t)
    return {k: float(v) for k, v in row.items()}


def run(paths, seed, device, out):
    import torch

    metric_device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {}
    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            X = np.asarray(data["X"], dtype=np.float32)
            y = np.unique(np.asarray(data["y"]), return_inverse=True)[1].astype(np.int32) if "y" in data.files else None
            t = np.asarray(data["t"], dtype=np.float64) if "t" in data.files else None
        table = {}
        for name, change in VARIANTS.items():
            Y = MERIDIAN(seed=seed, device=device, **change).fit_transform(X)
            table[name] = score(X, Y, y, t, metric_device)
        results[path.name] = table
        shown = [c for c in COLUMNS if c in table["default"]]
        print(f"\n{path.name}  ({len(X):,} x {X.shape[1]})")
        print("  " + "variant".ljust(44) + "".join(c[:12].rjust(13) for c in shown))
        for name, row in table.items():
            cells = []
            for c in shown:
                change = row[c] - table["default"][c]
                cells.append((f"{row[c]:.3f}" if name == "default" else f"{change:+.3f}").rjust(13))
            print("  " + name.ljust(44) + "".join(cells))
        if out:
            Path(out).write_text(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default=None, help="write all rows to this JSON file")
    args = parser.parse_args()
    run(args.paths, args.seed, args.device, args.out)
