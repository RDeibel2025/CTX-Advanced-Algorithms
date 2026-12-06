"""The three early-result figures, drawn from the benchmark CSVs (PNG, 150 dpi).

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import os

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from algorithms.lsh import collision_probability, threshold  # noqa: E402

DPI = 150
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 10})

STYLE = {
    "brute_force": dict(color="#555555", marker="s", linestyle="--", label="brute force (all pairs)"),
    "lsh_b32_r4": dict(color="#1f77b4", marker="o", linestyle="-", label="LSH b = 32, r = 4"),
    "lsh_b16_r8": dict(color="#d62728", marker="^", linestyle="-.", label="LSH b = 16, r = 8"),
}


def runtime_scaling(bench: pd.DataFrame, path: str) -> None:
    """Seconds against document count on log-log axes, one line per method."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, style in STYLE.items():
        g = bench[(bench.method == method)].dropna(subset=["seconds"]).sort_values("n_docs")
        g = g[g.n_docs.isin(bench[bench.method == "lsh_b32_r4"].n_docs)]
        if len(g):
            ax.plot(g.n_docs, g.seconds, markersize=7, linewidth=2, **style)
    ax.set_xscale("log")
    ax.set_yscale("log")
    sizes = sorted(bench[bench.method == "lsh_b32_r4"].n_docs.unique())
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{int(v):,}" for v in sizes])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Documents n (log scale)")
    ax.set_ylabel("Seconds, end to end (median of 3, log scale)")
    ax.set_title("Runtime against corpus size")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def candidates_vs_recall(bench: pd.DataFrame, path: str) -> None:
    """One point per banding at the largest brute-forced size: candidates verified against recall."""
    sweep = bench[bench.method.str.startswith("lsh_") & bench.recall.notna()]
    n = int(sweep.n_docs.max())
    g = sweep[sweep.n_docs == n].copy()
    g["bands"] = g.method.str.extract(r"_b(\d+)_").astype(int)
    g = g.sort_values("bands", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(g.candidates, g.recall, color="#1f77b4", marker="o", markersize=8, linewidth=1.5)
    offsets = {64: (6, 10, "left"), 32: (-10, 12, "right"), 16: (10, -40, "left"), 8: (12, -26, "left")}
    for _, row in g.iterrows():
        b, r = int(row.method.split("_")[1][1:]), int(row.method.split("_")[2][1:])
        dx, dy, ha = offsets.get(b, (8, 8, "left"))
        ax.annotate(f"b = {b}, r = {r}\nthreshold {threshold(b, r):.3f}", (row.candidates, row.recall),
                    textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=9,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="0.4", shrinkA=2, shrinkB=5))
    ax.set_xscale("log")
    ax.set_xlabel("Candidate pairs verified exactly (log scale)")
    ax.set_ylabel("Recall of pairs with J >= 0.7 (vs brute force)")
    ax.set_title(f"Verification work against recall ({n} documents)")
    ax.set_ylim(-0.05, 1.22)
    ax.grid(True, which="both", alpha=0.3)
    positive = g.candidates[g.candidates > 0]
    if len(positive):                                   # a setting with 0 candidates cannot sit on a log axis
        ax.set_xlim(positive.min() / 3, positive.max() * 6)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def s_curve(srows: pd.DataFrame, path: str) -> None:
    """Empirical collision rate against Jaccard, with the theoretical s-curves."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    s = np.linspace(0, 1, 401)
    for (bands, rows), color, marker in (((32, 4), "#1f77b4", "o"), ((16, 8), "#d62728", "^")):
        ax.plot(s, [collision_probability(v, bands, rows) for v in s], color=color, linewidth=1.5,
                label=f"formula 1 - (1 - s^{rows})^{bands}")
        g = srows[(srows.bands == bands) & (srows.rows == rows)]
        ax.plot(g.true_j, g.empirical_rate, color=color, marker=marker, linestyle="none", markersize=8,
                markerfacecolor="white", markeredgewidth=1.8, label=f"measured, b = {bands}, r = {rows}")
    ax.axvline(0.7, color="#777777", linestyle=":", linewidth=1.2, label="threshold t = 0.7")
    ax.set_xlabel("Jaccard similarity of the pair")
    ax.set_ylabel("Fraction of pairs that share a bucket")
    ax.set_title("LSH s-curve: 200 constructed pairs per point")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def draw_all(bench_csv: str, s_csv: str, out_dir: str) -> None:
    """Draw the three figures from the CSVs (so they can be redrawn without re-measuring)."""
    bench = pd.read_csv(bench_csv)
    runtime_scaling(bench, os.path.join(out_dir, "runtime_scaling.png"))
    candidates_vs_recall(bench, os.path.join(out_dir, "candidates_vs_recall.png"))
    s_curve(pd.read_csv(s_csv), os.path.join(out_dir, "s_curve.png"))
