#!/usr/bin/env python3
"""Draw the pipeline architecture diagram: ``docs/architecture.png`` (PNG, 150 dpi).

Run from ``FinalProject/``::

    python docs/make_architecture_diagram.py

Every box is labelled with the module file that implements it (Week 15 package layout:
``src/algorithms``, ``src/data_structures``, ``src/utils``). The Week 14 diagram is kept as
``docs/architecture_week14.png``.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "architecture.png")

CHEAP = "#dbe9f6"      # cheap, approximate stages
EXACT = "#dff0d8"      # exact stages
IO = "#f3f3f3"         # input and output
SIDE = "#fcefd9"       # baseline, metrics, tooling


def box(ax, x, y, w, h, title, detail, module, color):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor="#333333", linewidth=1.2))
    ax.text(x, y + h * 0.22, title, ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.text(x, y - h * 0.05, detail, ha="center", va="center", fontsize=9.6)
    ax.text(x, y - h * 0.31, module, ha="center", va="center", fontsize=9.2, family="monospace", color="#14507d")


def arrow(ax, start, end, text=None, rad=0.0, offset=(0, 0.12), style="-|>", color="#333333", ls="-"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=14, linewidth=1.4, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((start[0] + end[0]) / 2 + offset[0], (start[1] + end[1]) / 2 + offset[1], text,
                ha="center", va="center", fontsize=9.4, color="#444444", style="italic")


def main() -> str:
    fig, ax = plt.subplots(figsize=(12, 7.7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.7)
    ax.axis("off")
    w, h = 2.2, 1.12
    row1, row2, row3, row4 = 6.85, 4.75, 2.75, 1.05
    xs1 = [1.2, 3.6, 6.0, 8.4, 10.8]
    box(ax, xs1[0], row1, w, h, "Config + CLI", "default.yaml: paths, seed,\nk, b, r, t, trials", "main.py, config.py", IO)
    box(ax, xs1[1], row1, w, h, "Datasets", "synthetic | TSV |\n20 Newsgroups (cached)", "datasets.py", IO)
    box(ax, xs1[2], row1, w, h, "Ingest + normalize", "lowercase,\n[a-z0-9] tokens", "ingest.py", IO)
    box(ax, xs1[3], row1, w, h, "Bloom filter (optional)", "exact duplicates skip later\nstages, digest-confirmed",
        "bloom_filter.py", EXACT)
    box(ax, xs1[4], row1, w, h, "Shingling", "word k = 5 (or char k)\nblake2b 64-bit ints", "shingling.py", IO)
    for a, b in zip(xs1, xs1[1:]):
        arrow(ax, (a + w / 2 + 0.02, row1), (b - w / 2 - 0.02, row1))

    xs2 = [1.6, 4.55, 7.45, 10.4]
    bus = row2 + h / 2 + 0.42
    ax.plot([xs1[4], xs1[4]], [row1 - h / 2 - 0.02, bus], color="#333333", linewidth=1.4)
    ax.plot([xs2[0], xs1[4]], [bus, bus], color="#333333", linewidth=1.4)
    ax.text(xs1[4] - 0.1, bus + 0.17, "shingle sets  (method = lsh | simhash | prefix | brute)", ha="right",
            fontsize=9.4, style="italic", color="#444444")
    for x in xs2:
        arrow(ax, (x, bus), (x, row2 + h / 2 + 0.02))
    w2 = 2.6
    box(ax, xs2[0], row2, w2, h, "MinHash + LSH", "128 hashes, b bands x r rows;\nbucket cap max_bucket",
        "minhash.py, lsh.py", CHEAP)
    ax.text(xs2[0], row2 - h / 2 - 0.13, "bucket_table.py", ha="center", fontsize=9.2, family="monospace",
            color="#14507d")
    box(ax, xs2[1], row2, w2, h, "SimHash", "64-bit fingerprints; k + 1\npigeonhole block tables",
        "simhash.py", CHEAP)
    box(ax, xs2[2], row2, w2, h, "Prefix filter", "rarest-first prefixes +\nlength filter (exact)",
        "prefix_filter.py", EXACT)
    box(ax, xs2[3], row2, w2, h, "Brute force", "all n(n-1)/2 pairs\n(small n only)", "verify.py", SIDE)

    xs3 = [4.55, 7.45, 10.4]
    for x in xs2:
        arrow(ax, (x, row2 - h / 2 - (0.3 if x == xs2[0] else 0.02)), (xs3[0] + (x - xs3[0]) * 0.12,
              row3 + h / 2 + 0.02), rad=0.0)
    ax.text(2.6, (row2 + row3) / 2 - 0.05, "candidate pairs", fontsize=9.4, style="italic", color="#444444")
    box(ax, xs3[0], row3, w2, h, "Exact verify", "Jaccard(A, B) >= t\non the shingle sets", "verify.py", EXACT)
    box(ax, xs3[1], row3, w2, h, "Union-find", "path halving,\nunion by size", "union_find.py", EXACT)
    box(ax, xs3[2], row3, w2, h, "PipelineResult", "pairs, clusters,\nstage times, stats", "pipeline.py", IO)
    arrow(ax, (xs3[0] + w2 / 2 + 0.02, row3), (xs3[1] - w2 / 2 - 0.02, row3))
    arrow(ax, (xs3[1] + w2 / 2 + 0.02, row3), (xs3[2] - w2 / 2 - 0.02, row3))

    xs4 = [1.6, 4.55, 7.45, 10.4]
    box(ax, xs4[0], row4, w2, h, "Synthetic generator", "seeded corpus with\nplanted variants", "synthetic.py", SIDE)
    box(ax, xs4[1], row4, w2, h, "Experiments E1-E6", "trials, caps, ground truth\nfrom the prefix filter",
        "experiments.py", SIDE)
    box(ax, xs4[2], row4, w2, h, "Metrics + memory", "recall, precision;\ntracemalloc peaks",
        "metrics.py, memory.py", SIDE)
    box(ax, xs4[3], row4, w2, h, "Report", "charts, tables,\nresults/summary.md", "report.py, plotting.py", SIDE)
    arrow(ax, (xs3[2], row3 - h / 2 - 0.02), (xs4[3] - 0.5, row4 + h / 2 + 0.02), color="#888888", ls="--")
    arrow(ax, (xs4[1] + w2 / 2 + 0.02, row4), (xs4[2] - w2 / 2 - 0.02, row4))
    arrow(ax, (xs4[2] + w2 / 2 + 0.02, row4), (xs4[3] - w2 / 2 - 0.02, row4))
    arrow(ax, (xs4[0] + w2 / 2 + 0.02, row4), (xs4[1] - w2 / 2 - 0.02, row4))

    for color, label, x in ((CHEAP, "cheap, approximate", 4.2), (EXACT, "exact", 6.75),
                            (SIDE, "baselines and tooling", 8.0), (IO, "input and output", 10.25)):
        ax.add_patch(FancyBboxPatch((x - 0.18, 0.12), 0.3, 0.2, boxstyle="round,pad=0.01", facecolor=color,
                                    edgecolor="#333333", linewidth=0.8))
        ax.text(x + 0.2, 0.22, label, fontsize=9.4, va="center")
    ax.text(0.15, 0.22, "src/algorithms, src/data_structures, src/utils", fontsize=9.4, va="center",
            color="#14507d", family="monospace")
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    plt.close(fig)
    return OUT


if __name__ == "__main__":
    print("wrote", main())
