#!/usr/bin/env python3
"""Draw the pipeline architecture diagram: ``docs/architecture.png`` (PNG, 150 dpi).

Run from ``FinalProject/``::

    python docs/make_architecture_diagram.py

Every box is labelled with the module file that implements it.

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
                ha="center", va="center", fontsize=7.8, color="#444444", style="italic")


def main() -> str:
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    w, h = 2.05, 1.05
    top, mid = 5.55, 3.45
    xs = [1.15, 3.55, 5.95, 8.35, 10.8]

    box(ax, xs[0], top, w, h, "TSV corpus", "doc_id <TAB> text", "data/*.tsv", IO)
    box(ax, xs[1], top, w, h, "Ingest + normalize", "load_tsv, lowercase,\n[a-z0-9] tokens", "ingest.py", CHEAP)
    box(ax, xs[2], top, w, h, "Shingling", "k = 5 word windows,\nblake2b 64-bit ints", "shingling.py", CHEAP)
    box(ax, xs[3], top, w, h, "MinHasher", "k = 128 universal hashes\n(a x + b) mod 2^61 - 1", "minhash.py", CHEAP)
    box(ax, xs[4], top, w, h, "LSHIndex", "b bands x r rows,\nbucket dicts per band", "lsh.py", CHEAP)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, (a + w / 2 + 0.02, top), (b - w / 2 - 0.02, top))
    ax.text((xs[2] + xs[3]) / 2, top + 0.68, "sets of 64-bit ints", fontsize=7.8, ha="center", style="italic",
            color="#444444")
    ax.text((xs[3] + xs[4]) / 2, top + 0.68, "signatures (8 bytes x k each)", fontsize=7.8, ha="center", style="italic",
            color="#444444")

    box(ax, xs[4], mid, w, h, "Candidate pairs", "pairs sharing a bucket\nin at least one band", "lsh.py", CHEAP)
    box(ax, xs[3], mid, w, h, "Exact verify", "Jaccard(A, B) >= t\non the shingle sets", "verify.py", EXACT)
    box(ax, xs[2], mid, w, h, "UnionFind", "path halving,\nunion by size", "clusters.py", EXACT)
    box(ax, xs[1], mid, w, h, "Duplicate clusters", "PipelineResult: pairs,\nclusters, stage times", "pipeline.py", IO)
    arrow(ax, (xs[4], top - h / 2 - 0.02), (xs[4], mid + h / 2 + 0.02))
    arrow(ax, (xs[4] - w / 2 - 0.02, mid), (xs[3] + w / 2 + 0.02, mid))
    arrow(ax, (xs[3] - w / 2 - 0.02, mid), (xs[2] + w / 2 + 0.02, mid))
    arrow(ax, (xs[2] - w / 2 - 0.02, mid), (xs[1] + w / 2 + 0.02, mid))
    arrow(ax, (xs[2] + 0.35, top - h / 2 - 0.02), (xs[3] - 0.45, mid + h / 2 + 0.02), "shingle sets",
          offset=(-0.55, 0.0), color="#2e7d32", ls="--")
    ax.text(xs[4] + 0.12, (top + mid) / 2, "candidates", fontsize=7.8, ha="left", style="italic", color="#444444")

    box(ax, xs[0], mid, w, h, "Brute force", "all n(n-1)/2 pairs,\nexact (ground truth)", "verify.py", SIDE)
    arrow(ax, (xs[2] - 0.6, top - h / 2 - 0.02), (xs[0] + w / 2 - 0.1, mid + h / 2 + 0.02), "shingle sets",
          offset=(0.15, 0.22), color="#888888", ls="--")

    bottom = 1.35
    box(ax, 5.55, bottom, 2.5, h, "Metrics", "precision, recall, F1,\nreduction ratio", "metrics.py", SIDE)
    arrow(ax, (xs[0], mid - h / 2 - 0.02), (5.55 - 1.25 - 0.02, bottom + 0.1), "true pairs", offset=(-0.35, -0.2))
    arrow(ax, (xs[3], mid - h / 2 - 0.02), (5.55 + 1.25 + 0.02, bottom + 0.1), "found pairs", offset=(0.45, 0.1))
    box(ax, 9.75, bottom, 2.9, h, "Logging, CLI, benchmark", "get_logger; generate / run /\nbench subcommands",
        "logging_setup.py, cli.py, bench.py", SIDE)
    box(ax, 1.4, bottom, 2.5, h, "Synthetic generator", "seeded corpus with planted\nvariants, writes data/*.tsv",
        "synthetic.py", SIDE)

    for color, label, x in ((CHEAP, "cheap, approximate stages", 6.6), (EXACT, "exact stages", 8.85),
                            (SIDE, "baseline, metrics, tooling", 10.55)):
        ax.add_patch(FancyBboxPatch((x - 0.18, 0.22), 0.3, 0.22, boxstyle="round,pad=0.01", facecolor=color,
                                    edgecolor="#333333", linewidth=0.8))
        ax.text(x + 0.2, 0.33, label, fontsize=8.4, va="center")
    ax.text(0.15, 0.33, "src/neardup/ modules in blue monospace", fontsize=8.4, va="center", color="#14507d")
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    plt.close(fig)
    return OUT


if __name__ == "__main__":
    print("wrote", main())
