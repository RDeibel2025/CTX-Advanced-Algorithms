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
plt.rcParams.update(
    {"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 10}
)

STYLE = {
    "brute_force": dict(
        color="#555555", marker="s", linestyle="--", label="brute force (all pairs)"
    ),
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
    offsets = {
        64: (6, 10, "left"),
        32: (-10, 12, "right"),
        16: (10, -40, "left"),
        8: (12, -26, "left"),
    }
    for _, row in g.iterrows():
        b, r = int(row.method.split("_")[1][1:]), int(row.method.split("_")[2][1:])
        dx, dy, ha = offsets.get(b, (8, 8, "left"))
        ax.annotate(
            f"b = {b}, r = {r}\nthreshold {threshold(b, r):.3f}",
            (row.candidates, row.recall),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=9,
            arrowprops=dict(arrowstyle="-", lw=0.6, color="0.4", shrinkA=2, shrinkB=5),
        )
    ax.set_xscale("log")
    ax.set_xlabel("Candidate pairs verified exactly (log scale)")
    ax.set_ylabel("Recall of pairs with J >= 0.7 (vs brute force)")
    ax.set_title(f"Verification work against recall ({n} documents)")
    ax.set_ylim(-0.05, 1.22)
    ax.grid(True, which="both", alpha=0.3)
    positive = g.candidates[g.candidates > 0]
    if len(positive):  # a setting with 0 candidates cannot sit on a log axis
        ax.set_xlim(positive.min() / 3, positive.max() * 6)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def s_curve(srows: pd.DataFrame, path: str) -> None:
    """Empirical collision rate against Jaccard, with the theoretical s-curves."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    s = np.linspace(0, 1, 401)
    for (bands, rows), color, marker in (((32, 4), "#1f77b4", "o"), ((16, 8), "#d62728", "^")):
        ax.plot(
            s,
            [collision_probability(v, bands, rows) for v in s],
            color=color,
            linewidth=1.5,
            label=f"formula 1 - (1 - s^{rows})^{bands}",
        )
        g = srows[(srows.bands == bands) & (srows.rows == rows)]
        ax.plot(
            g.true_j,
            g.empirical_rate,
            color=color,
            marker=marker,
            linestyle="none",
            markersize=8,
            markerfacecolor="white",
            markeredgewidth=1.8,
            label=f"measured, b = {bands}, r = {rows}",
        )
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


# --------------------------------------------------------------------------------------------------
# Experiment charts (E1-E8), drawn from results/processed/*.csv by ``python src/main.py report``.
# --------------------------------------------------------------------------------------------------

METHOD_STYLE = {
    "brute": dict(color="#555555", marker="s", linestyle="--", label="brute force"),
    "prefix": dict(color="#2ca02c", marker="D", linestyle="-", label="prefix filter (exact)"),
    "lsh": dict(color="#1f77b4", marker="o", linestyle="-", label="MinHash-LSH (32, 4)"),
    "simhash": dict(color="#ff7f0e", marker="^", linestyle="-", label="SimHash (k = 3 bits)"),
}
STAGE_COLORS = {
    "prefilter_s": "#8c564b",
    "shingle_s": "#9e9e9e",
    "sign_s": "#1f77b4",
    "index_s": "#ff7f0e",
    "verify_s": "#2ca02c",
    "cluster_s": "#9467bd",
}
STAGE_LABELS = {
    "prefilter_s": "Bloom stage",
    "shingle_s": "shingle",
    "sign_s": "sign",
    "index_s": "index / candidates",
    "verify_s": "verify",
    "cluster_s": "cluster",
}
VARIANT_LABELS = {
    "lsh": "MinHash-LSH",
    "simhash_k3": "SimHash k = 3",
    "simhash_k6": "SimHash k = 6",
}


#: Extra folder that receives a PNG copy and a vector PDF of every chart (``results/plots``); set by
#: :func:`utils.report.build_report`, ``None`` to write the PNG only.
PLOTS_DIR = None


def _save(fig: "plt.Figure", path: str) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    if PLOTS_DIR:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        stem = os.path.splitext(os.path.basename(path))[0]
        fig.savefig(os.path.join(PLOTS_DIR, stem + ".png"), dpi=DPI)
        fig.savefig(os.path.join(PLOTS_DIR, stem + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)
    return path


def _log_n_axis(ax: "plt.Axes", sizes) -> None:
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{int(v):,}" for v in sizes], rotation=0)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def e1_runtime(e1: pd.DataFrame, slopes: pd.DataFrame, caps: pd.DataFrame, path: str) -> str:
    """E1: median seconds against n on log-log axes (bars: min and max of the trials), slopes in the legend."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for method, style in METHOD_STYLE.items():
        g = e1[e1.method == method].sort_values("n")
        if g.empty:
            continue
        slope = slopes.loc[slopes.method == method, "slope"]
        label = style["label"] + (
            f", slope {slope.iloc[0]:.2f}" if len(slope) and pd.notna(slope.iloc[0]) else ""
        )
        yerr = [g.seconds_median - g.seconds_min, g.seconds_max - g.seconds_median]
        ax.errorbar(
            g.n,
            g.seconds_median,
            yerr=yerr,
            markersize=6,
            linewidth=1.8,
            capsize=3,
            **{**style, "label": label},
        )
    cap = caps[(caps.experiment == "E1") & (caps.kind != "none")] if len(caps) else caps
    for _, row in cap.iterrows():
        ax.annotate(
            f"{row.setting} capped at n = {int(row.n):,}\n({row.kind} {row.seconds:.0f} s > {row.cap_seconds:.0f} s)",
            xy=(0.98, 0.04),
            xycoords="axes fraction",
            ha="right",
            va="bottom",
            fontsize=8.5,
            color="#555555",
        )
    _log_n_axis(ax, sorted(e1.n.unique()))
    ax.set_yscale("log")
    ax.set_xlabel("Documents n (log scale)")
    ax.set_ylabel("Seconds, end to end (median of 3, log scale)")
    ax.set_title("E1: runtime against corpus size (synthetic corpus)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    return _save(fig, path)


def e1_throughput(e1: pd.DataFrame, path: str) -> str:
    """E1: documents per second (n / median seconds) against n."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for method, style in METHOD_STYLE.items():
        g = e1[e1.method == method].sort_values("n")
        if not g.empty:
            ax.plot(g.n, g.n / g.seconds_median, markersize=6, linewidth=1.8, **style)
    _log_n_axis(ax, sorted(e1.n.unique()))
    ax.set_yscale("log")
    ax.set_xlabel("Documents n (log scale)")
    ax.set_ylabel("Throughput, documents per second (log scale)")
    ax.set_title("E1: throughput against corpus size")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    return _save(fig, path)


def e1_stages(e1: pd.DataFrame, path: str) -> str:
    """E1: where the time goes at the largest size every non-brute method ran (stacked median seconds)."""
    n = int(e1[e1.method != "brute"].n.max())
    g = e1[(e1.n == n)].set_index("method")
    methods = [m for m in ("prefix", "lsh", "simhash") if m in g.index]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    left = np.zeros(len(methods))
    for col, color in STAGE_COLORS.items():
        if f"{col}_median" not in g.columns:
            continue
        values = np.array([g.loc[m, f"{col}_median"] for m in methods])
        ax.barh(
            [METHOD_STYLE[m]["label"] for m in methods],
            values,
            left=left,
            color=color,
            label=STAGE_LABELS[col],
        )
        left += values
    for i, total in enumerate(left):
        ax.text(total, i, f" {total:.1f} s", va="center", fontsize=9)
    ax.set_xlim(0, left.max() * 1.15)
    ax.set_xlabel("Seconds (median of 3 trials for each stage; totals are their sum)")
    ax.set_title(f"E1: time per stage at n = {n:,}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5, ncol=5, frameon=False)
    ax.grid(True, axis="x", alpha=0.3)
    return _save(fig, path)


def e2_candidates_recall(e2: pd.DataFrame, path: str) -> str:
    """E2 (the organizing-idea chart): candidate pairs verified against recall, one point per banding."""
    g = e2.sort_values("bands", ascending=False)
    n = int(g.n.iloc[0])
    true_pairs = int(g.true_pairs.iloc[0])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(g.candidates, g.recall, color="#1f77b4", marker="o", markersize=8, linewidth=1.5)
    offsets = {64: (10, -30, "left"), 32: (-14, 6, "right"), 16: (10, -30, "left")}
    for _, row in g.iterrows():
        dx, dy, ha = offsets.get(int(row.bands), (8, 8, "left"))
        ax.annotate(
            f"b = {int(row.bands)}, r = {int(row.rows)}\nthreshold {row.threshold_estimate:.2f}",
            (row.candidates, row.recall),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=8.5,
        )
    ax.axvline(
        true_pairs,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.4,
        label=f"true pairs ({true_pairs:,}): the least work for recall 1.0",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Candidate pairs verified exactly (log scale)")
    ax.set_ylabel("Recall of pairs with J >= 0.7")
    ax.set_title(f"E2: verification work against recall ({n:,} documents)")
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlim(max(1, g.candidates.min() / 3), g.candidates.max() * 4)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    return _save(fig, path)


def e2_s_curves(curve: pd.DataFrame, min_pairs: int, path: str) -> str:
    """E2: measured share of pairs that became candidates per Jaccard bin, against 1 - (1 - s^r)^b."""
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    s = np.linspace(0, 1, 401)
    for (key, g), color in zip(curve.groupby(["bands", "rows"], sort=False), colors):
        b, r = key
        ax.plot(
            s,
            [collision_probability(v, int(b), int(r)) for v in s],
            color=color,
            linewidth=1.3,
            alpha=0.8,
        )
        g = g[g.pairs_in_bin >= min_pairs]
        x = g.mean_j if "mean_j" in g else (g.j_low + g.j_high) / 2
        ax.plot(
            x,
            g.empirical,
            color=color,
            marker="o",
            linestyle="none",
            markersize=6,
            markerfacecolor="white",
            markeredgewidth=1.6,
            label=f"b = {int(b)}, r = {int(r)}",
        )
    ax.axvline(0.7, color="#777777", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Jaccard similarity (mean of the pairs in each 0.05-wide bin)")
    ax.set_ylabel("Share of pairs that became candidates")
    ax.set_title(
        f"E2: measured share (points, bins with >= {min_pairs} pairs) vs 1 - (1 - s^r)^b (lines)",
        fontsize=11,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, title="banding")
    return _save(fig, path)


def e3_shingles(e3: pd.DataFrame, path: str) -> str:
    """E3: exact pairs and LSH pairs found per shingle setting, with LSH recall, one panel per size."""
    sizes = sorted(e3.n.unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes) + 0.6, 4.4), squeeze=False)
    for ax, n in zip(axes[0], sizes):
        g = e3[e3.n == n].sort_values(["mode", "k"], ascending=[False, True])
        labels = [f"{m} k = {int(k)}" for m, k in zip(g["mode"], g.k)]
        x = np.arange(len(g))
        ax.bar(
            x - 0.2, g.true_pairs, width=0.4, color="#2ca02c", label="exact pairs (prefix filter)"
        )
        ax.bar(x + 0.2, g.pairs, width=0.4, color="#1f77b4", label="found by MinHash-LSH")
        for xi, (p, rec) in enumerate(zip(g.pairs, g.recall)):
            ax.text(
                xi + 0.2,
                p,
                f"recall\n{rec:.3f}" if pd.notna(rec) else "n/a",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Pairs with J >= 0.7")
        ax.set_title(f"n = {int(n):,} documents")
        ax.set_ylim(0, max(g.true_pairs.max(), g.pairs.max()) * 1.3)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0][0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("E3: what counts as a duplicate depends on the shingle size", fontsize=12)
    return _save(fig, path)


def e4_quality(e4: pd.DataFrame, path: str) -> str:
    """E4: recall and candidate precision of MinHash-LSH and SimHash, one panel per dataset."""
    datasets = list(dict.fromkeys(e4.dataset))
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(4.4 * len(datasets) + 0.6, 4.4), squeeze=False
    )
    for ax, name in zip(axes[0], datasets):
        g = e4[e4.dataset == name]
        x = np.arange(len(g))
        ax.bar(x - 0.2, g.recall.fillna(0), width=0.4, color="#1f77b4", label="recall")
        ax.bar(
            x + 0.2,
            g.candidate_precision.fillna(0),
            width=0.4,
            color="#ff7f0e",
            label="candidate precision",
        )
        for xi, (rec, cp) in enumerate(zip(g.recall, g.candidate_precision)):
            ax.text(
                xi - 0.2,
                (rec if pd.notna(rec) else 0) + 0.02,
                f"{rec:.3f}" if pd.notna(rec) else "n/a",
                ha="center",
                fontsize=8,
            )
            ax.text(
                xi + 0.2,
                (cp if pd.notna(cp) else 0) + 0.02,
                f"{cp:.3f}" if pd.notna(cp) else "n/a",
                ha="center",
                fontsize=8,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([VARIANT_LABELS.get(m, m) for m in g.method], fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Share (0 to 1)")
        ax.set_title(f"{name} (n = {int(g.n.iloc[0]):,}, {int(g.true_pairs.iloc[0]):,} true pairs)")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0][0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle(
        "E4: MinHash-LSH vs SimHash on pairs with J >= 0.7 (final precision is 1.0 for both)",
        fontsize=11.5,
    )
    return _save(fig, path)


def e4_time(e4: pd.DataFrame, path: str) -> str:
    """E4: median seconds per method and dataset, split by stage."""
    datasets = list(dict.fromkeys(e4.dataset))
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(4.4 * len(datasets) + 0.6, 4.2), squeeze=False
    )
    for ax, name in zip(axes[0], datasets):
        g = e4[e4.dataset == name]
        x = np.arange(len(g))
        bottom = np.zeros(len(g))
        for col, color in STAGE_COLORS.items():
            if f"{col}_median" not in g.columns:
                continue
            values = g[f"{col}_median"].to_numpy()
            ax.bar(x, values, bottom=bottom, color=color, width=0.6, label=STAGE_LABELS[col])
            bottom += values
        for xi, total in enumerate(bottom):
            ax.text(xi, total, f"{total:.1f} s", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels([VARIANT_LABELS.get(m, m) for m in g.method], fontsize=9)
        ax.set_ylim(0, bottom.max() * 1.18)
        ax.set_ylabel("Seconds (median of 3)")
        ax.set_title(f"{name} (n = {int(g.n.iloc[0]):,})")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0][-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("E4: time per method, split by stage", fontsize=12)
    return _save(fig, path)


def e5_clusters(clusters: pd.DataFrame, path: str) -> str:
    """E5: number of clusters of each size on 20 Newsgroups, LSH against the exact join."""
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    shown = [
        ("lsh", "#1f77b4", "MinHash-LSH, no cap"),
        ("exact (prefix filter)", "#2ca02c", "exact join"),
    ]
    sizes = sorted(clusters.cluster_size.unique())
    x = np.arange(len(sizes))
    for offset, (method, color, label) in zip((-0.2, 0.2), shown):
        g = (
            clusters[clusters.method == method]
            .set_index("cluster_size")
            .reindex(sizes)
            .clusters.fillna(0)
        )
        ax.bar(x + offset, g.to_numpy(), width=0.4, color=color, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(s)) for s in sizes])
    ax.set_yscale("log")
    ax.set_xlabel("Cluster size (documents)")
    ax.set_ylabel("Number of clusters (log scale)")
    ax.set_title("E5: near-duplicate cluster sizes on 20 Newsgroups (J >= 0.7)")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(fontsize=9)
    return _save(fig, path)


def e5_buckets(buckets: pd.DataFrame, cap: int, e5: pd.DataFrame, path: str) -> str:
    """E5: LSH bucket-size distribution (log-log) with the max_bucket cap marked."""
    g = buckets[buckets.method == "lsh"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(
        g.bucket_size, g.buckets, s=18, color="#1f77b4", label="buckets of this size (32 bands)"
    )
    ax.axvline(cap, color="#d62728", linestyle="--", linewidth=1.4, label=f"max_bucket = {cap}")
    over = g[g.bucket_size > cap]
    capped = e5[e5.method == f"lsh_max_bucket_{cap}"]
    if len(capped):
        row = capped.iloc[0]
        text = (
            f"{int(over.buckets.sum()):,} buckets over the cap\n"
            f"{int(row.skipped_pairs):,} pairs skipped, recall {row.recall:.4f}"
        )
        ax.text(0.97, 0.75, text, transform=ax.transAxes, ha="right", fontsize=9, color="#d62728")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Bucket size: documents sharing one band key (log scale)")
    ax.set_ylabel("Number of buckets (log scale)")
    ax.set_title("E5: LSH bucket sizes on 20 Newsgroups")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    return _save(fig, path)


def e6_memory(e6: pd.DataFrame, path: str) -> str:
    """E6: retained KiB per document of each structure at each size (log scale)."""
    structures = list(dict.fromkeys(e6.structure))
    sizes = sorted(e6.n.unique())
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    width = 0.8 / len(sizes)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    x = np.arange(len(structures))
    for i, (n, color) in enumerate(zip(sizes, colors)):
        g = e6[e6.n == n].set_index("structure").reindex(structures)
        values = g.retained_kib_per_doc.to_numpy()
        ax.bar(
            x + (i - (len(sizes) - 1) / 2) * width,
            values,
            width=width,
            color=color,
            label=f"n = {int(n):,}",
        )
        for xi, v in zip(x, values):
            ax.text(
                xi + (i - (len(sizes) - 1) / 2) * width,
                v * 1.08,
                f"{v:.2f}",
                ha="center",
                fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(" (", "\n(") for s in structures], fontsize=8.5)
    ax.set_yscale("log")
    ax.set_ylabel("KiB per document, retained (log scale)")
    ax.set_title("E6: memory per document (tracemalloc)")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(fontsize=9)
    return _save(fig, path)


def e7_threshold_sweep(e7: pd.DataFrame, path: str) -> str:
    """E7: median seconds of the exact prefix filter and of LSH with a matched banding, against t."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    exact = e7[e7.method == "prefix"].sort_values("threshold")
    lsh = e7[e7.method == "lsh_matched"].sort_values("threshold")
    for g, style, label in (
        (exact, METHOD_STYLE["prefix"], "prefix filter (exact)"),
        (lsh, METHOD_STYLE["lsh"], "MinHash-LSH, banding matched to t"),
    ):
        yerr = [
            g.after_shingle_s_median - g.after_shingle_s_min,
            g.after_shingle_s_max - g.after_shingle_s_median,
        ]
        ax.errorbar(
            g.threshold,
            g.after_shingle_s_median,
            yerr=yerr,
            capsize=3,
            linewidth=1.8,
            markersize=6,
            **{**style, "label": label},
        )
    for _, row in lsh.iterrows():
        ax.annotate(
            f"({int(row.bands)}, {int(row.rows)})\nrecall {row.recall:.2f}",
            (row.threshold, row.after_shingle_s_median),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8,
        )
    ax.set_xlabel("Jaccard threshold t")
    ax.set_ylabel("Seconds after shingling (median of 3)")
    ax.set_title(f"E7: exact join vs LSH across thresholds (n = {int(e7.n.iloc[0]):,})")
    ax.set_ylim(0, max(e7.after_shingle_s_max) * 1.3)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    return _save(fig, path)


def e8_stage_ablation(e8: pd.DataFrame, path: str) -> str:
    """E8: median seconds per LSH variant (Bloom stage, bucket cap), split by stage, with recall."""
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    labels = {
        m: m.replace("lsh_bloom_cap_", "Bloom + cap ")
        .replace("lsh_cap_", "cap ")
        .replace("lsh_bloom", "Bloom stage")
        .replace("lsh", "LSH only")
        for m in e8.method
    }
    x = np.arange(len(e8))
    bottom = np.zeros(len(e8))
    for col, color in STAGE_COLORS.items():
        if f"{col}_median" not in e8.columns:
            continue
        values = e8[f"{col}_median"].to_numpy()
        ax.bar(x, values, bottom=bottom, color=color, width=0.6, label=STAGE_LABELS[col])
        bottom += values
    for xi, (total, rec) in enumerate(zip(bottom, e8.recall)):
        ax.text(
            xi, total, f"{total:.1f} s\nrecall {rec:.3f}", ha="center", va="bottom", fontsize=8.5
        )
    ax.set_xticks(x)
    ax.set_xticklabels([labels[m] for m in e8.method], fontsize=9)
    ax.set_ylim(0, bottom.max() * 1.3)
    ax.set_ylabel("Seconds (median of 3 per stage)")
    ax.set_title(f"E8: stage ablation on {int(e8.n.iloc[0]):,} synthetic documents")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, fontsize=8, frameon=False)
    return _save(fig, path)


def draw_experiment_charts(processed: str, charts: str, config: dict) -> list:
    """Draw every E1-E8 chart whose processed CSV exists; return the written paths."""
    os.makedirs(charts, exist_ok=True)

    def read(name: str) -> pd.DataFrame:
        path = os.path.join(processed, f"{name}.csv")
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    out = []
    caps = read("caps")
    e1 = read("E1")
    if len(e1):
        out.append(
            e1_runtime(e1, read("E1_slopes"), caps, os.path.join(charts, "e1_runtime_vs_n.png"))
        )
        out.append(e1_throughput(e1, os.path.join(charts, "e1_throughput.png")))
        out.append(e1_stages(e1, os.path.join(charts, "e1_stage_breakdown.png")))
    e2 = read("E2")
    if len(e2):
        out.append(e2_candidates_recall(e2, os.path.join(charts, "e2_candidates_vs_recall.png")))
        out.append(e2_s_curves(read("E2_s_curve"), 10, os.path.join(charts, "e2_s_curves.png")))
    e3 = read("E3")
    if len(e3):
        out.append(e3_shingles(e3, os.path.join(charts, "e3_shingle_size.png")))
    e4 = read("E4")
    if len(e4):
        out.append(e4_quality(e4, os.path.join(charts, "e4_recall_precision.png")))
        out.append(e4_time(e4, os.path.join(charts, "e4_time.png")))
    e5 = read("E5")
    if len(e5):
        cap = int(config["experiments"]["E5"]["max_bucket"])
        clusters, buckets = read("E5_cluster_sizes"), read("E5_bucket_sizes")
        if len(clusters):
            out.append(e5_clusters(clusters, os.path.join(charts, "e5_cluster_sizes.png")))
        if len(buckets):
            out.append(e5_buckets(buckets, cap, e5, os.path.join(charts, "e5_bucket_sizes.png")))
    e6 = read("E6")
    if len(e6):
        out.append(e6_memory(e6, os.path.join(charts, "e6_memory_per_doc.png")))
    e7 = read("E7")
    if len(e7):
        out.append(e7_threshold_sweep(e7, os.path.join(charts, "e7_threshold_sweep.png")))
    e8 = read("E8")
    if len(e8):
        out.append(e8_stage_ablation(e8, os.path.join(charts, "e8_stage_ablation.png")))
    return out
