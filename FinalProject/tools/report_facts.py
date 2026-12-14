#!/usr/bin/env python3
"""Print every number the Week 15 report draft and ``results/summary.md`` quote, from the processed CSVs.

Run from ``FinalProject/``::

    python tools/report_facts.py            # print the facts
    python tools/report_facts.py --summary  # also rewrite results/summary.md
    python tools/report_facts.py --readme   # also rewrite the results snapshot in README.md

Reads ``results/processed/*.csv`` and ``results/raw/environment.csv``. If a
number in ``docs/final_report_draft.md`` or ``results/summary.md`` is not
printed here (or is not a design constant such as num_perm = 128), it should
not be there.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
from typing import Any, Dict, List

import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(PROJECT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT, "src"))

from utils.report import TABLES, integer, markdown_table, ratio, read_processed, sig  # noqa: E402

Facts = Dict[str, Any]


def load(project: str = PROJECT) -> Dict[str, pd.DataFrame]:
    """Every processed CSV, plus the environment and per-experiment wall times."""
    processed = os.path.join(project, "results", "processed")
    raw = os.path.join(project, "results", "raw")
    names = [
        "E1",
        "E1_slopes",
        "E2",
        "E2_s_curve",
        "E3",
        "E4",
        "E5",
        "E5_bucket_sizes",
        "E5_cluster_sizes",
        "E6",
        "caps",
        "E7",
        "E8",
    ]
    data = {name: read_processed(processed, name) for name in names}
    data["environment"] = read_processed(raw, "environment")
    data["experiment_seconds"] = read_processed(raw, "experiment_seconds")
    return data


def facts(project: str = PROJECT) -> Facts:
    """Return the quoted numbers as a flat dictionary (raw values; format them where they are used)."""
    d = load(project)
    f: Facts = {}
    env = d["environment"]
    if len(env):
        f["env"] = dict(zip(env.key, env.value))
        for key, value in f["env"].items():
            f[f"env_{key.replace('-', '_')}"] = value
        f["env_sklearn"] = f["env"].get("scikit-learn")
    secs = d["experiment_seconds"]
    if len(secs):
        f["exp_seconds"] = dict(zip(secs.experiment, secs.seconds))
        main = secs[secs.experiment.isin(["E1", "E2", "E3", "E4", "E5", "E6"])]
        f["total_seconds"] = float(main.seconds.sum())  # the six main experiments
        for _, row in secs[~secs.experiment.isin(main.experiment)].iterrows():
            f[f"{row.experiment}_wall_seconds"] = float(row.seconds)
        f["total_minutes"] = f["total_seconds"] / 60

    e1 = d["E1"]
    if len(e1):
        f["E1_sizes"] = sorted(int(n) for n in e1.n.unique())
        for _, r in e1.iterrows():
            key = f"E1_{r.method}_{int(r.n)}"
            f[key + "_s"] = r.seconds_median
            f[key + "_min"] = r.seconds_min
            f[key + "_max"] = r.seconds_max
            f[key + "_tput"] = r.n / r.seconds_median
            f[key + "_pairs"] = int(r.pairs)
            f[key + "_cands"] = int(r.candidates)
            f[key + "_recall"] = r.recall
            f[key + "_precision"] = r.precision
        for _, r in d["E1_slopes"].iterrows():
            f[f"E1_slope_{r.method}"] = r.slope
            f[f"E1_largest_{r.method}"] = int(r.largest_n)
        brute = e1[e1.method == "brute"]
        f["E1_brute_sizes"] = sorted(int(n) for n in brute.n)
        f["E1_prefix_equals_brute_all"] = bool(
            brute.prefix_equals_brute.astype(str).eq("True").all()
        )
        lsh = e1[e1.method == "lsh"]
        f["E1_lsh_recall_min"] = lsh.recall.min()
        f["E1_lsh_precision_min"] = lsh.precision.min()
        sim = e1[e1.method == "simhash"]
        f["E1_simhash_recall_min"] = sim.recall.min()
        f["E1_simhash_recall_max"] = sim.recall.max()
        f["E1_trials_agree"] = bool(e1.trials_agree.astype(str).eq("True").all())
        nmax = int(e1[e1.method != "brute"].n.max())
        f["E1_nmax"] = nmax
        for _, r in e1[e1.n == nmax].iterrows():
            for stage in ("shingle", "sign", "index", "verify", "cluster"):
                f[f"E1_{r.method}_{nmax}_{stage}_s"] = r[f"{stage}_s_median"]

    e2 = d["E2"]
    if len(e2):
        f["E2_n"] = int(e2.n.iloc[0])
        f["E2_true_pairs"] = int(e2.true_pairs.iloc[0])
        for _, r in e2.iterrows():
            key = f"E2_{int(r.bands)}x{int(r.rows)}"
            f[key + "_cands"] = int(r.candidates)
            f[key + "_recall"] = r.recall
            f[key + "_thr"] = r.threshold_estimate
            f[key + "_cprec"] = r.candidate_precision
            f[key + "_s"] = r.seconds_median
            f[key + "_verify_s"] = r.verify_s_median
            f[key + "_largest_bucket"] = int(r.largest_bucket)
        f["E2_truth_seconds"] = e2.truth_seconds.iloc[0]
        f["E2_sign_s"] = float(e2.sign_s_median.median())
        f["E2_shingle_s"] = float(e2.shingle_s_median.median())
        curve = d["E2_s_curve"]
        f["E2_scurve_pairs"] = int(curve.groupby(["bands", "rows"]).pairs_in_bin.sum().iloc[0])
        bins = curve[curve.pairs_in_bin >= 10].copy()
        bins["gap"] = (bins.empirical - bins.theory_mean).abs()
        bins["z"] = bins.gap / bins.binomial_se.where(bins.binomial_se > 0)
        worst = bins.sort_values("gap", ascending=False).iloc[0]
        f["E2_scurve_bins"] = int(len(bins))
        f["E2_scurve_within_2se"] = int(
            ((bins.gap <= 2 * bins.binomial_se) | (bins.gap < 1e-9)).sum()
        )
        f["E2_scurve_max_abs_gap"] = float(worst.gap)
        f["E2_scurve_worst_b"] = int(worst.bands)
        f["E2_scurve_worst_r"] = int(worst.rows)
        f["E2_scurve_worst_jlow"] = float(worst.j_low)
        f["E2_scurve_worst_jhigh"] = float(worst.j_high)
        f["E2_scurve_worst_pairs"] = int(worst.pairs_in_bin)
        f["E2_scurve_worst_z"] = float(worst.z)
        f["E2_scurve_worst_emp"] = float(worst.empirical)
        f["E2_scurve_worst_theory"] = float(worst.theory_mean)
        zmax = bins.sort_values("z", ascending=False).iloc[0]
        f["E2_scurve_max_z"] = float(zmax.z)
        f["E2_scurve_max_z_b"] = int(zmax.bands)
        f["E2_scurve_max_z_r"] = int(zmax.rows)
        f["E2_scurve_max_z_jlow"] = float(zmax.j_low)
        f["E2_scurve_max_z_jhigh"] = float(zmax.j_high)
        f["E2_scurve_max_z_emp"] = float(zmax.empirical)
        f["E2_scurve_max_z_theory"] = float(zmax.theory_mean)
        f["E2_scurve_max_z_pairs"] = int(zmax.pairs_in_bin)

    e3 = d["E3"]
    if len(e3):
        for _, r in e3.iterrows():
            key = f"E3_{r['mode']}{int(r.k)}_{int(r.n)}"
            f[key + "_truth"] = int(r.true_pairs)
            f[key + "_pairs"] = int(r.pairs)
            f[key + "_recall"] = r.recall
            f[key + "_set"] = r.mean_set_size
            f[key + "_truth_s"] = r.truth_seconds
            f[key + "_s"] = r.seconds_median
        f["E3_settings"] = int(len(e3))
        f["E3_recall_min"] = float(e3.recall.min())

    e4 = d["E4"]
    if len(e4):
        for _, r in e4.iterrows():
            key = f"E4_{r.dataset}_{r.method}"
            f[key + "_n"] = int(r.n)
            f[key + "_recall"] = r.recall
            f[key + "_cprec"] = r.candidate_precision
            f[key + "_precision"] = r.precision
            f[key + "_cands"] = int(r.candidates)
            f[key + "_pairs"] = int(r.pairs)
            f[key + "_truth"] = int(r.true_pairs)
            f[key + "_s"] = r.seconds_median

    e5 = d["E5"]
    if len(e5):
        for _, r in e5.iterrows():
            key = f"E5_{r.method}"
            for col in (
                "n",
                "candidates",
                "pairs",
                "true_pairs",
                "recall",
                "precision",
                "clusters",
                "largest_cluster",
                "largest_bucket",
                "skipped_buckets",
                "skipped_pairs",
                "exact_duplicates",
                "bloom_hits",
                "bloom_false_positives",
                "bloom_bits",
                "bloom_k",
                "seconds_median",
                "truth_seconds",
                "same_pairs_as_lsh",
                "shingle_s_median",
            ):
                if col in r.index and pd.notna(r[col]):
                    f[f"{key}_{col}"] = r[col]
        buckets = d["E5_bucket_sizes"]
        if len(buckets):
            b = buckets[buckets.method == "lsh"]
            f["E5_buckets_total"] = int(b.buckets.sum())
            f["E5_buckets_singletons"] = int(b[b.bucket_size == 1].buckets.sum())
            f["E5_buckets_over_cap"] = int(b[b.over_cap.astype(str) == "True"].buckets.sum())
            f["E5_pairs_in_buckets"] = int(b.pairs_if_verified.sum())
            f["E5_pairs_in_over_cap"] = int(
                b[b.over_cap.astype(str) == "True"].pairs_if_verified.sum()
            )
        clusters = d["E5_cluster_sizes"]
        if len(clusters):
            for method, g in clusters.groupby("method"):
                f[f"E5_clusters_{method}"] = int(g.clusters.sum())
                f[f"E5_clusters_{method}_max"] = int(g.cluster_size.max())
                f[f"E5_clusters_{method}_pairs"] = int(g.clusters[g.cluster_size == 2].sum())

    e6 = d["E6"]
    if len(e6):
        for _, r in e6.iterrows():
            short = (
                "shingles"
                if r.structure.startswith("shingle")
                else (
                    "u64"
                    if "uint64" in r.structure
                    else "u32" if "uint32" in r.structure else "simhash"
                )
            )
            f[f"E6_{short}_{int(r.n)}_kib"] = r.retained_kib_per_doc
            f[f"E6_{short}_{int(r.n)}_peak"] = r.peak_kib_per_doc
            if short == "shingles":
                f[f"E6_mean_shingles_{int(r.n)}"] = r.mean_shingles_per_doc

    e7 = d.get("E7", pd.DataFrame())
    if len(e7):
        for _, r in e7.iterrows():
            key = f"E7_{r.method}_{int(round(r.threshold * 10))}"
            f[key + "_s"] = r.after_shingle_s_median
            f[key + "_cands"] = int(r.candidates)
            f[key + "_pairs"] = int(r.pairs)
            f[key + "_recall"] = r.recall
            if pd.notna(r.get("bands")):
                f[key + "_b"] = int(r.bands)
                f[key + "_r"] = int(r.rows)
        exact = e7[e7.method == "prefix"].set_index("threshold")
        lsh = e7[e7.method == "lsh_matched"].set_index("threshold")
        ratio_by_t = lsh.after_shingle_s_median / exact.after_shingle_s_median
        f["E7_n"] = int(e7.n.iloc[0])
        f["E7_prefix_faster_everywhere"] = bool((ratio_by_t > 1).all())
        f["E7_lsh_over_prefix_min"] = float(ratio_by_t.min())
        f["E7_lsh_over_prefix_max"] = float(ratio_by_t.max())
        f["E7_lsh_recall_min"] = float(lsh.recall.min())
        f["E7_lsh_recall_max"] = float(lsh.recall.max())
        f["E7_prefix_cands_low_t"] = int(exact.candidates.iloc[0])
        f["E7_prefix_cands_high_t"] = int(exact.candidates.iloc[-1])
        f["E7_t_min"] = float(exact.index.min())
        f["E7_t_max"] = float(exact.index.max())
    e8 = d.get("E8", pd.DataFrame())
    if len(e8):
        f["E8_n"] = int(e8.n.iloc[0])
        for _, r in e8.iterrows():
            key = f"E8_{r.method}"
            f[key + "_s"] = r.seconds_median
            f[key + "_recall"] = r.recall
            f[key + "_cands"] = int(r.candidates)
            for col in ("exact_duplicates", "skipped_pairs", "largest_bucket"):
                if pd.notna(r.get(col)):
                    f[f"{key}_{col}"] = r[col]
        f["E8_time_spread"] = float(e8.seconds_median.max() / e8.seconds_median.min())
        f["E8_recall_min"] = float(e8.recall.min())

    caps = d["caps"]
    f["caps"] = [] if caps.empty else caps[caps.kind != "none"].to_dict("records")
    for cap in f["caps"]:
        if cap["experiment"] == "E1" and cap["setting"] == "brute":
            f["E1_brute_cap_n"] = int(cap["n"])
            f["E1_brute_cap_s"] = float(cap["seconds"])
        if cap["experiment"] == "E3" and str(cap["setting"]).startswith("char"):
            f["E3_char_cap_n"] = int(cap["n"])
            f["E3_char_cap_s"] = float(cap["seconds"])
            match = re.search(r"\((\d+) candidates, (\d+)% of all pairs", str(cap["note"]))
            if match:
                f["E3_char_truth_candidates"] = int(match.group(1))
                f["E3_char_truth_share"] = int(match.group(2)) / 100

    # derived values the text quotes
    if len(e1):
        n = f["E1_nmax"]
        f["E1_lsh_over_prefix"] = f[f"E1_lsh_{n}_s"] / f[f"E1_prefix_{n}_s"]
        f["E1_lsh_sign_share"] = f[f"E1_lsh_{n}_sign_s"] / f[f"E1_lsh_{n}_s"]
        f["E1_prefix_index_share"] = f[f"E1_prefix_{n}_index_s"] / f[f"E1_prefix_{n}_s"]
        f["E1_shingle_share_lsh"] = f[f"E1_lsh_{n}_shingle_s"] / f[f"E1_lsh_{n}_s"]
        bn = max(f["E1_brute_sizes"])
        f["E1_brute_n"] = bn
        f["E1_brute_over_prefix"] = f[f"E1_brute_{bn}_s"] / f[f"E1_prefix_{bn}_s"]
        f["E1_brute_over_lsh"] = f[f"E1_brute_{bn}_s"] / f[f"E1_lsh_{bn}_s"]
        f["E1_brute_pairs_checked"] = f[f"E1_brute_{bn}_cands"]
        f["E1_lsh_cands_per_pair"] = f[f"E1_lsh_{n}_cands"] / f[f"E1_lsh_{n}_pairs"]
        f["E1_prefix_cands_per_pair"] = f[f"E1_prefix_{n}_cands"] / f[f"E1_prefix_{n}_pairs"]
    if len(e2):
        f["E2_32x4_cands_per_true"] = f["E2_32x4_cands"] / f["E2_true_pairs"]
        f["E2_64x2_over_32x4"] = f["E2_64x2_cands"] / f["E2_32x4_cands"]
        f["E2_32x4_over_16x8"] = f["E2_32x4_cands"] / f["E2_16x8_cands"]
        f["E2_missed_16x8"] = f["E2_true_pairs"] - round(f["E2_16x8_recall"] * f["E2_true_pairs"])
    if len(e6):
        nmax6 = int(e6.n.max())
        f["E6_sets_over_u64"] = f[f"E6_shingles_{nmax6}_kib"] / f[f"E6_u64_{nmax6}_kib"]
    if len(e5) and "E5_lsh_n" in f:
        f["E5_lsh_cand_per_pair"] = f["E5_lsh_candidates"] / f["E5_lsh_pairs"]
        lsh_row = e5[e5.method == "lsh"].iloc[0]
        f["E5_lsh_sign_s"] = float(lsh_row.sign_s_median)
        f["E5_lsh_sign_share"] = float(lsh_row.sign_s_median / lsh_row.seconds_median)
        f["E5_lsh_after_shingle_s"] = f["E5_lsh_seconds_median"] - f["E5_lsh_shingle_s_median"]
        if "E5_lsh_bloom_bloom_false_positives" in f:
            new_posts = f["E5_lsh_bloom_n"] - f["E5_lsh_bloom_exact_duplicates"]
            f["E5_bloom_fp_rate"] = f["E5_lsh_bloom_bloom_false_positives"] / new_posts
    if len(e5):
        caps_e5 = [m for m in e5.method if str(m).startswith("lsh_max_bucket_")]
        if caps_e5:
            f["E5_cap"] = int(caps_e5[0].rsplit("_", 1)[1])
            f["E5_capped"] = caps_e5[0]
    return f


def design_facts() -> Facts:
    """Numbers that follow from the design constants by formula (s-curve values, MinHash error, Bloom size)."""
    from algorithms.lsh import collision_probability, threshold

    f: Facts = {}
    for b, r in ((64, 2), (32, 4), (16, 8), (8, 16), (4, 32)):
        f[f"formula_{b}x{r}_thr"] = threshold(b, r)
        f[f"formula_{b}x{r}_p07"] = collision_probability(0.7, b, r)
        f[f"formula_{b}x{r}_p03"] = collision_probability(0.3, b, r)
        f[f"formula_{b}x{r}_p05"] = collision_probability(0.5, b, r)
    f["minhash_se_05"] = math.sqrt(0.5 * 0.5 / 128)
    f["bloom_bits_per_doc"] = -math.log(0.01) / math.log(2) ** 2
    cosine = 2 * 0.7 / (1 + 0.7)  # equal-size sets with Jaccard 0.7 share 2J/(1+J) of each set
    f["simhash_cosine_07"] = cosine
    f["simhash_expected_bits_07"] = 64 * math.acos(cosine) / math.pi
    return f


def test_count(project: str = PROJECT) -> int:
    """Number of tests pytest collects (``pytest --collect-only -q``)."""
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=project,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    match = re.search(r"(\d+) tests? collected", out)
    if not match:
        raise RuntimeError(f"could not count tests:\n{out[-500:]}")
    return int(match.group(1))


def test_counts_by_file(project: str = PROJECT) -> Dict[str, int]:
    """Tests collected per file, for example ``{"test_correctness.py": 91, ...}``."""
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=project,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    counts: Dict[str, int] = {}
    for line in out.splitlines():
        if "::" in line:
            name = os.path.basename(line.split("::", 1)[0])
            counts[name] = counts.get(name, 0) + 1
    return counts


def time_tests(project: str = PROJECT) -> Dict[str, Any]:
    """Run ``pytest -q`` once and record the counts and the wall time in ``results/raw/test_runtime.csv``."""
    import time

    t0 = time.perf_counter()
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=project, capture_output=True, text=True
    ).stdout
    seconds = time.perf_counter() - t0
    found = {k: re.search(rf"(\d+) {k}", out) for k in ("passed", "skipped", "failed")}
    row = {k: int(m.group(1)) if m else 0 for k, m in found.items()}
    row["seconds"] = round(seconds, 1)
    with open(
        os.path.join(project, "results", "raw", "test_runtime.csv"), "w", encoding="utf-8"
    ) as h:
        h.write(",".join(row) + "\n" + ",".join(str(v) for v in row.values()) + "\n")
    return row


def deck_facts(project: str = PROJECT) -> Facts:
    """Everything the slides and the final report quote: measured facts, formula facts and test counts."""
    f = facts(project)
    f.update(design_facts())
    n = f.get("E1_nmax", 50000)
    f["all_pairs_nmax"] = n * (n - 1) // 2
    f["all_pairs_1m"] = 10**6 * (10**6 - 1) // 2
    by_file = test_counts_by_file(project)
    f["tests_total"] = sum(by_file.values())
    for name, count in by_file.items():
        f[f"tests_{name[:-3]}"] = count
    f["tests_files"] = len(by_file)
    runtime = os.path.join(project, "results", "raw", "test_runtime.csv")
    if os.path.exists(runtime):
        rt = pd.read_csv(runtime).iloc[0]
        f["tests_passed"] = int(rt.passed)
        f["tests_skipped"] = int(rt.skipped)
        f["tests_failed"] = int(rt.failed)
        f["tests_seconds"] = float(rt.seconds)
    return f


def summary_markdown(project: str = PROJECT) -> str:
    """The text of ``results/summary.md``: environment, one paragraph and table per experiment, caps, failures."""
    f = facts(project)
    f.update(design_facts())
    d = load(project)
    tables = {name: (title, cols, prep) for name, (title, cols, prep) in TABLES.items()}

    def table(name: str) -> str:
        df = d[name]
        if df.empty:
            return "_No rows (the experiment did not run)._"
        title, cols, prep = tables[name]
        if prep is not None:
            df = prep(df)
        return markdown_table(df, cols)

    env = f.get("env", {})
    out: List[str] = ["# Results summary (final)", ""]
    out += [
        "Every number below is read from `results/processed/*.csv` by `tools/report_facts.py`; "
        "`python src/main.py report` rewrites this file, the tables and the charts without re-running anything.",
        "",
    ]
    out += ["## Environment", "", "| item | value |", "|---|---|"]
    for key in (
        "platform",
        "machine",
        "cpu_count",
        "ram_gb",
        "python",
        "numpy",
        "scikit-learn",
        "pandas",
        "matplotlib",
        "seed",
        "trials",
        "cap_seconds",
        "run_at_utc",
    ):
        if key in env:
            out.append(f"| {key} | {env[key]} |")
    if "exp_seconds" in f:
        per = ", ".join(f"{k} {v:.0f} s" for k, v in f["exp_seconds"].items())
        out += [
            "",
            f"Wall time of the six main experiments E1-E6: {f['total_seconds'] / 60:.1f} minutes "
            f"(per experiment: {per}).",
        ]
    out += [""]
    out += SECTION_TEXT(f)
    for name, heading in (
        ("E1", "E1 scaling"),
        ("E2", "E2 banding sweep"),
        ("E3", "E3 shingle size"),
        ("E4", "E4 MinHash-LSH vs SimHash"),
        ("E5", "E5 20 Newsgroups"),
        ("E6", "E6 memory"),
        ("E7", "E7 threshold sweep"),
        ("E8", "E8 stage ablation"),
    ):
        marker = f"<!-- table {name} -->"
        idx = out.index(marker) if marker in out else None
        if idx is not None:
            block = table(name)
            if name == "E1":
                block += "\n\n" + table("E1_slopes")
            out[idx] = block
    out += ["## Caps and skipped settings", "", table("caps"), ""]
    return "\n".join(out).rstrip() + "\n"


def _r(x: Any) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{float(x):.4f}"


def SECTION_TEXT(f: Facts) -> List[str]:  # noqa: N802 - a template, kept upper-case like a constant
    """Per-experiment paragraphs (every number from ``f``), each followed by a table marker."""
    out: List[str] = []
    if "E1_nmax" in f:
        n, bn = f["E1_nmax"], f["E1_brute_n"]
        same = (
            "returned exactly the brute-force pair set"
            if f["E1_prefix_equals_brute_all"]
            else "differed from brute force at some size (see the table)"
        )
        out += [
            "## E1: scaling (synthetic)",
            "",
            f"Question: how close to linear is each method? Fitted log-log slopes over {f['E1_sizes'][0]:,} to "
            f"{n:,} documents: MinHash-LSH {f['E1_slope_lsh']:.2f}, prefix filter {f['E1_slope_prefix']:.2f}, "
            f"SimHash {f['E1_slope_simhash']:.2f}, brute force {f['E1_slope_brute']:.2f} (up to n = {bn:,}). "
            f"Brute force took {sig(f[f'E1_brute_{bn}_s'])} s at n = {bn:,} and was capped above that. "
            f"At every brute-force size the prefix filter {same}. LSH recall was at least "
            f"{_r(f['E1_lsh_recall_min'])} and precision at least {_r(f['E1_lsh_precision_min'])} at every size. "
            f"At n = {n:,} the prefix filter took {sig(f[f'E1_prefix_{n}_s'])} s and LSH "
            f"{sig(f[f'E1_lsh_{n}_s'])} s ({f['E1_lsh_over_prefix']:.2f} times as long), of which signing was "
            f"{sig(f[f'E1_lsh_{n}_sign_s'])} s. SimHash was fastest ({sig(f[f'E1_simhash_{n}_s'])} s) but its "
            f"recall stayed between {_r(f['E1_simhash_recall_min'])} and {_r(f['E1_simhash_recall_max'])}.",
            "",
            "<!-- table E1 -->",
            "",
        ]
    if "E2_n" in f:
        out += [
            "## E2: banding sweep (synthetic)",
            "",
            f"Question: what does recall cost in verification work? At n = {f['E2_n']:,} there are "
            f"{f['E2_true_pairs']:,} true pairs. (64, 2) and (32, 4) reached recall {_r(f['E2_64x2_recall'])} and "
            f"{_r(f['E2_32x4_recall'])} with {f['E2_64x2_cands']:,} and {f['E2_32x4_cands']:,} candidates; "
            f"(16, 8) verified {f['E2_16x8_cands']:,} candidates for recall {_r(f['E2_16x8_recall'])}; "
            f"(8, 16) and (4, 32) reached {_r(f['E2_8x16_recall'])} and {_r(f['E2_4x32_recall'])}. Signing "
            f"({sig(f['E2_sign_s'])} s per trial) is shared by every banding, so the candidate savings changed "
            f"the total time little. For the s-curves, the {f['E2_scurve_pairs']:,} pairs with J >= 0.2 were binned by "
            f"similarity; in {f['E2_scurve_within_2se']} of the {f['E2_scurve_bins']} bins with at least 10 pairs "
            f"the share that became candidates was within two binomial standard errors of the formula averaged "
            f"over the bin's pairs. The largest departure in standard errors was for ({f['E2_scurve_max_z_b']}, "
            f"{f['E2_scurve_max_z_r']}) in [{f['E2_scurve_max_z_jlow']:.2f}, {f['E2_scurve_max_z_jhigh']:.2f}): "
            f"{f['E2_scurve_max_z_emp']:.3f} measured against {f['E2_scurve_max_z_theory']:.3f} expected "
            f"({f['E2_scurve_max_z']:.1f} standard errors, {f['E2_scurve_max_z_pairs']} pairs); its cause is "
            "not yet known.",
            "",
            "<!-- table E2 -->",
            "",
        ]
    if "E3_word5_10000_truth" in f:
        cn = f.get("E3_char_cap_n")
        char_key = [k for k in f if k.startswith("E3_char5_") and k.endswith("_truth")]
        cs = int(char_key[0].split("_")[2]) if char_key else None
        text = (
            f"Question: does the shingle size change what counts as a duplicate? At 10,000 documents, word "
            f"shingles of k = 3, 5 and 8 gave {f['E3_word3_10000_truth']:,}, {f['E3_word5_10000_truth']:,} and "
            f"{f['E3_word8_10000_truth']:,} exact pairs. "
        )
        if cs:
            text += (
                f"At {cs:,} documents, character 5-shingles gave {f[f'E3_char5_{cs}_truth']:,} pairs against "
                f"{f[f'E3_word5_{cs}_truth']:,} for word 5-shingles. "
            )
        recalls = [v for k, v in f.items() if k.startswith("E3_") and k.endswith("_recall")]
        text += f"MinHash-LSH recall was at least {_r(min(recalls))} in every setting. "
        if cn:
            text += (
                f"Character shingles were capped: their exact join took {sig(f[f'E3_char5_{cs}_truth_s'])} s at "
                f"n = {cs:,} with {f['E3_char_truth_candidates']:,} candidates "
                f"({f['E3_char_truth_share']:.0%} of all pairs), which predicts {f['E3_char_cap_s']:,.0f} s at "
                f"n = {cn:,}."
            )
        out += ["## E3: shingle size (synthetic)", "", text, "", "<!-- table E3 -->", ""]
    if "E4_synthetic_lsh_recall" in f:
        text = (
            f"Question: which approximate method finds more of the Jaccard pairs? On 10,000 synthetic documents "
            f"MinHash-LSH reached recall {_r(f['E4_synthetic_lsh_recall'])}, SimHash with radius 3 "
            f"{_r(f['E4_synthetic_simhash_k3_recall'])} and with radius 6 {_r(f['E4_synthetic_simhash_k6_recall'])}. "
        )
        if "E4_newsgroups_lsh_recall" in f:
            text += (
                f"On 20 Newsgroups the same three reached {_r(f['E4_newsgroups_lsh_recall'])}, "
                f"{_r(f['E4_newsgroups_simhash_k3_recall'])} and {_r(f['E4_newsgroups_simhash_k6_recall'])}. "
            )
        text += (
            f"Precision after verification was 1.0 for every method. SimHash proposed few candidates, almost all "
            f"true (candidate precision {_r(f['E4_synthetic_simhash_k3_cprec'])} and "
            f"{_r(f['E4_synthetic_simhash_k6_cprec'])} on synthetic text), so its problem is misses, not wasted "
            f"work: for two equal-size sets at J = 0.7 the expected Hamming distance of unweighted SimHash "
            f"fingerprints is about {f['simhash_expected_bits_07']:.1f} of 64 bits, well beyond 3 or 6."
        )
        out += ["## E4: MinHash-LSH vs SimHash", "", text, "", "<!-- table E4 -->", ""]
    if "E5_lsh_n" in f:
        cap = f.get("E5_cap")
        capped = f.get("E5_capped", "")
        text = (
            f"Question: does the pipeline work on real text, and where does it break? All {int(f['E5_lsh_n']):,} "
            f"posts contain {int(f['E5_lsh_true_pairs']):,} exact pairs at J >= 0.7, in "
            f"{int(f['E5_lsh_clusters']):,} clusters (largest {int(f['E5_lsh_largest_cluster'])} posts). "
            f"MinHash-LSH reached recall {_r(f['E5_lsh_recall'])} and precision {_r(f['E5_lsh_precision'])} with "
            f"{int(f['E5_lsh_candidates']):,} candidates (candidate precision "
            f"{f['E5_lsh_pairs'] / f['E5_lsh_candidates']:.4f}). The largest bucket held "
            f"{int(f['E5_lsh_largest_bucket'])} posts, so the cap of {cap} skipped "
            f"{int(f['E5_' + capped + '_skipped_pairs']):,} pairs and recall with the cap was {_r(f['E5_' + capped + '_recall'])}: "
            f"skewed buckets did not appear on this corpus with 5-word shingles. The Bloom stage found "
            f"{int(f['E5_lsh_bloom_exact_duplicates'])} exact copies; of its {int(f['E5_lsh_bloom_bloom_hits'])} "
            f"hits, {int(f['E5_lsh_bloom_bloom_false_positives'])} were false positives, all rejected by the "
            f"digest check, and the output was "
            f"{'identical to' if f.get('E5_lsh_bloom_same_pairs_as_lsh') else 'different from'} the run without "
            f"it. LSH took {sig(f['E5_lsh_seconds_median'])} s; the exact prefix-filter join took "
            f"{sig(f['E5_lsh_truth_seconds'])} s on the same shingle sets (one run, after shingling). The "
            "lsh_bloom time in the table leaves out the normalization and Bloom stage itself, a measurement gap "
            "found after this run and fixed for E8, so it is not a saving."
        )
        out += ["## E5: 20 Newsgroups (real text)", "", text, "", "<!-- table E5 -->", ""]
    if "E6_u64_10000_kib" in f:
        sizes = sorted(
            {int(k.split("_")[2]) for k in f if k.startswith("E6_u64_") and k.endswith("_kib")}
        )
        n = sizes[-1]
        text = (
            f"Question: what do the structures cost per document? At n = {n:,}: Python shingle sets "
            f"{f[f'E6_shingles_{n}_kib']:.2f} KiB, uint64 signatures {f[f'E6_u64_{n}_kib']:.2f} KiB, uint32 "
            f"signatures {f[f'E6_u32_{n}_kib']:.2f} KiB and SimHash fingerprints {f[f'E6_simhash_{n}_kib']:.3f} KiB "
            f"retained per document. The shingle sets, which exact verification needs, take "
            f"{f[f'E6_shingles_{n}_kib'] / f[f'E6_u64_{n}_kib']:.1f} times the uint64 signatures. The values "
            f"per document were the same at every size measured ({', '.join(f'{s:,}' for s in sizes)})."
        )
        out += ["## E6: memory (synthetic)", "", text, "", "<!-- table E6 -->", ""]
    if "E7_n" in f:
        text = (
            f"Question: at which threshold does the cheap stage start to pay? At n = {f['E7_n']:,}, for t from "
            f"{f['E7_t_min']:.1f} to {f['E7_t_max']:.1f}, the exact prefix filter was compared with LSH using the "
            f"banding whose s-curve threshold is closest to t (at most 128 hash functions). The prefix filter "
            f"{'was faster at every threshold' if f['E7_prefix_faster_everywhere'] else 'was not faster at every threshold'}"
            f": LSH took {f['E7_lsh_over_prefix_min']:.2f} to {f['E7_lsh_over_prefix_max']:.2f} times as long "
            f"after shingling. The prefix filter's candidates grew from {f['E7_prefix_cands_high_t']:,} at "
            f"t = {f['E7_t_max']:.1f} to {f['E7_prefix_cands_low_t']:,} at t = {f['E7_t_min']:.1f}. With a "
            f"banding matched to t, LSH's recall was between "
            f"{_r(f['E7_lsh_recall_min'])} and {_r(f['E7_lsh_recall_max'])}, because pairs near the threshold "
            "collide with probability near one half. If LSH overtakes the exact join on this corpus, it does so "
            "below the thresholds tested; with common tokens (character shingles, E3) it already does."
        )
        out += ["## E7: threshold sweep (synthetic)", "", text, "", "<!-- table E7 -->", ""]
    if "E8_n" in f:
        text = (
            f"Question: what do the Bloom exact-duplicate stage and the bucket cap change? At n = {f['E8_n']:,}, "
            f"the four LSH variants differed in time by a factor of at most {f['E8_time_spread']:.2f} and the "
            f"lowest recall was {_r(f['E8_recall_min'])}. The synthetic corpus has "
            f"{int(f.get('E8_lsh_bloom_exact_duplicates', 0)):,} exact copies and its largest bucket holds "
            f"{int(f.get('E8_lsh_largest_bucket', 0)):,} documents, so neither stage had work to remove; their "
            "value shows only on inputs with many exact copies or skewed buckets (see the stress tests)."
        )
        out += ["## E8: stage ablation (synthetic)", "", text, "", "<!-- table E8 -->", ""]
    if "E1_nmax" in f and "E5_lsh_n" in f:
        n, bn = f["E1_nmax"], f["E1_brute_n"]
        out += [
            "## Comparison to baselines",
            "",
            f"All four methods verify their candidates with the exact Jaccard similarity, so precision was 1.0 "
            f"for every method in every experiment. Brute force is exact but quadratic (slope "
            f"{f['E1_slope_brute']:.2f}) and was capped above n = {bn:,}. The prefix-filter join is exact, "
            f"matched brute force at every size where both ran, and was faster than MinHash-LSH: "
            f"{sig(f[f'E1_prefix_{n}_s'])} s at n = {n:,} against {sig(f[f'E1_lsh_{n}_s'])} s for MinHash-LSH, "
            f"and {sig(f['E5_lsh_truth_seconds'])} s against {sig(f['E5_lsh_after_shingle_s'])} s for LSH's "
            f"stages after shingling on 20 Newsgroups. SimHash was the fastest method overall "
            f"({sig(f[f'E1_simhash_{n}_s'])} s at n = {n:,}) but found at most "
            f"{_r(max(f['E4_synthetic_simhash_k6_recall'], f['E4_newsgroups_simhash_k6_recall']))} of the "
            f"pairs. MinHash-LSH with the default (32, 4) banding reached recall {_r(f['E1_lsh_recall_min'])} or "
            f"more at every E1 size and {_r(f['E5_lsh_recall'])} on 20 Newsgroups; bandings whose threshold is "
            f"near t lose pairs (E2, E7).",
            "",
            "## Thesis outcome",
            "",
            f"The project's thesis was that a cheap stage (MinHash and LSH banding) decides where an exact stage "
            f"(Jaccard verification) spends its time. E2 measured the price of the cheap stage: (32, 4) needed "
            f"{f['E2_32x4_cands_per_true']:.2f} candidates per true pair for recall "
            f"{_r(f['E2_32x4_recall'])}. The hypothesis that this makes LSH the fastest way to the exact answer "
            f"was partly wrong on these corpora. Signing took {f['E1_lsh_sign_share']:.0%} of LSH's time at "
            f"n = {n:,}, while the exact prefix filter, helped by rare word-shingle tokens, needed no signatures "
            f"and was faster at every size. The cheap stage paid off where the prefix filter lost its power: "
            f"with character 5-shingles the exact join generated {f['E3_char_truth_share']:.0%} of all pairs as "
            f"candidates and was capped, while LSH still found every pair. The expected skewed buckets did not "
            f"appear on 20 Newsgroups (largest bucket {int(f['E5_lsh_largest_bucket'])}).",
            "",
        ]
    out += ["## Failure cases found", ""]
    if "E3_char_cap_s" in f:
        out.append(
            f"- **Character shingles defeat the prefix filter.** Every character 5-gram of the pseudo-word "
            f"vocabulary is common, so the prefixes share tokens and the exact join generated "
            f"{f['E3_char_truth_share']:.0%} of all pairs as candidates; it was capped (see E3)."
        )
    if "E4_synthetic_simhash_k3_recall" in f:
        out.append(
            "- **SimHash measures a different similarity.** At the Hamming radii used for web crawling it "
            "misses most pairs with Jaccard >= 0.7 (Section E4)."
        )
    if "E5_lsh_largest_bucket" in f:
        out.append(
            f"- **No skewed buckets on 20 Newsgroups.** The expected failure did not occur: the largest bucket "
            f"held {int(f['E5_lsh_largest_bucket'])} posts. The bucket cap was only exercised by the "
            "constructed boilerplate test in `tests/test_edge_cases.py`."
        )
    if "E1_lsh_sign_share" in f:
        out.append(
            f"- **Signing dominates LSH.** {f['E1_lsh_sign_share']:.0%} of LSH's time at n = "
            f"{f['E1_nmax']:,} was spent computing 128 hashes per shingle, which is why the exact prefix "
            "filter was faster on both corpora."
        )
    out.append("")
    return out


def write_summary(project: str, path: str) -> str:
    """Write ``results/summary.md`` and return its path."""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(summary_markdown(project))
    return path


README_START = "<!-- snapshot:start (written by tools/report_facts.py --readme) -->"
README_END = "<!-- snapshot:end -->"


def readme_snapshot(project: str = PROJECT) -> str:
    """The README's results snapshot: a few headline numbers per experiment, from the processed CSVs."""
    f = facts(project)
    f.update(design_facts())
    n = f["E1_nmax"]
    lines = [
        f"- **E1 scaling** (synthetic, {f['E1_sizes'][0]:,} to {n:,} documents): log-log slopes LSH "
        f"{f['E1_slope_lsh']:.2f}, prefix filter {f['E1_slope_prefix']:.2f}, SimHash {f['E1_slope_simhash']:.2f}, "
        f"brute force {f['E1_slope_brute']:.2f} (capped above n = {f['E1_brute_n']:,}). At n = {n:,}: prefix "
        f"filter {sig(f[f'E1_prefix_{n}_s'])} s, LSH {sig(f[f'E1_lsh_{n}_s'])} s, SimHash "
        f"{sig(f[f'E1_simhash_{n}_s'])} s; LSH recall {_r(f[f'E1_lsh_{n}_recall'])}, SimHash recall "
        f"{_r(f[f'E1_simhash_{n}_recall'])}.",
        f"- **E2 banding** (n = {f['E2_n']:,}, {f['E2_true_pairs']:,} true pairs): (32, 4) recall "
        f"{_r(f['E2_32x4_recall'])} with {f['E2_32x4_cands']:,} candidates; (16, 8) recall {_r(f['E2_16x8_recall'])} "
        f"with {f['E2_16x8_cands']:,}.",
        f"- **E3 shingle size** (n = 10,000): word k = 3, 5, 8 give {f['E3_word3_10000_truth']:,}, "
        f"{f['E3_word5_10000_truth']:,} and {f['E3_word8_10000_truth']:,} exact pairs; character 5-shingles were "
        f"capped at n = 2,000 (exact join {sig(f['E3_char5_2000_truth_s'])} s).",
        f"- **E4 SimHash** recall at radius 3 and 6: {_r(f['E4_synthetic_simhash_k3_recall'])} and "
        f"{_r(f['E4_synthetic_simhash_k6_recall'])} (synthetic), {_r(f['E4_newsgroups_simhash_k3_recall'])} and "
        f"{_r(f['E4_newsgroups_simhash_k6_recall'])} (20 Newsgroups); MinHash-LSH {_r(f['E4_newsgroups_lsh_recall'])}.",
        f"- **E5 20 Newsgroups** ({int(f['E5_lsh_n']):,} posts): {int(f['E5_lsh_true_pairs']):,} exact pairs, LSH "
        f"recall {_r(f['E5_lsh_recall'])}, largest bucket {int(f['E5_lsh_largest_bucket'])} (the cap of "
        f"{f['E5_cap']} never triggered), {int(f['E5_lsh_bloom_exact_duplicates'])} exact copies found by the Bloom "
        f"stage.",
        f"- **E6 memory** (n = 50,000): shingle sets {f['E6_shingles_50000_kib']:.2f} KiB per document, uint64 "
        f"signatures {f['E6_u64_50000_kib']:.2f}, uint32 {f['E6_u32_50000_kib']:.2f}, SimHash "
        f"{f['E6_simhash_50000_kib']:.3f}.",
        f"- **E7 threshold sweep** (n = {f['E7_n']:,}, t from {f['E7_t_min']:.1f} to {f['E7_t_max']:.1f}): "
        f"LSH with a matched banding took {f['E7_lsh_over_prefix_min']:.2f} to {f['E7_lsh_over_prefix_max']:.2f} "
        f"times as long as the prefix filter after shingling, with recall {_r(f['E7_lsh_recall_min'])} to "
        f"{_r(f['E7_lsh_recall_max'])}.",
        f"- **E8 stage ablation** (n = {f['E8_n']:,}): the Bloom stage and the bucket cap changed the time by a "
        f"factor of at most {f['E8_time_spread']:.2f}; recall {_r(f['E8_recall_min'])} in every variant.",
        f"- **Run time:** E1-E6 took {f['total_minutes']:.1f} minutes on the recorded machine "
        f"({f['env_platform']}, {f['env_cpu_count']} cores).",
    ]
    return "\n".join([README_START, ""] + lines + ["", README_END])


def write_readme_snapshot(project: str = PROJECT) -> str:
    """Replace the snapshot block in ``README.md`` and return the README path."""
    path = os.path.join(project, "README.md")
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    start, end = text.index(README_START), text.index(README_END) + len(README_END)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text[:start] + readme_snapshot(project) + text[end:])
    return path


def main(argv: Any = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", action="store_true", help="also rewrite results/summary.md")
    parser.add_argument(
        "--readme", action="store_true", help="also rewrite the results snapshot in README.md"
    )
    parser.add_argument(
        "--time-tests",
        action="store_true",
        help="run pytest once; write results/raw/test_runtime.csv",
    )
    args = parser.parse_args(argv)
    f = facts()
    for key, value in f.items():
        if isinstance(value, float):
            value = sig(value, 4)
        print(f"{key:<44} {value}")
    if args.summary:
        print("wrote", write_summary(PROJECT, os.path.join(PROJECT, "results", "summary.md")))
    if args.readme:
        print("wrote", write_readme_snapshot(PROJECT))
    if args.time_tests:
        print("tests:", time_tests(PROJECT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
