#!/usr/bin/env python3
"""Print every number the capstone proposal quotes, from the committed results.

Run from ``FinalProject/``::

    python tools/proposal_facts.py

Reads ``results/early_benchmark.csv``, ``results/s_curve.csv`` and
``results/memory_per_document.csv``, and recomputes the s-curve formula
values and the statistics of ``data/synthetic_corpus.tsv``. If a number in
``docs/proposal.md`` is not printed here (or is not a design constant such as
k = 128), it should not be in the proposal.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))

from algorithms.lsh import collision_probability, threshold  # noqa: E402
from algorithms.pipeline import NearDupPipeline  # noqa: E402
from algorithms.verify import brute_force_pairs  # noqa: E402
from utils.ingest import load_tsv  # noqa: E402


def sig(x: float, digits: int = 3) -> str:
    """Format to ``digits`` significant figures with thousands separators."""
    if x == 0 or not math.isfinite(x):
        return str(x)
    magnitude = math.floor(math.log10(abs(x)))
    decimals = max(digits - 1 - magnitude, 0)
    value = round(x, decimals)
    return f"{int(value):,}" if decimals == 0 else f"{value:,.{decimals}f}"


def header(title: str) -> None:
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def main() -> int:
    bench = pd.read_csv(os.path.join(HERE, "results", "week14_snapshot", "early_benchmark.csv"))
    scurve = pd.read_csv(os.path.join(HERE, "results", "week14_snapshot", "s_curve.csv"))
    memory = pd.read_csv(
        os.path.join(HERE, "results", "week14_snapshot", "memory_per_document.csv")
    )

    header("1. Early benchmark rows")
    for _, r in bench.iterrows():
        extra = ""
        if pd.notna(r.recall):
            extra = f" precision {sig(r.precision)} recall {sig(r.recall)}"
        print(
            f"  n {r.n_docs:>5} {r.method:<12} {sig(r.seconds)} s  {r.n_docs / r.seconds:,.0f} docs/s  "
            f"candidates {int(r.candidates):,}  true {int(r.true_pairs)} found {int(r.found_pairs)}{extra}  "
            f"reduction {r.reduction_ratio:.6f}  peak {sig(r.peak_kib)} KiB"
        )
    capped = bench.notes.str.contains("capped", na=False)
    print(f"  capped rows: {int(capped.sum())}; sizes: {sorted(bench.n_docs.unique().tolist())}")

    header("2. Derived comparisons")
    n_max = int(bench[bench.method == "brute_force"].n_docs.max())
    at = bench[bench.n_docs == n_max].set_index("method")
    bf, l32, l16 = at.loc["brute_force"], at.loc["lsh_b32_r4"], at.loc["lsh_b16_r8"]
    print(f"  largest brute-forced n = {n_max}; all pairs {int(bf.candidates):,}")
    print(f"  brute / lsh_b32_r4 seconds at n = {n_max}: {sig(bf.seconds / l32.seconds)}")
    print(
        f"  lsh_b32_r4 candidates / all pairs: {l32.candidates / bf.candidates:.6f} "
        f"({sig(100 * l32.candidates / bf.candidates)}%)"
    )
    print(
        f"  verified share of candidates (true pairs / candidates) b32_r4: {sig(l32.found_pairs / l32.candidates)}"
    )
    n_min = int(bench.n_docs.min())
    small = bench[bench.n_docs == n_min].set_index("method")
    print(
        f"  smallest n = {n_min}: brute {sig(small.loc['brute_force'].seconds)} s, "
        f"lsh_b32_r4 {sig(small.loc['lsh_b32_r4'].seconds)} s, "
        f"lsh/brute {sig(small.loc['lsh_b32_r4'].seconds / small.loc['brute_force'].seconds)}"
    )
    for method in ("brute_force", "lsh_b32_r4", "lsh_b16_r8"):
        g = bench[bench.method == method].sort_values("n_docs")
        slope = np.polyfit(np.log(g.n_docs), np.log(g.seconds), 1)[0]
        print(f"  log-log slope {method}: {sig(slope)} (n {g.n_docs.min()} to {g.n_docs.max()})")
    for method in ("lsh_b32_r4", "lsh_b16_r8"):
        g = bench[bench.method == method]
        print(
            f"  {method}: recall {sig(g.recall.min())} to {sig(g.recall.max())}; precision min {sig(g.precision.min())}; "
            f"true pairs {int(g.true_pairs.min())} to {int(g.true_pairs.max())}"
        )
    sweep = bench[(bench.n_docs == n_max) & bench.method.str.startswith("lsh_")].copy()
    sweep["b"] = sweep.method.str.extract(r"_b(\d+)_").astype(int)
    for _, r in sweep.sort_values("b", ascending=False).iterrows():
        b, rr = r.method.split("_")[1][1:], r.method.split("_")[2][1:]
        print(
            f"  sweep (b={b}, r={rr}): threshold {threshold(int(b), int(rr)):.3f}  candidates {int(r.candidates)}  "
            f"recall {sig(r.recall)}  found {int(r.found_pairs)} of {int(r.true_pairs)}  seconds {sig(r.seconds)}"
        )
    print(
        f"  peak KiB at n = {n_max}: brute {sig(bf.peak_kib)}, lsh_b32_r4 {sig(l32.peak_kib)}, "
        f"lsh_b16_r8 {sig(l16.peak_kib)}"
    )

    header("3. S-curve: measured vs formula")
    for (b, r), g in scurve.groupby(["bands", "rows"]):
        diff = (g.empirical_rate - g.theoretical_rate).abs()
        worst = g.loc[diff.idxmax()]
        print(
            f"  (b={b}, r={r}): max |measured - formula| = {diff.max():.3f} at J = {worst.true_j:.3f} "
            f"(measured {worst.empirical_rate:.3f}, formula {worst.theoretical_rate:.3f}); pairs per point "
            f"{int(g.pairs.iloc[0])}"
        )
        for _, row in g.iterrows():
            print(
                f"      J {row.true_j:.3f}: measured {row.empirical_rate:.3f}, formula {row.theoretical_rate:.6f}"
            )

    header("4. Formula values (design, not measured)")
    for b, r in ((64, 2), (32, 4), (16, 8), (8, 16)):
        p7 = collision_probability(0.7, b, r)
        print(
            f"  (b={b}, r={r}): threshold {threshold(b, r):.6f}; P(collide | J=0.7) {p7:.6f}; "
            f"miss at 0.7 {1 - p7:.6f}; P at 0.5 {collision_probability(0.5, b, r):.6f}; "
            f"P at 0.3 {collision_probability(0.3, b, r):.6f}; P at 0.1 {collision_probability(0.1, b, r):.6f}"
        )
    print(
        f"  MinHash standard error at J = 0.5, k = 128: {math.sqrt(0.25 / 128):.4f}; 3 sigma {3 * math.sqrt(0.25 / 128):.4f}"
    )

    header("5. Memory per document")
    m = memory.iloc[0]
    print(f"  corpus n = {int(m.n_docs)}; mean shingles per doc {sig(m.mean_shingles_per_doc)}")
    print(
        f"  shingle sets (tracemalloc) {sig(m.shingle_set_kib_per_doc)} KiB per doc; raw 8-byte values "
        f"{sig(m.raw_shingle_bytes_per_doc)} bytes; signature {int(m.signature_bytes_per_doc)} bytes"
    )
    print(
        f"  shingle-set memory / signature: {sig(m.shingle_set_kib_per_doc * 1024 / m.signature_bytes_per_doc)}; "
        f"bytes per shingle in the set {sig(m.shingle_set_kib_per_doc * 1024 / m.mean_shingles_per_doc)}"
    )

    header("6. The committed sample corpus")
    path = os.path.join(HERE, "data", "synthetic_corpus.tsv")
    docs = load_tsv(path)
    pipe = NearDupPipeline(logger=None)
    pipe.logger.setLevel("WARNING")
    sets = pipe.shingle_all(docs)
    pairs = brute_force_pairs(sets, 0.3)
    js = np.array([v for *_, v in pairs])
    print(f"  {len(docs)} documents, {os.path.getsize(path):,} bytes")
    print(
        f"  pairs with J >= 0.3: {len(js)}; >= 0.5: {int((js >= 0.5).sum())}; >= 0.7: {int((js >= 0.7).sum())}; "
        f">= 0.9: {int((js >= 0.9).sum())}"
    )
    print(f"  J of those pairs: min {js.min():.3f}, median {np.median(js):.3f}, max {js.max():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
