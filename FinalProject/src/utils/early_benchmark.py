"""The early benchmark and sanity checks (``python -m neardup.cli bench``).

Writes, next to ``out_csv`` (default ``results/early_benchmark.csv``):

1. ``early_benchmark.csv``: for corpora generated with ``n_base`` 100, 200,
   400 and 800 (seed 42), the brute-force baseline and LSH with
   ``(b, r) = (32, 4)`` and ``(16, 8)``; at the largest size where brute force
   ran, also ``(64, 2)`` and ``(8, 16)``. ``seconds`` is the median of 3 timed
   runs after one untimed warm-up, end to end from the documents (shingling
   included) to the verified pairs. ``peak_kib`` comes from a separate
   ``tracemalloc`` run, never from a timed one. Ground truth is always the
   brute-force pairs at the same threshold. Brute force is capped if one run
   takes longer than 30 s, or if the quadratic prediction from the previous
   size says it would; a capped row says so in ``notes``.
2. ``s_curve.csv`` and ``s_curve.png``: the empirical LSH collision rate of
   200 constructed set pairs at each Jaccard value 0.1 ... 0.9, against the
   formula ``1 - (1 - s^r)^b`` for (32, 4) and (16, 8).
3. ``runtime_scaling.png``: seconds against document count, log-log.
4. ``candidates_vs_recall.png``: candidates verified against recall for the
   four banding settings at the largest brute-forced size.
5. ``memory_per_document.csv``: measured ``tracemalloc`` size of the shingle
   sets per document against the fixed 1 KiB signature.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import csv
import logging
import os
import statistics
import time
import tracemalloc
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from algorithms.lsh import collision_probability
from algorithms.minhash import MinHasher
from algorithms.pipeline import NearDupPipeline
from algorithms.verify import brute_force_pairs
from utils.ingest import Document
from utils.metrics import precision_recall, reduction_ratio
from utils.synthetic import generate_corpus

COLUMNS = [
    "n_docs",
    "method",
    "seconds",
    "candidates",
    "true_pairs",
    "found_pairs",
    "precision",
    "recall",
    "reduction_ratio",
    "peak_kib",
    "notes",
]
SIZES = (100, 200, 400, 800)
MAIN_BANDINGS = ((32, 4), (16, 8))
SWEEP_BANDINGS = ((64, 2), (32, 4), (16, 8), (8, 16))
THRESHOLD = 0.7
K = 5
RUNS = 3
CAP_S = 30.0
S_VALUES = tuple(round(0.1 * i, 1) for i in range(1, 10))
S_PAIRS = 200
S_SET_SIZE = 200


def _quiet_logger() -> logging.Logger:
    logger = logging.getLogger("neardup.bench")
    logger.setLevel(logging.WARNING)
    return logger


def _timed(function: Callable[[], object], runs: int) -> Tuple[float, object]:
    """One untimed warm-up, then ``runs`` timed calls; return (median seconds, last result)."""
    result = function()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), result


def _peak_kib(function: Callable[[], object]) -> float:
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1] / 1024
    finally:
        tracemalloc.stop()


def _brute(docs: Sequence[Document], pipe: NearDupPipeline):
    return brute_force_pairs(pipe.shingle_all(docs), THRESHOLD)


def benchmark_rows(
    sizes: Sequence[int] = SIZES, seed: int = 42, runs: int = RUNS, cap_s: float = CAP_S
) -> List[Dict[str, object]]:
    """Measure brute force and LSH on generated corpora; return CSV rows."""
    rows: List[Dict[str, object]] = []
    logger = _quiet_logger()
    last_brute: Optional[Tuple[int, float]] = None
    capped = False
    largest_truth: Optional[Tuple[List[Document], list]] = None
    for n_base in sizes:
        docs = generate_corpus(n_base=n_base, seed=seed)
        n = len(docs)
        base_pipe = NearDupPipeline(k=K, threshold=THRESHOLD, seed=seed, logger=logger)
        note = f"n_base={n_base}; seed={seed}; median of {runs} runs after 1 warm-up"
        predicted = None if last_brute is None else last_brute[1] * (n / last_brute[0]) ** 2
        if capped or (predicted is not None and predicted > cap_s):
            capped = True
            rows.append(
                dict(
                    n_docs=n,
                    method="brute_force",
                    notes=f"capped: one run would exceed {cap_s:.0f} s "
                    f"(predicted {predicted:.1f} s); not run",
                    **{c: "" for c in COLUMNS[2:-1]},
                )
            )
            truth = None
        else:
            t_first = time.perf_counter()
            truth = _brute(docs, base_pipe)
            first = time.perf_counter() - t_first
            if first > cap_s:
                capped = True
                seconds, extra = (
                    first,
                    f"; capped after one run of {first:.1f} s; peak memory not measured",
                )
            else:
                seconds, truth = _timed(lambda: _brute(docs, base_pipe), runs)
                extra = ""
            last_brute = (n, seconds)
            peak = "" if capped else _peak_kib(lambda: _brute(docs, base_pipe))
            total = n * (n - 1) // 2
            rows.append(
                dict(
                    n_docs=n,
                    method="brute_force",
                    seconds=seconds,
                    candidates=total,
                    true_pairs=len(truth),
                    found_pairs=len(truth),
                    precision=1.0,
                    recall=1.0,
                    reduction_ratio=0.0,
                    peak_kib=peak,
                    notes=note + extra,
                )
            )
            largest_truth = (docs, truth)
        for bands, r in MAIN_BANDINGS:
            rows.append(_lsh_row(docs, truth, bands, r, seed, runs, logger, note))
        print(f"  n_base {n_base:>4} ({n} documents) measured", flush=True)
    if largest_truth is not None:
        docs, truth = largest_truth
        note = f"banding sweep at the largest brute-forced size; seed={seed}; median of {runs} runs after 1 warm-up"
        for bands, r in SWEEP_BANDINGS:
            if (bands, r) not in MAIN_BANDINGS:
                rows.append(_lsh_row(docs, truth, bands, r, seed, runs, logger, note))
    return rows


def _lsh_row(docs, truth, bands, r, seed, runs, logger, note) -> Dict[str, object]:
    pipe = NearDupPipeline(
        k=K, num_perm=bands * r, bands=bands, rows=r, threshold=THRESHOLD, seed=seed, logger=logger
    )
    seconds, result = _timed(lambda: pipe.run(docs), runs)
    peak = _peak_kib(lambda: pipe.run(docs))
    n = len(docs)
    row = dict(
        n_docs=n,
        method=f"lsh_b{bands}_r{r}",
        seconds=seconds,
        candidates=result.num_candidates,
        found_pairs=len(result.pairs),
        reduction_ratio=reduction_ratio(result.num_candidates, n),
        peak_kib=peak,
        notes=note,
    )
    if truth is None:
        row.update(true_pairs="", precision="", recall="")
        row["notes"] = note + "; no brute-force truth at this size (capped), so no recall"
    else:
        precision, recall, _ = precision_recall(result.pairs, truth)
        row.update(true_pairs=len(truth), precision=precision, recall=recall)
    return row


def s_curve_rows(
    seed: int = 42,
    pairs: int = S_PAIRS,
    set_size: int = S_SET_SIZE,
    s_values: Sequence[float] = S_VALUES,
) -> List[Dict[str, object]]:
    """Empirical collision rate of constructed set pairs at each Jaccard value, for (32, 4) and (16, 8).

    Each pair is two sets of ``set_size`` random 64-bit values sharing exactly
    ``round(2 set_size J / (1 + J))`` of them, so its true Jaccard similarity
    is ``shared / (2 set_size - shared)``. A pair collides when all rows of at
    least one band of the two signatures agree.
    """
    # A child stream of the same seed, so the constructed sets are independent of the
    # MinHasher's coefficients (which use default_rng(seed) itself).
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    hasher = MinHasher(num_perm=128, seed=seed)
    out: List[Dict[str, object]] = []
    for target in s_values:
        shared = round(2 * set_size * target / (1 + target))
        true_j = shared / (2 * set_size - shared)
        sig_a = np.empty((pairs, 128), dtype=np.uint64)
        sig_b = np.empty((pairs, 128), dtype=np.uint64)
        for p in range(pairs):
            values = rng.choice(2**62, size=2 * set_size - shared, replace=False).tolist()
            common = values[:shared]
            a = set(common) | set(values[shared:set_size])
            b = set(common) | set(values[set_size:])
            sig_a[p], sig_b[p] = hasher.signature(a), hasher.signature(b)
        equal = sig_a == sig_b
        for bands, r in MAIN_BANDINGS:
            collide = equal.reshape(pairs, bands, r).all(axis=2).any(axis=1)
            out.append(
                dict(
                    target_j=target,
                    true_j=true_j,
                    shared=shared,
                    pairs=pairs,
                    bands=bands,
                    rows=r,
                    empirical_rate=float(collide.mean()),
                    theoretical_rate=collision_probability(true_j, bands, r),
                )
            )
    return out


def memory_rows(seed: int = 42, n_base: int = 400) -> List[Dict[str, object]]:
    """Measured tracemalloc size of the shingle sets per document, against the 128 x 8-byte signature."""
    docs = generate_corpus(n_base=n_base, seed=seed)
    pipe = NearDupPipeline(k=K, seed=seed, logger=_quiet_logger())
    texts = [d.text for d in docs]  # allocated before tracing starts
    from algorithms.shingling import shingles
    from utils.ingest import normalize

    tokens = [normalize(t) for t in texts]
    tracemalloc.start()
    try:
        sets = [shingles(tok, K) for tok in tokens]
        set_kib = tracemalloc.get_traced_memory()[0] / 1024
    finally:
        tracemalloc.stop()
    signatures = pipe.hasher.signatures(sets)
    n = len(docs)
    return [
        dict(
            n_docs=n,
            mean_shingles_per_doc=sum(len(s) for s in sets) / n,
            shingle_set_kib_per_doc=set_kib / n,
            raw_shingle_bytes_per_doc=8 * sum(len(s) for s in sets) / n,
            signature_bytes_per_doc=signatures.nbytes / n,
        )
    ]


def write_rows(path: str, rows: Sequence[Dict[str, object]], columns: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({c: _fmt(row.get(c, "")) for c in columns})


def _fmt(value):
    if isinstance(value, float):
        return f"{value:.6g}"
    return value


def run_benchmark(
    out_csv: str = "results/early_benchmark.csv", seed: int = 42, quick: bool = False
) -> None:
    """Run every measurement, write the CSVs and draw the figures."""
    out_dir = os.path.dirname(out_csv) or "."
    os.makedirs(out_dir, exist_ok=True)
    start = time.perf_counter()
    sizes, runs, pairs = ((10, 20), 1, 20) if quick else (SIZES, RUNS, S_PAIRS)
    print("=== early benchmark: brute force vs LSH ===", flush=True)
    rows = benchmark_rows(sizes, seed=seed, runs=runs)
    write_rows(out_csv, rows, COLUMNS)
    print("=== s-curve ===", flush=True)
    srows = s_curve_rows(seed=seed, pairs=pairs)
    s_csv = os.path.join(out_dir, "s_curve.csv")
    write_rows(s_csv, srows, list(srows[0].keys()))
    print("=== memory per document ===", flush=True)
    mrows = memory_rows(seed=seed, n_base=sizes[-1] if quick else 400)
    write_rows(os.path.join(out_dir, "memory_per_document.csv"), mrows, list(mrows[0].keys()))
    from utils import plotting as figures

    figures.draw_all(out_csv, s_csv, out_dir)
    print(
        f"wrote {out_csv}, {s_csv}, memory_per_document.csv and 3 figures in {time.perf_counter() - start:.1f} s",
        flush=True,
    )
