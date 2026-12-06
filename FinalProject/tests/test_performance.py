"""Performance: runtime, scalability, memory and stress checks (marked ``performance``; run by ``pytest -v``).

These are sanity checks with slack, not benchmarks: the experiments (``python src/main.py experiments``)
do the measuring. Each test stays under 15 s on the development laptop.
"""

import logging
import random
import time

import pytest

from algorithms.minhash import MinHasher
from algorithms.pipeline import NearDupPipeline
from algorithms.prefix_filter import prefix_filter_pairs
from algorithms.verify import brute_force_pairs
from utils.datasets import synthetic_of_size
from utils.memory import retained_kib
from utils.metrics import precision_recall
from utils.synthetic import generate_corpus

pytestmark = pytest.mark.performance
QUIET = logging.getLogger("neardup.performance-tests")
QUIET.setLevel(logging.WARNING)


def timed(pipe, docs):
    t0 = time.perf_counter()
    result = pipe.run(docs)
    return time.perf_counter() - t0, result


def test_runtime_lsh_beats_brute_force_at_2k():
    docs = synthetic_of_size(2000, seed=42)
    lsh_seconds, lsh = timed(NearDupPipeline(logger=QUIET), docs)
    brute_seconds, brute = timed(NearDupPipeline(method="brute", logger=QUIET), docs)
    assert lsh_seconds < brute_seconds
    assert set(lsh.pairs) <= set(brute.pairs)


def test_scalability_lsh_time_ratio_4k_over_1k_below_6():
    small, large = synthetic_of_size(1000, seed=42), synthetic_of_size(4000, seed=42)
    pipe = NearDupPipeline(logger=QUIET)
    pipe.run(small)                                              # warm-up
    t_small = min(timed(pipe, small)[0] for _ in range(2))
    t_large = min(timed(pipe, large)[0] for _ in range(2))
    assert t_large / t_small < 6                                 # 4x the documents; linear would be 4


def test_memory_uint32_signatures_under_60_percent_of_uint64():
    sets = NearDupPipeline(logger=QUIET).shingle_all(synthetic_of_size(2000, seed=42))
    _, kib64, _ = retained_kib(MinHasher(dtype="uint64").signatures, sets)
    _, kib32, _ = retained_kib(MinHasher(dtype="uint32").signatures, sets)
    assert kib32 < 0.6 * kib64


def test_stress_20k_synthetic_run_completes():
    docs = synthetic_of_size(20_000, seed=42)
    # 64 hash functions (16 bands x 4 rows) keep this run inside the 15 s budget; 128 is tested elsewhere.
    result = NearDupPipeline(num_perm=64, bands=16, rows=4, logger=QUIET).run(docs)
    assert len(result.doc_ids) == 20_000 and result.pairs
    assert all(v >= 0.7 for _, _, v in result.pairs)
    assert all(len(c) >= 2 for c in result.clusters)


def test_stress_randomized_property_50_seeded_corpora():
    for seed in range(50):
        rng = random.Random(seed)
        docs = generate_corpus(n_base=rng.randint(5, 40), dup_fraction=rng.choice([0.0, 0.25, 0.6]),
                               max_variants=rng.randint(1, 4), seed=seed)
        t = rng.choice([0.5, 0.7, 0.9])
        pipe = NearDupPipeline(threshold=t, logger=QUIET, seed=seed)
        sets = pipe.shingle_all(docs)
        truth = brute_force_pairs(sets, t)
        assert prefix_filter_pairs(sets, t) == truth, f"seed {seed}"
        precision, _, _ = precision_recall(pipe.run(docs).pairs, truth)
        assert precision == 1.0, f"seed {seed}"
