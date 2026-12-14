"""Stress tests (marked ``stress``; run by a plain ``pytest -v``).

Large or pathological inputs: a 20k and a 30k synthetic run, 50 and 100 seeded random corpora checked against
exact answers, and a corpus of 5,000 identical documents. The first two tests moved here unchanged from
``test_performance.py`` in Week 16. Each test stays under 15 s on the development laptop.
"""

import logging
import random
import time

import pytest

from algorithms.pipeline import NearDupPipeline
from algorithms.prefix_filter import prefix_filter_pairs
from algorithms.verify import brute_force_pairs, jaccard
from utils.datasets import synthetic_of_size
from utils.ingest import Document
from utils.metrics import precision_recall
from utils.synthetic import generate_corpus

pytestmark = pytest.mark.stress
QUIET = logging.getLogger("neardup.stress-tests")
QUIET.setLevel(logging.WARNING)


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
        docs = generate_corpus(
            n_base=rng.randint(5, 40),
            dup_fraction=rng.choice([0.0, 0.25, 0.6]),
            max_variants=rng.randint(1, 4),
            seed=seed,
        )
        t = rng.choice([0.5, 0.7, 0.9])
        pipe = NearDupPipeline(threshold=t, logger=QUIET, seed=seed)
        sets = pipe.shingle_all(docs)
        truth = brute_force_pairs(sets, t)
        assert prefix_filter_pairs(sets, t) == truth, f"seed {seed}"
        precision, _, _ = precision_recall(pipe.run(docs).pairs, truth)
        assert precision == 1.0, f"seed {seed}"


def test_stress_30k_synthetic_run_with_bucket_cap_under_15_s():
    docs = synthetic_of_size(30_000, seed=7)
    # 32 hash functions (8 bands x 4 rows, s-curve threshold 0.59) keep the run inside 15 s.
    pipe = NearDupPipeline(num_perm=32, bands=8, rows=4, max_bucket=100, logger=QUIET)
    t0 = time.perf_counter()
    result = pipe.run(docs)
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"30k run took {elapsed:.1f} s"
    assert len(result.doc_ids) == 30_000 and result.pairs
    assert all(v >= 0.7 for _, _, v in result.pairs)
    assert result.stats["largest_bucket"] >= 1


def test_stress_lsh_pairs_subset_of_prefix_filter_on_100_seeded_corpora():
    for seed in range(100):
        rng = random.Random(1000 + seed)
        docs = generate_corpus(
            n_base=rng.randint(5, 30),
            dup_fraction=rng.choice([0.25, 0.5, 0.8]),
            max_variants=rng.randint(1, 4),
            seed=1000 + seed,
        )
        t = rng.choice([0.5, 0.6, 0.7, 0.8, 0.9])
        pipe = NearDupPipeline(threshold=t, seed=seed, logger=QUIET)
        sets = pipe.shingle_all(docs)
        exact = {(i, j): v for i, j, v in prefix_filter_pairs(sets, t)}
        for i, j, v in pipe.run(docs).pairs:
            assert (i, j) in exact, f"seed {seed}: LSH pair {(i, j)} is not an exact pair"
            assert v == exact[(i, j)] == jaccard(sets[i], sets[j]), f"seed {seed}: J differs"


def _identical_corpus(n: int) -> list:
    text = " ".join(f"word{i % 97}" for i in range(200))
    return [Document(f"same_{i:05d}", text) for i in range(n)]


def test_stress_5000_identical_documents_with_bloom_stage():
    docs = _identical_corpus(5_000)
    t0 = time.perf_counter()
    result = NearDupPipeline(exact_prefilter=True, logger=QUIET).run(docs)
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"took {elapsed:.1f} s"
    assert result.stats["exact_duplicates"] == 4_999
    assert result.clusters == [list(range(5_000))]
    assert len(result.pairs) == 5_000 * 4_999 // 2
    assert all(v == 1.0 for _, _, v in result.pairs[:1000])


def test_stress_5000_identical_documents_bucket_cap_bounds_the_work():
    docs = _identical_corpus(5_000)
    result = NearDupPipeline(max_bucket=100, logger=QUIET).run(docs)
    # every band puts all 5,000 documents in one bucket; the cap skips all of them
    assert result.stats["largest_bucket"] == 5_000
    assert result.stats["skipped_pairs"] == 32 * (5_000 * 4_999 // 2)
    assert result.num_candidates == 0 and result.pairs == []
