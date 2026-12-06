"""Bloom filter, bucket table and LSH cap, uint32 signatures, char shingles, pipeline methods."""

import math

import numpy as np
import pytest

from algorithms.lsh import LSHIndex
from algorithms.minhash import P, MinHasher
from algorithms.pipeline import METHODS, NearDupPipeline
from algorithms.shingling import char_shingles, shingle_tokens, shingles
from algorithms.verify import brute_force_pairs
from data_structures.bloom_filter import BloomFilter
from data_structures.bucket_table import BucketTable
from utils.ingest import Document
from utils.synthetic import generate_corpus


def test_bloom_sizing_formulas():
    bf = BloomFilter(capacity=10_000, fp_rate=0.01, seed=3)
    assert bf.m == math.ceil(-10_000 * math.log(0.01) / math.log(2) ** 2)
    assert bf.k == round(bf.m / 10_000 * math.log(2))
    with pytest.raises(ValueError):
        BloomFilter(capacity=0)
    with pytest.raises(ValueError):
        BloomFilter(capacity=10, fp_rate=1.5)


def test_bloom_false_positive_rate_within_2x_of_p_at_10000():
    p = 0.01
    bf = BloomFilter(capacity=10_000, fp_rate=p, seed=7)
    for i in range(10_000):
        bf.add(f"member-{i}")
    assert all(f"member-{i}" in bf for i in range(10_000))          # no false negatives
    trials = 100_000
    false_pos = sum(f"other-{i}" in bf for i in range(trials))
    assert false_pos / trials <= 2 * p
    assert abs(bf.expected_fp_rate() - p) < p


def test_bucket_table_cap_counts_what_it_skips():
    table = BucketTable(max_bucket=3)
    for doc in range(5):
        table.add(b"big", doc)
    table.add(b"small", 10)
    table.add(b"small", 11)
    assert list(table.pairs()) == [(10, 11)]
    assert table.skipped_buckets == 1 and table.skipped_pairs == 10
    assert sorted(table.sizes()) == [2, 5] and table.largest() == 5 and len(table) == 2
    with pytest.raises(ValueError):
        BucketTable(max_bucket=1)


def test_lsh_max_bucket_caps_work_on_identical_signatures():
    sig = np.arange(128, dtype=np.uint64)
    free, capped = LSHIndex(), LSHIndex(max_bucket=10)
    for i in range(50):
        free.insert(i, sig)
        capped.insert(i, sig)
    assert len(free.candidate_pairs()) == 50 * 49 // 2
    assert capped.candidate_pairs() == set()
    assert capped.skipped_buckets == 32 and capped.skipped_pairs == 32 * 1225


def test_uint32_signatures():
    a = {int(v) for v in np.random.default_rng(1).integers(0, 2 ** 63, size=200)}
    b = set(list(a)[:150]) | {int(v) for v in np.random.default_rng(2).integers(0, 2 ** 63, size=50)}
    m64, m32 = MinHasher(seed=4), MinHasher(seed=4, dtype="uint32")
    s64, s32 = m64.signature(a), m32.signature(a)
    assert s32.dtype == np.uint32 and np.array_equal(s32, (s64 & np.uint64(0xFFFFFFFF)).astype(np.uint32))
    assert MinHasher.estimate_jaccard(s32, m32.signature(b)) == MinHasher.estimate_jaccard(s64, m64.signature(b))
    assert m32.signature(set()).tolist() == [P & 0xFFFFFFFF] * 128
    assert m32.signatures([a, b]).nbytes * 2 == m64.signatures([a, b]).nbytes
    with pytest.raises(ValueError):
        MinHasher(dtype="float32")
    idx = LSHIndex()
    idx.insert(0, s32)
    idx.insert(1, s32.copy())
    assert idx.candidate_pairs() == {(0, 1)}


def test_char_shingles():
    assert len(char_shingles(["abc", "de"], 3)) == 4          # "abc de": abc, bc_, c_d, _de
    assert char_shingles(["ab"], 5) == char_shingles(["ab"], 9)
    assert char_shingles([], 5) == set()
    assert shingle_tokens("a b c".split(), 2, "word") == shingles("a b c".split(), 2)
    with pytest.raises(ValueError):
        shingle_tokens(["a"], 2, "line")


def corpus_with_exact_duplicates():
    docs = generate_corpus(n_base=40, seed=8)
    extra = [Document(f"copy_{i}", docs[i].text.upper() + " !!") for i in range(0, 12, 2)]   # same normalized text
    return docs + extra


@pytest.mark.parametrize("method", METHODS)
def test_every_method_returns_exact_pairs(method):
    docs = corpus_with_exact_duplicates()
    pipe = NearDupPipeline(method=method)
    truth = brute_force_pairs(pipe.shingle_all(docs), 0.7)
    result = pipe.run(docs)
    assert result.method == method
    assert set(result.pairs) <= set(truth)                      # never a false positive, same J values
    if method in ("brute", "prefix"):
        assert result.pairs == truth                            # the exact methods find everything


@pytest.mark.parametrize("method", METHODS)
def test_exact_prefilter_changes_nothing_but_the_work(method):
    docs = corpus_with_exact_duplicates()
    plain = NearDupPipeline(method=method).run(docs)
    pre = NearDupPipeline(method=method, exact_prefilter=True).run(docs)
    assert pre.pairs == plain.pairs and pre.clusters == plain.clusters
    assert pre.stats["exact_duplicates"] == 6
    assert "prefilter" in pre.stage_seconds


def test_unknown_method_and_shingle_mode():
    with pytest.raises(ValueError):
        NearDupPipeline(method="magic")
    with pytest.raises(ValueError):
        NearDupPipeline(shingle_mode="line")
