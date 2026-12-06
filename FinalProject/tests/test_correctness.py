"""Correctness: unit tests for every module, the spec anchors, and cross-checks against brute force.

Folded from the Week 14 files and the Week 15 additions; every earlier assertion is kept.
Edge cases are in test_edge_cases.py and timing, memory and stress checks in test_performance.py.
"""

import copy
import logging
import math
import numpy as np
import os
import pytest
import random
import subprocess
import sys
import utils.datasets as datasets
import yaml

from algorithms.lsh import LSHIndex
from algorithms.lsh import LSHIndex, collision_probability, threshold
from algorithms.minhash import MinHasher
from algorithms.minhash import P, MinHasher
from algorithms.minhash import P, MinHasher, _mulmod, reference_signature
from algorithms.pipeline import METHODS, NearDupPipeline
from algorithms.pipeline import STAGES, NearDupPipeline
from algorithms.prefix_filter import prefix_filter_pairs, prefix_length
from algorithms.shingling import char_shingles, shingle_tokens, shingles
from algorithms.shingling import shingle_hash, shingles
from algorithms.shingling import shingles
from algorithms.simhash import (block_bounds, candidate_pairs, fingerprint, hamming, hamming_reference,
                                reference_fingerprint)
from algorithms.verify import brute_force_pairs
from algorithms.verify import brute_force_pairs, jaccard, verify_pairs
from data_structures.bloom_filter import BloomFilter
from data_structures.bucket_table import BucketTable
from data_structures.union_find import UnionFind
from main import DEFAULT_CONFIG, main
from main import main
from utils.config import ConfigError, load_config, pipeline_kwargs, quick, resolve_hardware, validate
from utils.datasets import DatasetUnavailable, load_dataset, synthetic_of_size
from utils.ingest import Document
from utils.ingest import Document, load_tsv, normalize
from utils.ingest import Document, normalize
from utils.ingest import load_tsv
from utils.ingest import normalize
from utils.logging_setup import FORMAT, get_logger
from utils.metrics import precision_recall
from utils.metrics import precision_recall, reduction_ratio
from utils.synthetic import generate_corpus


# ============================================================================
# From the Week 14/15 test_ingest.py
# ============================================================================


def write(tmp_path, text):
    path = tmp_path / "corpus.tsv"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_load_tsv_parses_lines_and_skips_blanks(tmp_path):
    path = write(tmp_path, "d1\tHello world\n\nd2\tSecond\tdocument with a tab\n   \nd3\t\n")
    docs = load_tsv(path)
    assert docs == [Document("d1", "Hello world"), Document("d2", "Second\tdocument with a tab"), Document("d3", "")]


def test_documents_are_frozen():
    doc = Document("d1", "x")
    with pytest.raises(Exception):
        doc.text = "y"


def test_normalize():
    assert normalize("Hello, World!") == ["hello", "world"]
    assert normalize("e-mail: A.B@c.com 42") == ["e", "mail", "a", "b", "c", "com", "42"]
    assert normalize("Ünïcode café") == ["n", "code", "caf"]
    assert normalize("") == []
    assert normalize("\t\n  ") == []


def test_logger_format_and_no_duplicate_handlers():
    first = get_logger("neardup.test_ingest", logging.INFO)
    second = get_logger("neardup.test_ingest", logging.DEBUG)
    assert first is second
    assert len(second.handlers) == 1
    assert second.handlers[0].formatter._fmt == FORMAT
    assert second.level == logging.DEBUG



# ============================================================================
# From the Week 14/15 test_shingling.py
# ============================================================================


SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def test_anchor_counts():
    tokens = "a b c d e f".split()
    assert len(shingles(tokens, 3)) == 4
    assert len(shingles(tokens, 6)) == 1
    assert len(shingles(tokens, 7)) == 1


def test_values_are_64_bit():
    values = shingles("the quick brown fox jumps over the lazy dog".split(), 3)
    assert all(0 <= v < 2 ** 64 for v in values)


def test_repeated_windows_collapse():
    assert len(shingles("x y x y x y".split(), 2)) == 2


def test_hash_is_the_same_in_another_process():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "from algorithms.shingling import shingle_hash; print(shingle_hash(['near', 'duplicate', 'test']))")
    env = dict(os.environ, PYTHONHASHSEED="12345")
    out = subprocess.run([sys.executable, "-c", code, SRC], capture_output=True, text=True, env=env, check=True)
    assert int(out.stdout.strip()) == shingle_hash(["near", "duplicate", "test"])


def test_shingle_set_is_order_independent():
    # The same windows in a different order give the same set, and a set's signature
    # does not depend on the order its elements are fed in.
    a = shingles("x y z x y".split(), 2)
    b = shingles("z x y z x".split(), 2)
    assert isinstance(a, set) and a == b
    s = shingles("one two three four five six seven".split(), 2)
    mh = MinHasher(num_perm=16, seed=1)
    assert np.array_equal(mh.signature(sorted(s)), mh.signature(sorted(s, reverse=True)))



# ============================================================================
# From the Week 14/15 test_minhash.py
# ============================================================================


def random_sets(count=20, seed=7):
    rng = np.random.default_rng(seed)
    sets = [set()]
    for i in range(count - 1):
        size = int(rng.integers(1, 300))
        sets.append({int(v) for v in rng.integers(0, 2 ** 64, size=size, dtype=np.uint64)})
    sets.append({0, 1, P - 1, P, P + 1, 2 ** 64 - 1})  # edge values around p and 2^64
    return sets


def test_vectorized_matches_python_reference_on_20_random_sets():
    mh = MinHasher(num_perm=128, seed=42)
    for s in random_sets():
        assert mh.signature(s).tolist() == reference_signature(s, mh.a.tolist(), mh.b.tolist())


def test_mulmod_matches_big_integers():
    rng = np.random.default_rng(3)
    a = rng.integers(0, P, size=5000, dtype=np.uint64)
    x = rng.integers(0, P, size=5000, dtype=np.uint64)
    a[:3] = [P - 1, P - 1, 0]
    x[:3] = [P - 1, 1, P - 1]
    got = _mulmod(a, x).tolist()
    assert got == [int(ai) * int(xi) % P for ai, xi in zip(a.tolist(), x.tolist())]


def test_coefficient_ranges_and_shape():
    mh = MinHasher(num_perm=64, seed=5)
    assert mh.a.dtype == np.uint64 and mh.b.dtype == np.uint64
    assert int(mh.a.min()) >= 1 and int(mh.a.max()) <= P - 1 and int(mh.b.max()) <= P - 1
    sig = mh.signature({1, 2})
    assert sig.shape == (64,) and sig.dtype == np.uint64 and int(sig.max()) < P


def test_identical_sets_estimate_one():
    mh = MinHasher()
    s = set(range(1000, 1300))
    assert mh.estimate_jaccard(mh.signature(s), mh.signature(set(s))) == 1.0


def test_disjoint_large_sets_estimate_below_005():
    mh = MinHasher()
    a = set(range(0, 5000))
    b = set(range(10_000, 15_000))
    assert mh.estimate_jaccard(mh.signature(a), mh.signature(b)) < 0.05


def test_constructed_half_similarity_within_three_standard_errors():
    rng = np.random.default_rng(11)
    pool = [int(v) for v in rng.choice(2 ** 40, size=400, replace=False)]
    shared = round(400 * 0.5 / 1.5)                      # 133 shared of 200 each
    a = set(pool[:200])
    b = set(pool[:shared]) | set(pool[200:200 + 200 - shared])
    true_j = len(a & b) / len(a | b)
    mh = MinHasher(num_perm=128, seed=42)
    est = mh.estimate_jaccard(mh.signature(a), mh.signature(b))
    assert abs(est - true_j) <= 3 * math.sqrt(0.25 / 128)
    assert round(3 * math.sqrt(0.25 / 128), 4) == 0.1326


def test_seed_reproducibility():
    s = set(range(50))
    assert np.array_equal(MinHasher(seed=9).signature(s), MinHasher(seed=9).signature(s))
    assert not np.array_equal(MinHasher(seed=9).signature(s), MinHasher(seed=10).signature(s))


def test_signatures_matrix_and_shape_check():
    mh = MinHasher(num_perm=8)
    m = mh.signatures([{1}, {2, 3}])
    assert m.shape == (2, 8)
    with pytest.raises(ValueError):
        mh.estimate_jaccard(m[0], m[0][:4])
    with pytest.raises(ValueError):
        MinHasher(num_perm=0)



# ============================================================================
# From the Week 14/15 test_lsh.py
# ============================================================================


def test_threshold_anchors():
    assert round(threshold(16, 8), 6) == 0.707107
    assert round(threshold(32, 4), 6) == 0.420448


@pytest.mark.parametrize("s, expected", [(0.1, 0.003195), (0.3, 0.229145), (0.5, 0.873211), (0.7, 0.999847)])
def test_collision_probability_b32_r4(s, expected):
    assert round(collision_probability(s, 32, 4), 6) == expected


@pytest.mark.parametrize("s, expected", [(0.5, 0.060702), (0.7, 0.613268), (0.8, 0.947049)])
def test_collision_probability_b16_r8(s, expected):
    assert round(collision_probability(s, 16, 8), 6) == expected


def test_identical_signatures_always_collide():
    mh = MinHasher(seed=1)
    rng = np.random.default_rng(2)
    idx = LSHIndex()
    for i in range(50):
        sig = mh.signature({int(v) for v in rng.integers(0, 2 ** 63, size=100)})
        idx.insert(2 * i, sig)
        idx.insert(2 * i + 1, sig.copy())
    pairs = idx.candidate_pairs()
    assert all((2 * i, 2 * i + 1) in pairs for i in range(50))


def test_candidate_pairs_have_no_self_pairs_or_duplicates():
    idx = LSHIndex(num_perm=4, bands=2, rows=2)
    same = np.array([1, 2, 3, 4], dtype=np.uint64)
    for key in (3, 1, 2):
        idx.insert(key, same)
    pairs = idx.candidate_pairs()
    assert pairs == {(1, 2), (1, 3), (2, 3)}
    assert all(u < v for u, v in pairs)
    assert len(pairs) == len(set(pairs))


def test_bands_are_independent_tables():
    idx = LSHIndex(num_perm=4, bands=2, rows=2)
    idx.insert("a", np.array([1, 2, 3, 4], dtype=np.uint64))
    idx.insert("b", np.array([3, 4, 1, 2], dtype=np.uint64))  # same rows, different bands
    assert idx.candidate_pairs() == set()


def test_query_returns_bucket_mates():
    idx = LSHIndex(num_perm=4, bands=2, rows=2)
    idx.insert("a", np.array([1, 2, 3, 4], dtype=np.uint64))
    idx.insert("b", np.array([9, 9, 3, 4], dtype=np.uint64))
    idx.insert("c", np.array([7, 7, 7, 7], dtype=np.uint64))
    assert idx.query(np.array([1, 2, 0, 0], dtype=np.uint64)) == {"a"}
    assert idx.query(np.array([0, 0, 3, 4], dtype=np.uint64)) == {"a", "b"}
    assert idx.largest_bucket() == 2 and idx.size == 3



# ============================================================================
# From the Week 14/15 test_verify_and_clusters.py
# ============================================================================


def test_jaccard_values():
    assert jaccard({1, 2, 3}, {2, 3, 4}) == 0.5
    assert jaccard({1, 2}, {1, 2}) == 1.0
    assert jaccard({1}, {2}) == 0.0
    assert jaccard(set(), set()) == 1.0
    assert jaccard({1, 2, 3, 4}, {1}) == 0.25


TOY = [
    Document("t0", "the cat sat on the mat today"),
    Document("t1", "the cat sat on the mat today"),        # identical to t0
    Document("t2", "the cat sat on the mat yesterday"),    # one word changed
    Document("t3", "a completely different sentence about dogs"),
    Document("t4", "another unrelated line of text here"),
    Document("t5", "a completely different sentence about cats"),
]


def test_brute_force_on_toy_corpus():
    sets = [shingles(normalize(d.text), 2) for d in TOY]
    # t0/t1 identical; t0-t2 share 5 of 7 bigrams (J = 5/7); t3-t5 share 4 of 6 (J = 4/6)
    pairs = brute_force_pairs(sets, 0.6)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1), (0, 2), (1, 2), (3, 5)]
    assert pairs[0][2] == 1.0
    assert pairs[1][2] == pytest.approx(5 / 7)
    assert pairs[3][2] == pytest.approx(4 / 6)
    assert [(i, j) for i, j, _ in brute_force_pairs(sets, 0.7)] == [(0, 1), (0, 2), (1, 2)]


def test_verify_pairs_filters_and_orders():
    sets = [{1, 2, 3}, {1, 2, 3}, {7, 8}]
    assert verify_pairs({(1, 0), (2, 0)}, sets, 0.7) == [(0, 1, 1.0)]
    assert verify_pairs([], sets, 0.0) == []


def test_union_find_anchor_and_properties():
    uf = UnionFind(6)
    assert uf.union(0, 1) and uf.union(1, 2) and uf.union(3, 4)
    assert not uf.union(2, 0)
    assert uf.groups() == [[0, 1, 2], [3, 4]]
    assert uf.find(2) == uf.find(0) and uf.find(5) == 5
    assert UnionFind(0).groups() == []
    with pytest.raises(ValueError):
        UnionFind(-1)


def test_union_by_size_keeps_trees_shallow():
    uf = UnionFind(1024)
    for i in range(1, 1024):
        uf.union(0, i)
    assert uf.groups() == [list(range(1024))]
    assert max(uf.size) == 1024


def test_metrics():
    assert precision_recall([(0, 1), (2, 3)], [(1, 0), (4, 5)]) == (0.5, 0.5, 0.5)
    assert precision_recall([], []) == (1.0, 1.0, 1.0)
    assert precision_recall([], [(0, 1)]) == (1.0, 0.0, 0.0)
    assert precision_recall([(0, 1)], []) == (0.0, 1.0, 0.0)
    assert reduction_ratio(0, 10) == 1.0
    assert reduction_ratio(45, 10) == 0.0
    assert reduction_ratio(0, 1) == 1.0



# ============================================================================
# From the Week 14/15 test_prefix_filter.py
# ============================================================================


THRESHOLDS = (0.0, 0.05, 0.1, 0.25, 1 / 3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0)


def random_corpus(rng):
    """A small corpus with heavy overlap: sets drawn from a small universe, some copied and edited."""
    n = rng.randint(0, 25)
    universe = rng.randint(3, 40)
    sets = []
    for _ in range(n):
        if sets and rng.random() < 0.35:
            base = set(rng.choice(sets))
            for _ in range(rng.randint(0, 3)):
                if base and rng.random() < 0.5:
                    base.discard(rng.choice(sorted(base)))
                else:
                    base.add(rng.randrange(universe))
            sets.append(base)
        else:
            sets.append(set(rng.sample(range(universe), rng.randint(0, min(universe, 12)))))
    return sets


def test_prefix_filter_equals_brute_force_on_200_seeded_random_corpora():
    for seed in range(200):
        rng = random.Random(seed)
        sets = random_corpus(rng)
        t = rng.choice(THRESHOLDS)
        assert prefix_filter_pairs(sets, t) == brute_force_pairs(sets, t), f"seed {seed}, t {t}"


@pytest.mark.parametrize("t", [0.3, 0.5, 0.7, 0.9])
def test_prefix_filter_equals_brute_force_on_a_generated_corpus(t):
    docs = generate_corpus(n_base=60, seed=11)
    sets = [shingles(normalize(d.text), 5) for d in docs]
    stats = {}
    assert prefix_filter_pairs(sets, t, stats) == brute_force_pairs(sets, t)
    n = len(sets)
    assert stats["candidates"] < n * (n - 1) // 2          # it did skip pairs



# ============================================================================
# From the Week 14/15 test_simhash.py
# ============================================================================


def test_fingerprint_matches_bit_by_bit_reference():
    rng = np.random.default_rng(5)
    for size in (0, 1, 2, 3, 10, 64, 250):
        s = {int(v) for v in rng.integers(0, 2 ** 64, size=size, dtype=np.uint64)}
        assert fingerprint(s) == reference_fingerprint(s)


def test_hamming_matches_reference():
    rng = random.Random(9)
    for _ in range(500):
        a, b = rng.getrandbits(64), rng.getrandbits(64)
        assert hamming(a, b) == hamming_reference(a, b)
    assert hamming(5, 5) == 0 and hamming(0, 2 ** 64 - 1) == 64


def test_pigeonhole_tables_find_every_pair_within_k_bits():
    rng = random.Random(3)
    base = [rng.getrandbits(64) for _ in range(60)]
    prints = list(base)
    for b in base[:40]:                                   # planted near copies, 0..6 flipped bits
        flipped = b
        for bit in rng.sample(range(64), rng.randint(0, 6)):
            flipped ^= 1 << bit
        prints.append(flipped)
    for k in (0, 1, 3, 5):
        expected = {(i, j) for i in range(len(prints)) for j in range(i + 1, len(prints))
                    if hamming(prints[i], prints[j]) <= k}
        assert candidate_pairs(prints, k) == expected


def test_block_bounds():
    assert block_bounds(0) == [(0, 64)]
    assert block_bounds(3) == [(0, 16), (16, 32), (32, 48), (48, 64)]
    assert sum(e - s for s, e in block_bounds(7)) == 64
    with pytest.raises(ValueError):
        block_bounds(64)


def test_similar_sets_have_close_fingerprints():
    rng = random.Random(1)
    a = {rng.getrandbits(64) for _ in range(300)}
    b = set(list(a)[:290]) | {rng.getrandbits(64) for _ in range(10)}
    c = {rng.getrandbits(64) for _ in range(300)}
    assert hamming(fingerprint(a), fingerprint(b)) < hamming(fingerprint(a), fingerprint(c))



# ============================================================================
# From the Week 14/15 test_bloom_bucket.py
# ============================================================================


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



# ============================================================================
# From the Week 14/15 test_pipeline.py
# ============================================================================


def handmade_corpus(seed=3, n_base=40):
    """Random word documents plus lightly edited copies (built here, independent of synthetic.py)."""
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(3000)]
    docs = []
    for b in range(n_base):
        words = [rng.choice(vocab) for _ in range(rng.randint(80, 160))]
        docs.append(words)
        if b % 3 == 0:
            copy = list(words)
            for _ in range(rng.randint(0, 3)):
                copy[rng.randrange(len(copy))] = rng.choice(vocab)
            docs.append(copy)
    rng.shuffle(docs)
    return [Document(f"doc_{i:05d}", " ".join(w)) for i, w in enumerate(docs)]


def test_pipeline_pairs_are_exact_and_recall_is_high():
    docs = handmade_corpus()
    pipe = NearDupPipeline(threshold=0.7)
    result = pipe.run(docs)
    truth = brute_force_pairs(pipe.shingle_all(docs), 0.7)
    assert truth, "the corpus must contain planted near-duplicates"
    truth_j = {(i, j): v for i, j, v in truth}
    for i, j, v in result.pairs:
        assert truth_j[(i, j)] == v
    precision, recall, _ = precision_recall(result.pairs, truth)
    assert precision == 1.0
    assert recall >= 0.9
    assert set(result.stage_seconds) == set(STAGES)
    assert result.num_candidates >= len(result.pairs)
    assert all(len(c) >= 2 for c in result.clusters)


def test_each_stage_logs_one_info_line(caplog):
    docs = handmade_corpus(n_base=10)
    logger = logging.getLogger("neardup.test_pipeline")
    with caplog.at_level(logging.INFO, logger="neardup.test_pipeline"):
        NearDupPipeline(logger=logger).run(docs)
    messages = [r.getMessage() for r in caplog.records if r.name == "neardup.test_pipeline"]
    assert [m.split(":")[0] for m in messages] == list(STAGES)


def test_memory_measurement_is_optional():
    docs = handmade_corpus(n_base=5)
    assert NearDupPipeline().run(docs).peak_kib is None
    assert NearDupPipeline().run(docs, measure_memory=True).peak_kib > 0


def test_cluster_ids_and_bad_banding():
    docs = [Document("a", "x y z w v u t s"), Document("b", "x y z w v u t s"), Document("c", "q r")]
    result = NearDupPipeline(k=3).run(docs)
    assert result.cluster_ids() == [["a", "b"]]
    try:
        NearDupPipeline(bands=10, rows=10)
    except ValueError:
        pass
    else:
        raise AssertionError("bands * rows != num_perm must raise")


def test_on_a_60_document_synthetic_corpus():
    from utils.synthetic import generate_corpus

    docs = generate_corpus(n_base=37, dup_fraction=0.25, seed=2)   # exactly 60 documents
    assert len(docs) == 60
    pipe = NearDupPipeline(threshold=0.7)
    result = pipe.run(docs)
    truth = brute_force_pairs(pipe.shingle_all(docs), 0.7)
    assert truth
    truth_j = {(i, j): v for i, j, v in truth}
    assert all(truth_j[(i, j)] == v for i, j, v in result.pairs)
    precision, recall, _ = precision_recall(result.pairs, truth)
    assert precision == 1.0 and recall >= 0.9



# ============================================================================
# From the Week 14/15 test_config_datasets.py
# ============================================================================


PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))




def test_default_config_loads(config):
    assert config["seed"] == 42 and config["pipeline"]["bands"] * config["pipeline"]["rows"] == 128
    assert pipeline_kwargs(config)["seed"] == 42
    assert config["experiments"]["trials"] == 3


@pytest.mark.parametrize("path, value, message", [
    (("pipeline", "bands"), 30, "must equal pipeline.num_perm"),
    (("pipeline", "threshold"), 1.5, "threshold must be in"),
    (("pipeline", "method"), "magic", "pipeline.method must be one of"),
    (("data", "default_dataset"), "web", "default_dataset must be one of"),
    (("pipeline", "max_bucket"), 1, "max_bucket must be null"),
    (("experiments", "trials"), 0, "trials must be at least 1"),
    (("pipeline", "k"), "five", "pipeline.k must be int"),
    (("pipeline", "exact_prefilter"), "yes", "exact_prefilter must be bool"),
])
def test_validation_errors(config, path, value, message):
    bad = copy.deepcopy(config)
    bad[path[0]][path[1]] = value
    with pytest.raises(ConfigError, match=message):
        validate(bad)


def test_hardware_and_quick(config):
    resolved = resolve_hardware(config)
    assert all(v != "auto" for v in resolved["hardware"].values())
    assert resolved["hardware"]["cpu_count"] >= 1
    small = quick(config)
    assert max(small["experiments"]["E1"]["sizes"]) <= 400 and small["experiments"]["trials"] == 1
    assert config["experiments"]["trials"] == 3                           # the original is untouched


def test_synthetic_and_tsv_loaders(config):
    assert len(synthetic_of_size(137, seed=3)) == 137
    assert synthetic_of_size(50, seed=3) == synthetic_of_size(50, seed=3)
    assert len(load_dataset("synthetic", config)) == 581                 # the configured n_base = 400 corpus
    tsv = load_dataset("tsv", config, path=os.path.join(PROJECT, "data", "synthetic_corpus.tsv"))
    assert len(tsv) == 581 and tsv[0].doc_id == "doc_00000"
    with pytest.raises(ValueError):
        load_dataset("web", config)


def test_newsgroups_failure_is_reported(monkeypatch, tmp_path):
    import sklearn.datasets

    def broken(**kwargs):
        raise OSError("no network")

    monkeypatch.setattr(sklearn.datasets, "fetch_20newsgroups", broken)
    with pytest.raises(DatasetUnavailable, match="could not be loaded"):
        datasets.load_newsgroups(str(tmp_path))


@pytest.mark.skipif(not os.path.isfile(os.path.join(PROJECT, "data", "cache", "20news-bydate_py3.pkz")),
                    reason="20 Newsgroups is not cached (it is downloaded on first use, never committed)")
def test_newsgroups_loads_from_cache(config):
    config["data"]["cache_dir"] = os.path.join(PROJECT, "data", "cache")
    docs = load_dataset("newsgroups", config, n=25)
    assert len(docs) == 25 and docs[0].doc_id == "ng_00000" and docs[0].text


def test_main_run_with_config_options(tmp_path, capsys):
    log = tmp_path / "run.log"
    assert main(["run", "--dataset", "synthetic", "--method", "prefix", "--exact-prefilter",
                 "--log-file", str(log)]) == 0
    out = capsys.readouterr().out
    assert "method             prefix" in out and "exact duplicates" in out
    assert "verify:" in log.read_text()
    assert main(["generate", "--out", str(tmp_path / "g.tsv"), "--n-base", "8", "--seed", "1"]) == 0



# ============================================================================
# From the Week 14/15 test_smoke.py
# ============================================================================


def cli(*args, cwd):
    return subprocess.run([sys.executable, os.path.join(PROJECT, "src", "main.py"), *args], cwd=cwd,
                          capture_output=True, text=True)


def test_generate_and_run_exit_zero(tmp_path):
    corpus = tmp_path / "tiny.tsv"
    gen = cli("generate", "--out", str(corpus), "--n-base", "12", "--seed", "3", cwd=tmp_path)
    assert gen.returncode == 0, gen.stderr
    assert "wrote" in gen.stdout
    run = cli("run", "--corpus", str(corpus), "--memory", cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    assert "verified pairs" in run.stdout and "peak memory" in run.stdout
    assert "sign:" in run.stderr                       # stage log lines go to stderr


def test_main_in_process(tmp_path, capsys):
    corpus = tmp_path / "c.tsv"
    assert main(["generate", "--out", str(corpus), "--n-base", "10"]) == 0
    assert len(load_tsv(str(corpus))) == len(generate_corpus(n_base=10))
    assert main(["run", "--corpus", str(corpus), "--bands", "16", "--rows", "8", "--log-level", "WARNING"]) == 0
    assert "candidate pairs" in capsys.readouterr().out


def test_generator_is_seeded_and_ids_hide_variants():
    a = generate_corpus(n_base=30, seed=5)
    assert a == generate_corpus(n_base=30, seed=5)
    assert a != generate_corpus(n_base=30, seed=6)
    assert [d.doc_id for d in a] == [f"doc_{i:05d}" for i in range(len(a))]
    assert 30 < len(a) <= 30 + 8 * 3


def test_bench_quick_writes_csvs_and_figures(tmp_path):
    import csv

    from utils.early_benchmark import COLUMNS

    out = tmp_path / "early_benchmark.csv"
    assert main(["early-bench", "--out", str(out), "--quick"]) == 0
    with open(out, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0].keys()) == COLUMNS
    assert {r["method"] for r in rows} >= {"brute_force", "lsh_b32_r4", "lsh_b16_r8"}
    assert all(float(r["precision"]) == 1.0 for r in rows if r["precision"])
    for name in ("s_curve.csv", "memory_per_document.csv", "s_curve.png", "runtime_scaling.png",
                 "candidates_vs_recall.png"):
        assert (tmp_path / name).exists()


# ============================================================================
# Week 15 additions: package isolation, reproducibility, memory helpers
# ============================================================================


def test_packages_are_the_capstones_own_not_the_course_src():
    import algorithms
    import data_structures
    import utils as capstone_utils

    src = os.path.join(PROJECT, "src")
    for module in (algorithms, data_structures, capstone_utils):
        assert os.path.abspath(module.__file__).startswith(src + os.sep), module.__file__
    assert "src.utils" not in sys.modules                       # the course's top-level package is never imported


@pytest.mark.parametrize("method", METHODS)
def test_same_seed_gives_an_identical_pipeline_result(method):
    docs = generate_corpus(n_base=50, seed=21)
    first = NearDupPipeline(method=method, seed=5, exact_prefilter=True).run(docs)
    second = NearDupPipeline(method=method, seed=5, exact_prefilter=True).run(generate_corpus(n_base=50, seed=21))
    assert first == second                                       # timings and memory are not compared
    assert first.stage_seconds and first.pairs == second.pairs


def test_memory_helpers():
    from utils.memory import peak_kib, retained_kib

    result, peak = peak_kib(lambda: list(range(50_000)))
    assert len(result) == 50_000 and peak > 300
    kept_obj, kept, peak2 = retained_kib(lambda: bytearray(2 << 20))
    assert len(kept_obj) == 2 << 20 and kept >= 2048 and peak2 >= kept


# ---------------------------------------------------------------- Week 15 experiments
from utils.config import quick as quick_config  # noqa: E402
from utils.experiments import aggregate, fit_slope, recall_precision, run_experiments  # noqa: E402


def test_pipeline_reuses_precomputed_shingle_sets():
    docs = generate_corpus(n_base=60, seed=3)
    for method in METHODS:
        pipe = NearDupPipeline(method=method)
        assert pipe.run(docs, shingle_sets=pipe.shingle_all(docs)) == pipe.run(docs)
    with pytest.raises(ValueError):
        NearDupPipeline().run(docs, shingle_sets=[set()])
    with pytest.raises(ValueError):
        NearDupPipeline(exact_prefilter=True).run(docs, shingle_sets=NearDupPipeline().shingle_all(docs))


def test_experiment_helpers():
    assert recall_precision({(0, 1), (2, 3)}, {(0, 1)}) == (1.0, 0.5)
    assert fit_slope([10], [1.0]) is None
    assert abs(fit_slope([1e3, 1e4, 1e5], [1.0, 10.0, 100.0]) - 1.0) < 1e-9
    rows = [{"n": 1, "trial": 0, "seconds": 2.0, "pairs": 3}, {"n": 1, "trial": 1, "seconds": 4.0, "pairs": 4}]
    out = aggregate(rows, ["n"])[0]
    assert out["seconds_median"] == 3.0 and out["trials_agree"] is False


def test_quick_experiments_write_raw_and_processed_csvs(config, tmp_path):
    cfg = quick_config(config)
    cfg["experiments"]["E1"]["sizes"] = [150, 300]
    elapsed = run_experiments(cfg, str(tmp_path), only=["E1", "E2", "E6"], quick=True)
    assert set(elapsed) == {"E1", "E2", "E6"}
    for name in ("raw/E1.csv", "raw/E2.csv", "raw/E6.csv", "raw/environment.csv", "processed/E1.csv",
                 "processed/E1_slopes.csv", "processed/E2_s_curve.csv", "processed/caps.csv"):
        assert (tmp_path / name).is_file(), name
    import pandas as pd

    e1 = pd.read_csv(tmp_path / "processed" / "E1.csv")
    assert set(e1.method) == {"brute", "prefix", "lsh", "simhash"}
    assert (e1[e1.method == "brute"].prefix_equals_brute.astype(str) == "True").all()
    assert (e1.precision.dropna() == 1.0).all()          # undefined (empty) when nothing was found
    with pytest.raises(ValueError):
        run_experiments(cfg, str(tmp_path), only=["E9"])
