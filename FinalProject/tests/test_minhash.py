"""MinHash: vectorized vs Python reference, estimates, seeding."""

import math

import numpy as np
import pytest

from algorithms.minhash import P, MinHasher, _mulmod, reference_signature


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


def test_empty_sets_use_the_sentinel_and_estimate_one():
    mh = MinHasher(num_perm=32)
    e = mh.signature(set())
    assert e.tolist() == [P] * 32
    assert mh.estimate_jaccard(e, mh.signature([])) == 1.0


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
