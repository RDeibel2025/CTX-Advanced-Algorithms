"""LSH banding: s-curve anchors, validation, collisions, candidate pairs."""

import numpy as np
import pytest

from algorithms.lsh import LSHIndex, collision_probability, threshold
from algorithms.minhash import MinHasher


def test_threshold_anchors():
    assert round(threshold(16, 8), 6) == 0.707107
    assert round(threshold(32, 4), 6) == 0.420448


@pytest.mark.parametrize("s, expected", [(0.1, 0.003195), (0.3, 0.229145), (0.5, 0.873211), (0.7, 0.999847)])
def test_collision_probability_b32_r4(s, expected):
    assert round(collision_probability(s, 32, 4), 6) == expected


@pytest.mark.parametrize("s, expected", [(0.5, 0.060702), (0.7, 0.613268), (0.8, 0.947049)])
def test_collision_probability_b16_r8(s, expected):
    assert round(collision_probability(s, 16, 8), 6) == expected


def test_bands_times_rows_must_equal_num_perm():
    with pytest.raises(ValueError):
        LSHIndex(num_perm=128, bands=30, rows=4)
    with pytest.raises(ValueError):
        LSHIndex(num_perm=0, bands=0, rows=4)
    LSHIndex(num_perm=128, bands=16, rows=8)


def test_signature_shape_checked():
    with pytest.raises(ValueError):
        LSHIndex(num_perm=8, bands=2, rows=4).insert(0, np.zeros(7, dtype=np.uint64))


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
