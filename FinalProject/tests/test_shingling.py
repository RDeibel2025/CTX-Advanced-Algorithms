"""Word shingling: the spec anchors, determinism across processes, set semantics."""

import os
import subprocess
import sys

import numpy as np
import pytest

from algorithms.minhash import MinHasher
from algorithms.shingling import shingle_hash, shingles

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def test_anchor_counts():
    tokens = "a b c d e f".split()
    assert len(shingles(tokens, 3)) == 4
    assert len(shingles(tokens, 6)) == 1
    assert len(shingles(tokens, 7)) == 1


def test_short_and_empty_documents():
    assert shingles([], 5) == set()
    assert shingles(["a", "b"], 5) == {shingle_hash(["a", "b"])}
    assert shingles("a b c d e".split(), 5) == {shingle_hash("a b c d e".split())}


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


def test_bad_k():
    with pytest.raises(ValueError):
        shingles(["a"], 0)
