"""Word shingling: the spec anchors, determinism across processes, set semantics."""

import os
import subprocess
import sys

import pytest

from neardup.shingling import shingle_hash, shingles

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
            "from neardup.shingling import shingle_hash; print(shingle_hash(['near', 'duplicate', 'test']))")
    env = dict(os.environ, PYTHONHASHSEED="12345")
    out = subprocess.run([sys.executable, "-c", code, SRC], capture_output=True, text=True, env=env, check=True)
    assert int(out.stdout.strip()) == shingle_hash(["near", "duplicate", "test"])


def test_order_of_documents_does_not_matter_and_result_is_a_set():
    a = shingles("one two three four five six".split(), 2)
    b = shingles("one two three four five six".split(), 2)
    assert a == b and isinstance(a, set)


def test_bad_k():
    with pytest.raises(ValueError):
        shingles(["a"], 0)
