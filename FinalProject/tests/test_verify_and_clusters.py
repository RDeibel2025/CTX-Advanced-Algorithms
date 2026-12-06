"""Exact Jaccard, brute force on a toy corpus, union-find, metrics."""

import pytest

from data_structures.union_find import UnionFind
from utils.ingest import Document, normalize
from utils.metrics import precision_recall, reduction_ratio
from algorithms.shingling import shingles
from algorithms.verify import brute_force_pairs, jaccard, verify_pairs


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
