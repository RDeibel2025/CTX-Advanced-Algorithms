"""Exact Jaccard similarity, candidate verification and the all-pairs baseline.

Verification is what makes the pipeline's output exact: every candidate pair
proposed by LSH is checked against the real shingle sets, so no pair below
the threshold is ever reported. :func:`brute_force_pairs` checks all
``n(n-1)/2`` pairs and is the ground truth for recall.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Set, Tuple

Pair = Tuple[int, int, float]


def jaccard(a: Set[int], b: Set[int]) -> float:
    """Return ``|A & B| / |A | B|``; two empty sets give 1.0.

    Examples:
        >>> jaccard({1, 2, 3}, {2, 3, 4})
        0.5
        >>> jaccard(set(), set()), jaccard({1}, set())
        (1.0, 0.0)
    """
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def verify_pairs(
    pairs: Iterable[Tuple[int, int]], shingle_sets: Sequence[Set[int]], threshold: float
) -> List[Pair]:
    """Keep the candidate pairs whose exact Jaccard similarity is at least ``threshold``.

    Args:
        pairs: Index pairs ``(i, j)``.
        shingle_sets: The shingle set of every document, by index.
        threshold: The similarity threshold t.

    Returns:
        ``(i, j, J)`` with ``i < j``, sorted by ``(i, j)``.

    Time Complexity:
        O(C |S|) for C candidates of set size |S|.

    Examples:
        >>> verify_pairs([(1, 0), (0, 2)], [{1, 2}, {1, 2}, {9}], 0.7)
        [(0, 1, 1.0)]
    """
    out: List[Pair] = []
    for i, j in pairs:
        if i > j:
            i, j = j, i
        value = jaccard(shingle_sets[i], shingle_sets[j])
        if value >= threshold:
            out.append((i, j, value))
    out.sort(key=lambda p: (p[0], p[1]))
    return out


def brute_force_pairs(shingle_sets: Sequence[Set[int]], threshold: float) -> List[Pair]:
    """Compare every pair of documents exactly: the ground truth.

    Time Complexity:
        O(n^2 |S|).

    Space Complexity:
        O(number of reported pairs).

    Examples:
        >>> brute_force_pairs([{1, 2}, {1, 2}, {2, 3}], 0.3)
        [(0, 1, 1.0), (0, 2, 0.3333333333333333), (1, 2, 0.3333333333333333)]
    """
    out: List[Pair] = []
    n = len(shingle_sets)
    sizes = [len(s) for s in shingle_sets]
    for i in range(n):
        a, size_a = shingle_sets[i], sizes[i]
        for j in range(i + 1, n):
            b = shingle_sets[j]
            if not a and not b:
                value = 1.0
            else:
                inter = len(a & b)
                value = inter / (size_a + sizes[j] - inter)
            if value >= threshold:
                out.append((i, j, value))
    return out
