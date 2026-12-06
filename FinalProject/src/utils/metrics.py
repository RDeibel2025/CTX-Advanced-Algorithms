"""Quality and cost metrics on unordered document pairs.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Set, Tuple


def _pair_set(pairs: Iterable[Sequence]) -> Set[Tuple]:
    """Unordered pairs as sorted 2-tuples; extra fields (such as J) are ignored."""
    out = set()
    for p in pairs:
        a, b = p[0], p[1]
        out.add((a, b) if a <= b else (b, a))
    return out


def precision_recall(
    found: Iterable[Sequence], truth: Iterable[Sequence]
) -> Tuple[float, float, float]:
    """Return ``(precision, recall, f1)`` of ``found`` against ``truth`` as unordered pairs.

    Conventions for empty inputs: both empty gives (1.0, 1.0, 1.0); nothing
    found but some truth gives precision 1.0 (no false claims), recall 0.0;
    something found but no truth gives precision 0.0, recall 1.0. F1 is 0.0
    whenever precision + recall is 0.

    Examples:
        >>> precision_recall([(0, 1), (2, 3)], [(1, 0), (4, 5)])
        (0.5, 0.5, 0.5)
        >>> precision_recall([], [])
        (1.0, 1.0, 1.0)
        >>> precision_recall([(0, 1, 0.9)], [(0, 1, 0.9)])
        (1.0, 1.0, 1.0)
    """
    f, t = _pair_set(found), _pair_set(truth)
    if not f and not t:
        return 1.0, 1.0, 1.0
    hit = len(f & t)
    precision = hit / len(f) if f else 1.0
    recall = hit / len(t) if t else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def reduction_ratio(num_candidates: int, n: int) -> float:
    """Return ``1 - num_candidates / (n (n - 1) / 2)``: the share of all pairs never verified.

    For ``n < 2`` there are no pairs and the ratio is defined as 1.0.

    Examples:
        >>> reduction_ratio(45, 100)
        0.990909090909091
        >>> reduction_ratio(0, 1)
        1.0
    """
    total = n * (n - 1) / 2
    if total == 0:
        return 1.0
    return 1.0 - num_candidates / total
