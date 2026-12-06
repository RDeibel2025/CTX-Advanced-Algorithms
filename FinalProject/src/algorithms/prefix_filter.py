"""Prefix-filter exact similarity join: all pairs with Jaccard >= t, without comparing every pair.

This is the exact all-pairs method of the similarity-join literature
(Chaudhuri, Ganti & Kaushik, 2006; Bayardo, Ma & Srikant, 2007). It returns
exactly the pairs and Jaccard values that :func:`algorithms.verify.brute_force_pairs`
returns, so it serves as ground truth on corpora too large for brute force.

Method:

1. Order every shingle by its global document frequency, rarest first, with
   ties broken by the shingle value, so the order is deterministic.
2. Sort each set by that order. For threshold t, a set S needs an overlap of
   at least ``alpha = ceil(t |S|)`` with any partner T where ``J(S, T) >= t``,
   because ``|S & T| >= t |S | T| >= t |S|``. Its **prefix** is its first
   ``|S| - alpha + 1`` tokens.
3. **Why the prefix is enough (pigeonhole).** If ``|S & T| >= alpha`` for
   both sets' alphas, the part of S after its prefix holds only ``alpha - 1``
   tokens, so at least one shared token lies in S's prefix; the same holds
   for T. Let s be the shared token that comes first in the global order.
   Each prefix is the first part of its set in that order and already
   contains a shared token, so it contains s as well: the two prefixes share
   s. Indexing prefixes in an inverted index therefore finds every pair.
4. **Length filter.** ``J(S, T) <= min(|S|, |T|) / max(|S|, |T|)``, so a
   pair with ``|T| < t |S|`` (for ``|T| <= |S|``) is skipped.
5. Every remaining candidate is verified with exact Jaccard similarity.

Rarest-first ordering keeps prefixes made of rare shingles, which few
documents share, so candidate lists stay short. The worst case is still
O(n^2) pairs, when every prefix token is common to most documents.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

from algorithms.verify import Pair, verify_pairs

_EPS = 1e-9


def prefix_length(size: int, threshold: float) -> int:
    """Return the prefix length ``size - ceil(t * size) + 1`` (at least 1, at most ``size``).

    The tolerance keeps a product such as ``0.7 * 10 = 7.000000000000001``
    from rounding the required overlap up, which would shorten the prefix and
    could lose a pair.

    Examples:
        >>> prefix_length(10, 0.7), prefix_length(10, 1.0), prefix_length(3, 0.5)
        (4, 1, 2)
    """
    if size <= 0:
        return 0
    alpha = math.ceil(threshold * size - _EPS)
    return max(1, min(size, size - alpha + 1))


def prefix_candidates(shingle_sets: Sequence[Set[int]], threshold: float,
                      stats: Optional[Dict[str, int]] = None) -> Set[Tuple[int, int]]:
    """Return the candidate pairs the prefix and length filters keep: every pair with ``J >= t`` and some others.

    Args:
        shingle_sets: The shingle set of every document, by index.
        threshold: The Jaccard threshold t.
        stats: If given, filled with ``candidates``, ``prefix_tokens`` (index
            entries) and ``distinct_tokens``.

    Returns:
        Index pairs ``(i, j)`` with ``i < j``.

    Time Complexity:
        O(L log L) to order the L shingles of the corpus plus the inverted-index
        work; O(n^2) in the worst case.

    Examples:
        >>> sorted(prefix_candidates([{1, 2, 3, 4}, {1, 2, 3, 5}, {7, 8}, set(), set()], 0.6))
        [(0, 1), (3, 4)]
    """
    n = len(shingle_sets)
    if stats is not None:
        stats.update(candidates=0, prefix_tokens=0, distinct_tokens=0)
    if threshold <= 0:
        # Every pair qualifies (J >= 0 always), including pairs that share no
        # token, which no index can find: every pair is a candidate.
        out = {(i, j) for i in range(n) for j in range(i + 1, n)}
        if stats is not None:
            stats["candidates"] = len(out)
        return out
    if threshold > 1:
        return set()

    cands: Set[Tuple[int, int]] = set()
    empty = [i for i in range(n) if not shingle_sets[i]]
    # Two empty sets have J = 1 by definition; an empty and a non-empty set have J = 0.
    cands.update((a, b) for x, a in enumerate(empty) for b in empty[x + 1:])

    df: Counter = Counter()
    for s in shingle_sets:
        df.update(s)
    index: Dict[int, List[int]] = defaultdict(list)
    sizes = [len(s) for s in shingle_sets]
    prefix_tokens = 0
    for i, s in enumerate(shingle_sets):
        size = sizes[i]
        if size == 0:
            continue
        ordered = sorted(s, key=lambda tok: (df[tok], tok))
        prefix = ordered[:prefix_length(size, threshold)]
        for tok in prefix:
            for j in index[tok]:
                small, large = (size, sizes[j]) if size <= sizes[j] else (sizes[j], size)
                if small >= threshold * large - _EPS:            # length filter
                    cands.add((j, i))
        for tok in prefix:
            index[tok].append(i)
        prefix_tokens += len(prefix)
    if stats is not None:
        stats.update(candidates=len(cands), prefix_tokens=prefix_tokens, distinct_tokens=len(df))
    return cands


def prefix_filter_pairs(shingle_sets: Sequence[Set[int]], threshold: float,
                        stats: Optional[Dict[str, int]] = None) -> List[Pair]:
    """Return every pair ``(i, j, J)`` with ``i < j`` and ``J >= threshold``, exactly.

    The result equals ``brute_force_pairs(shingle_sets, threshold)``: the same
    pairs, the same J values, in the same ``(i, j)`` order.

    Args:
        shingle_sets: The shingle set of every document, by index.
        threshold: The Jaccard threshold t.
        stats: If given, filled as by :func:`prefix_candidates`.

    Returns:
        The qualifying pairs, sorted by ``(i, j)``.

    Time Complexity:
        O(L log L) to order the shingles, plus O(C |S|) to verify C
        candidates; O(n^2 |S|) in the worst case.

    Space Complexity:
        O(L) for the frequencies, the ordered sets and the inverted index.

    Examples:
        >>> prefix_filter_pairs([{1, 2, 3, 4}, {1, 2, 3, 5}, {7, 8}, set(), set()], 0.6)
        [(0, 1, 0.6), (3, 4, 1.0)]
    """
    return verify_pairs(prefix_candidates(shingle_sets, threshold, stats), shingle_sets, threshold)
