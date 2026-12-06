"""Word k-shingles hashed to 64-bit integers.

A document becomes the set of its contiguous ``k``-word windows (Broder,
1997). Each window is hashed with ``blake2b`` to 8 bytes, read as an unsigned
big-endian integer, so the same window gets the same value in every process
and on every machine. The builtin ``hash()`` is never used: it is salted per
process for strings.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import hashlib
from typing import Sequence, Set


def shingle_hash(words: Sequence[str]) -> int:
    """Hash one window of words to a 64-bit unsigned integer.

    Args:
        words: The window's tokens.

    Returns:
        ``int.from_bytes(blake2b(" ".join(words), digest_size=8), "big")``.

    Examples:
        >>> 0 <= shingle_hash(["a", "b", "c"]) < 2 ** 64
        True
    """
    digest = hashlib.blake2b(" ".join(words).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def shingles(tokens: Sequence[str], k: int = 5) -> Set[int]:
    """Return the set of hashed ``k``-word windows of ``tokens``.

    A document shorter than ``k`` tokens gives the single shingle of all its
    tokens, so short documents still have a set to compare; no tokens give
    the empty set.

    Args:
        tokens: The normalized tokens.
        k: The window length in words, ``k >= 1``.

    Returns:
        A set of 64-bit integers.

    Raises:
        ValueError: If ``k < 1``.

    Time Complexity:
        O(L * k) for L tokens (each window is joined and hashed).

    Space Complexity:
        O(L) integers.

    Examples:
        >>> toks = "a b c d e f".split()
        >>> len(shingles(toks, 3)), len(shingles(toks, 6)), len(shingles(toks, 7))
        (4, 1, 1)
        >>> shingles([], 5)
        set()
    """
    if not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    if not tokens:
        return set()
    if len(tokens) < k:
        return {shingle_hash(tokens)}
    return {shingle_hash(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}
