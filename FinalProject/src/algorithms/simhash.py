"""SimHash baseline (proposal experiment E4): 64-bit Charikar fingerprints with pigeonhole tables.

**Fingerprint.** Each document's hashed shingles (the same 64-bit values the
other methods use) vote on every bit: a shingle adds +1 to bit i if its bit i
is set and -1 otherwise, and the fingerprint bit is 1 when the vote is
positive (Charikar, 2002). This is the unweighted SimHash.

**What it approximates.** For two documents the probability that a
fingerprint bit differs grows with the angle between their 0/1 shingle
vectors, so the Hamming distance approximates **cosine similarity**, not
Jaccard similarity. That is why SimHash is a baseline here: a Jaccard
threshold maps to a range of Hamming distances, not to one value.

**Candidates (Manku et al., 2007).** A pair is a candidate when its
fingerprints differ in at most ``k_bits`` bits. Split the 64 bits into
``k_bits + 1`` contiguous blocks: ``k_bits`` differing bits can touch at most
``k_bits`` blocks, so a pair within ``k_bits`` agrees exactly on at least one
block (pigeonhole). Bucketing every fingerprint by each block value therefore
finds every such pair; the Hamming distance is then checked, and the pipeline
verifies the survivors with exact Jaccard similarity like LSH.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np

BITS = 64
_SHIFTS = np.arange(BITS, dtype=np.uint64)


def fingerprint(shingle_set: Iterable[int]) -> int:
    """Return the 64-bit unweighted SimHash of a set of 64-bit integers (0 for the empty set).

    Time Complexity:
        O(64 |S|), vectorized.

    Examples:
        >>> fingerprint(set())
        0
        >>> fingerprint({1, 2, 3}) == fingerprint({3, 2, 1})
        True
        >>> fingerprint({0xFFFFFFFFFFFFFFFF})
        18446744073709551615
    """
    values = np.fromiter(shingle_set, dtype=np.uint64)
    if values.size == 0:
        return 0
    bits = (values[:, None] >> _SHIFTS) & np.uint64(1)
    ones = bits.sum(axis=0)
    positive = (2 * ones) > values.size                  # vote > 0 means more 1s than 0s
    return int.from_bytes(np.packbits(positive, bitorder="little").tobytes(), "little")


def reference_fingerprint(shingle_set: Iterable[int]) -> int:
    """Pure-Python SimHash, bit by bit (the test reference).

    Examples:
        >>> reference_fingerprint({5}) == fingerprint({5})
        True
    """
    votes = [0] * BITS
    for value in shingle_set:
        for i in range(BITS):
            votes[i] += 1 if (value >> i) & 1 else -1
    return sum(1 << i for i in range(BITS) if votes[i] > 0)


def fingerprints(shingle_sets: Sequence[Iterable[int]]) -> List[int]:
    """Return the fingerprint of every set, by index."""
    return [fingerprint(s) for s in shingle_sets]


def hamming(a: int, b: int) -> int:
    """Return the number of differing bits between two 64-bit fingerprints.

    Examples:
        >>> hamming(0b1011, 0b0010), hamming(0, 2 ** 64 - 1)
        (2, 64)
    """
    return (a ^ b).bit_count()


def hamming_reference(a: int, b: int) -> int:
    """Count differing bits one position at a time (the test reference)."""
    return sum(((a >> i) & 1) != ((b >> i) & 1) for i in range(BITS))


def block_bounds(k_bits: int) -> List[Tuple[int, int]]:
    """Split the 64 bit positions into ``k_bits + 1`` contiguous blocks ``[start, end)`` of near-equal size.

    Raises:
        ValueError: Unless ``0 <= k_bits < 64``.

    Examples:
        >>> block_bounds(3)
        [(0, 16), (16, 32), (32, 48), (48, 64)]
        >>> [e - s for s, e in block_bounds(4)]
        [13, 13, 13, 13, 12]
    """
    if not isinstance(k_bits, int) or not 0 <= k_bits < BITS:
        raise ValueError(f"k_bits must be an integer in [0, 63], got {k_bits!r}")
    blocks = k_bits + 1
    base, extra = divmod(BITS, blocks)
    bounds, start = [], 0
    for b in range(blocks):
        width = base + (1 if b < extra else 0)
        bounds.append((start, start + width))
        start += width
    return bounds


def candidate_pairs(prints: Sequence[int], k_bits: int = 3,
                    stats: Dict[str, int] | None = None) -> Set[Tuple[int, int]]:
    """Return every index pair whose fingerprints differ in at most ``k_bits`` bits.

    Pairs that share a block value are bucket-mates; each is checked once
    for its full Hamming distance.

    Args:
        prints: Fingerprints by document index.
        k_bits: The Hamming radius.
        stats: If given, filled with ``table_pairs`` (bucket-mate pairs
            checked) and ``within_k`` (pairs returned).

    Returns:
        Sorted index pairs ``(i, j)`` with ``i < j``.

    Time Complexity:
        O((k_bits + 1) n) to bucket, plus the bucket-mate pairs checked.

    Examples:
        >>> sorted(candidate_pairs([0b0, 0b111, 0b1, 2 ** 63], k_bits=1))
        [(0, 2), (0, 3)]
    """
    bounds = block_bounds(k_bits)
    checked: Set[Tuple[int, int]] = set()
    found: Set[Tuple[int, int]] = set()
    for start, end in bounds:
        mask = (1 << (end - start)) - 1
        table: Dict[int, List[int]] = defaultdict(list)
        for i, fp in enumerate(prints):
            table[(fp >> start) & mask].append(i)
        for members in table.values():
            m = len(members)
            for x in range(m):
                for y in range(x + 1, m):
                    pair = (members[x], members[y])
                    if pair in checked:
                        continue
                    checked.add(pair)
                    if hamming(prints[pair[0]], prints[pair[1]]) <= k_bits:
                        found.add(pair)
    if stats is not None:
        stats.update(table_pairs=len(checked), within_k=len(found))
    return found
