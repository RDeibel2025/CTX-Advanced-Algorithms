"""LSH banding: split each signature into ``b`` bands of ``r`` rows and bucket each band.

Two documents become a candidate pair when all ``r`` rows of at least one
band agree (Leskovec, Rajaraman & Ullman, 2020, Ch. 3). For two documents
with Jaccard similarity s the probability of that is the s-curve
``1 - (1 - s^r)^b``, which rises most steeply near the threshold
``(1/b)^(1/r)``. Candidates are only proposals: every one is checked by
exact Jaccard similarity later, so a false candidate costs verification time
but never reaches the output, while a missed pair is lost. ``(b, r)``
therefore sets how much exact work is spent to lower the miss rate.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Dict, Hashable, List, Set, Tuple

import numpy as np


def threshold(bands: int, rows: int) -> float:
    """Return the approximate similarity threshold ``(1/bands)^(1/rows)`` of the s-curve.

    Examples:
        >>> round(threshold(16, 8), 6), round(threshold(32, 4), 6)
        (0.707107, 0.420448)
    """
    return (1.0 / bands) ** (1.0 / rows)


def collision_probability(s: float, bands: int, rows: int) -> float:
    """Return ``1 - (1 - s^rows)^bands``: the chance two documents with similarity s share a bucket.

    Examples:
        >>> round(collision_probability(0.5, 32, 4), 6), round(collision_probability(0.7, 16, 8), 6)
        (0.873211, 0.613268)
    """
    return 1.0 - (1.0 - s ** rows) ** bands


class LSHIndex:
    """Banded MinHash index: ``buckets[band][key] -> [doc_key, ...]``.

    Args:
        num_perm: Signature length.
        bands: Number of bands b.
        rows: Rows per band r.

    Raises:
        ValueError: Unless ``bands * rows == num_perm`` (all positive).

    Examples:
        >>> idx = LSHIndex(num_perm=4, bands=2, rows=2)
        >>> idx.insert("x", np.array([1, 2, 3, 4], dtype=np.uint64))
        >>> idx.insert("y", np.array([1, 2, 9, 9], dtype=np.uint64))
        >>> idx.candidate_pairs()
        {('x', 'y')}
    """

    def __init__(self, num_perm: int = 128, bands: int = 32, rows: int = 4) -> None:
        if min(num_perm, bands, rows) < 1 or bands * rows != num_perm:
            raise ValueError(f"bands * rows must equal num_perm: {bands} * {rows} != {num_perm}")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = rows
        self.buckets: List[Dict[bytes, List[Hashable]]] = [defaultdict(list) for _ in range(bands)]
        self.size = 0

    def _band_keys(self, signature: np.ndarray) -> List[bytes]:
        """Return one 8-byte blake2b key per band (band number plus the band's rows, little-endian)."""
        sig = np.asarray(signature)
        if sig.shape != (self.num_perm,):
            raise ValueError(f"signature must have shape ({self.num_perm},), got {sig.shape}")
        raw = sig.astype("<u8").tobytes()
        width = 8 * self.rows
        return [hashlib.blake2b(band.to_bytes(4, "big") + raw[band * width:(band + 1) * width],
                                digest_size=8).digest() for band in range(self.bands)]

    def insert(self, doc_key: Hashable, signature: np.ndarray) -> None:
        """Add a document's signature to one bucket per band.

        Time Complexity:
            O(b) dictionary operations (plus hashing k values).
        """
        for band, key in enumerate(self._band_keys(signature)):
            self.buckets[band][key].append(doc_key)
        self.size += 1

    def candidate_pairs(self) -> Set[Tuple[Hashable, Hashable]]:
        """Return every pair of distinct documents that share at least one bucket.

        Pairs are sorted tuples and appear once, however many bands they share.

        Time Complexity:
            O(sum over buckets of bucket size squared) in the worst case.
        """
        pairs: Set[Tuple[Hashable, Hashable]] = set()
        for table in self.buckets:
            for members in table.values():
                m = len(members)
                if m < 2:
                    continue
                for i in range(m):
                    for j in range(i + 1, m):
                        u, v = members[i], members[j]
                        if u != v:
                            pairs.add((u, v) if u < v else (v, u))
        return pairs

    def query(self, signature: np.ndarray) -> Set[Hashable]:
        """Return the stored documents that share at least one bucket with ``signature``.

        Time Complexity:
            O(b + size of the matching buckets).
        """
        found: Set[Hashable] = set()
        for band, key in enumerate(self._band_keys(signature)):
            found.update(self.buckets[band].get(key, ()))
        return found

    def largest_bucket(self) -> int:
        """Return the size of the largest bucket (0 when empty), a skew diagnostic."""
        return max((len(m) for table in self.buckets for m in table.values()), default=0)
