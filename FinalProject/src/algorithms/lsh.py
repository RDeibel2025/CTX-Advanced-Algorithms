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
from typing import Hashable, List, Optional, Set, Tuple

import numpy as np

from data_structures.bucket_table import BucketTable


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
    return 1.0 - (1.0 - s**rows) ** bands


class LSHIndex:
    """Banded MinHash index: one :class:`~data_structures.bucket_table.BucketTable` per band.

    Args:
        num_perm: Signature length.
        bands: Number of bands b.
        rows: Rows per band r.
        max_bucket: Buckets larger than this propose no candidate pairs
            (``None``, the default, means no cap). See :attr:`skipped_buckets`.

    Raises:
        ValueError: Unless ``bands * rows == num_perm`` (all positive).

    Examples:
        >>> idx = LSHIndex(num_perm=4, bands=2, rows=2)
        >>> idx.insert("x", np.array([1, 2, 3, 4], dtype=np.uint64))
        >>> idx.insert("y", np.array([1, 2, 9, 9], dtype=np.uint64))
        >>> idx.candidate_pairs()
        {('x', 'y')}
    """

    def __init__(
        self, num_perm: int = 128, bands: int = 32, rows: int = 4, max_bucket: Optional[int] = None
    ) -> None:
        if min(num_perm, bands, rows) < 1 or bands * rows != num_perm:
            raise ValueError(f"bands * rows must equal num_perm: {bands} * {rows} != {num_perm}")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = rows
        self.max_bucket = max_bucket
        self.buckets: List[BucketTable] = [BucketTable(max_bucket) for _ in range(bands)]
        self.size = 0
        self.skipped_buckets = 0
        self.skipped_pairs = 0

    def _band_keys(self, signature: np.ndarray) -> List[bytes]:
        """Return one 8-byte blake2b key per band (band number plus the band's rows, little-endian).

        Works for uint64 and uint32 signatures alike: the band's bytes are
        taken at the signature's own width.
        """
        sig = np.asarray(signature)
        if sig.shape != (self.num_perm,):
            raise ValueError(f"signature must have shape ({self.num_perm},), got {sig.shape}")
        raw = sig.astype(sig.dtype.newbyteorder("<")).tobytes()
        width = sig.dtype.itemsize * self.rows
        return [
            hashlib.blake2b(
                band.to_bytes(4, "big") + raw[band * width : (band + 1) * width], digest_size=8
            ).digest()
            for band in range(self.bands)
        ]

    def insert(self, doc_key: Hashable, signature: np.ndarray) -> None:
        """Add a document's signature to one bucket per band.

        Time Complexity:
            O(b) dictionary operations (plus hashing k values).
        """
        for band, key in enumerate(self._band_keys(signature)):
            self.buckets[band].add(key, doc_key)
        self.size += 1

    def candidate_pairs(self) -> Set[Tuple[Hashable, Hashable]]:
        """Return every pair of distinct documents that share at least one bucket.

        Pairs are sorted tuples and appear once, however many bands they share.
        With ``max_bucket`` set, buckets over the cap are skipped; the totals
        are left in :attr:`skipped_buckets` and :attr:`skipped_pairs` (pairs
        those buckets would have proposed, counted once per band).

        Time Complexity:
            O(sum over buckets of bucket size squared) in the worst case;
            at most O(b n max_bucket) with the cap.
        """
        pairs: Set[Tuple[Hashable, Hashable]] = set()
        self.skipped_buckets = 0
        self.skipped_pairs = 0
        for table in self.buckets:
            pairs.update(table.pairs())
            self.skipped_buckets += table.skipped_buckets
            self.skipped_pairs += table.skipped_pairs
        return pairs

    def query(self, signature: np.ndarray) -> Set[Hashable]:
        """Return the stored documents that share at least one bucket with ``signature``.

        Time Complexity:
            O(b + size of the matching buckets).
        """
        found: Set[Hashable] = set()
        for band, key in enumerate(self._band_keys(signature)):
            found.update(self.buckets[band].get(key))
        return found

    def largest_bucket(self) -> int:
        """Return the size of the largest bucket (0 when empty), a skew diagnostic."""
        return max((table.largest() for table in self.buckets), default=0)

    def bucket_sizes(self) -> List[int]:
        """Return the size of every bucket in every band (for the bucket-size distribution)."""
        return [size for table in self.buckets for size in table.sizes()]
