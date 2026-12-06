"""The per-band hash table LSH uses: bucket key -> document keys, with size statistics and a cap.

A bucket holding m documents proposes m(m - 1)/2 candidate pairs, so one
oversized bucket (for example, many documents that share a boilerplate
paragraph) can dominate the verification work. ``max_bucket`` skips any
bucket larger than the cap when candidates are listed; the table counts what
it skipped so the cost of the cap (possible missed pairs) can be reported.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Hashable, Iterator, List, Optional, Tuple


class BucketTable:
    """One band's buckets.

    Args:
        max_bucket: Buckets with more members than this propose no pairs
            (``None`` means no cap).

    Attributes:
        skipped_buckets: Buckets skipped by the cap in the last :meth:`pairs` pass.
        skipped_pairs: Pairs those buckets would have proposed.

    Examples:
        >>> table = BucketTable(max_bucket=2)
        >>> for doc, key in [("a", b"k1"), ("b", b"k1"), ("c", b"k2"), ("d", b"k2"), ("e", b"k2")]:
        ...     table.add(key, doc)
        >>> list(table.pairs()), table.skipped_buckets, table.skipped_pairs
        ([('a', 'b')], 1, 3)
        >>> sorted(table.sizes())
        [2, 3]
    """

    def __init__(self, max_bucket: Optional[int] = None) -> None:
        if max_bucket is not None and (not isinstance(max_bucket, int) or max_bucket < 2):
            raise ValueError(f"max_bucket must be None or an integer >= 2, got {max_bucket!r}")
        self.max_bucket = max_bucket
        self._buckets: Dict[bytes, List[Hashable]] = defaultdict(list)
        self.skipped_buckets = 0
        self.skipped_pairs = 0

    def add(self, key: bytes, doc: Hashable) -> None:
        """Append ``doc`` to the bucket ``key``. O(1) amortized."""
        self._buckets[key].append(doc)

    def get(self, key: bytes) -> List[Hashable]:
        """Return the members of bucket ``key`` (an empty list if absent)."""
        return self._buckets.get(key, [])

    def __len__(self) -> int:
        """Return the number of non-empty buckets."""
        return len(self._buckets)

    def sizes(self) -> List[int]:
        """Return every bucket's size."""
        return [len(m) for m in self._buckets.values()]

    def largest(self) -> int:
        """Return the largest bucket size (0 when empty)."""
        return max((len(m) for m in self._buckets.values()), default=0)

    def pairs(self) -> Iterator[Tuple[Hashable, Hashable]]:
        """Yield every pair of distinct members that share a bucket, as sorted tuples.

        Buckets over the cap are skipped and counted. A pair may be yielded
        by several buckets of other tables; de-duplication is the caller's.

        Time Complexity:
            O(sum of m^2) over the buckets not skipped.
        """
        self.skipped_buckets = 0
        self.skipped_pairs = 0
        for members in self._buckets.values():
            m = len(members)
            if m < 2:
                continue
            if self.max_bucket is not None and m > self.max_bucket:
                self.skipped_buckets += 1
                self.skipped_pairs += m * (m - 1) // 2
                continue
            for i in range(m):
                for j in range(i + 1, m):
                    u, v = members[i], members[j]
                    if u != v:
                        yield (u, v) if u < v else (v, u)
