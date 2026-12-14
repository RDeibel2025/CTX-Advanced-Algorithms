"""A Bloom filter (Bloom, 1970), used as the exact-duplicate pre-filter.

Sizing for ``n`` items and a target false-positive rate ``p``:
``m = ceil(-n ln p / (ln 2)^2)`` bits and ``k = max(1, round((m / n) ln 2))``
hash functions. The k bit positions of an item come from double hashing,
``(h1 + i h2) mod m`` for ``i = 0 .. k-1``, with h1 and h2 the two halves of
one keyed ``blake2b`` digest (the seed is the key), so the filter is
deterministic across processes.

A Bloom filter never gives a false negative; it gives a false positive with
probability about p once n items are inserted. The pipeline therefore
confirms every hit against an exact digest before it treats a document as a
duplicate, so a false positive costs a lookup but never drops a document.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import hashlib
import math
from typing import List, Union

Item = Union[str, bytes]


class BloomFilter:
    """A fixed-size Bloom filter over strings or bytes.

    Args:
        capacity: The number of items n it is sized for (at least 1).
        fp_rate: The target false-positive rate p, in (0, 1).
        seed: Keys the hash, so different seeds give independent filters.

    Attributes:
        m: Number of bits.
        k: Number of hash functions.
        count: Items added.

    Examples:
        >>> bf = BloomFilter(capacity=1000, fp_rate=0.01, seed=1)
        >>> bf.m, bf.k
        (9586, 7)
        >>> bf.add("hello")
        False
        >>> "hello" in bf, bf.add("hello")
        (True, True)
    """

    def __init__(self, capacity: int, fp_rate: float = 0.01, seed: int = 0) -> None:
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError(f"capacity must be a positive integer, got {capacity!r}")
        if not 0 < fp_rate < 1:
            raise ValueError(f"fp_rate must be in (0, 1), got {fp_rate!r}")
        self.capacity = capacity
        self.fp_rate = fp_rate
        self.m = math.ceil(-capacity * math.log(fp_rate) / (math.log(2) ** 2))
        self.k = max(1, round(self.m / capacity * math.log(2)))
        self._bits = bytearray((self.m + 7) // 8)
        self._key = int(seed).to_bytes(8, "big", signed=True)
        self.count = 0

    def _positions(self, item: Item) -> List[int]:
        data = item.encode("utf-8") if isinstance(item, str) else bytes(item)
        digest = hashlib.blake2b(data, digest_size=16, key=self._key).digest()
        h1 = int.from_bytes(digest[:8], "big")
        h2 = (
            int.from_bytes(digest[8:], "big") | 1
        )  # forced odd, so the double-hashing step is never 0
        return [(h1 + i * h2) % self.m for i in range(self.k)]

    def add(self, item: Item) -> bool:
        """Insert ``item``; return True if it was (possibly) present already. O(k)."""
        present = True
        for pos in self._positions(item):
            byte, bit = divmod(pos, 8)
            if not self._bits[byte] >> bit & 1:
                present = False
                self._bits[byte] |= 1 << bit
        self.count += 1
        return present

    def __contains__(self, item: Item) -> bool:
        """Return True if ``item`` may have been added (never False for an added item). O(k)."""
        for pos in self._positions(item):
            byte, bit = divmod(pos, 8)
            if not self._bits[byte] >> bit & 1:
                return False
        return True

    def expected_fp_rate(self) -> float:
        """Return the theoretical false-positive rate ``(1 - e^(-k n / m))^k`` at the current count."""
        return (1 - math.exp(-self.k * self.count / self.m)) ** self.k
