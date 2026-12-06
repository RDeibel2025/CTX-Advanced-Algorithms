"""Union-find (disjoint sets) to turn verified pairs into duplicate clusters.

Path halving plus union by size gives amortized O(alpha(n)) per operation
(Cormen et al., 2022, Ch. 19).

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

from typing import Dict, List


class UnionFind:
    """Disjoint sets over ``0 .. n-1``.

    Examples:
        >>> uf = UnionFind(6)
        >>> for a, b in [(0, 1), (1, 2), (3, 4)]:
        ...     _ = uf.union(a, b)
        >>> uf.groups()
        [[0, 1, 2], [3, 4]]
    """

    def __init__(self, n: int) -> None:
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        """Return the representative of ``x``'s set, halving the path on the way."""
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        """Merge the sets of ``a`` and ``b`` (smaller under larger); return False if already joined."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True

    def groups(self) -> List[List[int]]:
        """Return the components with at least 2 members, each sorted, ordered by smallest member."""
        members: Dict[int, List[int]] = {}
        for x in range(len(self.parent)):
            members.setdefault(self.find(x), []).append(x)
        return sorted((g for g in members.values() if len(g) >= 2), key=lambda g: g[0])
