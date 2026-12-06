"""MinHash signatures: a fixed-size sketch whose agreement rate estimates Jaccard similarity.

For a random hash function h, ``P[min h(A) = min h(B)] = J(A, B)`` when h
behaves like a random permutation (Broder, 1997). With ``k`` independent hash
functions the fraction of positions where two signatures agree is an
unbiased estimate of J with standard error ``sqrt(J (1 - J) / k)``; for
``k = 128`` and ``J = 0.5`` that is 0.0442.

The hash functions are the universal family ``h_i(x) = (a_i x + b_i) mod p``
with the Mersenne prime ``p = 2^61 - 1``, ``a_i`` drawn from ``[1, p - 1]``
and ``b_i`` from ``[0, p - 1]`` by ``numpy.random.default_rng(seed)``.

Overflow: ``a_i * x`` needs up to 122 bits, so it cannot be computed in
uint64 directly. The vectorized code reduces ``x`` mod p, splits ``a`` and
``x`` into 31-bit halves, and folds the partial products with
``2^61 = 1 (mod p)`` and ``2^62 = 2 (mod p)``; every intermediate stays
below 2^64. :func:`reference_signature` computes the same values with Python
integers, and the tests check that the two agree.

Costs: time O(k |S|) per document, space 8k bytes per signature (1 KiB for
k = 128).

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np

#: The Mersenne prime 2^61 - 1.
P = (1 << 61) - 1
_P = np.uint64(P)
_MASK31 = np.uint64((1 << 31) - 1)
_MASK30 = np.uint64((1 << 30) - 1)


def _fold(v: np.ndarray) -> np.ndarray:
    """Reduce uint64 values modulo p using 2^61 = 1 (mod p).

    Examples:
        >>> int(_fold(np.array([P + 5], dtype=np.uint64))[0])
        5
    """
    v = (v & _P) + (v >> np.uint64(61))
    v = (v & _P) + (v >> np.uint64(61))
    return np.where(v >= _P, v - _P, v)


def _mulmod(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Return ``a * x mod p`` elementwise for uint64 arrays with ``a, x < p``.

    Writing ``a = a1 2^31 + a0`` and ``x = x1 2^31 + x0``:
    ``a x = a1 x1 2^62 + (a1 x0 + a0 x1) 2^31 + a0 x0``, with
    ``2^62 = 2`` and ``m 2^31 = (m >> 30) + (m & (2^30 - 1)) 2^31`` mod p.
    The sum of the reduced terms is below 2^64.

    Examples:
        >>> a = np.array([P - 1], dtype=np.uint64); x = np.array([P - 2], dtype=np.uint64)
        >>> int(_mulmod(a, x)[0]) == (P - 1) * (P - 2) % P
        True
    """
    a1, a0 = a >> np.uint64(31), a & _MASK31
    x1, x0 = x >> np.uint64(31), x & _MASK31
    high = (a1 * x1) << np.uint64(1)                 # a1 x1 2^62 = 2 a1 x1 (mod p), < 2^61
    mid = a1 * x0 + a0 * x1                          # < 2^62
    mid_red = (mid >> np.uint64(30)) + ((mid & _MASK30) << np.uint64(31))
    low = a0 * x0                                    # < 2^62
    return _fold(_fold(high + mid_red) + low)


class MinHasher:
    """Compute MinHash signatures with ``num_perm`` universal hash functions.

    Args:
        num_perm: The number of hash functions k (signature length).
        seed: Seed of ``numpy.random.default_rng`` for the coefficients.
        dtype: ``"uint64"`` (default) or ``"uint32"``. A uint32 signature keeps
            the low 32 bits of each minimum, halving the memory; two different
            minima then agree by chance with probability 2^-32 per position,
            which biases the estimate upward by a negligible amount.

    Attributes:
        num_perm: k.
        seed: The seed.
        a: uint64 array of the multipliers, each in [1, p - 1].
        b: uint64 array of the offsets, each in [0, p - 1].

    Examples:
        >>> mh = MinHasher(num_perm=16, seed=1)
        >>> sig = mh.signature({1, 2, 3})
        >>> sig.shape, sig.dtype.name
        ((16,), 'uint64')
        >>> mh.estimate_jaccard(sig, mh.signature({3, 2, 1}))
        1.0
    """

    def __init__(self, num_perm: int = 128, seed: int = 42, dtype: str = "uint64") -> None:
        if not isinstance(num_perm, int) or num_perm < 1:
            raise ValueError(f"num_perm must be a positive integer, got {num_perm!r}")
        if dtype not in ("uint64", "uint32"):
            raise ValueError(f"dtype must be 'uint64' or 'uint32', got {dtype!r}")
        self.num_perm = num_perm
        self.seed = seed
        self.dtype = np.dtype(dtype)
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, P, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, P, size=num_perm, dtype=np.uint64)

    def signature(self, shingle_set: Iterable[int]) -> np.ndarray:
        """Return the MinHash signature of a set of 64-bit integers.

        An empty set gives the sentinel p in every position, so two empty
        sets agree everywhere and estimate J = 1 (matching
        :func:`algorithms.verify.jaccard`, which defines J(empty, empty) = 1).
        With ``dtype="uint32"`` the sentinel is the low 32 bits of p.

        Args:
            shingle_set: The shingle values (any iterable of ints in [0, 2^64)).

        Returns:
            An array of shape ``(num_perm,)`` and the hasher's dtype.

        Time Complexity:
            O(k |S|), vectorized.

        Space Complexity:
            O(k |S|) temporarily; 8k bytes for the result.
        """
        values = np.fromiter(shingle_set, dtype=np.uint64)
        if values.size == 0:
            mins = np.full(self.num_perm, P, dtype=np.uint64)
        else:
            x = values % _P
            hashed = _fold(_mulmod(self.a[:, None], x[None, :]) + self.b[:, None])
            mins = hashed.min(axis=1)
        if self.dtype == np.uint32:
            return (mins & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        return mins

    def signatures(self, shingle_sets: Sequence[Iterable[int]]) -> np.ndarray:
        """Return a ``(len(shingle_sets), num_perm)`` matrix of signatures in the hasher's dtype.

        One vectorized :meth:`signature` call per document. (Hashing many
        documents in one large batch was measured to be slower on this
        machine: the large temporaries fall out of the CPU cache.)

        Time Complexity:
            O(k L) for L shingle values in total.

        Examples:
            >>> mh = MinHasher(num_perm=8, seed=2)
            >>> sets = [{1, 2}, set(), {5}]
            >>> bool((mh.signatures(sets) == np.stack([mh.signature(s) for s in sets])).all())
            True
        """
        out = np.empty((len(shingle_sets), self.num_perm), dtype=self.dtype)
        for i, s in enumerate(shingle_sets):
            out[i] = self.signature(s)
        return out

    @staticmethod
    def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        """Return the fraction of positions where two signatures agree.

        Raises:
            ValueError: If the signatures differ in length.

        Examples:
            >>> MinHasher.estimate_jaccard(np.array([1, 2, 3, 4]), np.array([1, 0, 3, 0]))
            0.5
        """
        if sig_a.shape != sig_b.shape:
            raise ValueError(f"signature shapes differ: {sig_a.shape} vs {sig_b.shape}")
        return float(np.mean(sig_a == sig_b))


def reference_signature(shingle_set: Iterable[int], a: Sequence[int], b: Sequence[int]) -> List[int]:
    """Pure-Python MinHash with arbitrary-precision integers (the test reference).

    Examples:
        >>> reference_signature([5], [2], [3])
        [13]
        >>> reference_signature([], [2], [3]) == [P]
        True
    """
    values = [int(v) % P for v in shingle_set]
    if not values:
        return [P] * len(a)
    return [min((int(ai) * v + int(bi)) % P for v in values) for ai, bi in zip(a, b)]
