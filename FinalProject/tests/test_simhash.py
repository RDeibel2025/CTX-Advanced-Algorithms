"""SimHash: fingerprints against a bit-by-bit reference, Hamming distance, pigeonhole completeness."""

import random

import numpy as np
import pytest

from algorithms.simhash import (block_bounds, candidate_pairs, fingerprint, hamming, hamming_reference,
                                reference_fingerprint)


def test_fingerprint_matches_bit_by_bit_reference():
    rng = np.random.default_rng(5)
    for size in (0, 1, 2, 3, 10, 64, 250):
        s = {int(v) for v in rng.integers(0, 2 ** 64, size=size, dtype=np.uint64)}
        assert fingerprint(s) == reference_fingerprint(s)


def test_hamming_matches_reference():
    rng = random.Random(9)
    for _ in range(500):
        a, b = rng.getrandbits(64), rng.getrandbits(64)
        assert hamming(a, b) == hamming_reference(a, b)
    assert hamming(5, 5) == 0 and hamming(0, 2 ** 64 - 1) == 64


def test_pigeonhole_tables_find_every_pair_within_k_bits():
    rng = random.Random(3)
    base = [rng.getrandbits(64) for _ in range(60)]
    prints = list(base)
    for b in base[:40]:                                   # planted near copies, 0..6 flipped bits
        flipped = b
        for bit in rng.sample(range(64), rng.randint(0, 6)):
            flipped ^= 1 << bit
        prints.append(flipped)
    for k in (0, 1, 3, 5):
        expected = {(i, j) for i in range(len(prints)) for j in range(i + 1, len(prints))
                    if hamming(prints[i], prints[j]) <= k}
        assert candidate_pairs(prints, k) == expected


def test_block_bounds():
    assert block_bounds(0) == [(0, 64)]
    assert block_bounds(3) == [(0, 16), (16, 32), (32, 48), (48, 64)]
    assert sum(e - s for s, e in block_bounds(7)) == 64
    with pytest.raises(ValueError):
        block_bounds(64)


def test_similar_sets_have_close_fingerprints():
    rng = random.Random(1)
    a = {rng.getrandbits(64) for _ in range(300)}
    b = set(list(a)[:290]) | {rng.getrandbits(64) for _ in range(10)}
    c = {rng.getrandbits(64) for _ in range(300)}
    assert hamming(fingerprint(a), fingerprint(b)) < hamming(fingerprint(a), fingerprint(c))
