"""Prefix-filter exact join: equal to brute force on every input."""

import random

import pytest

from algorithms.prefix_filter import prefix_filter_pairs, prefix_length
from algorithms.verify import brute_force_pairs
from utils.ingest import normalize
from algorithms.shingling import shingles
from utils.synthetic import generate_corpus

THRESHOLDS = (0.0, 0.05, 0.1, 0.25, 1 / 3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0)


def random_corpus(rng):
    """A small corpus with heavy overlap: sets drawn from a small universe, some copied and edited."""
    n = rng.randint(0, 25)
    universe = rng.randint(3, 40)
    sets = []
    for _ in range(n):
        if sets and rng.random() < 0.35:
            base = set(rng.choice(sets))
            for _ in range(rng.randint(0, 3)):
                if base and rng.random() < 0.5:
                    base.discard(rng.choice(sorted(base)))
                else:
                    base.add(rng.randrange(universe))
            sets.append(base)
        else:
            sets.append(set(rng.sample(range(universe), rng.randint(0, min(universe, 12)))))
    return sets


def test_prefix_filter_equals_brute_force_on_200_seeded_random_corpora():
    for seed in range(200):
        rng = random.Random(seed)
        sets = random_corpus(rng)
        t = rng.choice(THRESHOLDS)
        assert prefix_filter_pairs(sets, t) == brute_force_pairs(sets, t), f"seed {seed}, t {t}"


@pytest.mark.parametrize("t", [0.3, 0.5, 0.7, 0.9])
def test_prefix_filter_equals_brute_force_on_a_generated_corpus(t):
    docs = generate_corpus(n_base=60, seed=11)
    sets = [shingles(normalize(d.text), 5) for d in docs]
    stats = {}
    assert prefix_filter_pairs(sets, t, stats) == brute_force_pairs(sets, t)
    n = len(sets)
    assert stats["candidates"] < n * (n - 1) // 2          # it did skip pairs


def test_prefix_length_and_thresholds():
    assert prefix_length(10, 0.7) == 4                     # 0.7 * 10 is 7.000000000000001 in floating point
    assert prefix_length(0, 0.7) == 0
    assert prefix_length(5, 1.0) == 1
    sets = [{1, 2}, {1, 2}, set(), set(), {3}]
    assert prefix_filter_pairs(sets, 1.0) == [(0, 1, 1.0), (2, 3, 1.0)]
    assert prefix_filter_pairs(sets, 1.01) == []
    assert prefix_filter_pairs(sets, 0.0) == brute_force_pairs(sets, 0.0)
    assert prefix_filter_pairs([], 0.7) == [] and prefix_filter_pairs([{1}], 0.7) == []
