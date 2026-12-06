"""Edge cases: empty and degenerate inputs, malformed files, extreme thresholds, adversarial buckets."""

import copy
import logging
import math
import numpy as np
import os
import pytest
import random
import subprocess
import sys
import utils.datasets as datasets
import yaml

from algorithms.lsh import LSHIndex
from algorithms.lsh import LSHIndex, collision_probability, threshold
from algorithms.minhash import MinHasher
from algorithms.minhash import P, MinHasher
from algorithms.minhash import P, MinHasher, _mulmod, reference_signature
from algorithms.pipeline import METHODS, NearDupPipeline
from algorithms.pipeline import STAGES, NearDupPipeline
from algorithms.prefix_filter import prefix_filter_pairs, prefix_length
from algorithms.shingling import char_shingles, shingle_tokens, shingles
from algorithms.shingling import shingle_hash, shingles
from algorithms.shingling import shingles
from algorithms.simhash import (block_bounds, candidate_pairs, fingerprint, hamming, hamming_reference,
                                reference_fingerprint)
from algorithms.verify import brute_force_pairs
from algorithms.verify import brute_force_pairs, jaccard, verify_pairs
from data_structures.bloom_filter import BloomFilter
from data_structures.bucket_table import BucketTable
from data_structures.union_find import UnionFind
from main import DEFAULT_CONFIG, main
from main import main
from utils.config import ConfigError, load_config, pipeline_kwargs, quick, resolve_hardware, validate
from utils.datasets import DatasetUnavailable, load_dataset, synthetic_of_size
from utils.ingest import Document
from utils.ingest import Document, load_tsv, normalize
from utils.ingest import Document, normalize
from utils.ingest import load_tsv
from utils.ingest import normalize
from utils.logging_setup import FORMAT, get_logger
from utils.metrics import precision_recall
from utils.metrics import precision_recall, reduction_ratio
from utils.synthetic import generate_corpus
from test_correctness import write


def test_line_without_tab_reports_its_line_number(tmp_path):
    path = write(tmp_path, "d1\tok\n\nno tab here\n")
    with pytest.raises(ValueError, match="line 3"):
        load_tsv(path)


def test_duplicate_ids_raise(tmp_path):
    path = write(tmp_path, "d1\tone\nd2\ttwo\nd1\tthree\n")
    with pytest.raises(ValueError, match="line 3 repeats doc_id 'd1'"):
        load_tsv(path)


def test_empty_id_raises(tmp_path):
    path = write(tmp_path, "\ttext\n")
    with pytest.raises(ValueError, match="line 1"):
        load_tsv(path)


def test_short_and_empty_documents():
    assert shingles([], 5) == set()
    assert shingles(["a", "b"], 5) == {shingle_hash(["a", "b"])}
    assert shingles("a b c d e".split(), 5) == {shingle_hash("a b c d e".split())}


def test_bad_k():
    with pytest.raises(ValueError):
        shingles(["a"], 0)


def test_empty_sets_use_the_sentinel_and_estimate_one():
    mh = MinHasher(num_perm=32)
    e = mh.signature(set())
    assert e.tolist() == [P] * 32
    assert mh.estimate_jaccard(e, mh.signature([])) == 1.0


def test_bands_times_rows_must_equal_num_perm():
    with pytest.raises(ValueError):
        LSHIndex(num_perm=128, bands=30, rows=4)
    with pytest.raises(ValueError):
        LSHIndex(num_perm=0, bands=0, rows=4)
    LSHIndex(num_perm=128, bands=16, rows=8)


def test_signature_shape_checked():
    with pytest.raises(ValueError):
        LSHIndex(num_perm=8, bands=2, rows=4).insert(0, np.zeros(7, dtype=np.uint64))


def test_prefix_length_and_thresholds():
    assert prefix_length(10, 0.7) == 4                     # 0.7 * 10 is 7.000000000000001 in floating point
    assert prefix_length(0, 0.7) == 0
    assert prefix_length(5, 1.0) == 1
    sets = [{1, 2}, {1, 2}, set(), set(), {3}]
    assert prefix_filter_pairs(sets, 1.0) == [(0, 1, 1.0), (2, 3, 1.0)]
    assert prefix_filter_pairs(sets, 1.01) == []
    assert prefix_filter_pairs(sets, 0.0) == brute_force_pairs(sets, 0.0)
    assert prefix_filter_pairs([], 0.7) == [] and prefix_filter_pairs([{1}], 0.7) == []


def test_unknown_method_and_shingle_mode():
    with pytest.raises(ValueError):
        NearDupPipeline(method="magic")
    with pytest.raises(ValueError):
        NearDupPipeline(shingle_mode="line")


def test_missing_keys_and_files(config, tmp_path):
    bad = copy.deepcopy(config)
    del bad["outputs"]
    with pytest.raises(ConfigError, match="missing key config.outputs"):
        validate(bad)
    with pytest.raises(ConfigError, match="not found"):
        load_config(str(tmp_path / "nope.yaml"))
    listy = tmp_path / "list.yaml"
    listy.write_text(yaml.safe_dump([1, 2]))
    with pytest.raises(ConfigError, match="must be a mapping"):
        load_config(str(listy))


# ============================================================================
# Week 15 additions: degenerate corpora for every method, extreme thresholds,
# and the adversarial boilerplate bucket
# ============================================================================

DEGENERATE = {
    "empty corpus": [],
    "one document": [Document("a", "just one document here with several words in it")],
    "all identical": [Document(f"d{i}", "the same text in every document of this corpus") for i in range(5)],
    "all empty": [Document(f"e{i}", "") for i in range(4)],
    "shorter than k": [Document("s1", "two words"), Document("s2", "two words"), Document("s3", "other")],
    "unicode and punctuation only": [Document("u1", "!!! ??? ..."), Document("u2", "éè 中文 ☃"),
                                     Document("u3", "café naïve"), Document("u4", "café naïve")],
}


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("case", sorted(DEGENERATE))
def test_degenerate_corpora_match_brute_force(case, method):
    docs = DEGENERATE[case]
    pipe = NearDupPipeline(method=method)
    truth = brute_force_pairs(pipe.shingle_all(docs), 0.7)
    result = pipe.run(docs)
    assert result.pairs == truth                                # tiny inputs: every method finds everything
    assert all(len(c) >= 2 for c in result.clusters)
    if case in ("all identical", "all empty"):
        assert len(result.clusters) == 1 and len(result.clusters[0]) == len(docs)


@pytest.mark.parametrize("t", [1.0, 0.01])
def test_extreme_thresholds(t):
    docs = generate_corpus(n_base=30, seed=4)
    docs = docs + [Document("copy", docs[0].text)]
    pipe = NearDupPipeline(threshold=t, method="prefix")
    sets = pipe.shingle_all(docs)
    assert pipe.run(docs).pairs == brute_force_pairs(sets, t)
    lsh = NearDupPipeline(threshold=t).run(docs)
    assert set(lsh.pairs) <= set(brute_force_pairs(sets, t))
    if t == 1.0:
        assert (0, len(docs) - 1, 1.0) in lsh.pairs              # an exact copy always collides


def boilerplate_corpus(n=300, seed=13):
    """Every document = one shared 150-word boilerplate paragraph + its own 75-word body; some bodies repeated."""
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(4000)]
    boiler = " ".join(rng.choice(vocab) for _ in range(150))
    docs = []
    for i in range(n):
        if i % 10 == 9:
            body = docs[i - 1].text.split(" ", 150)[150]          # repeat the previous body: a true near-duplicate
        else:
            body = " ".join(rng.choice(vocab) for _ in range(75))
        docs.append(Document(f"b{i:04d}", boiler + " " + body))
    return docs


def test_boilerplate_bucket_cap_cuts_work_and_recall_loss_is_reported(record_property):
    docs = boilerplate_corpus()
    free = NearDupPipeline().run(docs, keep_bucket_sizes=True)
    capped = NearDupPipeline(max_bucket=20).run(docs)
    truth = brute_force_pairs(NearDupPipeline().shingle_all(docs), 0.7)
    _, recall_free, _ = precision_recall(free.pairs, truth)
    precision_capped, recall_capped, _ = precision_recall(capped.pairs, truth)
    record_property("candidates_free", free.num_candidates)
    record_property("candidates_capped", capped.num_candidates)
    record_property("recall_loss", recall_free - recall_capped)
    assert free.stats["largest_bucket"] > 20                     # the shared paragraph makes huge buckets
    assert capped.stats["skipped_buckets"] > 0
    assert capped.num_candidates < free.num_candidates / 5       # the cap removes most of the work
    assert precision_capped == 1.0 and recall_capped <= recall_free
    assert recall_capped >= 0.5                                  # and still finds most true pairs here
