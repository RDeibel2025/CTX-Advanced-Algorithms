"""The pipeline against brute force: exact pairs (precision 1.0), high recall, logging."""

import logging
import random

from utils.ingest import Document
from utils.metrics import precision_recall
from algorithms.pipeline import STAGES, NearDupPipeline
from algorithms.verify import brute_force_pairs


def handmade_corpus(seed=3, n_base=40):
    """Random word documents plus lightly edited copies (built here, independent of synthetic.py)."""
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(3000)]
    docs = []
    for b in range(n_base):
        words = [rng.choice(vocab) for _ in range(rng.randint(80, 160))]
        docs.append(words)
        if b % 3 == 0:
            copy = list(words)
            for _ in range(rng.randint(0, 3)):
                copy[rng.randrange(len(copy))] = rng.choice(vocab)
            docs.append(copy)
    rng.shuffle(docs)
    return [Document(f"doc_{i:05d}", " ".join(w)) for i, w in enumerate(docs)]


def test_pipeline_pairs_are_exact_and_recall_is_high():
    docs = handmade_corpus()
    pipe = NearDupPipeline(threshold=0.7)
    result = pipe.run(docs)
    truth = brute_force_pairs(pipe.shingle_all(docs), 0.7)
    assert truth, "the corpus must contain planted near-duplicates"
    truth_j = {(i, j): v for i, j, v in truth}
    for i, j, v in result.pairs:
        assert truth_j[(i, j)] == v
    precision, recall, _ = precision_recall(result.pairs, truth)
    assert precision == 1.0
    assert recall >= 0.9
    assert set(result.stage_seconds) == set(STAGES)
    assert result.num_candidates >= len(result.pairs)
    assert all(len(c) >= 2 for c in result.clusters)


def test_each_stage_logs_one_info_line(caplog):
    docs = handmade_corpus(n_base=10)
    logger = logging.getLogger("neardup.test_pipeline")
    with caplog.at_level(logging.INFO, logger="neardup.test_pipeline"):
        NearDupPipeline(logger=logger).run(docs)
    messages = [r.getMessage() for r in caplog.records if r.name == "neardup.test_pipeline"]
    assert [m.split(":")[0] for m in messages] == list(STAGES)


def test_memory_measurement_is_optional():
    docs = handmade_corpus(n_base=5)
    assert NearDupPipeline().run(docs).peak_kib is None
    assert NearDupPipeline().run(docs, measure_memory=True).peak_kib > 0


def test_cluster_ids_and_bad_banding():
    docs = [Document("a", "x y z w v u t s"), Document("b", "x y z w v u t s"), Document("c", "q r")]
    result = NearDupPipeline(k=3).run(docs)
    assert result.cluster_ids() == [["a", "b"]]
    try:
        NearDupPipeline(bands=10, rows=10)
    except ValueError:
        pass
    else:
        raise AssertionError("bands * rows != num_perm must raise")


def test_on_a_60_document_synthetic_corpus():
    from utils.synthetic import generate_corpus

    docs = generate_corpus(n_base=37, dup_fraction=0.25, seed=2)   # exactly 60 documents
    assert len(docs) == 60
    pipe = NearDupPipeline(threshold=0.7)
    result = pipe.run(docs)
    truth = brute_force_pairs(pipe.shingle_all(docs), 0.7)
    assert truth
    truth_j = {(i, j): v for i, j, v in truth}
    assert all(truth_j[(i, j)] == v for i, j, v in result.pairs)
    precision, recall, _ = precision_recall(result.pairs, truth)
    assert precision == 1.0 and recall >= 0.9
