"""The end-to-end pipeline: shingle -> sign -> index -> verify -> cluster.

The cheap stages (MinHash and LSH banding) decide which pairs the exact stage
(Jaccard on the shingle sets) spends time on. Each stage logs one INFO line
with its count and its time.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import logging
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

from data_structures.union_find import UnionFind
from utils.ingest import Document, normalize
from utils.logging_setup import get_logger
from algorithms.lsh import LSHIndex
from algorithms.minhash import MinHasher
from algorithms.shingling import shingles
from algorithms.verify import Pair, verify_pairs

STAGES = ("shingle", "sign", "index", "verify", "cluster")


@dataclass
class PipelineResult:
    """What one run produced.

    Attributes:
        doc_ids: The document ids, by index.
        pairs: Verified pairs ``(i, j, J)`` with ``i < j`` and ``J >= threshold``.
        clusters: Duplicate groups (lists of document indices, size >= 2).
        num_candidates: Candidate pairs LSH proposed (and verification checked).
        stage_seconds: Wall-clock seconds per stage, keyed by :data:`STAGES`.
        peak_kib: tracemalloc peak in KiB if memory was measured, else None.
    """

    doc_ids: List[str]
    pairs: List[Pair]
    clusters: List[List[int]]
    num_candidates: int
    stage_seconds: Dict[str, float] = field(default_factory=dict)
    peak_kib: Optional[float] = None

    def cluster_ids(self) -> List[List[str]]:
        """Return the clusters as lists of document ids."""
        return [[self.doc_ids[i] for i in group] for group in self.clusters]


class NearDupPipeline:
    """Find near-duplicate pairs and clusters in a list of documents.

    Args:
        k: Shingle length in words.
        num_perm: MinHash signature length.
        bands: LSH bands b.
        rows: Rows per band r (``bands * rows == num_perm``).
        threshold: Jaccard threshold t for reported pairs.
        seed: Seed of the MinHash coefficients.
        logger: A logger; defaults to :func:`get_logger("neardup")`.
    """

    def __init__(self, k: int = 5, num_perm: int = 128, bands: int = 32, rows: int = 4,
                 threshold: float = 0.7, seed: int = 42, logger: Optional[logging.Logger] = None) -> None:
        if bands * rows != num_perm:
            raise ValueError(f"bands * rows must equal num_perm: {bands} * {rows} != {num_perm}")
        self.k = k
        self.num_perm = num_perm
        self.bands = bands
        self.rows = rows
        self.threshold = threshold
        self.seed = seed
        self.logger = logger or get_logger("neardup")
        self.hasher = MinHasher(num_perm=num_perm, seed=seed)

    def shingle_all(self, documents: Sequence[Document]) -> List[Set[int]]:
        """Return the shingle set of every document."""
        return [shingles(normalize(d.text), self.k) for d in documents]

    def run(self, documents: Sequence[Document], measure_memory: bool = False) -> PipelineResult:
        """Run all stages on ``documents``.

        Args:
            documents: The corpus.
            measure_memory: Trace allocations with ``tracemalloc`` and report
                the peak (this slows the run, so timings are taken without it).

        Returns:
            A :class:`PipelineResult`.
        """
        if measure_memory:
            tracemalloc.start()
        try:
            seconds: Dict[str, float] = {}
            log = self.logger

            t0 = time.perf_counter()
            sets = self.shingle_all(documents)
            seconds["shingle"] = time.perf_counter() - t0
            log.info("shingle: %d documents, %d shingles (k=%d) in %.3f s",
                     len(sets), sum(len(s) for s in sets), self.k, seconds["shingle"])

            t0 = time.perf_counter()
            signatures = self.hasher.signatures(sets)
            seconds["sign"] = time.perf_counter() - t0
            log.info("sign: %d signatures of %d values in %.3f s", len(signatures), self.num_perm, seconds["sign"])

            t0 = time.perf_counter()
            index = LSHIndex(self.num_perm, self.bands, self.rows)
            for i, sig in enumerate(signatures):
                index.insert(i, sig)
            candidates = index.candidate_pairs()
            seconds["index"] = time.perf_counter() - t0
            log.info("index: %d candidate pairs from b=%d, r=%d in %.3f s",
                     len(candidates), self.bands, self.rows, seconds["index"])

            t0 = time.perf_counter()
            pairs = verify_pairs(candidates, sets, self.threshold)
            seconds["verify"] = time.perf_counter() - t0
            log.info("verify: %d of %d candidates have J >= %.2f in %.3f s",
                     len(pairs), len(candidates), self.threshold, seconds["verify"])

            t0 = time.perf_counter()
            uf = UnionFind(len(documents))
            for i, j, _ in pairs:
                uf.union(i, j)
            clusters = uf.groups()
            seconds["cluster"] = time.perf_counter() - t0
            log.info("cluster: %d clusters covering %d documents in %.3f s",
                     len(clusters), sum(len(c) for c in clusters), seconds["cluster"])

            peak = None
            if measure_memory:
                peak = tracemalloc.get_traced_memory()[1] / 1024
        finally:
            if measure_memory:
                tracemalloc.stop()
        return PipelineResult([d.doc_id for d in documents], pairs, clusters, len(candidates), seconds, peak)
