"""The end-to-end pipeline: (prefilter) -> shingle -> sign -> index -> verify -> cluster.

A cheap stage decides where an exact stage spends its time. With
``method="lsh"`` (the default), MinHash signatures and LSH banding propose
candidate pairs and exact Jaccard verification keeps only the pairs that meet
the threshold. The other methods use the same shingles and the same exact
verification, so their outputs are directly comparable:

* ``"simhash"``: 64-bit SimHash fingerprints and pigeonhole tables propose
  pairs within ``k_bits`` Hamming distance (the E4 baseline).
* ``"prefix"``: the prefix-filter exact join; its output equals brute force.
* ``"brute"``: every pair is compared exactly (the O(n^2) baseline).

With ``exact_prefilter=True``, documents whose normalized text was already
seen are recorded as exact duplicates before shingling, through a Bloom
filter whose hits are confirmed against an exact digest; they skip the later
stages and are added back to the output afterwards, so the result is the
same as without the prefilter.

Each stage logs one INFO line with its count and its time; bucket statistics
are logged at DEBUG.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import hashlib
import logging
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from algorithms.lsh import LSHIndex
from algorithms.minhash import MinHasher
from algorithms.prefix_filter import prefix_candidates
from algorithms.shingling import shingle_tokens
from algorithms.simhash import candidate_pairs as simhash_candidates
from algorithms.simhash import fingerprints
from algorithms.verify import Pair, brute_force_pairs, verify_pairs
from data_structures.bloom_filter import BloomFilter
from data_structures.union_find import UnionFind
from utils.ingest import Document, normalize
from utils.logging_setup import get_logger

STAGES = ("shingle", "sign", "index", "verify", "cluster")
METHODS = ("lsh", "simhash", "brute", "prefix")


@dataclass
class PipelineResult:
    """What one run produced.

    Two results compare equal when everything but the timings and the memory
    peak is equal, so ``run(docs) == run(docs)`` checks reproducibility.

    Attributes:
        doc_ids: The document ids, by index.
        pairs: Verified pairs ``(i, j, J)`` with ``i < j`` and ``J >= threshold``.
        clusters: Duplicate groups (lists of document indices, size >= 2).
        num_candidates: Candidate pairs the method proposed (and verification checked).
        stage_seconds: Wall-clock seconds per stage, keyed by :data:`STAGES`
            (plus ``prefilter`` when it ran). Not compared.
        peak_kib: tracemalloc peak in KiB if memory was measured, else None. Not compared.
        method: The candidate method used.
        stats: Method-specific counts (bucket sizes, Bloom hits, ...).
    """

    doc_ids: List[str]
    pairs: List[Pair]
    clusters: List[List[int]]
    num_candidates: int
    stage_seconds: Dict[str, float] = field(default_factory=dict, compare=False)
    peak_kib: Optional[float] = field(default=None, compare=False)
    method: str = "lsh"
    stats: Dict[str, Any] = field(default_factory=dict)

    def cluster_ids(self) -> List[List[str]]:
        """Return the clusters as lists of document ids."""
        return [[self.doc_ids[i] for i in group] for group in self.clusters]


class NearDupPipeline:
    """Find near-duplicate pairs and clusters in a list of documents.

    Args:
        k: Shingle length (words, or characters with ``shingle_mode="char"``).
        num_perm: MinHash signature length.
        bands: LSH bands b.
        rows: Rows per band r (``bands * rows == num_perm``).
        threshold: Jaccard threshold t for reported pairs.
        seed: Seed of the MinHash coefficients and the Bloom filter.
        logger: A logger; defaults to :func:`get_logger("neardup")`.
        method: ``"lsh"``, ``"simhash"``, ``"brute"`` or ``"prefix"``.
        shingle_mode: ``"word"`` or ``"char"``.
        dtype: MinHash signature dtype, ``"uint64"`` or ``"uint32"``.
        max_bucket: LSH bucket cap (``None`` for no cap).
        k_bits: SimHash Hamming radius.
        exact_prefilter: Remove exact duplicates (by normalized text) first.
        bloom_fp_rate: Target false-positive rate of the prefilter's Bloom filter.

    Raises:
        ValueError: For an unknown method or ``bands * rows != num_perm``.
    """

    def __init__(
        self,
        k: int = 5,
        num_perm: int = 128,
        bands: int = 32,
        rows: int = 4,
        threshold: float = 0.7,
        seed: int = 42,
        logger: Optional[logging.Logger] = None,
        method: str = "lsh",
        shingle_mode: str = "word",
        dtype: str = "uint64",
        max_bucket: Optional[int] = None,
        k_bits: int = 3,
        exact_prefilter: bool = False,
        bloom_fp_rate: float = 0.01,
    ) -> None:
        if bands * rows != num_perm:
            raise ValueError(f"bands * rows must equal num_perm: {bands} * {rows} != {num_perm}")
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if shingle_mode not in ("word", "char"):
            raise ValueError(f"shingle_mode must be 'word' or 'char', got {shingle_mode!r}")
        self.k = k
        self.num_perm = num_perm
        self.bands = bands
        self.rows = rows
        self.threshold = threshold
        self.seed = seed
        self.method = method
        self.shingle_mode = shingle_mode
        self.max_bucket = max_bucket
        self.k_bits = k_bits
        self.exact_prefilter = exact_prefilter
        self.bloom_fp_rate = bloom_fp_rate
        self.logger = logger or get_logger("neardup")
        self.hasher = MinHasher(num_perm=num_perm, seed=seed, dtype=dtype)

    def shingle_all(self, documents: Sequence[Document]) -> List[Set[int]]:
        """Return the shingle set of every document."""
        return [shingle_tokens(normalize(d.text), self.k, self.shingle_mode) for d in documents]

    def _prefilter(self, tokens: List[List[str]]) -> Tuple[Dict[int, int], Dict[str, int]]:
        """Map each exact duplicate (by normalized text) to the first document with that text."""
        bloom = BloomFilter(
            capacity=max(1, len(tokens)), fp_rate=self.bloom_fp_rate, seed=self.seed
        )
        first: Dict[bytes, int] = {}
        dup_of: Dict[int, int] = {}
        hits = false_hits = 0
        for i, toks in enumerate(tokens):
            digest = hashlib.blake2b(" ".join(toks).encode("utf-8"), digest_size=16).digest()
            if bloom.add(digest):
                hits += 1
                if digest in first:
                    dup_of[i] = first[digest]
                    continue
                false_hits += 1  # a Bloom false positive: confirmed new, kept
            first[digest] = i
        return dup_of, {
            "exact_duplicates": len(dup_of),
            "bloom_hits": hits,
            "bloom_false_positives": false_hits,
            "bloom_bits": bloom.m,
            "bloom_k": bloom.k,
        }

    def run(
        self,
        documents: Sequence[Document],
        measure_memory: bool = False,
        keep_bucket_sizes: bool = False,
        shingle_sets: Optional[Sequence[Set[int]]] = None,
    ) -> PipelineResult:
        """Run all stages on ``documents``.

        Args:
            documents: The corpus.
            measure_memory: Trace allocations with ``tracemalloc`` and report
                the peak (this slows the run, so timings are taken without it).
            keep_bucket_sizes: Store every LSH bucket size in ``stats["bucket_sizes"]``.
            shingle_sets: Precomputed shingle sets for ``documents`` (as
                :meth:`shingle_all` returns them). The shingle stage is then
                skipped and timed as 0; the experiments use this to time
                shingling once and the method stages separately. Not allowed
                with ``exact_prefilter``.

        Returns:
            A :class:`PipelineResult`.
        """
        if measure_memory:
            tracemalloc.start()
        try:
            result = self._run(documents, keep_bucket_sizes, shingle_sets)
            if measure_memory:
                result.peak_kib = tracemalloc.get_traced_memory()[1] / 1024
        finally:
            if measure_memory:
                tracemalloc.stop()
        return result

    def _run(
        self,
        documents: Sequence[Document],
        keep_bucket_sizes: bool,
        shingle_sets: Optional[Sequence[Set[int]]] = None,
    ) -> PipelineResult:
        seconds: Dict[str, float] = {}
        stats: Dict[str, Any] = {}
        log = self.logger
        n = len(documents)
        if shingle_sets is not None:
            if self.exact_prefilter:
                raise ValueError("precomputed shingle_sets cannot be combined with exact_prefilter")
            if len(shingle_sets) != n:
                raise ValueError(f"{len(shingle_sets)} shingle sets for {n} documents")
            return self._from_sets(documents, list(shingle_sets), keep_bucket_sizes)

        t0 = time.perf_counter()
        tokens = [normalize(d.text) for d in documents]
        dup_of: Dict[int, int] = {}
        if self.exact_prefilter:
            dup_of, prefilter_stats = self._prefilter(tokens)
            stats.update(prefilter_stats)
            seconds["prefilter"] = time.perf_counter() - t0
            log.info(
                "prefilter: %d exact duplicates (%d Bloom hits, %d false positives) in %.3f s",
                len(dup_of),
                prefilter_stats["bloom_hits"],
                prefilter_stats["bloom_false_positives"],
                seconds["prefilter"],
            )
            t0 = time.perf_counter()
        reps = [i for i in range(n) if i not in dup_of]
        sets = [shingle_tokens(tokens[i], self.k, self.shingle_mode) for i in reps]
        seconds["shingle"] = time.perf_counter() - t0
        log.info(
            "shingle: %d documents, %d shingles (k=%d, %s) in %.3f s",
            len(sets),
            sum(len(s) for s in sets),
            self.k,
            self.shingle_mode,
            seconds["shingle"],
        )
        return self._stages(documents, sets, reps, dup_of, seconds, stats, keep_bucket_sizes)

    def _from_sets(
        self, documents: Sequence[Document], sets: List[Set[int]], keep_bucket_sizes: bool
    ) -> PipelineResult:
        """Run the stages after shingling on precomputed sets."""
        self.logger.info("shingle: reused %d precomputed shingle sets in %.3f s", len(sets), 0.0)
        return self._stages(
            documents,
            sets,
            list(range(len(documents))),
            {},
            {"shingle": 0.0},
            {},
            keep_bucket_sizes,
        )

    def _stages(
        self,
        documents: Sequence[Document],
        sets: List[Set[int]],
        reps: List[int],
        dup_of: Dict[int, int],
        seconds: Dict[str, float],
        stats: Dict[str, Any],
        keep_bucket_sizes: bool,
    ) -> PipelineResult:
        """The sign, index, verify and cluster stages on the representatives' shingle sets."""
        log = self.logger
        n = len(documents)

        t0 = time.perf_counter()
        prints: List[int] = []
        signatures = None
        if self.method == "lsh":
            signatures = self.hasher.signatures(sets)
            detail = f"{len(signatures)} MinHash signatures of {self.num_perm} values ({self.hasher.dtype})"
        elif self.method == "simhash":
            prints = fingerprints(sets)
            detail = f"{len(prints)} SimHash fingerprints of 64 bits"
        else:
            detail = f"not used by method {self.method}"
        seconds["sign"] = time.perf_counter() - t0
        log.info("sign: %s in %.3f s", detail, seconds["sign"])

        t0 = time.perf_counter()
        candidates: Set[Tuple[int, int]] = set()
        m = len(sets)
        if self.method == "lsh":
            index = LSHIndex(self.num_perm, self.bands, self.rows, max_bucket=self.max_bucket)
            for i, sig in enumerate(signatures):
                index.insert(i, sig)
            candidates = index.candidate_pairs()
            stats.update(
                largest_bucket=index.largest_bucket(),
                skipped_buckets=index.skipped_buckets,
                skipped_pairs=index.skipped_pairs,
            )
            if keep_bucket_sizes:
                stats["bucket_sizes"] = index.bucket_sizes()
            log.debug(
                "buckets: largest %d, skipped %d buckets (%d pairs) with max_bucket=%s",
                stats["largest_bucket"],
                index.skipped_buckets,
                index.skipped_pairs,
                self.max_bucket,
            )
            detail = f"{len(candidates)} candidate pairs from b={self.bands}, r={self.rows}"
        elif self.method == "simhash":
            sim_stats: Dict[str, int] = {}
            candidates = simhash_candidates(prints, self.k_bits, sim_stats)
            stats.update(sim_stats)
            detail = f"{len(candidates)} candidate pairs within {self.k_bits} bits"
        elif self.method == "prefix":
            prefix_stats: Dict[str, int] = {}
            candidates = prefix_candidates(sets, self.threshold, prefix_stats)
            stats.update(prefix_stats)
            detail = f"{len(candidates)} candidate pairs from the prefix and length filters"
        else:
            detail = f"{m * (m - 1) // 2} pairs (all of them)"
        seconds["index"] = time.perf_counter() - t0
        log.info("index: %s in %.3f s", detail, seconds["index"])

        t0 = time.perf_counter()
        if self.method == "brute":
            rep_pairs = brute_force_pairs(sets, self.threshold)
            num_candidates = m * (m - 1) // 2
        else:
            rep_pairs = verify_pairs(candidates, sets, self.threshold)
            num_candidates = len(candidates)
        pairs = self._expand(rep_pairs, reps, dup_of)
        seconds["verify"] = time.perf_counter() - t0
        log.info(
            "verify: %d of %d candidates have J >= %.2f in %.3f s",
            len(rep_pairs),
            num_candidates,
            self.threshold,
            seconds["verify"],
        )

        t0 = time.perf_counter()
        uf = UnionFind(n)
        for i, j, _ in pairs:
            uf.union(i, j)
        clusters = uf.groups()
        seconds["cluster"] = time.perf_counter() - t0
        log.info(
            "cluster: %d clusters covering %d documents in %.3f s",
            len(clusters),
            sum(len(c) for c in clusters),
            seconds["cluster"],
        )
        stats["candidates"] = num_candidates
        return PipelineResult(
            [d.doc_id for d in documents],
            pairs,
            clusters,
            num_candidates,
            seconds,
            None,
            self.method,
            stats,
        )

    def _expand(self, rep_pairs: List[Pair], reps: List[int], dup_of: Dict[int, int]) -> List[Pair]:
        """Map pairs of representatives back to document indices and add the exact duplicates."""
        if not dup_of:
            return [(reps[a], reps[b], v) for a, b, v in rep_pairs]
        group: Dict[int, List[int]] = {r: [r] for r in reps}
        for dup, first in dup_of.items():
            group[first].append(dup)
        out: List[Pair] = []
        for a, b, v in rep_pairs:
            for x in group[reps[a]]:
                for y in group[reps[b]]:
                    out.append((x, y, v) if x < y else (y, x, v))
        if self.threshold <= 1.0:
            for members in group.values():
                members.sort()
                out.extend(
                    (members[x], members[y], 1.0)
                    for x in range(len(members))
                    for y in range(x + 1, len(members))
                )
        out.sort(key=lambda p: (p[0], p[1]))
        return out
