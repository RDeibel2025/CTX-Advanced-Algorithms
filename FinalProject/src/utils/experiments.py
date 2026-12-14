"""Experiments E1-E8 (``python src/main.py experiments``): raw rows, processed rows and caps.

Every experiment takes its sizes, seeds and trials from the configuration.
Each timed setting runs ``experiments.trials`` times; the processed CSVs keep
the median, minimum and maximum of every time and the counts of the first
trial (the counts do not change between trials, because every run is seeded;
``trials_agree`` records that this was checked).

Ground truth is the exact set of pairs with Jaccard >= t. It comes from the
prefix filter, which returns exactly the brute-force pairs (tested on 200
seeded corpora, and checked again in E1 wherever brute force ran).

Shingling is timed once per trial and the method stages are timed on the
same shingle sets, so every method's total includes the same shingling
measurement. A method is capped at a size where one run passes
``experiments.cap_seconds``; brute force is also skipped at a size where the
quadratic extrapolation from the previous size passes the cap. Every cap is
written to ``caps.csv``.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import csv
import logging
import math
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from algorithms.lsh import LSHIndex, collision_probability
from algorithms.lsh import threshold as lsh_threshold
from algorithms.minhash import MinHasher
from algorithms.pipeline import NearDupPipeline, PipelineResult
from algorithms.prefix_filter import prefix_filter_pairs
from algorithms.simhash import fingerprints
from algorithms.verify import verify_pairs
from utils.config import Config, detect_hardware
from utils.datasets import DatasetUnavailable, load_newsgroups, synthetic_of_size
from utils.ingest import Document
from utils.memory import retained_kib

EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8")
TIME_COLUMNS = (
    "seconds",
    "prefilter_s",
    "shingle_s",
    "sign_s",
    "index_s",
    "verify_s",
    "cluster_s",
    "after_shingle_s",
)
PairSet = Set[Tuple[int, int]]

LOG = logging.getLogger("experiments")


def _quiet_logger() -> logging.Logger:
    """The pipeline logger used inside experiments: warnings only, so the progress lines stay readable."""
    logger = logging.getLogger("neardup.experiments")
    logger.setLevel(logging.WARNING)
    return logger


def pair_set(pairs: Iterable[Sequence]) -> PairSet:
    """Return ``{(i, j)}`` from ``(i, j, J)`` triples.

    Examples:
        >>> sorted(pair_set([(0, 1, 0.9), (2, 3, 1.0)]))
        [(0, 1), (2, 3)]
    """
    return {(p[0], p[1]) for p in pairs}


def recall_precision(found: PairSet, truth: PairSet) -> Tuple[Optional[float], Optional[float]]:
    """Return ``(recall, precision)``; recall is ``None`` when there is no truth, precision when nothing was found.

    Examples:
        >>> recall_precision({(0, 1)}, {(0, 1), (2, 3)})
        (0.5, 1.0)
        >>> recall_precision(set(), set())
        (None, None)
    """
    hit = len(found & truth)
    recall = hit / len(truth) if truth else None
    precision = hit / len(found) if found else None
    return recall, precision


def fit_slope(sizes: Sequence[float], seconds: Sequence[float]) -> Optional[float]:
    """Least-squares slope of log(seconds) against log(n); ``None`` with fewer than two points.

    Examples:
        >>> round(fit_slope([1000, 2000, 4000], [1.0, 4.0, 16.0]), 6)
        2.0
    """
    if len(sizes) < 2:
        return None
    slope, _ = np.polyfit(np.log(np.asarray(sizes, float)), np.log(np.asarray(seconds, float)), 1)
    return float(slope)


class Runner:
    """Runs the experiments and writes their CSVs.

    Args:
        config: The validated configuration (already shrunk by :func:`utils.config.quick` for ``--quick``).
        out_root: Folder that holds ``raw/`` and ``processed/`` (``results`` or ``results/quick``).
        quick: Whether this is a ``--quick`` run (recorded in ``environment.csv``).
    """

    def __init__(self, config: Config, out_root: str, quick: bool = False) -> None:
        self.config = config
        self.exp = config["experiments"]
        self.trials = self.exp["trials"]
        self.cap = float(self.exp["cap_seconds"])
        self.seed = config["seed"]
        self.pipe = dict(config["pipeline"])
        self.quick = quick
        self.raw_dir = os.path.join(out_root, "raw")
        self.processed_dir = os.path.join(out_root, "processed")
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        self.caps: List[Dict[str, Any]] = []
        self._corpora: Dict[Any, List[Document]] = {}
        self._sets: Dict[Any, List[Set[int]]] = {}
        self._truth: Dict[Any, Tuple[PairSet, float]] = {}
        self.truth_stats: Dict[Any, Dict[str, int]] = {}
        self.logger = _quiet_logger()

    # ------------------------------------------------------------------ data
    def corpus(self, name: str, n: Optional[int] = None) -> List[Document]:
        """Synthetic corpus of exactly ``n`` documents, or the 20 Newsgroups posts (cached per run)."""
        key = (name, n)
        if key not in self._corpora:
            t0 = time.perf_counter()
            if name == "synthetic":
                docs = synthetic_of_size(n, self.seed, self.config["synthetic"])
            else:
                docs = load_newsgroups(self.config["data"]["cache_dir"], limit=n)
            self._corpora[key] = docs
            LOG.info("loaded %s: %d documents in %.1f s", name, len(docs), time.perf_counter() - t0)
        return self._corpora[key]

    def shingle_sets(self, name: str, n: Optional[int], k: int, mode: str) -> List[Set[int]]:
        """Shingle sets of a corpus (cached per run; used for ground truth, not for timing)."""
        key = (name, n, k, mode)
        if key not in self._sets:
            self._sets[key] = self.pipeline(k=k, shingle_mode=mode).shingle_all(
                self.corpus(name, n)
            )
        return self._sets[key]

    def truth(
        self, name: str, n: Optional[int], k: int = 5, mode: str = "word", t: Optional[float] = None
    ) -> Tuple[PairSet, float]:
        """Exact pairs with J >= t from the prefix filter, and the seconds the join took."""
        t = self.pipe["threshold"] if t is None else t
        key = (name, n, k, mode, t)
        if key not in self._truth:
            sets = self.shingle_sets(name, n, k, mode)
            stats: Dict[str, int] = {}
            t0 = time.perf_counter()
            pairs = pair_set(prefix_filter_pairs(sets, t, stats))
            self._truth[key] = (pairs, time.perf_counter() - t0)
            self.truth_stats[key] = stats
            LOG.info(
                "truth %s n=%s k=%d %s t=%.2f: %d pairs in %.1f s",
                name,
                n,
                k,
                mode,
                t,
                len(pairs),
                self._truth[key][1],
            )
        return self._truth[key]

    def drop(self, name: str, n: Optional[int]) -> None:
        """Free the cached shingle sets and truth of one corpus (the documents stay cached)."""
        for cache in (self._sets, self._truth, self.truth_stats):
            for key in [key for key in cache if key[:2] == (name, n)]:
                del cache[key]

    # ------------------------------------------------------------- helpers
    def pipeline(self, **overrides: Any) -> NearDupPipeline:
        """A pipeline with the configured parameters, a quiet logger and ``overrides`` applied."""
        kwargs = dict(self.pipe)
        kwargs.update(overrides)
        if "bands" in overrides or "rows" in overrides:
            kwargs["num_perm"] = kwargs["bands"] * kwargs["rows"]
        return NearDupPipeline(seed=self.seed, logger=self.logger, **kwargs)

    def timed_shingles(
        self, pipe: NearDupPipeline, docs: Sequence[Document]
    ) -> Tuple[List[Set[int]], float]:
        """Shingle every document; return the sets and the seconds."""
        t0 = time.perf_counter()
        sets = pipe.shingle_all(docs)
        return sets, time.perf_counter() - t0

    def add_cap(
        self, experiment: str, setting: str, n: Optional[int], seconds: float, kind: str, note: str
    ) -> None:
        """Record a cap: ``kind`` is ``measured`` (one run passed the cap) or ``predicted``."""
        self.caps.append(
            {
                "experiment": experiment,
                "setting": setting,
                "n": n,
                "seconds": round(seconds, 3),
                "kind": kind,
                "cap_seconds": self.cap,
                "note": note,
            }
        )
        LOG.warning("cap %s %s n=%s: %s", experiment, setting, n, note)

    @staticmethod
    def stage_row(result: PipelineResult, shingle_s: float) -> Dict[str, Any]:
        """Time columns of one run: the Bloom prefilter (if any), shingling and the method's own stages.

        Before Week 16 the prefilter time was left out, so the Bloom variant of E5 (run in Week 15) understates
        its total; E8 was run with this fix.
        """
        s = result.stage_seconds
        row = {
            "prefilter_s": s.get(
                "prefilter", 0.0
            ),  # normalization + Bloom stage (exact_prefilter only)
            "shingle_s": shingle_s,
            "sign_s": s.get("sign", 0.0),
            "index_s": s.get("index", 0.0),
            "verify_s": s.get("verify", 0.0),
            "cluster_s": s.get("cluster", 0.0),
        }
        row["seconds"] = sum(row.values())
        return row

    # ---------------------------------------------------------------- E1
    def e1(self) -> List[Dict[str, Any]]:
        """E1 scaling: runtime of brute force, prefix filter, LSH and SimHash against n (synthetic)."""
        cfg = self.exp["E1"]
        methods = list(cfg["methods"])
        stopped: Dict[str, str] = {}
        last: Dict[str, Tuple[int, float]] = {}
        rows: List[Dict[str, Any]] = []
        for n in cfg["sizes"]:
            docs = self.corpus("synthetic", n)
            active = []
            for m in methods:
                if m in stopped:
                    continue
                if m == "brute" and m in last:
                    n0, t0 = last[m]
                    predicted = t0 * (n / n0) ** 2
                    if predicted > self.cap:
                        stopped[m] = (
                            f"quadratic extrapolation from n={n0} ({t0:.1f} s) predicts {predicted:.0f} s"
                        )
                        self.add_cap(
                            "E1",
                            m,
                            n,
                            predicted,
                            "predicted",
                            stopped[m] + f" > {self.cap:.0f} s; "
                            "brute force not run at this size or larger",
                        )
                        continue
                active.append(m)
            truth_by_trial: Dict[int, PairSet] = {}
            found: Dict[Tuple[str, int], PairSet] = {}
            for trial in range(self.trials):
                sets, shingle_s = self.timed_shingles(self.pipeline(), docs)
                for m in active:
                    if m in stopped:
                        continue
                    result = self.pipeline(method=m).run(docs, shingle_sets=sets)
                    row = {
                        "experiment": "E1",
                        "dataset": "synthetic",
                        "n": n,
                        "method": m,
                        "trial": trial,
                    }
                    row.update(self.stage_row(result, shingle_s))
                    row.update(
                        candidates=result.num_candidates,
                        pairs=len(result.pairs),
                        clusters=len(result.clusters),
                    )
                    found[(m, trial)] = pair_set(result.pairs)
                    if m == "prefix":
                        truth_by_trial[trial] = found[(m, trial)]
                    rows.append(row)
                    LOG.info(
                        "E1 n=%d %-7s trial %d: %.2f s, %d pairs",
                        n,
                        m,
                        trial,
                        row["seconds"],
                        row["pairs"],
                    )
                    if row["seconds"] > self.cap:
                        stopped[m] = f"one run at n={n} took {row['seconds']:.1f} s"
                        self.add_cap(
                            "E1",
                            m,
                            n,
                            row["seconds"],
                            "measured",
                            stopped[m] + f" > {self.cap:.0f} s; no more trials or larger sizes",
                        )
                del sets
            for row in rows:
                if row["n"] != n:
                    continue
                truth = truth_by_trial.get(row["trial"])
                mine = found[(row["method"], row["trial"])]
                if truth is not None:
                    row["recall"], row["precision"] = recall_precision(mine, truth)
                    row["true_pairs"] = len(truth)
                if row["method"] == "brute" and truth is not None:
                    row["prefix_equals_brute"] = mine == truth
            for m in active:
                times = [r["seconds"] for r in rows if r["n"] == n and r["method"] == m]
                if times:
                    last[m] = (n, statistics.median(times))
        return rows

    # ---------------------------------------------------------------- E2
    def e2(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """E2 banding sweep at one size: candidates verified against recall, and the empirical s-curves.

        All bandings use the same signature length (b * r = 128), so each
        trial signs once and every banding indexes the same signatures; each
        banding's total is that signing time plus its own index and verify
        times.
        """
        cfg = self.exp["E2"]
        n = cfg["size"]
        docs = self.corpus("synthetic", n)
        truth, truth_s = self.truth("synthetic", n)
        low_truth = self.truth("synthetic", n, t=cfg["s_curve_min_j"])[0]
        sets_ref = self.shingle_sets("synthetic", n, self.pipe["k"], self.pipe["shingle_mode"])
        low_pairs = sorted(low_truth)
        low_j = np.array(
            [len(sets_ref[i] & sets_ref[j]) / len(sets_ref[i] | sets_ref[j]) for i, j in low_pairs]
        )
        bins = np.round(np.arange(cfg["s_curve_min_j"], 1.0 + 1e-9, 0.05), 2)
        rows: List[Dict[str, Any]] = []
        curve: List[Dict[str, Any]] = []
        num_perm = {b * r for b, r in cfg["bandings"]}
        if len(num_perm) != 1:
            raise ValueError(f"E2 bandings must share one signature length, got {sorted(num_perm)}")
        num_perm_value = num_perm.pop()
        for trial in range(self.trials):
            sets, shingle_s = self.timed_shingles(self.pipeline(), docs)
            hasher = MinHasher(num_perm_value, seed=self.seed, dtype=self.pipe["dtype"])
            t0 = time.perf_counter()
            sigs = hasher.signatures(sets)
            sign_s = time.perf_counter() - t0
            for b, r in cfg["bandings"]:
                t0 = time.perf_counter()
                index = LSHIndex(num_perm_value, b, r)
                for i, sig in enumerate(sigs):
                    index.insert(i, sig)
                cands = index.candidate_pairs()
                index_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                pairs = pair_set(verify_pairs(cands, sets, self.pipe["threshold"]))
                verify_s = time.perf_counter() - t0
                recall, precision = recall_precision(pairs, truth)
                hit = len(cands & truth)
                row = {
                    "experiment": "E2",
                    "dataset": "synthetic",
                    "n": n,
                    "bands": b,
                    "rows": r,
                    "trial": trial,
                    "seconds": shingle_s + sign_s + index_s + verify_s,
                    "shingle_s": shingle_s,
                    "sign_s": sign_s,
                    "index_s": index_s,
                    "verify_s": verify_s,
                    "threshold_estimate": lsh_threshold(b, r),
                    "candidates": len(cands),
                    "pairs": len(pairs),
                    "true_pairs": len(truth),
                    "recall": recall,
                    "precision": precision,
                    "candidate_precision": hit / len(cands) if cands else None,
                    "largest_bucket": index.largest_bucket(),
                    "truth_seconds": truth_s,
                }
                rows.append(row)
                LOG.info(
                    "E2 b=%d r=%d trial %d: %d candidates, recall %.4f, %.2f s",
                    b,
                    r,
                    trial,
                    len(cands),
                    recall or 0.0,
                    row["seconds"],
                )
                if trial == 0:
                    hits = np.array([p in cands for p in low_pairs], dtype=bool)
                    for lo in bins[:-1]:
                        mask = (
                            (low_j >= lo) & (low_j < lo + 0.05 - 1e-12)
                            if lo < 0.95
                            else (low_j >= lo)
                        )
                        mid = lo + 0.025
                        expected = [collision_probability(float(j), b, r) for j in low_j[mask]]
                        share = float(hits[mask].mean()) if mask.any() else None
                        curve.append(
                            {
                                "bands": b,
                                "rows": r,
                                "j_low": round(float(lo), 2),
                                "j_high": round(float(lo) + 0.05, 2),
                                "pairs_in_bin": int(mask.sum()),
                                "mean_j": float(low_j[mask].mean()) if mask.any() else None,
                                "empirical": share,
                                "theory_mid": collision_probability(float(mid), b, r),
                                "theory_mean": float(np.mean(expected)) if expected else None,
                                "binomial_se": (
                                    math.sqrt(
                                        np.mean(expected) * (1 - np.mean(expected)) / len(expected)
                                    )
                                    if expected
                                    else None
                                ),
                            }
                        )
            del sets, sigs
        return rows, curve

    # ---------------------------------------------------------------- E3
    def e3(self) -> List[Dict[str, Any]]:
        """E3 shingle size: word k and character k, pairs found and recall against the exact join for that k."""
        cfg = self.exp["E3"]
        rows: List[Dict[str, Any]] = []
        settings = [(cfg["size"], "word", k) for k in cfg["word_k"]]
        char_size = cfg.get("char_size", cfg["size"])
        settings += [(char_size, "char", k) for k in cfg["char_k"]]
        if char_size != cfg["size"]:
            settings += [(char_size, "word", k) for k in cfg["word_k"]]
        for n, mode, k in settings:
            docs = self.corpus("synthetic", n)
            truth, truth_s = self.truth("synthetic", n, k=k, mode=mode)
            if truth_s > self.cap:
                self.add_cap(
                    "E3",
                    f"prefix-filter truth, {mode} k={k}",
                    n,
                    truth_s,
                    "measured",
                    f"the exact join took {truth_s:.1f} s > {self.cap:.0f} s",
                )
            if mode == "char" and n < cfg["size"]:
                cands = self.truth_stats[("synthetic", n, k, mode, self.pipe["threshold"])][
                    "candidates"
                ]
                share = cands / max(1, n * (n - 1) // 2)
                predicted = truth_s * (cfg["size"] / n) ** 2
                self.add_cap(
                    "E3",
                    f"char k={k}",
                    cfg["size"],
                    predicted,
                    "predicted",
                    f"the exact join for character {k}-shingles took {truth_s:.1f} s at n={n} "
                    f"({cands} candidates, {share:.0%} of all pairs, so the work grows with n^2); "
                    f"that predicts {predicted:.0f} s at n={cfg['size']} > {self.cap:.0f} s, "
                    f"so character shingles run at n={n}",
                )
            for trial in range(self.trials):
                pipe = self.pipeline(k=k, shingle_mode=mode)
                sets, shingle_s = self.timed_shingles(pipe, docs)
                result = pipe.run(docs, shingle_sets=sets)
                found = pair_set(result.pairs)
                recall, precision = recall_precision(found, truth)
                row = {
                    "experiment": "E3",
                    "dataset": "synthetic",
                    "n": n,
                    "mode": mode,
                    "k": k,
                    "trial": trial,
                }
                row.update(self.stage_row(result, shingle_s))
                row.update(
                    mean_set_size=sum(map(len, sets)) / max(1, len(sets)),
                    candidates=result.num_candidates,
                    pairs=len(found),
                    true_pairs=len(truth),
                    recall=recall,
                    precision=precision,
                    truth_seconds=truth_s,
                )
                rows.append(row)
                LOG.info(
                    "E3 n=%d %s k=%d trial %d: %d pairs (truth %d), %.2f s",
                    n,
                    mode,
                    k,
                    trial,
                    len(found),
                    len(truth),
                    row["seconds"],
                )
                del sets
        return rows

    # ---------------------------------------------------------------- E4
    def _compare(
        self,
        experiment: str,
        name: str,
        n: Optional[int],
        docs: Sequence[Document],
        variants: List[Tuple[str, Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        truth, truth_s = self.truth(name, n)
        rows = []
        for trial in range(self.trials):
            sets, shingle_s = self.timed_shingles(self.pipeline(), docs)
            for label, overrides in variants:
                result = self.pipeline(**overrides).run(docs, shingle_sets=sets)
                found = pair_set(result.pairs)
                recall, precision = recall_precision(found, truth)
                hit = len(found & truth)
                row = {
                    "experiment": experiment,
                    "dataset": name,
                    "n": len(docs),
                    "method": label,
                    "trial": trial,
                }
                row.update(self.stage_row(result, shingle_s))
                row.update(
                    candidates=result.num_candidates,
                    pairs=len(found),
                    true_pairs=len(truth),
                    recall=recall,
                    precision=precision,
                    candidate_precision=(
                        hit / result.num_candidates if result.num_candidates else None
                    ),
                    truth_seconds=truth_s,
                )
                rows.append(row)
                LOG.info(
                    "%s %s %-12s trial %d: recall %s, %d candidates, %.2f s",
                    experiment,
                    name,
                    label,
                    trial,
                    f"{recall:.4f}" if recall is not None else "n/a",
                    result.num_candidates,
                    row["seconds"],
                )
            del sets
        return rows

    def e4(self) -> List[Dict[str, Any]]:
        """E4 MinHash-LSH against SimHash (k_bits from the config) on synthetic text and 20 Newsgroups."""
        cfg = self.exp["E4"]
        variants = [("lsh", {"method": "lsh"})]
        variants += [
            (f"simhash_k{kb}", {"method": "simhash", "k_bits": kb}) for kb in cfg["k_bits"]
        ]
        n = cfg["size"]
        rows = self._compare("E4", "synthetic", n, self.corpus("synthetic", n), variants)
        if cfg.get("newsgroups", True):
            limit = cfg.get("limit")
            try:
                docs = self.corpus("newsgroups", limit)
            except DatasetUnavailable as err:
                self.add_cap(
                    "E4", "20 Newsgroups", limit, 0.0, "skipped", f"dataset unavailable: {err}"
                )
                return rows
            rows += self._compare("E4", "newsgroups", limit, docs, variants)
        return rows

    # ---------------------------------------------------------------- E5
    def e5(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """E5 real corpus: LSH with and without the bucket cap, the Bloom stage, buckets and clusters."""
        cfg = self.exp["E5"]
        limit = cfg.get("limit")
        try:
            docs = self.corpus("newsgroups", limit)
        except DatasetUnavailable as err:
            self.add_cap(
                "E5", "20 Newsgroups", limit, 0.0, "skipped", f"dataset unavailable: {err}"
            )
            return [], [], []
        truth, truth_s = self.truth("newsgroups", limit)
        cap = cfg["max_bucket"]
        variants = [
            ("lsh", {}),
            (f"lsh_max_bucket_{cap}", {"max_bucket": cap}),
            ("lsh_bloom", {"exact_prefilter": True}),
        ]
        rows: List[Dict[str, Any]] = []
        buckets: List[Dict[str, Any]] = []
        clusters: List[Dict[str, Any]] = []
        reference: Optional[PipelineResult] = None
        for trial in range(self.trials):
            sets, shingle_s = self.timed_shingles(self.pipeline(), docs)
            for label, overrides in variants:
                pipe = self.pipeline(**overrides)
                if overrides.get("exact_prefilter"):
                    result = pipe.run(docs)  # the Bloom stage needs the raw documents
                    times = self.stage_row(result, result.stage_seconds.get("shingle", 0.0))
                else:
                    result = pipe.run(docs, shingle_sets=sets, keep_bucket_sizes=(trial == 0))
                    times = self.stage_row(result, shingle_s)
                found = pair_set(result.pairs)
                recall, precision = recall_precision(found, truth)
                st = result.stats
                row = {
                    "experiment": "E5",
                    "dataset": "newsgroups",
                    "n": len(docs),
                    "method": label,
                    "trial": trial,
                }
                row.update(times)
                row.update(
                    candidates=result.num_candidates,
                    pairs=len(found),
                    true_pairs=len(truth),
                    recall=recall,
                    precision=precision,
                    clusters=len(result.clusters),
                    largest_cluster=max((len(c) for c in result.clusters), default=0),
                    largest_bucket=st.get("largest_bucket"),
                    skipped_buckets=st.get("skipped_buckets"),
                    skipped_pairs=st.get("skipped_pairs"),
                    exact_duplicates=st.get("exact_duplicates"),
                    bloom_hits=st.get("bloom_hits"),
                    bloom_false_positives=st.get("bloom_false_positives"),
                    bloom_bits=st.get("bloom_bits"),
                    bloom_k=st.get("bloom_k"),
                    truth_seconds=truth_s,
                )
                if label == "lsh":
                    reference = result
                elif label == "lsh_bloom" and reference is not None:
                    row["same_pairs_as_lsh"] = result.pairs == reference.pairs
                rows.append(row)
                LOG.info(
                    "E5 %-18s trial %d: %d pairs, recall %.4f, largest bucket %s, %.2f s",
                    label,
                    trial,
                    len(found),
                    recall or 0.0,
                    st.get("largest_bucket"),
                    row["seconds"],
                )
                if trial == 0 and "bucket_sizes" in st:
                    counts: Dict[int, int] = {}
                    for size in st["bucket_sizes"]:
                        counts[size] = counts.get(size, 0) + 1
                    buckets += [
                        {
                            "method": label,
                            "bucket_size": s,
                            "buckets": c,
                            "pairs_if_verified": c * s * (s - 1) // 2,
                            "over_cap": s > cap,
                        }
                        for s, c in sorted(counts.items())
                    ]
                if trial == 0 and label in ("lsh", f"lsh_max_bucket_{cap}"):
                    sizes: Dict[int, int] = {}
                    for group in result.clusters:
                        sizes[len(group)] = sizes.get(len(group), 0) + 1
                    clusters += [
                        {"method": label, "cluster_size": s, "clusters": c}
                        for s, c in sorted(sizes.items())
                    ]
            del sets
        truth_sizes: Dict[int, int] = {}
        for group in _groups(len(docs), truth):
            truth_sizes[len(group)] = truth_sizes.get(len(group), 0) + 1
        clusters += [
            {"method": "exact (prefix filter)", "cluster_size": s, "clusters": c}
            for s, c in sorted(truth_sizes.items())
        ]
        return rows, buckets, clusters

    # ---------------------------------------------------------------- E6
    def e6(self) -> List[Dict[str, Any]]:
        """E6 memory per document: shingle sets, uint64 and uint32 signatures and SimHash fingerprints.

        tracemalloc counts allocations, which do not change between runs for a
        fixed seed and input, so each setting is measured once and never timed.
        """
        rows: List[Dict[str, Any]] = []
        for n in self.exp["E6"]["sizes"]:
            docs = self.corpus("synthetic", n)
            pipe = self.pipeline()
            sets, kept, peak = retained_kib(pipe.shingle_all, docs)
            measured = [("shingle sets (Python)", kept, peak, sum(map(len, sets)) / n)]
            for dtype in ("uint64", "uint32"):
                hasher = MinHasher(self.pipe["num_perm"], seed=self.seed, dtype=dtype)
                sigs, kept, peak = retained_kib(hasher.signatures, sets)
                measured.append(
                    (
                        f"MinHash {dtype} ({self.pipe['num_perm']} values)",
                        kept,
                        peak,
                        sigs.nbytes / n / 1024,
                    )
                )
                del sigs
            prints, kept, peak = retained_kib(fingerprints, sets)
            measured.append(("SimHash fingerprints (64-bit int)", kept, peak, None))
            del prints, sets
            for what, kept, peak, extra in measured:
                rows.append(
                    {
                        "experiment": "E6",
                        "dataset": "synthetic",
                        "n": n,
                        "structure": what,
                        "retained_kib": kept,
                        "peak_kib": peak,
                        "retained_kib_per_doc": kept / n,
                        "peak_kib_per_doc": peak / n,
                        "mean_shingles_per_doc": extra if what.startswith("shingle") else None,
                        "array_kib_per_doc": extra if what.startswith("MinHash") else None,
                    }
                )
                LOG.info(
                    "E6 n=%d %-34s retained %.2f KiB/doc, peak %.2f KiB/doc",
                    n,
                    what,
                    kept / n,
                    peak / n,
                )
            self.drop("synthetic", n)
        return rows

    # ---------------------------------------------------------------- E7
    @staticmethod
    def matched_banding(t: float, num_perm: int = 128) -> Tuple[int, int]:
        """The (b, r) with b * r <= num_perm whose s-curve threshold (1/b)^(1/r) is closest to ``t``.

        Examples:
            >>> Runner.matched_banding(0.7)
            (16, 8)
        """
        best = min(
            ((num_perm // r, r) for r in range(1, num_perm + 1) if num_perm // r >= 1),
            key=lambda br: (abs(lsh_threshold(*br) - t), -br[0] * br[1]),
        )
        return best

    def e7(self) -> List[Dict[str, Any]]:
        """E7 threshold sweep: the exact prefix filter against LSH with a banding matched to each threshold."""
        cfg = self.exp["E7"]
        n = cfg["size"]
        docs = self.corpus("synthetic", n)
        rows: List[Dict[str, Any]] = []
        for trial in range(self.trials):
            sets, shingle_s = self.timed_shingles(self.pipeline(), docs)
            for t in cfg["thresholds"]:
                exact = self.pipeline(method="prefix", threshold=t).run(docs, shingle_sets=sets)
                truth = pair_set(exact.pairs)
                b, r = self.matched_banding(t, self.pipe["num_perm"])
                approx = self.pipeline(method="lsh", threshold=t, bands=b, rows=r).run(
                    docs, shingle_sets=sets
                )
                found = pair_set(approx.pairs)
                recall, precision = recall_precision(found, truth)
                for label, result in (("prefix", exact), ("lsh_matched", approx)):
                    row = {
                        "experiment": "E7",
                        "dataset": "synthetic",
                        "n": n,
                        "threshold": t,
                        "method": label,
                        "trial": trial,
                    }
                    row.update(self.stage_row(result, shingle_s))
                    row["after_shingle_s"] = row["seconds"] - shingle_s
                    row.update(
                        bands=b if label != "prefix" else None,
                        rows=r if label != "prefix" else None,
                        s_curve_threshold=lsh_threshold(b, r) if label != "prefix" else None,
                        candidates=result.num_candidates,
                        pairs=len(result.pairs),
                        true_pairs=len(truth),
                        recall=recall if label != "prefix" else 1.0,
                        precision=precision if label != "prefix" else 1.0,
                    )
                    rows.append(row)
                LOG.info(
                    "E7 t=%.1f trial %d: prefix %.2f s (%d cands), LSH %dx%d %.2f s recall %.4f",
                    t,
                    trial,
                    sum(exact.stage_seconds.values()),
                    exact.num_candidates,
                    b,
                    r,
                    sum(approx.stage_seconds.values()),
                    recall or 0.0,
                )
            del sets
        return rows

    # ---------------------------------------------------------------- E8
    def e8(self) -> List[Dict[str, Any]]:
        """E8 stage ablation: LSH with and without the Bloom exact-duplicate stage and the bucket cap."""
        cfg = self.exp["E8"]
        n = cfg["size"]
        cap = cfg["max_bucket"]
        docs = self.corpus("synthetic", n)
        truth, _ = self.truth("synthetic", n)
        variants = [
            ("lsh", {}),
            ("lsh_bloom", {"exact_prefilter": True}),
            (f"lsh_cap_{cap}", {"max_bucket": cap}),
            (f"lsh_bloom_cap_{cap}", {"exact_prefilter": True, "max_bucket": cap}),
        ]
        rows: List[Dict[str, Any]] = []
        for trial in range(self.trials):
            for label, overrides in variants:
                result = self.pipeline(**overrides).run(docs)
                found = pair_set(result.pairs)
                recall, precision = recall_precision(found, truth)
                st = result.stats
                row = {
                    "experiment": "E8",
                    "dataset": "synthetic",
                    "n": n,
                    "method": label,
                    "trial": trial,
                }
                row.update(self.stage_row(result, result.stage_seconds.get("shingle", 0.0)))
                row.update(
                    candidates=result.num_candidates,
                    pairs=len(found),
                    true_pairs=len(truth),
                    recall=recall,
                    precision=precision,
                    largest_bucket=st.get("largest_bucket"),
                    skipped_pairs=st.get("skipped_pairs"),
                    exact_duplicates=st.get("exact_duplicates"),
                    bloom_false_positives=st.get("bloom_false_positives"),
                )
                rows.append(row)
                LOG.info(
                    "E8 %-18s trial %d: %.2f s, recall %.4f",
                    label,
                    trial,
                    row["seconds"],
                    recall or 0.0,
                )
        return rows


def _groups(n: int, pairs: Iterable[Tuple[int, int]]) -> List[List[int]]:
    from data_structures.union_find import UnionFind

    uf = UnionFind(n)
    for i, j in pairs:
        uf.union(i, j)
    return uf.groups()


# ----------------------------------------------------------------- CSV I/O
def write_csv(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    """Write dictionaries as CSV with the union of their keys (first-seen order) as the header."""
    header: List[str] = []
    for row in rows:
        for key in row:
            if key not in header:
                header.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(v) for k, v in row.items()})


def _fmt(value: Any) -> Any:
    if isinstance(value, float):
        return f"{value:.6g}" if not math.isnan(value) else ""
    return "" if value is None else value


def aggregate(rows: Sequence[Dict[str, Any]], keys: Sequence[str]) -> List[Dict[str, Any]]:
    """Group trial rows by ``keys``: median, min and max of each time column; counts from the first trial.

    ``trials_agree`` is True when every count column is identical across the
    trials of a group (it should be: every run is seeded).

    Examples:
        >>> rows = [{"n": 1, "trial": t, "seconds": s, "pairs": 5} for t, s in enumerate([3.0, 1.0, 2.0])]
        >>> out = aggregate(rows, ["n"])[0]
        >>> out["seconds_median"], out["seconds_min"], out["seconds_max"], out["pairs"], out["trials_agree"]
        (2.0, 1.0, 3.0, 5, True)
    """
    groups: Dict[Tuple, List[Dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(k) for k in keys), []).append(row)
    out = []
    for group in groups.values():
        first = group[0]
        agg: Dict[str, Any] = {k: first.get(k) for k in keys}
        agg["trials"] = len(group)
        for col in TIME_COLUMNS:
            values = [r[col] for r in group if r.get(col) is not None]
            if values:
                agg[f"{col}_median"] = statistics.median(values)
                agg[f"{col}_min"] = min(values)
                agg[f"{col}_max"] = max(values)
        counts = [
            c
            for c in first
            if c not in keys and c not in TIME_COLUMNS and c not in ("trial", "experiment")
        ]
        for col in counts:
            agg[col] = first.get(col)
        agg["trials_agree"] = all(
            all(r.get(c) == first.get(c) for c in counts if not c.endswith("seconds"))
            for r in group
        )
        out.append(agg)
    return out


def _merge_csv(path: str, rows: Sequence[Dict[str, Any]], experiments: Sequence[str]) -> None:
    """Replace the rows of ``experiments`` in a shared CSV (keyed by its ``experiment`` column)."""
    kept: List[Dict[str, Any]] = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as handle:
            kept = [r for r in csv.DictReader(handle) if r.get("experiment") not in experiments]
    write_csv(path, kept + list(rows))


def environment_rows(config: Config, quick: bool) -> List[Dict[str, Any]]:
    """The hardware and software the run used (written to ``raw/environment.csv``)."""
    import matplotlib
    import pandas
    import sklearn

    hw = detect_hardware()
    rows = [{"key": key, "value": value} for key, value in hw.items()]
    rows += [
        {"key": "numpy", "value": np.__version__},
        {"key": "scikit-learn", "value": sklearn.__version__},
        {"key": "pandas", "value": pandas.__version__},
        {"key": "matplotlib", "value": matplotlib.__version__},
        {"key": "implementation", "value": platform.python_implementation()},
        {"key": "seed", "value": config["seed"]},
        {"key": "trials", "value": config["experiments"]["trials"]},
        {"key": "cap_seconds", "value": config["experiments"]["cap_seconds"]},
        {"key": "quick", "value": quick},
        {"key": "run_at_utc", "value": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")},
    ]
    return rows


# ----------------------------------------------------------------- entry
def run_experiments(
    config: Config, out_root: str, only: Optional[Sequence[str]] = None, quick: bool = False
) -> Dict[str, float]:
    """Run the chosen experiments (all by default) and write raw and processed CSVs under ``out_root``.

    Args:
        config: The validated configuration.
        out_root: Folder for ``raw/`` and ``processed/``.
        only: Experiment ids to run, for example ``["E1", "E2"]``.
        quick: Whether ``config`` was shrunk with ``--quick``.

    Returns:
        Wall-clock seconds per experiment run.

    Complexity:
        Dominated by E1: O(n) per method per size for LSH and SimHash, O(n^2)
        for brute force up to its cap.
    """
    chosen = [e for e in EXPERIMENTS if (not only or e in only) and e in config["experiments"]]
    unknown = [e for e in (only or []) if e not in EXPERIMENTS]
    if unknown:
        raise ValueError(f"unknown experiments {unknown}; expected some of {EXPERIMENTS}")
    runner = Runner(config, out_root, quick)
    raw, processed = runner.raw_dir, runner.processed_dir
    write_csv(os.path.join(raw, "environment.csv"), environment_rows(config, quick))
    elapsed: Dict[str, float] = {}
    for exp in chosen:
        LOG.info("---- %s ----", exp)
        t0 = time.perf_counter()
        if exp == "E1":
            rows = runner.e1()
            agg = aggregate(rows, ["experiment", "dataset", "n", "method"])
            slopes = []
            for m in sorted(
                {r["method"] for r in agg}, key=list(config["experiments"]["E1"]["methods"]).index
            ):
                pts = [(r["n"], r["seconds_median"]) for r in agg if r["method"] == m]
                slopes.append(
                    {
                        "method": m,
                        "sizes_run": len(pts),
                        "largest_n": max(p[0] for p in pts),
                        "slope": fit_slope([p[0] for p in pts], [p[1] for p in pts]),
                    }
                )
            write_csv(os.path.join(processed, "E1_slopes.csv"), slopes)
        elif exp == "E2":
            rows, curve = runner.e2()
            agg = aggregate(rows, ["experiment", "dataset", "n", "bands", "rows"])
            write_csv(os.path.join(processed, "E2_s_curve.csv"), curve)
        elif exp == "E3":
            rows = runner.e3()
            agg = aggregate(rows, ["experiment", "dataset", "n", "mode", "k"])
        elif exp == "E4":
            rows = runner.e4()
            agg = aggregate(rows, ["experiment", "dataset", "n", "method"])
        elif exp == "E5":
            rows, buckets, clusters = runner.e5()
            agg = aggregate(rows, ["experiment", "dataset", "n", "method"])
            write_csv(os.path.join(processed, "E5_bucket_sizes.csv"), buckets)
            write_csv(os.path.join(processed, "E5_cluster_sizes.csv"), clusters)
        elif exp == "E6":
            rows = runner.e6()
            agg = rows
        elif exp == "E7":
            rows = runner.e7()
            agg = aggregate(rows, ["experiment", "dataset", "n", "threshold", "method"])
        else:
            rows = runner.e8()
            agg = aggregate(rows, ["experiment", "dataset", "n", "method"])
        write_csv(os.path.join(raw, f"{exp}.csv"), rows)
        write_csv(os.path.join(processed, f"{exp}.csv"), agg)
        elapsed[exp] = time.perf_counter() - t0
        LOG.info("%s finished in %.1f s", exp, elapsed[exp])
    capped = {c["experiment"] for c in runner.caps}
    no_cap = [
        {
            "experiment": e,
            "setting": "",
            "n": "",
            "seconds": "",
            "kind": "none",
            "cap_seconds": runner.cap,
            "note": "no cap needed",
        }
        for e in chosen
        if e not in capped
    ]
    _merge_csv(os.path.join(processed, "caps.csv"), runner.caps + no_cap, chosen)
    _merge_csv(
        os.path.join(raw, "experiment_seconds.csv"),
        [{"experiment": e, "seconds": round(s, 1), "quick": quick} for e, s in elapsed.items()],
        chosen,
    )
    return elapsed
