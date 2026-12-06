"""Entry point: ``python src/main.py generate|run|early-bench``.

Run from ``FinalProject/``::

    python src/main.py generate --out data/synthetic_corpus.tsv --n-base 400 --seed 42
    python src/main.py run --corpus data/synthetic_corpus.tsv --bands 32 --rows 4 --threshold 0.7
    python src/main.py early-bench --out results/week14_snapshot/early_benchmark.csv

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

SRC = os.path.dirname(os.path.abspath(__file__))
if SRC not in sys.path:  # so the packages import however main.py is started
    sys.path.insert(0, SRC)

from algorithms.pipeline import NearDupPipeline  # noqa: E402
from utils.ingest import load_tsv  # noqa: E402
from utils.logging_setup import get_logger  # noqa: E402
from utils.metrics import reduction_ratio  # noqa: E402
from utils.synthetic import generate_corpus, write_tsv  # noqa: E402


def _generate(args: argparse.Namespace) -> int:
    docs = generate_corpus(n_base=args.n_base, dup_fraction=args.dup_fraction, max_variants=args.max_variants,
                           seed=args.seed)
    folder = os.path.dirname(args.out)
    if folder:
        os.makedirs(folder, exist_ok=True)
    write_tsv(docs, args.out)
    print(f"wrote {len(docs)} synthetic documents to {args.out} (n_base={args.n_base}, seed={args.seed})")
    return 0


def _run(args: argparse.Namespace) -> int:
    logger = get_logger("neardup", args.log_level)
    docs = load_tsv(args.corpus)
    pipe = NearDupPipeline(k=args.k, num_perm=args.bands * args.rows, bands=args.bands, rows=args.rows,
                           threshold=args.threshold, seed=args.seed, logger=logger)
    result = pipe.run(docs, measure_memory=args.memory)
    n = len(docs)
    print(f"documents          {n}")
    print(f"candidate pairs    {result.num_candidates} (reduction ratio {reduction_ratio(result.num_candidates, n):.4f})")
    print(f"verified pairs     {len(result.pairs)} with J >= {args.threshold}")
    print(f"clusters           {len(result.clusters)}")
    print(f"total seconds      {sum(result.stage_seconds.values()):.3f}")
    if result.peak_kib is not None:
        print(f"peak memory        {result.peak_kib:,.0f} KiB (tracemalloc)")
    for number, group in enumerate(result.cluster_ids()[:5], start=1):
        print(f"cluster {number}: {', '.join(group)}")
    return 0


def _bench(args: argparse.Namespace) -> int:
    from utils.early_benchmark import run_benchmark  # imported here: matplotlib is only needed here
    run_benchmark(out_csv=args.out, seed=args.seed, quick=args.quick)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser with the three subcommands."""
    parser = argparse.ArgumentParser(prog="python src/main.py",
                                     description="Near-duplicate detection with MinHash, LSH and exact verification.")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="write a seeded synthetic corpus as TSV")
    g.add_argument("--out", default="data/synthetic_corpus.tsv")
    g.add_argument("--n-base", type=int, default=400)
    g.add_argument("--dup-fraction", type=float, default=0.25)
    g.add_argument("--max-variants", type=int, default=3)
    g.add_argument("--seed", type=int, default=42)
    g.set_defaults(func=_generate)

    r = sub.add_parser("run", help="find near-duplicate pairs and clusters in a TSV corpus")
    r.add_argument("--corpus", default="data/synthetic_corpus.tsv")
    r.add_argument("--bands", type=int, default=32)
    r.add_argument("--rows", type=int, default=4)
    r.add_argument("--threshold", type=float, default=0.7)
    r.add_argument("--k", type=int, default=5, help="shingle length in words")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--memory", action="store_true", help="also report the tracemalloc peak")
    r.add_argument("--log-level", default="INFO", type=str.upper, choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    r.set_defaults(func=_run)

    b = sub.add_parser("early-bench", help="re-run the Week 14 early benchmark (CSV and figures)")
    b.add_argument("--out", default="results/week14_snapshot/early_benchmark.csv")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--quick", action="store_true", help="tiny sizes, for a smoke test")
    b.set_defaults(func=_bench)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Parse ``argv`` and run the chosen subcommand; return its exit code."""
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
