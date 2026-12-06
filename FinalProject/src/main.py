"""Entry point of the near-duplicate detection system.

Run from ``FinalProject/``::

    python src/main.py run         --config configs/default.yaml [--dataset newsgroups] [--method lsh]
    python src/main.py generate    --config configs/default.yaml
    python src/main.py experiments --config configs/default.yaml [--only E1,E2] [--quick]
    python src/main.py report      --config configs/default.yaml   # charts, tables and summary from results/
    python src/main.py early-bench --out results/week14_snapshot/early_benchmark.csv

Every option has its default in the YAML configuration; a command-line flag
overrides the configuration for that run.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, Dict, List, Optional

SRC = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(SRC)
if SRC not in sys.path:  # so the packages import however main.py is started
    sys.path.insert(0, SRC)

from algorithms.pipeline import METHODS, NearDupPipeline  # noqa: E402
from utils.config import Config, load_config, pipeline_kwargs  # noqa: E402
from utils.datasets import DATASETS_HELP, load_dataset  # noqa: E402
from utils.ingest import load_tsv  # noqa: E402
from utils.logging_setup import FORMAT, get_logger  # noqa: E402
from utils.metrics import reduction_ratio  # noqa: E402
from utils.synthetic import generate_corpus, write_tsv  # noqa: E402

DEFAULT_CONFIG = os.path.join(PROJECT, "configs", "default.yaml")


def project_path(path: str) -> str:
    """Resolve a configured path relative to ``FinalProject/`` (absolute paths are kept)."""
    return path if os.path.isabs(path) else os.path.join(PROJECT, path)


def _config(args: argparse.Namespace) -> Config:
    config = load_config(args.config)
    if getattr(args, "seed", None) is not None:
        config["seed"] = args.seed
    return config


def _generate(args: argparse.Namespace) -> int:
    config = _config(args)
    syn = dict(config["synthetic"])
    n_base = args.n_base if args.n_base is not None else syn["n_base"]
    dup_fraction = args.dup_fraction if args.dup_fraction is not None else syn["dup_fraction"]
    max_variants = args.max_variants if args.max_variants is not None else syn["max_variants"]
    docs = generate_corpus(
        n_base=n_base,
        dup_fraction=dup_fraction,
        max_variants=max_variants,
        vocab_size=syn["vocab_size"],
        doc_len=tuple(syn["doc_len"]),
        seed=config["seed"],
    )
    out = args.out or project_path(config["data"]["synthetic_tsv"])
    folder = os.path.dirname(out)
    if folder:
        os.makedirs(folder, exist_ok=True)
    write_tsv(docs, out)
    print(
        f"wrote {len(docs)} synthetic documents to {out} (n_base={n_base}, seed={config['seed']})"
    )
    return 0


def _attach_log_file(logger: logging.Logger, path: str) -> None:
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(FORMAT))
    logger.addHandler(handler)


def _pipeline_options(args: argparse.Namespace, config: Config) -> Dict[str, Any]:
    kwargs = pipeline_kwargs(config)
    overrides = {
        "method": args.method,
        "k": args.k,
        "threshold": args.threshold,
        "bands": args.bands,
        "rows": args.rows,
        "max_bucket": args.max_bucket,
    }
    kwargs.update({key: value for key, value in overrides.items() if value is not None})
    if args.exact_prefilter:
        kwargs["exact_prefilter"] = True
    if args.bands is not None or args.rows is not None:
        kwargs["num_perm"] = kwargs["bands"] * kwargs["rows"]
    return kwargs


def _run(args: argparse.Namespace) -> int:
    config = _config(args)
    logger = get_logger("neardup", args.log_level)
    if args.log_file:
        _attach_log_file(logger, project_path(args.log_file))
    if args.corpus:
        name, docs = "tsv", load_tsv(args.corpus)
    else:
        name = args.dataset or config["data"]["default_dataset"]
        docs = load_dataset(name, config, path=project_path(config["data"]["synthetic_tsv"]))
    kwargs = _pipeline_options(args, config)
    pipe = NearDupPipeline(logger=logger, **kwargs)
    result = pipe.run(docs, measure_memory=args.memory)
    n = len(docs)
    print(f"dataset            {name}")
    print(f"method             {result.method}")
    print(f"documents          {n}")
    print(
        f"candidate pairs    {result.num_candidates} (reduction ratio {reduction_ratio(result.num_candidates, n):.4f})"
    )
    print(f"verified pairs     {len(result.pairs)} with J >= {kwargs['threshold']}")
    print(f"clusters           {len(result.clusters)}")
    if "exact_duplicates" in result.stats:
        print(f"exact duplicates   {result.stats['exact_duplicates']} (Bloom prefilter)")
    print(f"total seconds      {sum(result.stage_seconds.values()):.3f}")
    if result.peak_kib is not None:
        print(f"peak memory        {result.peak_kib:,.0f} KiB (tracemalloc)")
    for number, group in enumerate(result.cluster_ids()[:5], start=1):
        print(f"cluster {number}: {', '.join(group)}")
    return 0


def _experiments(args: argparse.Namespace) -> int:
    from utils.config import quick as shrink
    from utils.experiments import run_experiments

    config = _config(args)
    get_logger("experiments", args.log_level)
    if args.quick:
        config = shrink(config)
    out_root = project_path(os.path.dirname(config["outputs"]["raw"]))
    if args.quick:
        out_root = os.path.join(out_root, "quick")
    only = [e.strip().upper() for e in args.only.split(",")] if args.only else None
    elapsed = run_experiments(config, out_root, only=only, quick=args.quick)
    for exp, seconds in elapsed.items():
        print(f"{exp}  {seconds:7.1f} s")
    print(f"total {sum(elapsed.values()):7.1f} s; CSVs in {out_root}/raw and {out_root}/processed")
    return 0


def _report(args: argparse.Namespace) -> int:
    from utils.report import build_report

    written = build_report(_config(args), PROJECT)
    for kind, paths in written.items():
        print(f"{kind:<7} {len(paths)} written")
        for path in paths:
            print(f"        {os.path.relpath(path, PROJECT)}")
    return 0


def _early_bench(args: argparse.Namespace) -> int:
    from utils.early_benchmark import run_benchmark  # imported here: matplotlib is only needed here

    run_benchmark(
        out_csv=args.out, seed=args.seed if args.seed is not None else 42, quick=args.quick
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser with every subcommand."""
    parser = argparse.ArgumentParser(
        prog="python src/main.py",
        description="Near-duplicate detection with MinHash, LSH and exact verification.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def with_config(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument(
            "--config",
            default=DEFAULT_CONFIG,
            help="YAML configuration (default: configs/default.yaml)",
        )
        p.add_argument("--seed", type=int, default=None, help="override the configured seed")
        return p

    g = with_config(sub.add_parser("generate", help="write a seeded synthetic corpus as TSV"))
    g.add_argument("--out", default=None, help="output TSV (default: data.synthetic_tsv)")
    g.add_argument("--n-base", type=int, default=None)
    g.add_argument("--dup-fraction", type=float, default=None)
    g.add_argument("--max-variants", type=int, default=None)
    g.set_defaults(func=_generate)

    r = with_config(sub.add_parser("run", help="find near-duplicate pairs and clusters"))
    r.add_argument(
        "--dataset", choices=["synthetic", "tsv", "newsgroups"], default=None, help=DATASETS_HELP
    )
    r.add_argument("--corpus", default=None, help="a TSV corpus (implies --dataset tsv)")
    r.add_argument("--method", choices=list(METHODS), default=None)
    r.add_argument("--bands", type=int, default=None)
    r.add_argument("--rows", type=int, default=None)
    r.add_argument("--threshold", type=float, default=None)
    r.add_argument("--k", type=int, default=None, help="shingle length")
    r.add_argument("--max-bucket", type=int, default=None, help="LSH bucket cap")
    r.add_argument(
        "--exact-prefilter",
        action="store_true",
        help="remove exact duplicates first (Bloom filter)",
    )
    r.add_argument("--memory", action="store_true", help="also report the tracemalloc peak")
    r.add_argument(
        "--log-level", default="INFO", type=str.upper, choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    r.add_argument(
        "--log-file",
        nargs="?",
        const="results/raw/run.log",
        default=None,
        help="also write the log to this file (default results/raw/run.log, git-ignored)",
    )
    r.set_defaults(func=_run)

    e = with_config(
        sub.add_parser("experiments", help="run experiments E1-E6 and write raw and processed CSVs")
    )
    e.add_argument("--only", default=None, help="comma-separated experiment ids, for example E1,E2")
    e.add_argument(
        "--quick",
        action="store_true",
        help="shrink every size (smoke test; writes to results/quick)",
    )
    e.add_argument(
        "--log-level", default="INFO", type=str.upper, choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    e.set_defaults(func=_experiments)

    rp = with_config(
        sub.add_parser("report", help="rebuild charts, tables and results/summary.md from results/")
    )
    rp.set_defaults(func=_report)

    b = sub.add_parser("early-bench", help="re-run the Week 14 early benchmark (CSV and figures)")
    b.add_argument(
        "--out", default=os.path.join(PROJECT, "results", "week14_snapshot", "early_benchmark.csv")
    )
    b.add_argument("--seed", type=int, default=None)
    b.add_argument("--quick", action="store_true", help="tiny sizes, for a smoke test")
    b.set_defaults(func=_early_bench)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Parse ``argv`` and run the chosen subcommand; return its exit code."""
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
