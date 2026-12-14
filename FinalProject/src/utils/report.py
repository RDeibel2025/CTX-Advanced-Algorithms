"""Rebuild charts, tables and ``results/summary.md`` from ``results/processed`` (``python src/main.py report``).

Nothing here measures anything: every number is read from the processed CSVs
that ``python src/main.py experiments`` wrote, so the charts, the tables, the
summary and the report can be rebuilt without re-running the experiments.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

Column = Tuple[str, str, Callable[[Any], str]]


def sig(x: Any, digits: int = 3) -> str:
    """Format a number to ``digits`` significant figures with thousands separators ("" for missing).

    Examples:
        >>> sig(12345.678), sig(0.012345), sig(None), sig(3)
        ('12,346', '0.0123', '', '3.00')
    """
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    if isinstance(x, (bool,)):
        return str(x)
    x = float(x)
    if x == 0 or not math.isfinite(x):
        return f"{x:g}"
    magnitude = math.floor(math.log10(abs(x)))
    decimals = max(digits - 1 - magnitude, 0)
    value = round(x, decimals)
    return f"{int(round(value)):,}" if decimals == 0 else f"{value:,.{decimals}f}"


def integer(x: Any) -> str:
    """Format a count with thousands separators ("" for missing)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return f"{int(x):,}"


def ratio(x: Any) -> str:
    """Format a share in [0, 1] with four decimals ("n/a" for missing)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{float(x):.4f}"


def text(x: Any) -> str:
    """Format any value as text ("" for missing)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return str(x)


def markdown_table(df: pd.DataFrame, columns: Sequence[Column]) -> str:
    """Render ``df`` as a Markdown table with the given (column, header, formatter) triples."""
    lines = [
        "| " + " | ".join(h for _, h, _ in columns) + " |",
        "|" + "|".join("---" if f is text else "---:" for _, _, f in columns) + "|",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(f(row.get(c)) for c, _, f in columns) + " |")
    return "\n".join(lines)


def time_cols(prefix: str = "seconds") -> List[Column]:
    return [
        (f"{prefix}_median", "median s", sig),
        (f"{prefix}_min", "min s", sig),
        (f"{prefix}_max", "max s", sig),
    ]


TABLES: Dict[str, Tuple[str, List[Column], Optional[Callable[[pd.DataFrame], pd.DataFrame]]]] = {
    "E1": (
        "E1 scaling (synthetic)",
        [("n", "n", integer), ("method", "method", text)]
        + time_cols()
        + [
            ("throughput", "docs/s", sig),
            ("candidates", "candidates", integer),
            ("pairs", "pairs", integer),
            ("recall", "recall", ratio),
            ("precision", "precision", ratio),
        ],
        lambda d: d.assign(throughput=d.n / d.seconds_median),
    ),
    "E1_slopes": (
        "E1 fitted log-log slopes",
        [
            ("method", "method", text),
            ("sizes_run", "sizes run", integer),
            ("largest_n", "largest n", integer),
            ("slope", "slope", sig),
        ],
        None,
    ),
    "E2": (
        "E2 banding sweep",
        [
            ("bands", "b", integer),
            ("rows", "r", integer),
            ("threshold_estimate", "(1/b)^(1/r)", sig),
            ("candidates", "candidates", integer),
            ("pairs", "pairs", integer),
            ("true_pairs", "true pairs", integer),
            ("recall", "recall", ratio),
            ("candidate_precision", "cand. precision", ratio),
            ("largest_bucket", "largest bucket", integer),
        ]
        + time_cols(),
        None,
    ),
    "E3": (
        "E3 shingle size",
        [
            ("n", "n", integer),
            ("mode", "shingles", text),
            ("k", "k", integer),
            ("mean_set_size", "shingles/doc", sig),
            ("true_pairs", "exact pairs", integer),
            ("pairs", "LSH pairs", integer),
            ("candidates", "candidates", integer),
            ("recall", "recall", ratio),
            ("truth_seconds", "exact join s", sig),
        ]
        + time_cols(),
        None,
    ),
    "E4": (
        "E4 MinHash-LSH vs SimHash",
        [
            ("dataset", "dataset", text),
            ("n", "n", integer),
            ("method", "method", text),
            ("candidates", "candidates", integer),
            ("pairs", "pairs", integer),
            ("true_pairs", "true pairs", integer),
            ("recall", "recall", ratio),
            ("precision", "precision", ratio),
            ("candidate_precision", "cand. precision", ratio),
        ]
        + time_cols(),
        None,
    ),
    "E5": (
        "E5 20 Newsgroups",
        [
            ("method", "method", text),
            ("n", "n", integer),
            ("candidates", "candidates", integer),
            ("pairs", "pairs", integer),
            ("true_pairs", "true pairs", integer),
            ("recall", "recall", ratio),
            ("precision", "precision", ratio),
            ("clusters", "clusters", integer),
            ("largest_bucket", "largest bucket", integer),
            ("skipped_pairs", "skipped pairs", integer),
            ("exact_duplicates", "exact dups", integer),
        ]
        + time_cols(),
        None,
    ),
    "E6": (
        "E6 memory per document",
        [
            ("n", "n", integer),
            ("structure", "structure", text),
            ("retained_kib_per_doc", "retained KiB/doc", sig),
            ("peak_kib_per_doc", "peak KiB/doc", sig),
            ("retained_kib", "retained KiB", sig),
        ],
        None,
    ),
    "E7": (
        "E7 threshold sweep",
        [
            ("threshold", "t", sig),
            ("method", "method", text),
            ("bands", "b", integer),
            ("rows", "r", integer),
            ("s_curve_threshold", "(1/b)^(1/r)", sig),
            ("candidates", "candidates", integer),
            ("pairs", "pairs", integer),
            ("true_pairs", "true pairs", integer),
            ("recall", "recall", ratio),
        ]
        + time_cols(),
        None,
    ),
    "E8": (
        "E8 stage ablation",
        [
            ("method", "variant", text),
            ("candidates", "candidates", integer),
            ("pairs", "pairs", integer),
            ("recall", "recall", ratio),
            ("largest_bucket", "largest bucket", integer),
            ("skipped_pairs", "skipped pairs", integer),
            ("exact_duplicates", "exact dups", integer),
        ]
        + time_cols(),
        None,
    ),
    "caps": (
        "Caps and skipped settings",
        [
            ("experiment", "experiment", text),
            ("setting", "setting", text),
            ("n", "n", integer),
            ("kind", "kind", text),
            ("seconds", "seconds", sig),
            ("note", "note", text),
        ],
        None,
    ),
}


def read_processed(processed: str, name: str) -> pd.DataFrame:
    """Read one processed CSV (an empty DataFrame if it is missing or empty)."""
    path = os.path.join(processed, f"{name}.csv")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def write_tables(processed: str, tables: str) -> List[str]:
    """Write one Markdown and one CSV table per experiment to ``tables``; return the Markdown paths."""
    os.makedirs(tables, exist_ok=True)
    out = []
    for name, (title, columns, prepare) in TABLES.items():
        df = read_processed(processed, name)
        if df.empty:
            continue
        if prepare is not None:
            df = prepare(df)
        md = os.path.join(tables, f"{name}.md")
        with open(md, "w", encoding="utf-8") as handle:
            handle.write(f"### {title}\n\n{markdown_table(df, columns)}\n")
        df[[c for c, _, _ in columns if c in df.columns]].to_csv(
            os.path.join(tables, f"{name}.csv"), index=False
        )
        out.append(md)
    return out


def write_json(processed: str) -> List[str]:
    """Write a JSON copy (a list of row objects) of every processed CSV next to it; return the paths.

    Examples:
        >>> import tempfile
        >>> folder = tempfile.mkdtemp()
        >>> _ = open(os.path.join(folder, "T.csv"), "w").write("a,b\\n1,x\\n")
        >>> [os.path.basename(p) for p in write_json(folder)]
        ['T.json']
    """
    out = []
    for name in sorted(os.listdir(processed)):
        if not name.endswith(".csv"):
            continue
        df = read_processed(processed, name[:-4])
        path = os.path.join(processed, name[:-4] + ".json")
        df.to_json(path, orient="records", indent=1)
        out.append(path)
    return out


def build_report(config: Dict[str, Any], project: str) -> Dict[str, List[str]]:
    """Draw the charts, write the tables and write ``results/summary.md``; return the paths written."""
    import utils.plotting as plotting

    outputs = config["outputs"]
    processed = os.path.join(project, outputs["processed"])
    plotting.PLOTS_DIR = os.path.join(project, outputs.get("plots", "results/plots"))
    try:
        charts = plotting.draw_experiment_charts(
            processed, os.path.join(project, outputs["charts"]), config
        )
    finally:
        plotting.PLOTS_DIR = None
    tables = write_tables(processed, os.path.join(project, outputs["tables"]))
    tables += write_json(processed)
    tools = os.path.join(project, "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import report_facts

    summary = os.path.join(project, outputs["summary"])
    report_facts.write_summary(project, summary)
    return {"charts": charts, "tables": tables, "summary": [summary]}
