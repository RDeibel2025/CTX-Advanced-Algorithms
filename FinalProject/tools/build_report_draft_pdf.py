#!/usr/bin/env python3
"""Build ``docs/final_report_draft.md`` and ``docs/final_report_draft.pdf`` and check the page count.

Run from ``FinalProject/`` (or anywhere)::

    python tools/build_report_draft_pdf.py

Steps:

1. Fill every ``{{fact|format}}`` placeholder in ``docs/final_report_draft.src.md``
   with a number from ``tools/report_facts.py`` (no number in the results is
   typed by hand) and write ``docs/final_report_draft.md``.
2. Check for en or em dashes, insert the repository URL banner under the title.
3. Render the PDF with the repository's ``tools/md_to_pdf.py`` (headless
   Chrome). Figures are addressed by absolute GitHub URL in the Markdown;
   ``md_to_pdf`` maps them back to the working copy and embeds the bytes.
4. Print the page count and exit non-zero unless it is between 8 and 12.
5. Copy the PDF to ``submissions/week-15-final-project-development/``.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(PROJECT)
TEMPLATE = os.path.join(PROJECT, "docs", "final_report_draft.src.md")
SOURCE = os.path.join(PROJECT, "docs", "final_report_draft.md")
STAGED = os.path.join(PROJECT, "docs", ".final_report_draft_staged.md")
OUT_PDF = os.path.join(PROJECT, "docs", "final_report_draft.pdf")
SUBMISSION = os.path.join(
    REPO_ROOT,
    "submissions",
    "week-15-final-project-development",
    "Deibel_CSC5300_Week15_Final_Report_Draft.pdf",
)
MD_TO_PDF = os.path.join(REPO_ROOT, "tools", "md_to_pdf.py")
URL = "https://github.com/RDeibel2025/CTX-Advanced-Algorithms/tree/main/FinalProject"
TITLE = "Deibel - CSC 5300 Final Report Draft (Week 15) - Near-Duplicate Detection"
PAGE_RANGE = (8, 12)

sys.path.insert(0, os.path.join(PROJECT, "tools"))
sys.path.insert(0, os.path.join(PROJECT, "src"))

import report_facts  # noqa: E402
from build_proposal_pdf import keep_together, page_count  # noqa: E402

BANNER = (
    '<div class="url-banner"><strong>Project folder (source, tests, data, notebook, results):</strong><br>'
    f"{URL}</div>"
)
STYLE = (
    "<style>body { font-size: 10.2pt; } img { max-height: 2.9in; } "
    'img[alt="Pipeline architecture"] { max-height: 4.4in; } '
    ".fig2 { display: flex; gap: 6px; align-items: center; margin: .5em 0; page-break-inside: avoid; } "
    ".fig2 img { width: 49.6%; max-height: none; margin: 0; } "
    "table { font-size: 8.2pt; } "
    ".status-box { border: 1px solid #2e7d32; background: #f1f8f1; padding: 6px 10px; margin: 8px 0 12px 0; "
    "font-size: 9.6pt; } "
    "p, li { orphans: 3; widows: 3; } p:has(+ ul) { break-after: avoid; }</style>"
)


def _num(x: Any) -> float:
    value = float(x)
    if math.isnan(value):
        raise ValueError("missing value")
    return value


FORMATS: Dict[str, Callable[[Any], str]] = {
    "sig": lambda x: report_facts.sig(_num(x), 3),
    "sig2": lambda x: report_facts.sig(_num(x), 2),
    "sig4": lambda x: report_facts.sig(_num(x), 4),
    "sig6": lambda x: f"{_num(x):.6f}",
    "int": lambda x: f"{int(round(_num(x))):,}",
    "ratio": lambda x: f"{_num(x):.4f}",
    "r3": lambda x: f"{_num(x):.3f}",
    "r2": lambda x: f"{_num(x):.2f}",
    "s1": lambda x: f"{_num(x):,.1f}",
    "s0": lambda x: f"{_num(x):,.0f}",
    "pct": lambda x: f"{100 * _num(x):.1f}%",
    "pct0": lambda x: f"{100 * _num(x):.0f}%",
    "text": str,
}
PLACEHOLDER = re.compile(r"\{\{([A-Za-z0-9_.]+)(?:\|(\w+))?\}\}")


def fill(text: str, facts: Dict[str, Any]) -> str:
    """Replace every ``{{key|format}}`` with the formatted fact; fail on an unknown key or format.

    Examples:
        >>> fill("{{a|int}} pairs, recall {{b|ratio}}", {"a": 1234.0, "b": 0.5})
        '1,234 pairs, recall 0.5000'
    """

    def replace(match: re.Match) -> str:
        key, fmt = match.group(1), match.group(2) or "sig"
        if key not in facts:
            raise KeyError(f"no fact named {key!r} (see python tools/report_facts.py)")
        if fmt not in FORMATS:
            raise KeyError(f"unknown format {fmt!r} for {key!r}")
        return FORMATS[fmt](facts[key])

    return PLACEHOLDER.sub(replace, text)


#: Statements the text makes in words ("exactly the same pair set", "found every true pair", ...). The build
#: stops if a re-run of the experiments makes one of them false, so the wording never outlives the data.
CLAIMS = [
    (
        "E1_prefix_equals_brute_all",
        lambda v: v is True,
        "prefix filter == brute force at every brute-force size",
    ),
    ("E1_lsh_recall_min", lambda v: v == 1.0, "LSH recall 1.0 at every E1 size"),
    ("E1_lsh_precision_min", lambda v: v == 1.0, "LSH precision 1.0 at every E1 size"),
    ("E1_trials_agree", lambda v: v is True, "counts identical in every trial"),
    ("E1_lsh_over_prefix", lambda v: v > 1.0, "prefix filter faster than LSH at the largest size"),
    ("E2_64x2_recall", lambda v: v == 1.0, "(64, 2) recall 1.0"),
    ("E2_32x4_recall", lambda v: v == 1.0, "(32, 4) recall 1.0"),
    ("E2_16x8_recall", lambda v: v < 1.0, "(16, 8) loses pairs"),
    ("E3_recall_min", lambda v: v == 1.0, "LSH found every exact pair in every E3 setting"),
    ("E4_synthetic_lsh_recall", lambda v: v == 1.0, "LSH recall 1.0 on synthetic E4"),
    ("E4_newsgroups_lsh_recall", lambda v: v == 1.0, "LSH recall 1.0 on 20 Newsgroups E4"),
    ("E4_newsgroups_simhash_k6_recall", lambda v: v < 0.5, "SimHash missed most pairs"),
    ("E4_synthetic_simhash_k6_recall", lambda v: v < 0.5, "SimHash missed most pairs"),
    ("E5_lsh_recall", lambda v: v == 1.0, "LSH found every E5 pair"),
    ("E5_lsh_precision", lambda v: v == 1.0, "LSH precision 1.0 on E5"),
    ("E5_lsh_max_bucket_100_skipped_pairs", lambda v: v == 0, "the cap skipped nothing"),
    ("E5_lsh_bloom_same_pairs_as_lsh", lambda v: bool(v) is True, "Bloom output identical"),
    ("E5_bloom_fp_rate", lambda v: v < 0.01, "Bloom false-positive rate below 0.01"),
    ("E5_lsh_after_shingle_s", lambda v: v > 0, "LSH time after shingling recorded"),
    ("E1_brute_cap_s", lambda v: v > 60, "brute-force cap prediction above 60 s"),
    ("E3_char_cap_s", lambda v: v > 60, "character-shingle cap prediction above 60 s"),
]


def check_claims(facts: Dict[str, Any]) -> None:
    """Fail if any worded claim no longer matches the measured facts."""
    failed = [why for key, test, why in CLAIMS if key not in facts or not test(facts[key])]
    for key, value in facts.items():
        if key.endswith("_trials_agree_all") and value is not True:
            failed.append(key)
    if facts["E5_lsh_truth_seconds"] >= facts["E5_lsh_after_shingle_s"]:
        failed.append("the exact join was cheaper than LSH on 20 Newsgroups")
    if abs(facts["E6_shingles_10000_kib"] - facts["E6_shingles_50000_kib"]) > 0.1:
        failed.append("per-document memory the same at 10,000 and 50,000 documents")
    if failed:
        raise SystemExit("claims in the report text no longer hold: " + "; ".join(failed))


def main() -> int:
    facts = report_facts.facts()
    facts.update(report_facts.design_facts())
    facts["tests_total"] = report_facts.test_count()
    check_claims(facts)
    with open(TEMPLATE, encoding="utf-8") as handle:
        text = fill(handle.read(), facts)
    dashes = re.findall("[–—]", text)
    if dashes:
        raise SystemExit(f"the report contains {len(dashes)} en or em dashes; use plain hyphens")
    with open(SOURCE, "w", encoding="utf-8") as handle:
        handle.write(text)
    body = text.split("\n## References", 1)[0]
    print(f"final_report_draft.md: {len(body.split())} words before the references")
    lines = text.split("\n")
    head, body_lines = lines[0], keep_together("\n".join(lines[1:])).split("\n")
    lines = [head] + body_lines
    lines.insert(1, "\n" + BANNER + "\n\n" + STYLE + "\n")
    with open(STAGED, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    try:
        subprocess.run(
            [sys.executable, MD_TO_PDF, STAGED, OUT_PDF, "--title", TITLE],
            check=True,
            cwd=REPO_ROOT,
        )
    finally:
        if os.path.exists(STAGED):
            os.remove(STAGED)
    pages = page_count(OUT_PDF)
    low, high = PAGE_RANGE
    print(f"final_report_draft.pdf: {pages} pages (required {low}-{high})")
    os.makedirs(os.path.dirname(SUBMISSION), exist_ok=True)
    shutil.copyfile(OUT_PDF, SUBMISSION)
    print("copied to", os.path.relpath(SUBMISSION, REPO_ROOT))
    if not low <= pages <= high:
        print(f"FAIL: page count {pages} is outside {low}-{high}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
