#!/usr/bin/env python3
"""Build ``docs/final_report.md`` and ``docs/final_report.pdf`` (the final technical report, 20-30 pages).

Run from ``FinalProject/`` (or anywhere)::

    python tools/build_final_report_pdf.py

Steps:

1. Fill every ``{{fact|format}}`` placeholder in ``docs/final_report.src.md`` with a number from
   ``tools/report_facts.py`` (no measured number is typed by hand) and check the worded claims against the facts.
2. Number the figures and tables: an image written as ``![Figure: caption](url)`` becomes a figure with the caption
   "Figure N. caption", a line ``Table: caption.`` above a table becomes "Table N. caption.", and every
   ``Figure @stem`` or ``Table @name`` reference in the text becomes the number.
3. Generate the reference list (APA 7) from ``docs/references.bib`` with ``tools/bibtex_apa.py``.
4. Check for en or em dashes, write ``docs/final_report.md``, add the repository URL banner on page 1 and render the
   PDF with the repository's ``tools/md_to_pdf.py`` (headless Chrome), which embeds every figure.
5. Print the page count and fail unless it is between 20 and 30; copy the PDF to
   ``submissions/week-16-capstone-completion/Deibel_CSC5300_Final_Report.pdf``.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Tuple

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(PROJECT)
TEMPLATE = os.path.join(PROJECT, "docs", "final_report.src.md")
SOURCE = os.path.join(PROJECT, "docs", "final_report.md")
STAGED = os.path.join(PROJECT, "docs", ".final_report_staged.md")
OUT_PDF = os.path.join(PROJECT, "docs", "final_report.pdf")
BIB = os.path.join(PROJECT, "docs", "references.bib")
SUBMISSION = os.path.join(
    REPO_ROOT, "submissions", "week-16-capstone-completion", "Deibel_CSC5300_Final_Report.pdf"
)
MD_TO_PDF = os.path.join(REPO_ROOT, "tools", "md_to_pdf.py")
TITLE = "Deibel - CSC 5300 Final Technical Report - Near-Duplicate Detection"
PAGE_RANGE = (20, 30)

sys.path.insert(0, os.path.join(PROJECT, "tools"))
sys.path.insert(0, os.path.join(PROJECT, "src"))

import bibtex_apa  # noqa: E402
import report_facts  # noqa: E402
from build_proposal_pdf import keep_together, page_count  # noqa: E402
from build_report_draft_pdf import BANNER, CLAIMS, fill  # noqa: E402

STYLE = (
    "<style>body { font-size: 10pt; } img { max-height: 2.45in; } "
    ".fig2 { display: flex; gap: 10px; align-items: flex-start; page-break-inside: avoid; } "
    ".fig2 figure { width: 50%; margin: .4em 0 .8em 0; } "
    ".fig2 img { width: 100%; max-height: none; } .fig2 figcaption { font-size: 8.4pt; } "
    'img[alt*="architecture"] { max-height: 4.4in; } '
    "table { font-size: 8.2pt; page-break-inside: auto; } tr { page-break-inside: avoid; } "
    "figure { margin: .6em 0 1em 0; page-break-inside: avoid; } "
    "figcaption { font-size: 9pt; color: #333; text-align: center; margin-top: .3em; } "
    "p.table-caption { font-size: 9pt; font-weight: 600; margin-bottom: .2em; page-break-after: avoid; } "
    ".title-page { text-align: center; margin-top: 1.2in; } "
    ".title-page h1 { border: none; font-size: 24pt; } "
    ".title-page p { font-size: 12pt; margin: .3em 0; } "
    ".page-break { page-break-before: always; } "
    "p, li { orphans: 3; widows: 3; } pre { font-size: 7pt; line-height: 1.3; page-break-inside: auto; }</style>"
)

FIGURE = re.compile(r"^!\[Figure: (?P<caption>.+?)\]\((?P<url>[^)]+)\)\s*$", re.M)
TABLE = re.compile(r"^Table: (?P<caption>.+?)\s*$", re.M)

#: Extra worded claims of the final report, checked like the draft's.
FINAL_CLAIMS = CLAIMS + [
    (
        "E7_prefix_faster_everywhere",
        lambda v: v is True,
        "prefix filter faster than LSH at every E7 t",
    ),
    ("E8_recall_min", lambda v: v == 1.0, "every E8 variant found every pair"),
]


def number_figures_and_tables(text: str) -> Tuple[str, Dict[str, int], Dict[str, int]]:
    """Number figures and tables in order of appearance and resolve ``Figure @stem`` / ``Table @name``.

    Examples:
        >>> src = ("See Figure @a.\\n\\n![Figure: First.](x/a.png)\\n\\n"
        ...        "Table: Things.\\n\\n| a |\\n|---|\\n| 1 |\\n")
        >>> out, figs, tabs = number_figures_and_tables(src)
        >>> figs, tabs, "Figure 1." in out, "See Figure 1." in out
        ({'a': 1}, {'Things': 1}, True, True)
    """
    figures: Dict[str, int] = {}

    def figure(match: re.Match) -> str:
        url = match.group("url")
        stem = os.path.splitext(os.path.basename(url))[0]
        if stem in figures:
            raise ValueError(f"figure {stem} appears twice")
        figures[stem] = len(figures) + 1
        caption = match.group("caption").strip()
        alt = f"Figure: {caption}".replace('"', "'")
        return (
            f'<figure><img alt="{alt}" src="{url}">'
            f"<figcaption><strong>Figure {figures[stem]}.</strong> {caption}</figcaption></figure>"
        )

    text = FIGURE.sub(figure, text)
    # two figures in consecutive paragraphs are set side by side, each with its own caption
    text = re.sub(
        r"^(<figure>.*?</figure>)\n+(<figure>.*?</figure>)$",
        r'<div class="fig2">\1\2</div>',
        text,
        flags=re.M,
    )
    tables: Dict[str, int] = {}

    def table(match: re.Match) -> str:
        caption = match.group("caption").strip()
        tables[caption] = len(tables) + 1
        return f'<p class="table-caption">Table {tables[caption]}. {caption}</p>'

    text = TABLE.sub(table, text)

    def figure_ref(match: re.Match) -> str:
        stem = match.group(1)
        if stem not in figures:
            raise KeyError(f"reference to unknown figure @{stem}")
        return f"Figure {figures[stem]}"

    text = re.sub(r"Figure @([A-Za-z0-9_]+)", figure_ref, text)
    return text, figures, tables


def check_claims(facts: Dict[str, Any]) -> None:
    """Fail if a worded claim in the report no longer matches the measured facts."""
    failed = [why for key, test, why in FINAL_CLAIMS if key not in facts or not test(facts[key])]
    if facts["E5_lsh_truth_seconds"] >= facts["E5_lsh_after_shingle_s"]:
        failed.append("the exact join was cheaper than LSH on 20 Newsgroups")
    if failed:
        raise SystemExit("claims in the report text no longer hold: " + "; ".join(failed))


def build_markdown() -> Tuple[str, Dict[str, int], Dict[str, int]]:
    """Return the final Markdown (facts filled, figures and tables numbered, references generated)."""
    facts = report_facts.deck_facts()
    check_claims(facts)
    with open(TEMPLATE, encoding="utf-8") as handle:
        text = fill(handle.read(), facts)
    leftovers = re.findall(r"\{\{[^}]*\}\}", text)
    if leftovers:
        raise SystemExit(f"unfilled placeholders: {leftovers[:5]}")
    text, figures, tables = number_figures_and_tables(text)
    text = text.replace("<!-- REFERENCES -->", bibtex_apa.reference_list(BIB))
    dashes = re.findall("[–—]", text)
    if dashes:
        raise SystemExit(f"the report contains {len(dashes)} en or em dashes; use plain hyphens")
    return text, figures, tables


def main() -> int:
    text, figures, tables = build_markdown()
    with open(SOURCE, "w", encoding="utf-8") as handle:
        handle.write(text)
    body = text.split("\n## References", 1)[0]
    print(
        f"final_report.md: {len(body.split())} words before the references, "
        f"{len(figures)} figures, {len(tables)} tables"
    )
    lines = text.split("\n")
    head, rest = lines[0], keep_together("\n".join(lines[1:])).split("\n")
    staged = [head, "", BANNER, "", STYLE, ""] + rest
    with open(STAGED, "w", encoding="utf-8") as handle:
        handle.write("\n".join(staged))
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
    print(f"final_report.pdf: {pages} pages (required {low}-{high})")
    os.makedirs(os.path.dirname(SUBMISSION), exist_ok=True)
    shutil.copyfile(OUT_PDF, SUBMISSION)
    print("copied to", os.path.relpath(SUBMISSION, REPO_ROOT))
    if not low <= pages <= high:
        print(f"FAIL: page count {pages} is outside {low}-{high}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
