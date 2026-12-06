#!/usr/bin/env python3
"""Build ``docs/proposal.pdf`` from ``docs/proposal.md`` and check its page count.

Run from ``FinalProject/`` (or anywhere)::

    python tools/build_proposal_pdf.py

Steps:

1. Draw the architecture diagram (``docs/make_architecture_diagram.py``).
2. Insert the repository URL banner under the title, as literal text.
3. Render the PDF with the repository's ``tools/md_to_pdf.py`` (headless
   Chrome). Figures are addressed by absolute GitHub URL in the Markdown;
   ``md_to_pdf`` maps them back to the working copy and embeds the bytes.
4. Print the page count and exit non-zero unless it is between 8 and 12.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(PROJECT)
SOURCE = os.path.join(PROJECT, "docs", "proposal.md")
STAGED = os.path.join(PROJECT, "docs", ".proposal_staged.md")
OUT_PDF = os.path.join(PROJECT, "docs", "proposal.pdf")
MD_TO_PDF = os.path.join(REPO_ROOT, "tools", "md_to_pdf.py")
DIAGRAM = os.path.join(PROJECT, "docs", "make_architecture_diagram.py")
URL = "https://github.com/RDeibel2025/CTX-Advanced-Algorithms/tree/main/FinalProject"
TITLE = "Deibel - CSC 5300 Final Project Proposal - Near-Duplicate Detection"
PAGE_RANGE = (8, 12)

BANNER = (
    '<div class="url-banner"><strong>Project folder (source, tests, data, notebook, results):</strong><br>'
    f"{URL}</div>"
)
#: Larger figures than md_to_pdf's default cap, so the diagram and charts stay
#: legible in print; paragraphs and list items are not split across pages.
STYLE = (
    '<style>img { max-height: 3.0in; } img[alt="Pipeline architecture"] { max-height: 4.6in; } '
    "table { font-size: 8.2pt; } "
    "p, li { break-inside: avoid; orphans: 2; widows: 2; } p:has(+ ul) { break-after: avoid; }</style>"
)


#: Spans kept on one line in the PDF only (the Markdown keeps ordinary spaces):
#: tuples such as "(32, 4)" or "(b, r)", short equations such as "k = 5", and "E1-E6".
_NBSP = "\u00a0"
_KEEP_TOGETHER = [
    (re.compile(r"\((\w+), (\w+)\)"), "(\\1," + _NBSP + "\\2)"),
    (re.compile(r"\b([A-Za-z]) = (?=[\d(])"), "\\1" + _NBSP + "=" + _NBSP),
    (re.compile(r"\bE1-E6\b"), '<span style="white-space:nowrap">E1-E6</span>'),
]


def keep_together(text: str) -> str:
    """Return ``text`` with non-breaking spaces in the spans above.

    Examples:
        >>> keep_together("at (32, 4) with k = 5") == "at (32,\u00a04) with k\u00a0=\u00a05"
        True
    """
    for pattern, replacement in _KEEP_TOGETHER:
        text = pattern.sub(replacement, text)
    return text


def body_words(text: str) -> int:
    """Words of the proposal body (everything before the References heading)."""
    return len(text.split("\n## References", 1)[0].split())


def page_count(path: str) -> int:
    """Count PDF pages with pypdf if installed, else pdfinfo, else /Type /Page objects."""
    try:
        from pypdf import PdfReader  # type: ignore

        return len(PdfReader(path).pages)
    except ImportError:
        pass
    if shutil.which("pdfinfo"):
        out = subprocess.run(["pdfinfo", path], capture_output=True, text=True, check=True).stdout
        match = re.search(r"^Pages:\s+(\d+)", out, re.M)
        if match:
            return int(match.group(1))
    with open(path, "rb") as handle:
        return len(re.findall(rb"/Type\s*/Page(?!s)", handle.read()))


def main() -> int:
    # The proposal is frozen at its Week 14 state: it embeds docs/architecture_week14.png, so the
    # Week 15 diagram script (DIAGRAM) is not re-run here.
    with open(SOURCE, encoding="utf-8") as handle:
        text = handle.read()
    dashes = re.findall("[–—]", text)
    if dashes:
        raise SystemExit(f"proposal.md contains {len(dashes)} en or em dashes; use plain hyphens")
    print(f"proposal body: {body_words(text)} words")
    lines = text.split("\n")
    head, body = lines[0], keep_together("\n".join(lines[1:])).split("\n")
    lines = [head] + body
    if not lines[0].startswith("# "):
        raise SystemExit("proposal.md must start with its H1 title")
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
    print(f"proposal.pdf: {pages} pages (required {low}-{high})")
    if not low <= pages <= high:
        print(f"FAIL: page count {pages} is outside {low}-{high}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
