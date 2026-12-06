#!/usr/bin/env python3
"""Build ``slides/draft_presentation.pptx``: the 12-slide draft deck (16:9, python-pptx).

Run from ``FinalProject/``::

    python slides/build_slides.py

The charts come from ``analysis/charts/`` and every number from
``tools/report_facts.py``, so the deck can be rebuilt after the experiments
are re-run. Style: white background, one dark text color, one accent color,
titles at 36 pt, body text at 20 pt or more, at most 5 bullets per slide and
speaker notes on every slide.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "tools"))
sys.path.insert(0, os.path.join(PROJECT, "src"))

import report_facts  # noqa: E402

OUT = os.path.join(PROJECT, "slides", "draft_presentation.pptx")
SUBMISSION = os.path.join(
    os.path.dirname(PROJECT),
    "submissions",
    "week-15-final-project-development",
    "Deibel_CSC5300_Week15_Draft_Presentation.pptx",
)
CHARTS = os.path.join(PROJECT, "analysis", "charts")
URL = "https://github.com/RDeibel2025/CTX-Advanced-Algorithms/tree/main/FinalProject"
DARK = RGBColor(0x1F, 0x29, 0x33)
ACCENT = RGBColor(0x1F, 0x6F, 0xB2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"
W, H = Inches(13.333), Inches(7.5)


def _text(
    frame: Any,
    lines: Sequence[str],
    size: int,
    bold: bool = False,
    color: RGBColor = DARK,
    align: Optional[Any] = None,
    bullets: bool = False,
    space: int = 10,
) -> None:
    frame.word_wrap = True
    for i, line in enumerate(lines):
        para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        para.text = ("• " if bullets else "") + line
        para.space_after = Pt(space)
        if align is not None:
            para.alignment = align
        for run in para.runs:
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = color
            run.font.name = FONT


def _title(slide: Any, title: str) -> None:
    box = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.95))
    _text(box.text_frame, [title], 36, bold=True)
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.28), Inches(1.6), Inches(0.08)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()


def _bullets(
    slide: Any,
    lines: Sequence[str],
    left: float = 0.6,
    top: float = 1.7,
    width: float = 12.1,
    height: float = 5.2,
    size: int = 22,
) -> None:
    if len(lines) > 5:
        raise ValueError("at most 5 bullets per slide")
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    _text(box.text_frame, lines, size, bullets=True, space=14)


def _picture(slide: Any, path: str, left: float, top: float, max_w: float, max_h: float) -> None:
    from PIL import Image

    with Image.open(path) as image:
        w, h = image.size
    scale = min(max_w / w, max_h / h)
    width, height = w * scale, h * scale
    slide.shapes.add_picture(
        path,
        Inches(left + (max_w - width) / 2),
        Inches(top + (max_h - height) / 2),
        Inches(width),
        Inches(height),
    )


def _notes(slide: Any, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def _slide(prs: Presentation, title: Optional[str]) -> Any:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    if title:
        _title(slide, title)
    return slide


def _footer(slide: Any, number: int) -> None:
    box = slide.shapes.add_textbox(Inches(11.6), Inches(7.0), Inches(1.4), Inches(0.35))
    _text(box.text_frame, [str(number)], 12, color=DARK, align=PP_ALIGN.RIGHT)


def _box_row(slide: Any, labels: Sequence[Tuple[str, bool]], top: float) -> None:
    n = len(labels)
    gap, width = 0.35, (12.1 - 0.35 * (n - 1)) / n
    for i, (label, exact) in enumerate(labels):
        left = 0.6 + i * (width + gap)
        shape = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(1.25)
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = ACCENT if exact else WHITE
        shape.line.color.rgb = ACCENT
        shape.line.width = Pt(2)
        frame = shape.text_frame
        _text(
            frame,
            [label],
            20,
            bold=True,
            color=WHITE if exact else DARK,
            align=PP_ALIGN.CENTER,
            space=0,
        )
        if i < n - 1:
            arrow = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW,
                Inches(left + width + 0.05),
                Inches(top + 0.47),
                Inches(gap - 0.1),
                Inches(0.3),
            )
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = DARK
            arrow.line.fill.background()


def _table(
    slide: Any, rows: List[List[str]], top: float, widths: Sequence[float], size: int = 18
) -> None:
    shape = slide.shapes.add_table(
        len(rows),
        len(rows[0]),
        Inches(0.6),
        Inches(top),
        Inches(sum(widths)),
        Inches(0.6 * len(rows)),
    )
    table = shape.table
    for j, w in enumerate(widths):
        table.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = value
            cell.fill.solid()
            cell.fill.fore_color.rgb = ACCENT if i == 0 else WHITE
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(size)
                    run.font.name = FONT
                    run.font.bold = i == 0
                    run.font.color.rgb = WHITE if i == 0 else DARK


def build(f: Dict[str, Any]) -> str:
    """Write the deck from the facts dictionary and return its path."""
    sig, ratio = report_facts.sig, (lambda x: f"{float(x):.4f}")
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    nmax = f["E1_nmax"]
    brute_n = max(f["E1_brute_sizes"])

    # 1 Title
    s = _slide(prs, None)
    box = s.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(2.2))
    _text(
        box.text_frame,
        ["Finding Near-Duplicate Documents", "Without Comparing Every Pair"],
        40,
        bold=True,
        space=4,
    )
    bar = s.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(3.75), Inches(2.0), Inches(0.1)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    box = s.shapes.add_textbox(Inches(0.8), Inches(4.1), Inches(11.7), Inches(2.6))
    _text(
        box.text_frame,
        [
            "Final project draft: MinHash-LSH, exact joins and verification",
            "Robert Deibel  |  CSC 5300 Advanced Algorithms  |  Dr. Moody Amakobe  |  December 2026",
            URL,
        ],
        20,
        space=8,
    )
    _notes(
        s,
        "This is the Week 15 draft of my final project on near-duplicate detection. The code, data, "
        "experiments and this deck are in the FinalProject folder of my course repository.",
    )

    # 2 Problem
    s = _slide(prs, "Problem & Motivation")
    _bullets(
        s,
        [
            "n documents give n(n-1)/2 pairs: checking all of them is quadratic",
            "One million documents: about 5 x 10^11 comparisons",
            "Search engines drop mirrored and lightly edited pages before indexing",
            "Language-model teams remove repeated training text, which models memorize",
            "Goal: every pair with Jaccard >= 0.7, in close to linear time",
        ],
    )
    _footer(s, 2)
    _notes(
        s,
        "The exact answer needs every pair, which does not scale. Two groups care: search and crawl teams, "
        "and teams that clean training data for language models. The target is every pair at Jaccard 0.7 "
        "or more, in time close to linear in the number of documents.",
    )

    # 3 Approach
    s = _slide(prs, "Approach in One Sentence")
    box = s.shapes.add_textbox(Inches(0.6), Inches(1.75), Inches(12.1), Inches(1.4))
    _text(
        box.text_frame,
        ["A cheap stage decides where an exact stage spends its time."],
        30,
        bold=True,
        color=ACCENT,
    )
    _box_row(
        s,
        [
            ("Shingle", False),
            ("MinHash", False),
            ("LSH buckets", False),
            ("Exact verify", True),
            ("Union-find", True),
        ],
        top=3.4,
    )
    box = s.shapes.add_textbox(Inches(0.6), Inches(5.1), Inches(12.1), Inches(1.6))
    _text(
        box.text_frame,
        [
            "White boxes are cheap and approximate; blue boxes are exact.",
            "False candidates cost one check each; missed pairs are lost.",
        ],
        20,
        space=8,
    )
    _footer(s, 3)
    _notes(
        s,
        "The cheap stage may propose pairs that are not duplicates, because the exact check removes them. "
        "It must not miss real pairs, because nothing later can recover them. The banding parameters set "
        "that trade.",
    )

    # 4 Architecture
    s = _slide(prs, "High-Level Architecture")
    _picture(s, os.path.join(PROJECT, "docs", "architecture.png"), 0.6, 1.55, 12.1, 5.55)
    _footer(s, 4)
    _notes(
        s,
        "One configuration file drives everything. Four candidate generators, LSH, SimHash, the prefix filter "
        "and brute force, feed the same exact verifier and union-find. The Bloom filter optionally removes "
        "exact copies first. The experiments, metrics and report modules sit underneath.",
    )

    # 5 MinHash + LSH
    s = _slide(prs, "Key Algorithm 1: MinHash and LSH Banding")
    _bullets(
        s,
        [
            "128 hashes: P(min values agree) = Jaccard",
            "b bands of r rows; a shared band makes a candidate",
            "P(candidate) = 1 - (1 - s^r)^b",
            f"(32, 4): threshold {sig(f['formula_32x4_thr'])}, s = 0.7 found with p = {f['formula_32x4_p07']:.4f}",
        ],
        width=5.4,
        size=20,
    )
    _picture(s, os.path.join(CHARTS, "e2_s_curves.png"), 6.1, 1.55, 6.9, 5.5)
    _footer(s, 5)
    _notes(
        s,
        "MinHash turns each shingle set into 128 numbers. Banding groups them so that similar documents share "
        "a bucket with high probability. The chart compares the measured share of pairs that became candidates "
        "with the formula, for five bandings on 10,000 synthetic documents.",
    )

    # 6 Prefix filter
    s = _slide(prs, "Key Algorithm 2: Prefix-Filter Exact Join")
    _bullets(
        s,
        [
            "Sort tokens rarest first; prefix = first |S| - ceil(t|S|) + 1 tokens",
            "If J >= t, the first shared token is in both prefixes",
            "So every true pair shares a prefix token: nothing is missed",
            "Length filter: skip pairs with min size < t x max size",
            "Matched brute force on 200 seeded corpora and every E1 size",
        ],
    )
    _footer(s, 6)
    _notes(
        s,
        "The prefix filter is exact. If two sets have Jaccard at least t, they share at least ceil(t times the "
        "size) elements, so the first shared element in the global order must sit inside both prefixes. "
        "Only pairs that meet in a prefix are verified. It is fast when prefix tokens are rare.",
    )

    # 7 Baselines
    s = _slide(prs, "Baselines")
    rows = [
        ["Method", "Exact?", f"Time at n = {nmax:,}", "Recall"],
        ["Brute force", "yes", f"capped above {brute_n:,}", "1.0"],
        [
            "Prefix filter",
            "yes",
            f"{sig(f[f'E1_prefix_{nmax}_s'])} s",
            ratio(f[f"E1_prefix_{nmax}_recall"]),
        ],
        [
            "MinHash-LSH (32, 4)",
            "no",
            f"{sig(f[f'E1_lsh_{nmax}_s'])} s",
            ratio(f[f"E1_lsh_{nmax}_recall"]),
        ],
        [
            "SimHash (k = 3)",
            "no",
            f"{sig(f[f'E1_simhash_{nmax}_s'])} s",
            ratio(f[f"E1_simhash_{nmax}_recall"]),
        ],
    ]
    _table(s, rows, top=1.8, widths=[4.0, 1.7, 3.6, 2.8], size=20)
    box = s.shapes.add_textbox(Inches(0.6), Inches(5.3), Inches(12.1), Inches(1.4))
    _text(
        box.text_frame,
        [
            "Synthetic corpus, median of 3 trials; recall against the exact pairs.",
            "Every method verifies its candidates, so precision is 1.0 for all four.",
        ],
        20,
        space=8,
    )
    _footer(s, 7)
    _notes(
        s,
        "All four methods run on the same shingle sets and the same exact verifier. Brute force is the "
        "reference on small inputs, the prefix filter gives exact ground truth at every size, and SimHash is "
        "the other approximate method from the literature.",
    )

    # 8 E1
    s = _slide(prs, "Early Results: Scaling (E1)")
    _picture(s, os.path.join(CHARTS, "e1_runtime_vs_n.png"), 0.6, 1.5, 8.2, 5.6)
    _bullets(
        s,
        [
            f"LSH slope {f['E1_slope_lsh']:.2f}, prefix {f['E1_slope_prefix']:.2f}, "
            f"brute {f['E1_slope_brute']:.2f}",
            f"Brute force capped above n = {brute_n:,}",
            f"LSH recall >= {ratio(f['E1_lsh_recall_min'])} at every size",
        ],
        left=9.0,
        top=1.8,
        width=3.9,
        height=5.0,
        size=20,
    )
    _footer(s, 8)
    _notes(
        s,
        "Log-log runtime against corpus size. The fitted slope is the empirical exponent: about 1 means linear, "
        "2 means quadratic. Brute force was stopped where one run would pass 60 seconds.",
    )

    # 9 E2
    s = _slide(prs, "Early Results: Recall vs Work (E2)")
    _picture(s, os.path.join(CHARTS, "e2_candidates_vs_recall.png"), 0.6, 1.5, 8.2, 5.6)
    _bullets(
        s,
        [
            f"{f['E2_true_pairs']:,} true pairs at n = {f['E2_n']:,}",
            f"(32, 4): {f['E2_32x4_cands']:,} candidates, recall {ratio(f['E2_32x4_recall'])}",
            f"(16, 8): {f['E2_16x8_cands']:,} candidates, recall {ratio(f['E2_16x8_recall'])}",
        ],
        left=9.0,
        top=1.8,
        width=3.9,
        height=5.0,
        size=20,
    )
    _footer(s, 9)
    _notes(
        s,
        "This is the price of the cheap stage. Each point is one banding. Moving left saves verification work "
        "but loses pairs; the dotted line is the least work that could reach full recall.",
    )

    # 10 E5
    s = _slide(prs, "Early Results: Real Data (E5)")
    _picture(s, os.path.join(CHARTS, "e5_bucket_sizes.png"), 0.6, 1.5, 8.2, 5.6)
    cap_label = f"E5_lsh_max_bucket_{f['E5_cap']}"
    _bullets(
        s,
        [
            f"{f['E5_lsh_n']:,} posts, {f['E5_lsh_true_pairs']:,} exact pairs",
            f"LSH recall {ratio(f['E5_lsh_recall'])}",
            f"Largest bucket: {f['E5_lsh_largest_bucket']:,} posts",
            f"Cap {f['E5_cap']}: recall {ratio(f[cap_label + '_recall'])}",
            f"Bloom: {f['E5_lsh_bloom_exact_duplicates']:,} exact copies",
        ],
        left=9.0,
        top=1.8,
        width=3.9,
        height=5.0,
        size=20,
    )
    _footer(s, 10)
    _notes(
        s,
        f"On the 20 Newsgroups posts the buckets stayed small: the largest held {f['E5_lsh_largest_bucket']:,} "
        f"posts, so the cap of {f['E5_cap']} never triggered. The skewed-bucket failure I expected did not "
        "happen here; LSH found every exact pair and its clusters matched the exact join. The Bloom stage "
        "removed the few exact copies without changing the output.",
    )

    # 11 Roadmap
    s = _slide(prs, "Roadmap to the Final Version (Week 16)")
    _bullets(
        s,
        [
            "Verify from disk or re-shingle on demand: keep only signatures in memory",
            "Add a positional filter (PPJoin) where the prefix filter slows down",
            "Tune (b, r) and the bucket cap for real text",
            "Final report, final slides and a recorded walkthrough",
            "Second real corpus only if time allows",
        ],
    )
    _footer(s, 11)
    _notes(
        s,
        "Week 16 turns the draft into the final version. The memory work and the positional filter come from "
        "the failure cases in the draft; the rest is reporting.",
    )

    # 12 Questions
    s = _slide(prs, None)
    box = s.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.7), Inches(1.4))
    _text(box.text_frame, ["Questions?"], 40, bold=True)
    bar = s.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(3.35), Inches(2.0), Inches(0.1)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    box = s.shapes.add_textbox(Inches(0.8), Inches(3.8), Inches(11.7), Inches(2.0))
    _text(
        box.text_frame,
        ["Robert Deibel  |  CSC 5300, Concordia University Texas", URL],
        20,
        space=10,
    )
    _notes(
        s,
        "Thank you. The repository has the code, tests, configuration, results and the report draft.",
    )

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    prs.save(OUT)
    return OUT


def main() -> int:
    f = report_facts.facts()
    f.update(report_facts.design_facts())
    path = build(f)
    os.makedirs(os.path.dirname(SUBMISSION), exist_ok=True)
    shutil.copyfile(path, SUBMISSION)
    prs = Presentation(path)
    missing = [
        i + 1
        for i, slide in enumerate(prs.slides)
        if not slide.has_notes_slide or not slide.notes_slide.notes_text_frame.text.strip()
    ]
    print(
        f"wrote {os.path.relpath(path, PROJECT)}: {len(prs.slides)} slides; slides without notes: {missing or 'none'}"
    )
    print("copied to", os.path.relpath(SUBMISSION, os.path.dirname(PROJECT)))
    return 0 if len(prs.slides) == 12 and not missing else 1


if __name__ == "__main__":
    sys.exit(main())
