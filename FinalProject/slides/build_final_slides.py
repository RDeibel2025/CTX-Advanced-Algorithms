#!/usr/bin/env python3
"""Build the final presentation: ``slides/final_presentation.pptx`` and ``slides/speaker_script.md``.

Run from ``FinalProject/``::

    python slides/build_final_slides.py

Fifteen 16:9 slides in the structure the final-project instructions recommend, in the same style as the Week 15
draft deck (white background, one dark text color, one accent color, titles at 36 pt, body text at 18 pt or more,
at most 5 bullets per slide). The speaker notes are the recording script: full sentences in the first person. The
same script is written to ``slides/speaker_script.md`` with a word count and an estimated time per slide. Every number
comes from ``tools/report_facts.py``; the charts come from ``analysis/charts/``.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from typing import Any, Dict, List, Tuple

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import build_slides as base  # noqa: E402  (style helpers shared with the Week 15 draft deck)
import report_facts  # noqa: E402  (build_slides put tools/ on the path)

PROJECT = base.PROJECT
CHARTS = base.CHARTS
URL = base.URL
OUT = os.path.join(PROJECT, "slides", "final_presentation.pptx")
SCRIPT = os.path.join(PROJECT, "slides", "speaker_script.md")
SUBMISSION_DIR = os.path.join(
    os.path.dirname(PROJECT), "submissions", "week-16-capstone-completion"
)
WORDS_PER_MINUTE = 140
WORD_RANGE = (1650, 1900)


def sig(x: Any, digits: int = 3) -> str:
    """Format a number to ``digits`` significant figures with thousands separators."""
    return report_facts.sig(float(x), digits)


def r4(x: Any) -> str:
    """Format a share with four decimals (recall, precision)."""
    return f"{float(x):.4f}"


def whole(x: Any) -> str:
    """Format a count with thousands separators."""
    return f"{int(round(float(x))):,}"


def word_count(text: str) -> int:
    """Count spoken words: whitespace-separated tokens that contain a letter or a digit."""
    return sum(1 for token in text.split() if re.search(r"[A-Za-z0-9]", token))


def pct(x: Any) -> str:
    """Say a share as a whole percent ("about 86 percent" style numbers for the script)."""
    return f"{round(100 * float(x))} percent"


def slides_content(f: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return the 15 slides: title, bullets, picture and the speaker note for each."""
    n = f["E1_nmax"]
    bn = f["E1_brute_n"]
    cap = f["E5_cap"]
    t_low = f["E7_t_min"]
    sign_share = round(f["E1_lsh_sign_share"] * 10) * 10  # spoken to the nearest 10 percent
    return [
        {
            "title": None,
            "note": (
                "Hello. I am Robert Deibel, and this is my final project for CSC 5300, Advanced "
                "Algorithms, with Dr. Moody Amakobe. The project is about finding near-duplicate "
                "documents without comparing every pair. Over the last three weeks I built a complete "
                "system in Python, ran eight experiments on synthetic and real text, and wrote up what I "
                "found. The short version is that my starting hypothesis was only partly right, and "
                "the reasons why turned out to be the most interesting result. The code, the synthetic "
                "data, the results and the report are in the FinalProject folder of my public course "
                "repository, and the real corpus is downloaded by the code."
            ),
        },
        {
            "title": "Motivation",
            "bullets": [
                "Search engines drop mirrored and lightly edited pages",
                "Language-model teams remove repeated training text",
                "Plagiarism and spam detection need similar pairs",
                f"n = {n:,} documents: {sig(f['all_pairs_nmax'] / 1e9)} billion pairs",
                "All-pairs is exact but grows with n squared",
            ],
            "note": (
                "Why does this matter? Search engines need to drop mirrored and lightly edited pages "
                "before they index them, or they waste crawl and index capacity. Teams that train "
                "language models remove repeated text, because models memorize it and repeat it back. "
                "Plagiarism and spam detection need the same thing: every pair of documents that are "
                "nearly the same. The obvious method compares every pair. That is exact, but the number "
                f"of pairs grows with the square of the corpus size. At {n:,} documents there are about "
                f"{sig(f['all_pairs_nmax'] / 1e9)} billion pairs, and at a million documents about "
                f"{sig(f['all_pairs_1m'] / 1e9)} billion. So the question is how to find all the similar "
                "pairs while doing far less work than that."
            ),
        },
        {
            "title": "Problem Definition",
            "bullets": [
                "Input: n documents, each a set of hashed 5-word shingles",
                "Output: every pair with Jaccard similarity >= 0.7, plus clusters",
                "Constraint: no false pairs in the output; fixed seeds",
                "Goal: near-linear time, recall close to 1.0",
                "Metrics: recall, precision, candidates verified, time, memory",
            ],
            "note": (
                "Here is the problem in precise terms. Each document is lowercased, split into words, "
                "and turned into the set of its five-word windows, called shingles, each hashed to a "
                "64-bit number. The similarity of two documents is the Jaccard similarity of their "
                "shingle sets: the size of the intersection divided by the size of the union. The "
                "output is every pair with similarity of at least 0.7, and the clusters those pairs "
                "form. The output must contain no false pairs, and every run must be reproducible from "
                "a fixed seed. My goals were running time close to linear in the number of documents "
                "and recall close to one. I measured recall, precision, the number of candidate pairs "
                "that had to be verified, time, and memory per document."
            ),
        },
        {
            "title": "Related Work (1): MinHash, LSH, SimHash",
            "bullets": [
                "Broder (1997): resemblance = Jaccard; MinHash sketches",
                "Indyk & Motwani (1998): locality-sensitive hashing",
                "Banding: b bands of r rows, P = 1 - (1 - s^r)^b",
                "Charikar (2002): SimHash approximates cosine similarity",
                "Manku et al. (2007): 64-bit fingerprints, 3-bit radius",
            ],
            "note": (
                "The approximate methods come from a well-known line of work. Broder defined the "
                "resemblance of two documents as the Jaccard similarity of their shingle sets, and "
                "showed that under a random permutation, two sets share their smallest shingle with "
                "probability equal to that similarity. That is MinHash. Indyk and Motwani introduced "
                "locality-sensitive hashing, and the banding construction turns MinHash signatures into "
                "buckets, so that similar documents collide with a probability that follows an s-shaped "
                "curve. Charikar's SimHash maps a document to one short bit string, and Manku and his "
                "colleagues used 64-bit SimHash fingerprints with a three-bit radius to find "
                "near-duplicates in a web crawl of several billion pages."
            ),
        },
        {
            "title": "Related Work (2): Exact Similarity Joins",
            "bullets": [
                "Chaudhuri et al. (2006): prefix filtering",
                "Bayardo et al. (2007): exact all-pairs search",
                "It beat LSH tuned to miss up to 5% of pairs",
                "Xiao et al. (2008): positional and suffix filters",
                "Gap: full-recall LSH vs exact join, cost by stage",
            ],
            "note": (
                "A second line of work answers the same question exactly. Chaudhuri and his colleagues "
                "built a similarity join on prefix filtering: if every set is sorted in one global "
                "order, two similar sets must share a token near the front of their lists. Bayardo and "
                "his colleagues built an exact all-pairs search on related ideas, and found it 1.3 to 6 "
                "times faster than LSH on Jaccard similarity, with LSH tuned to miss up to 5 percent of "
                "the pairs. Xiao and his colleagues then added positional and suffix filters. What I did "
                "not find was that comparison with LSH tuned to miss nothing, with the time split by "
                "stage and the verification work counted, on near-duplicate text. That is the gap this "
                "project measures."
            ),
        },
        {
            "title": "Solution (1): The Pipeline and the Thesis",
            "boxes": [
                ("Shingle", False),
                ("MinHash", False),
                ("LSH buckets", False),
                ("Exact verify", True),
                ("Union-find", True),
            ],
            "tagline": "A cheap stage decides where an exact stage spends its time.",
            "footnote": "White boxes are the cheap stage; blue boxes are exact.",
            "note": (
                "This is the pipeline and the thesis I started with. Each document is shingled, "
                "compressed to a MinHash signature of 128 values, and placed into LSH buckets. Only "
                "pairs that share a bucket become candidates. Every candidate is then checked with the "
                "exact Jaccard similarity, and union-find groups the verified pairs into clusters. The "
                "thesis is that a cheap stage decides where an exact stage spends its time. The cheap "
                "stage is allowed to propose false candidates, because verification removes them. It "
                "must not miss real pairs, because nothing later can recover them. The banding "
                "parameters control that trade, and measuring it was the plan."
            ),
        },
        {
            "title": "Solution (2): MinHash and LSH Banding",
            "bullets": [
                "128 hashes (a x + b) mod (2^61 - 1)",
                "32 bands x 4 rows; a full band match = candidate",
                f"Threshold {sig(f['formula_32x4_thr'])}; s = 0.7 found with p = {f['formula_32x4_p07']:.4f}",
                "Signing O(128 |S|) per document; index O(b) per document",
            ],
            "picture": "e2_s_curves.png",
            "note": (
                "MinHash uses 128 universal hash functions of the form a times x plus b, modulo the "
                "Mersenne prime two to the sixty-first minus one. The signature is cut into 32 bands of "
                "4 rows, and two documents become candidates if all four values of any band agree. A "
                "pair with similarity s collides with probability one minus the quantity one minus s to "
                "the fourth, all raised to the thirty-second power. For these settings the curve's "
                f"threshold is about {f['formula_32x4_thr']:.2f}, and a pair at 0.7 is proposed "
                f"{100 * f['formula_32x4_p07']:.2f} percent of the time. The chart shows the measured "
                "share of pairs that became candidates against the formula for five bandings. In "
                f"{f['E2_scurve_within_2se']} of {f['E2_scurve_bins']} bins the measurement is within two "
                "standard errors. The cost to note is signing: 128 hash evaluations for every shingle."
            ),
        },
        {
            "title": "Solution (3): The Prefix-Filter Exact Join",
            "bullets": [
                "Sort tokens rarest first; prefix = first |S| - ceil(t|S|) + 1",
                "If J >= t, the first shared token is in both prefixes",
                "So no true pair is missed: the join is exact",
                "Length filter: skip pairs with min size < t x max size",
                "Equals brute force on 200 seeded corpora and in E1",
            ],
            "note": (
                "I added the prefix-filter join as a way to get exact ground truth at sizes where brute "
                "force is too slow. Every token is sorted by how many documents contain it, rarest "
                "first, and each set keeps a prefix of about the first 30 percent of its sorted tokens. "
                "If two sets have similarity of at least the threshold t, they share enough tokens that "
                "the first shared one must sit inside both prefixes. So every true pair shares a prefix "
                "token, and nothing is missed. A length filter also skips pairs whose sizes are too "
                "different. The join matched brute force exactly on 200 seeded random corpora in the "
                "tests, and at every size where brute force ran in the experiments. It is fast when the "
                "prefix tokens are rare."
            ),
        },
        {
            "title": "Implementation Highlights",
            "bullets": [
                "Packages: algorithms, data_structures, utils",
                "One YAML config; fixed seeds; a log line per stage",
                f"{f['tests_total']} tests: correctness, edge cases, performance, stress",
                "Bloom exact-copy stage; LSH bucket cap",
                "One script reruns tests, results, report, slides",
            ],
            "picture": "architecture",
            "note": (
                "The system is organized in three packages: algorithms, data structures and utilities, "
                "with one command-line entry point. One YAML file holds every parameter, every random "
                "choice comes from a fixed seed, and each stage logs its count and time. Four candidate "
                "generators, LSH, SimHash, the prefix filter and brute force, all use the same exact "
                "Jaccard check and union-find. An optional Bloom filter removes exact copies first and "
                "adds them back at the end, and a bucket cap bounds the work of very large LSH buckets. "
                f"There are {f['tests_total']} automated tests covering correctness, edge cases, "
                "performance and stress, and a single script reruns the tests, the experiments, the "
                "charts, the report and these slides."
            ),
        },
        {
            "title": "Results (1): Scaling (E1)",
            "bullets": [
                f"Slopes: LSH {f['E1_slope_lsh']:.2f}, prefix {f['E1_slope_prefix']:.2f}, "
                f"brute {f['E1_slope_brute']:.2f}",
                f"n = {n:,}: prefix {sig(f[f'E1_prefix_{n}_s'])} s, LSH {sig(f[f'E1_lsh_{n}_s'])} s",
                f"LSH recall {r4(f['E1_lsh_recall_min'])} at every size",
                f"Brute force capped above n = {bn:,}",
            ],
            "picture": "e1_runtime_vs_n.png",
            "note": (
                "The first experiment measures scaling on synthetic corpora from 1,000 to "
                f"{n:,} documents. On log-log axes the slope of each line is the growth exponent. LSH "
                f"grew with a slope of {f['E1_slope_lsh']:.2f}, the prefix filter "
                f"{f['E1_slope_prefix']:.2f}, and brute force {f['E1_slope_brute']:.2f}, which is "
                f"quadratic. Brute force took {sig(f[f'E1_brute_{bn}_s'])} seconds at {bn:,} documents, "
                "so I stopped it there, because extrapolating predicted more than the 60 second cap. LSH "
                "found every true pair at every size. But look at the green line. The exact prefix "
                f"filter took {sig(f[f'E1_prefix_{n}_s'])} seconds at {n:,} documents, and LSH took "
                f"{sig(f[f'E1_lsh_{n}_s'])} seconds. The exact method was faster at every size, and that "
                "was not what I expected."
            ),
        },
        {
            "title": "Results (2): Recall vs Work (E2)",
            "bullets": [
                f"{f['E2_true_pairs']:,} true pairs at n = {f['E2_n']:,}",
                f"32 x 4: {f['E2_32x4_cands']:,} candidates, recall {r4(f['E2_32x4_recall'])}",
                f"16 x 8: {f['E2_16x8_cands']:,} candidates, recall {r4(f['E2_16x8_recall'])}",
                f"Signing {sig(f['E2_sign_s'])} s vs verifying {sig(f['E2_32x4_verify_s'])} s",
            ],
            "picture": "e2_candidates_vs_recall.png",
            "note": (
                "The second experiment is the one the proposal was built around: how much verification "
                "work does each recall level cost? At 10,000 documents there are "
                f"{f['E2_true_pairs']:,} true pairs. With 32 bands of 4 rows, LSH verified "
                f"{f['E2_32x4_cands']:,} candidates and found all of them. With 16 bands of 8 rows it "
                f"verified only {f['E2_16x8_cands']:,}, but recall fell to about "
                f"{pct(f['E2_16x8_recall'])}, and the longer bands lost most pairs. The surprise is in "
                "the times. Verifying all the candidates for 32 by 4 took under "
                f"{max(1, round(f['E2_32x4_verify_s'] * 100 + 0.5))} hundredths of a second, while "
                f"signing, which every banding pays, took {sig(f['E2_sign_s'])} seconds. Saving "
                "candidates saved almost nothing, and cost a lot of recall."
            ),
        },
        {
            "title": "Results (3): Real Data and Baselines",
            "bullets": [
                f"20 Newsgroups: {whole(f['E5_lsh_n'])} posts, {whole(f['E5_lsh_true_pairs'])} exact pairs",
                f"LSH recall {r4(f['E5_lsh_recall'])}; largest bucket {whole(f['E5_lsh_largest_bucket'])}",
                f"After shingling: exact join {sig(f['E5_lsh_truth_seconds'])} s vs LSH "
                f"{sig(f['E5_lsh_after_shingle_s'])} s",
                f"SimHash recall {r4(f['E4_newsgroups_simhash_k3_recall'])} (3 bits), "
                f"{r4(f['E4_newsgroups_simhash_k6_recall'])} (6 bits)",
            ],
            "picture": "e4_recall_precision.png",
            "note": (
                "Next, real text. I used all "
                f"{whole(f['E5_lsh_n'])} posts of the 20 Newsgroups collection, keeping headers, "
                "signatures and quoted replies, because that is where real near-duplicates appear. The "
                f"exact join found {whole(f['E5_lsh_true_pairs'])} pairs at 0.7, and LSH found all of "
                f"them. I expected boilerplate to create huge buckets, but the largest held only "
                f"{whole(f['E5_lsh_largest_bucket'])} posts, so the cap of {cap} never triggered. After "
                f"shingling, the exact join took {sig(f['E5_lsh_truth_seconds'])} seconds and LSH took "
                f"{sig(f['E5_lsh_after_shingle_s'])}. SimHash, the other baseline, was fast but found "
                f"only about {pct(f['E4_newsgroups_simhash_k3_recall'])} of the pairs with a three-bit "
                f"radius and about {pct(f['E4_newsgroups_simhash_k6_recall'])} with six bits. Its radius "
                "tracks cosine similarity, and at Jaccard 0.7 two fingerprints are expected to differ in "
                f"about {round(f['simhash_expected_bits_07'])} of their 64 bits, far more than three or six."
            ),
        },
        {
            "title": "Discussion: Why the Exact Join Won",
            "bullets": [
                f"Signing was about {sign_share}% of LSH time at n = {n:,}",
                "Rare tokens make prefix tokens selective",
                f"Exact join still faster at t = {t_low:.1f} (E7)",
                f"Character shingles: exact join checked {f['E3_char_truth_share']:.0%} of pairs",
                "The hypothesis was partly wrong",
            ],
            "picture": "e1_stage_breakdown.png",
            "note": (
                "So why did the exact join win? This chart splits the time at "
                f"{n:,} documents by stage. Signing was about {sign_share} percent of LSH's time, because "
                "every shingle is hashed 128 times, with the 61-bit arithmetic done in several NumPy "
                "passes. The prefix filter does no such work, and with word shingles most tokens appear "
                "in only one document, so prefix tokens are selective and few pairs meet in a prefix. A "
                f"threshold sweep showed the exact join still faster at {t_low:.1f}, which fits what "
                "Bayardo and his colleagues report: signature methods prune less at lower thresholds. "
                "The exact join did break once: with character five-grams "
                "even the rarest tokens in a set are shared by dozens of documents, so it checked "
                f"{f['E3_char_truth_share']:.0%} of all pairs, while LSH still found every pair. So my "
                "hypothesis was partly wrong. The cheap stage pays when signing costs less than the "
                "exact join's own filtering, as it did with character shingles."
            ),
        },
        {
            "title": "Limitations & Future Work",
            "bullets": [
                "Python constant factors; one machine; t = 0.7 main threshold",
                "Shingle sets dominate memory (16x the signatures)",
                f"Next: compiled signing; thresholds below {t_low:.1f}",
                "Next: streaming, incremental and distributed indexing",
                "Deployment: on-demand verification, a web-scale corpus",
            ],
            "note": (
                "There are clear limits. Most of the system runs in interpreted Python, so absolute "
                "times overstate a compiled system, and all results come from one machine, with 0.7 as "
                "the main threshold. Verification needs every shingle set in memory, and those sets take "
                f"about {f['E6_sets_over_u64']:.0f} times as much memory as the signatures. Next, I would "
                "make signing faster with compiled code or a cheaper hash, test thresholds below "
                f"{t_low:.1f}, and test streaming and distributed settings, where signatures are computed "
                "once and an exact join would need a global token order. A real deployment would also "
                "verify candidates on demand, so that only signatures stay in memory, and would be "
                "tested on a large web corpus with heavy templating."
            ),
        },
        {
            "title": "Conclusion",
            "bullets": [
                "Built: four candidate generators, one exact check",
                "Measured: eight experiments, synthetic and real text",
                "The exact prefix filter beat LSH on word shingles",
                "LSH pays when tokens are common or signing is cheap",
            ],
            "closing": True,
            "note": (
                "To conclude. I built a near-duplicate detection system with four candidate generators "
                "and one exact similarity check, and measured it in eight experiments on synthetic and "
                "real text. LSH did what the theory says: it scaled close to linearly and, with 32 bands "
                "of 4 rows, found every pair. But the exact prefix-filter join was faster on word "
                "shingles, because signing dominated LSH's cost, which matches what Bayardo and his "
                "colleagues reported. LSH earns its place when tokens are common, or when signatures are "
                "cheap or computed once. The lesson I take from this is to measure the baseline you "
                "assume is slow before building around it. Thank you. The repository link is on the "
                "slide, and I am happy to take questions."
            ),
        },
    ]


def build(f: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    """Write the deck and return its path and the slide contents."""
    content = slides_content(f)
    if len(content) != 15:
        raise ValueError(f"the final deck needs 15 slides, got {len(content)}")
    prs = Presentation()
    prs.slide_width, prs.slide_height = base.W, base.H
    for number, item in enumerate(content, start=1):
        if number == 1:
            slide = base._slide(prs, None)
            box = slide.shapes.add_textbox(Inches(0.8), Inches(1.4), Inches(11.7), Inches(2.2))
            base._text(
                box.text_frame,
                ["Finding Near-Duplicate Documents", "Without Comparing Every Pair"],
                40,
                bold=True,
                space=4,
            )
            bar = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(3.55), Inches(2.0), Inches(0.1)
            )
            bar.fill.solid()
            bar.fill.fore_color.rgb = base.ACCENT
            bar.line.fill.background()
            box = slide.shapes.add_textbox(Inches(0.8), Inches(3.9), Inches(11.7), Inches(3.0))
            base._text(
                box.text_frame,
                [
                    "MinHash-LSH, exact similarity joins and verification: final presentation",
                    "Robert Deibel  |  CSC 5300 Advanced Algorithms  |  Fall 2026",
                    "Dr. Moody Amakobe  |  Concordia University Texas",
                    URL,
                ],
                20,
                space=8,
            )
        else:
            slide = base._slide(prs, item["title"])
            picture = item.get("picture")
            if "boxes" in item:
                box = slide.shapes.add_textbox(Inches(0.6), Inches(1.75), Inches(12.1), Inches(1.4))
                base._text(box.text_frame, [item["tagline"]], 30, bold=True, color=base.ACCENT)
                base._box_row(slide, item["boxes"], top=3.4)
                box = slide.shapes.add_textbox(Inches(0.6), Inches(5.1), Inches(12.1), Inches(1.6))
                base._text(
                    box.text_frame,
                    [item["footnote"], "False candidates cost one check; missed pairs are lost."],
                    20,
                    space=8,
                )
            elif picture:
                path = (
                    os.path.join(PROJECT, "docs", "architecture.png")
                    if picture == "architecture"
                    else os.path.join(CHARTS, picture)
                )
                base._bullets(
                    slide, item["bullets"], left=0.6, top=1.75, width=4.6, height=5.3, size=18
                )
                base._picture(slide, path, 5.35, 1.55, 7.75, 5.6)
            else:
                base._bullets(slide, item["bullets"], height=3.6, size=22)
            if item.get("closing"):
                box = slide.shapes.add_textbox(Inches(0.6), Inches(5.0), Inches(12.1), Inches(1.9))
                base._text(
                    box.text_frame, ["Questions?"], 36, bold=True, color=base.ACCENT, space=6
                )
                para = box.text_frame.add_paragraph()
                para.text = URL
                for run in para.runs:
                    run.font.size = base.Pt(18)
                    run.font.name = base.FONT
                    run.font.color.rgb = base.DARK
            base._footer(slide, number)
        base._notes(slide, item["note"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    prs.save(OUT)
    return OUT, content


def write_script(content: List[Dict[str, Any]]) -> Tuple[str, int]:
    """Write ``slides/speaker_script.md`` (one heading per slide, running word count and time)."""
    lines = [
        "# Speaker Script - Final Presentation",
        "",
        "The speaker notes of `slides/final_presentation.pptx`, slide by slide, written by "
        "`slides/build_final_slides.py` from the same text. Times assume "
        f"{WORDS_PER_MINUTE} words per minute.",
        "",
    ]
    total = 0
    for number, item in enumerate(content, start=1):
        words = word_count(item["note"])
        total += words
        minutes, seconds = divmod(round(total / WORDS_PER_MINUTE * 60), 60)
        title = item["title"] or "Title and Overview"
        lines += [
            f"## Slide {number}: {title}",
            "",
            item["note"],
            "",
            f"*{words} words; running total {total} words, about {minutes}:{seconds:02d}.*",
            "",
        ]
    minutes, seconds = divmod(round(total / WORDS_PER_MINUTE * 60), 60)
    lines += [
        "## Total",
        "",
        f"{total} words across {len(content)} slides, about {minutes} minutes {seconds} seconds at "
        f"{WORDS_PER_MINUTE} words per minute.",
        "",
    ]
    with open(SCRIPT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return SCRIPT, total


def main() -> int:
    f = report_facts.deck_facts()
    path, content = build(f)
    script, total = write_script(content)
    os.makedirs(SUBMISSION_DIR, exist_ok=True)
    shutil.copyfile(path, os.path.join(SUBMISSION_DIR, "Deibel_CSC5300_Final_Presentation.pptx"))
    shutil.copyfile(script, os.path.join(SUBMISSION_DIR, "speaker_script.md"))
    prs = Presentation(path)
    missing = [
        i + 1
        for i, slide in enumerate(prs.slides)
        if not slide.has_notes_slide or not slide.notes_slide.notes_text_frame.text.strip()
    ]
    text = " ".join(
        shape.text_frame.text
        for slide in prs.slides
        for shape in slide.shapes
        if shape.has_text_frame
    )
    text += open(script, encoding="utf-8").read()
    dashes = re.findall("[–—]", text)
    low, high = WORD_RANGE
    print(
        f"wrote {os.path.relpath(path, PROJECT)}: {len(prs.slides)} slides, notes missing on "
        f"{missing or 'none'}; script {total} words (target {low}-{high}); dashes {dashes or 'none'}"
    )
    print(
        "copied the deck and the script to",
        os.path.relpath(SUBMISSION_DIR, os.path.dirname(PROJECT)),
    )
    ok = len(prs.slides) == 15 and not missing and low <= total <= high and not dashes
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
