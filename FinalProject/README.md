# Final Project: Near-Duplicate Document Detection

**Finding Near-Duplicate Documents Without Comparing Every Pair: MinHash-LSH, Exact Joins and Verification**

Robert Deibel · CSC 5300 Advanced Algorithms · Dr. Moody Amakobe · Concordia University Texas · Fall 2026

Week 15 (final project development): the restructured system, two new baselines, the experiments E1-E6 on
synthetic and real text, the final report draft and the draft slides.

## What the project is

Given a corpus of documents, the system reports every pair whose word-shingle Jaccard similarity is at least a
threshold t (default 0.7) and groups the pairs into duplicate clusters, without comparing all n(n-1)/2 pairs. Each
document becomes a set of hashed 5-word shingles. A candidate generator proposes pairs: MinHash signatures with LSH
banding, SimHash fingerprints with pigeonhole block tables, the exact prefix-filter join, or brute force. Every
candidate is checked with the exact Jaccard similarity, and union-find groups the verified pairs into clusters. An
optional Bloom-filter stage removes exact copies first and adds them back to the output.

The organizing idea: **a cheap stage decides where an exact stage spends its time.** The cheap stage may propose
pairs that are not duplicates, because verification removes them, but every pair it fails to propose is lost. The
experiments measure that trade (candidates verified against recall, E2), look for where it breaks on real text (E5),
and compare it with an exact join that is sometimes cheap enough on its own (E1, E3, E5).

## Folder tree

```
FinalProject/
├── src/
│   ├── algorithms/          shingling, minhash, lsh, prefix_filter, simhash, verify, pipeline
│   ├── data_structures/     union_find, bucket_table (LSH buckets with a size cap), bloom_filter
│   ├── utils/               config, datasets, ingest, synthetic, metrics, memory, logging_setup,
│   │                        experiments (E1-E6), report, plotting, early_benchmark (Week 14)
│   └── main.py              command-line entry point
├── configs/default.yaml     every parameter: paths, seed, k, b, r, t, caps, trials, sizes, hardware
├── data/                    synthetic sample corpus; data/cache/ holds 20 Newsgroups (git-ignored)
├── tests/                   test_correctness.py, test_edge_cases.py, test_performance.py, conftest.py
├── results/
│   ├── raw/                 one CSV per experiment (every trial), environment.csv
│   ├── processed/           medians, minima and maxima per setting; caps.csv
│   ├── summary.md           environment, a paragraph and table per experiment, caps, failure cases
│   └── week14_snapshot/     the Week 14 early benchmark, unchanged
├── analysis/
│   ├── experiments.ipynb    executed notebook: every table and chart
│   ├── charts/              11 PNG charts (150 dpi)
│   └── tables/              Markdown and CSV tables
├── docs/
│   ├── final_report_draft.md / .pdf   the Week 15 report draft (built from final_report_draft.src.md)
│   ├── proposal.md / .pdf             the Week 14 proposal, unchanged
│   ├── references.bib                 19 verified references
│   ├── architecture.png               the Week 15 architecture (architecture_week14.png kept)
│   └── make_architecture_diagram.py
├── slides/
│   ├── build_slides.py      python-pptx builder
│   └── draft_presentation.pptx
├── tools/                   report_facts.py, build_report_draft_pdf.py, build_notebook.py,
│                            proposal_facts.py, build_proposal_pdf.py
├── pyproject.toml           black and isort settings (line length 100)
├── requirements.txt
└── pytest.ini
```

## Install

From the repository root, with the course virtualenv (Python 3.12):

```bash
python3.12 -m venv algorithms_course
```

```bash
source algorithms_course/bin/activate
```

```bash
pip install -r FinalProject/requirements.txt
```

The code uses NumPy, pandas, matplotlib, PyYAML and scikit-learn (only to download 20 Newsgroups); the notebook needs
nbformat, nbclient, nbconvert and ipykernel; the report PDF needs Markdown and headless Google Chrome (through the
repository's `tools/md_to_pdf.py`); the slides need python-pptx; black and isort are for formatting.

## Usage

Run every command from `FinalProject/`. Each subcommand reads `configs/default.yaml`; `--config` selects another file
and a flag overrides the configuration for one run.

```bash
cd FinalProject
```

**generate** writes a seeded synthetic corpus as TSV (the committed `data/synthetic_corpus.tsv`):

```bash
python src/main.py generate --config configs/default.yaml --n-base 400 --seed 42
```

**run** finds the near-duplicate pairs and clusters of one corpus and prints a summary:

```bash
python src/main.py run --config configs/default.yaml --dataset synthetic --method lsh
```

```bash
python src/main.py run --dataset newsgroups --method prefix --exact-prefilter --memory
```

Options: `--dataset synthetic|tsv|newsgroups`, `--corpus FILE.tsv`, `--method lsh|simhash|prefix|brute`, `--bands`,
`--rows`, `--threshold`, `--k`, `--max-bucket`, `--exact-prefilter` (Bloom stage), `--memory` (tracemalloc peak),
`--log-level`, `--log-file` (default `results/raw/run.log`, git-ignored).

**experiments** runs E1-E6 and writes `results/raw/*.csv` and `results/processed/*.csv`:

```bash
python src/main.py experiments --config configs/default.yaml
```

```bash
python src/main.py experiments --only E1,E2 --quick
```

`--quick` shrinks every size (a smoke test of about 10 seconds) and writes to the git-ignored `results/quick/`.

**report** rebuilds the charts, the tables and `results/summary.md` from the processed CSVs, without re-running:

```bash
python src/main.py report --config configs/default.yaml
```

**early-bench** re-runs the Week 14 early benchmark (kept for reference):

```bash
python src/main.py early-bench --out results/week14_snapshot/early_benchmark.csv
```

## Datasets

- **Synthetic:** a seeded generator of pseudo-word documents with planted edited variants. The committed sample
  (`data/synthetic_corpus.tsv`) is under 1 MB; the experiments generate larger corpora in memory from the seed.
- **20 Newsgroups:** 18,846 Usenet posts (Lang, 1995), downloaded once by scikit-learn into `data/cache/`, which is
  git-ignored. Headers, signatures and quoted replies are kept, because that is where real near-duplicates appear.
  If the download fails, E4's real-text half and E5 are skipped and the skip is written to `caps.csv`.

Details, commands and attribution are in [`data/README.md`](data/README.md).

## Reproduce

From `FinalProject/`, in this order. The times are from the recorded machine.

| Step | Command | Time |
|---|---|---|
| Tests (134, including the performance tests) | `pytest -v` | about 45 s |
| Experiments E1-E6 | `python src/main.py experiments` | see the snapshot below |
| Charts, tables, summary | `python src/main.py report` | about 10 s |
| Notebook | `python tools/build_notebook.py` then `jupyter nbconvert --to notebook --execute --inplace analysis/experiments.ipynb` | a few seconds |
| Report draft PDF | `python tools/build_report_draft_pdf.py` | about 15 s |
| Slides | `python slides/build_slides.py` | a few seconds |
| Every quoted number | `python tools/report_facts.py` | a few seconds |

The report PDF build fills every measured number from `tools/report_facts.py`, stops if a sentence in the text no
longer matches the data, and fails unless the PDF has 8 to 12 pages. Formatting: `black src tests tools slides` and
`isort src tests tools slides`.

## Results snapshot

Written by `python tools/report_facts.py --readme` from the processed CSVs; the full tables are in
[`results/summary.md`](results/summary.md) and the discussion is in the report draft.

<!-- snapshot:start (written by tools/report_facts.py --readme) -->

- **E1 scaling** (synthetic, 1,000 to 50,000 documents): log-log slopes LSH 1.06, prefix filter 1.11, SimHash 1.04, brute force 1.96 (capped above n = 5,000). At n = 50,000: prefix filter 18.9 s, LSH 36.9 s, SimHash 10.9 s; LSH recall 1.0000, SimHash recall 0.0216.
- **E2 banding** (n = 10,000, 517 true pairs): (32, 4) recall 1.0000 with 2,562 candidates; (16, 8) recall 0.8627 with 730.
- **E3 shingle size** (n = 10,000): word k = 3, 5, 8 give 1,224, 517 and 195 exact pairs; character 5-shingles were capped at n = 2,000 (exact join 39.8 s).
- **E4 SimHash** recall at radius 3 and 6: 0.0213 and 0.1431 (synthetic), 0.0894 and 0.2979 (20 Newsgroups); MinHash-LSH 1.0000.
- **E5 20 Newsgroups** (18,846 posts): 235 exact pairs, LSH recall 1.0000, largest bucket 11 (the cap of 100 never triggered), 3 exact copies found by the Bloom stage.
- **E6 memory** (n = 50,000): shingle sets 15.99 KiB per document, uint64 signatures 1.00, uint32 0.50, SimHash 0.044.
- **Run time:** all six experiments took 18.6 minutes on the recorded machine (macOS-27.2.1-arm64-arm-64bit, 12 cores).

<!-- snapshot:end -->

## Deliverables

- [`docs/final_report_draft.pdf`](docs/final_report_draft.pdf): the Week 15 report draft (8-12 pages).
- [`slides/draft_presentation.pptx`](slides/draft_presentation.pptx): the 12-slide draft presentation. No PDF export
  was made, because LibreOffice is not installed and Keynote cannot run headless.
- [`docs/proposal.pdf`](docs/proposal.pdf): the Week 14 proposal, unchanged.

## Use of AI

I used Anthropic's Claude. Claude (Cowork) helped me choose the project topic and wrote the build specification for
each week. Claude Code wrote the code, the tests, the experiments, the notebook, the slides and the draft text of the
proposal, the report and these documents from those specifications, and checked the references against the
publishers' records. I reviewed the work. Every measured number comes from running the experiments on my machine. The
repository's full disclosure is in [`../docs/AI_USE.md`](../docs/AI_USE.md).
