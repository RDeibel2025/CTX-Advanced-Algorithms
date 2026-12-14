# Final Project: Near-Duplicate Document Detection

**Finding Near-Duplicate Documents Without Comparing Every Pair: MinHash-LSH, Exact Similarity Joins and Verification**

Robert Deibel · CSC 5300 Advanced Algorithms · Dr. Moody Amakobe · Concordia University Texas · Fall 2026

## Overview

Given a corpus of documents, the system reports every pair whose word-shingle Jaccard similarity is at least a
threshold t (default 0.7) and groups the pairs into clusters, without comparing all n(n-1)/2 pairs. Each document
becomes a set of hashed 5-word shingles. A candidate generator proposes pairs: MinHash signatures with LSH banding,
SimHash fingerprints with pigeonhole block tables, the exact prefix-filter join, or brute force. Every candidate is
checked with the exact Jaccard similarity, and union-find groups the verified pairs into clusters. An optional Bloom
filter removes exact copies first and adds them back to the output, and an optional cap bounds the work of large LSH
buckets.

**Thesis:** a cheap stage decides where an exact stage spends its time. **Outcome:** the hypothesis was partly
wrong. MinHash-LSH scaled close to linearly and, with 32 bands of 4 rows, found every pair, but the exact prefix-filter
join was faster on word shingles at every size and threshold tested, because computing the signatures took most of
LSH's time. The cheap stage paid off where the exact join lost its pruning power: with character shingles, whose
tokens are shared by many documents. The numbers are in the snapshot below, in `results/summary.md` and in the
report.

## Repository layout

```
FinalProject/
├── src/
│   ├── algorithms/          shingling, minhash, lsh, prefix_filter, simhash, verify, pipeline
│   ├── data_structures/     union_find, bucket_table (LSH buckets with a size cap), bloom_filter
│   ├── utils/               config, datasets, ingest, synthetic, metrics, memory, logging_setup,
│   │                        experiments (E1-E8), report, plotting, early_benchmark (Week 14)
│   └── main.py              command-line entry point
├── configs/default.yaml     every parameter: paths, seed, k, b, r, t, caps, trials, sizes, outputs, hardware
├── data/                    synthetic sample corpus; data/cache/ holds 20 Newsgroups (git-ignored)
├── tests/                   test_correctness, test_edge_cases, test_performance, test_stress, conftest
├── results/
│   ├── raw/                 one CSV per experiment (every trial), environment.csv, experiment_seconds.csv
│   ├── processed/           per-setting medians, minima and maxima as CSV and JSON; caps.csv
│   ├── plots/               every chart as PNG and PDF
│   ├── summary.md           the final interpretation of the results
│   └── week14_snapshot/     the Week 14 early benchmark, unchanged
├── analysis/                experiments.ipynb (executed), charts/ (PNG), tables/ (Markdown and CSV)
├── docs/                    final_report.md/.pdf, final_report_draft.* (Week 15), proposal.* (Week 14),
│                            references.bib, architecture.png, make_architecture_diagram.py
├── slides/                  final_presentation.pptx, speaker_script.md, build_final_slides.py,
│                            draft_presentation.pptx and build_slides.py (Week 15)
├── tools/                   reproduce.sh, report_facts.py, build_final_report_pdf.py, bibtex_apa.py,
│                            build_notebook.py, build_report_draft_pdf.py, proposal tools
├── pyproject.toml           black and isort settings (line length 100)
├── requirements.txt
└── pytest.ini
```

## Install

From the repository root, with Python 3.12:

```bash
python3.12 -m venv algorithms_course
```

```bash
source algorithms_course/bin/activate
```

```bash
pip install -r FinalProject/requirements.txt
```

The report PDF is rendered by the repository's `tools/md_to_pdf.py` with headless Google Chrome, which must be
installed. `tools/reproduce.sh` creates the virtual environment and installs the requirements itself.

## Dependency list

From `requirements.txt` (pinned versions):

| Package | Version | Used for |
|---|---|---|
| numpy | 2.5.2 | vectorized MinHash signatures, SimHash bit votes |
| pandas | 3.0.5 | result tables, aggregation, charts |
| matplotlib | 3.11.1 | charts and the architecture diagram |
| PyYAML | 6.0.3 | the configuration file |
| scikit-learn | 1.9.0 | downloading 20 Newsgroups only |
| pytest | 9.1.1 | the test suite |
| nbformat, nbclient, nbconvert, ipykernel | 5.11.1, 0.11.0, 7.17.1, 7.3.0 | building and executing the notebook |
| Markdown | 3.10.3 | rendering the reports to HTML before PDF |
| python-pptx | 1.0.2 | the slide decks |
| black, isort | 26.12.0, 9.0.2 | formatting (development only) |

Everything else is the Python standard library (`hashlib` for blake2b, `logging`, `tracemalloc`, `csv`, `json`).

## How to run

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

**experiments** runs E1-E8 (or `--only` some of them) and writes the raw and processed results:

```bash
python src/main.py experiments --config configs/default.yaml --only E1,E2
```

**report** rebuilds the charts, `results/plots/`, the tables, the JSON copies and `results/summary.md` from the
processed CSVs, without re-running anything:

```bash
python src/main.py report --config configs/default.yaml
```

**early-bench** re-runs the Week 14 early benchmark (kept for reference):

```bash
python src/main.py early-bench --out results/week14_snapshot/early_benchmark.csv
```

## Dataset instructions

- **Synthetic:** a seeded generator of pseudo-word documents with planted edited variants (`src/utils/synthetic.py`).
  The committed sample `data/synthetic_corpus.tsv` is under 1 MB; the experiments generate larger corpora in memory
  from the seed and never write them to disk.
- **20 Newsgroups:** 18,846 Usenet posts (Lang, 1995), fetched by scikit-learn into `data/cache/` the first time a
  command needs them (about 15 MB). `data/cache/` is git-ignored: nothing downloaded is committed. Headers,
  signatures and quoted replies are kept, because that is where real near-duplicates appear. To fetch it ahead of
  time: `python src/main.py run --dataset newsgroups --method prefix`. If the download fails, the real-text part of
  E4 and all of E5 are skipped and the skip is recorded in `results/processed/caps.csv`.

Attribution and details are in [`data/README.md`](data/README.md).

## Benchmark instructions

| Command | Time on the recorded machine | Writes |
|---|---|---|
| `python src/main.py experiments --quick` | about 10 s | `results/quick/raw`, `results/quick/processed` (git-ignored) |
| `python src/main.py experiments --only E1,E2,E3,E4,E5,E6` | about 19 minutes | `results/raw/E1..E6.csv`, `results/processed/E1..E6.csv` and extra tables |
| `python src/main.py experiments --only E7,E8` | about 3 minutes | `results/raw/E7.csv`, `E8.csv`, `results/processed/E7.csv`, `E8.csv` |
| `python src/main.py report` | about 10 s | `analysis/charts/`, `results/plots/`, `analysis/tables/`, `results/processed/*.json`, `results/summary.md` |

Every experiment runs 3 trials and keeps the median, minimum and maximum; every random choice comes from seed 42; a
method is capped where one run would pass 60 s, and every cap is recorded in `results/processed/caps.csv`. The machine
and library versions of the run are in `results/raw/environment.csv`.

## Expected outputs

- `results/raw/<experiment>.csv`: one row per trial and setting; `results/processed/<experiment>.csv` and `.json`:
  one row per setting with median, minimum and maximum times, counts, recall and precision.
- `results/plots/`: 13 charts (11 for E1-E6, one each for E7 and E8) as PNG and PDF; the same PNGs are in
  `analysis/charts/`.
- `results/summary.md`: one paragraph and table per experiment, the comparison to baselines, the thesis outcome,
  the caps and the failure cases.
- `docs/final_report.pdf` (20-30 pages) and `slides/final_presentation.pptx` (15 slides with the speaker script).

Headline numbers, written by `python tools/report_facts.py --readme` from the processed CSVs:

<!-- snapshot:start (written by tools/report_facts.py --readme) -->

- **E1 scaling** (synthetic, 1,000 to 50,000 documents): log-log slopes LSH 1.06, prefix filter 1.11, SimHash 1.04, brute force 1.96 (capped above n = 5,000). At n = 50,000: prefix filter 18.9 s, LSH 36.9 s, SimHash 10.9 s; LSH recall 1.0000, SimHash recall 0.0216.
- **E2 banding** (n = 10,000, 517 true pairs): (32, 4) recall 1.0000 with 2,562 candidates; (16, 8) recall 0.8627 with 730.
- **E3 shingle size** (n = 10,000): word k = 3, 5, 8 give 1,224, 517 and 195 exact pairs; character 5-shingles were capped at n = 2,000 (exact join 39.8 s).
- **E4 SimHash** recall at radius 3 and 6: 0.0213 and 0.1431 (synthetic), 0.0894 and 0.2979 (20 Newsgroups); MinHash-LSH 1.0000.
- **E5 20 Newsgroups** (18,846 posts): 235 exact pairs, LSH recall 1.0000, largest bucket 11 (the cap of 100 never triggered), 3 exact copies found by the Bloom stage.
- **E6 memory** (n = 50,000): shingle sets 15.99 KiB per document, uint64 signatures 1.00, uint32 0.50, SimHash 0.044.
- **E7 threshold sweep** (n = 10,000, t from 0.5 to 0.9): LSH with a matched banding took 2.49 to 3.92 times as long as the prefix filter after shingling, with recall 0.7391 to 0.8958.
- **E8 stage ablation** (n = 10,000): the Bloom stage and the bucket cap changed the time by a factor of at most 1.02; recall 1.0000 in every variant.
- **Run time:** E1-E6 took 18.6 minutes on the recorded machine (macOS-27.2.1-arm64-arm-64bit, 12 cores).

<!-- snapshot:end -->

## Tests

```bash
pytest -v
```

The suite (correctness, edge cases, performance and stress files; about 1.5 minutes) checks every function in the
packages, the prefix filter against brute force on 200 seeded corpora, LSH pairs against exact pairs on 100 more,
SimHash Hamming distances against a bit-by-bit reference, the Bloom false-positive rate, configuration errors,
degenerate and adversarial inputs, and runtime, memory and stress limits. Doctests:
`pytest --doctest-modules src`.

## Reproducing everything

```bash
bash tools/reproduce.sh
```

It creates or checks the virtual environment, installs the requirements, runs `pytest -v`, runs the experiments in
quick mode (or the full E1-E8 run with `--full`, about 22 minutes more), runs `main.py report`, executes the
notebook, and rebuilds the final report PDF and the slides. Quick mode took 1 minute 45 seconds on the recorded machine.

## Report and slides

- [`docs/final_report.pdf`](docs/final_report.pdf): the final technical report, built from
  `docs/final_report.src.md` by `python tools/build_final_report_pdf.py`, which fills every number from
  `tools/report_facts.py`, numbers the figures and tables, generates the reference list from `docs/references.bib`
  and fails unless the PDF has 20 to 30 pages.
- [`slides/final_presentation.pptx`](slides/final_presentation.pptx) and
  [`slides/speaker_script.md`](slides/speaker_script.md): the 15-slide final presentation and its script, built by
  `python slides/build_final_slides.py`. No PDF export was made, because LibreOffice is not installed and Keynote
  cannot run headless.
- Earlier deliverables, unchanged: `docs/proposal.pdf` (Week 14), `docs/final_report_draft.pdf` and
  `slides/draft_presentation.pptx` (Week 15).

## AI use

I used Anthropic's Claude. Claude (Cowork) helped me choose the project topic and wrote the build specification for
each week. Claude Code wrote the code, the tests, the experiments, the notebook, the report, the slides and the
speaker script from those specifications, and checked the references against the publishers' records. I reviewed
the work. Every measured number comes from running the experiments on my machine. The repository's full disclosure
is in [`../docs/AI_USE.md`](../docs/AI_USE.md).
