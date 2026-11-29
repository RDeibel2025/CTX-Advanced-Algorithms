# Final Project: Near-Duplicate Document Detection

**Finding Near-Duplicate Documents Without Comparing Every Pair: MinHash Signatures, LSH Banding and Exact Verification**

Robert Deibel · CSC 5300 Advanced Algorithms · Dr. Moody Amakobe · Concordia University Texas · Fall 2026

Capstone launch (Week 14): the proposal, a working prototype, the experimental plan and the first measurements.

## What the project is

Given a corpus of documents, the project reports every pair whose word-shingle Jaccard similarity is at least a
threshold t (default 0.7) and groups the pairs into duplicate clusters, without comparing all n(n-1)/2 pairs. Each
document becomes a set of hashed 5-word shingles; a MinHash signature of 128 values compresses the set; LSH banding
(b bands of r rows) puts signatures into buckets; only pairs that share a bucket are checked by exact Jaccard
similarity; and union-find groups the verified pairs into clusters. A brute-force all-pairs baseline is the ground
truth for recall.

The organizing idea: a cheap stage decides where an exact stage spends its time. MinHash and LSH may propose pairs
that are not duplicates, because exact verification removes them, but they should rarely miss a real one, and the
banding parameters (b, r) set that miss rate. The experiments measure verification work (candidates) against recall.

The prototype is self-contained: it imports nothing from the course's top-level `src/`. It extends the Week 7 MinHash
module (`src/randomized/minhash_similarity.py`) from one pair to a whole corpus and was written fresh for the project.

## Install

From the repository root, with the course virtualenv (Python 3.12):

```bash
python3.12 -m venv algorithms_course   # once, if it does not exist yet (see the root README Setup)
```

```bash
source algorithms_course/bin/activate
```

```bash
pip install -r FinalProject/requirements.txt
```

Only NumPy, pandas, matplotlib and pytest are used by the code, plus nbformat, nbclient, nbconvert and ipykernel to
execute the notebook, and Markdown with headless Google Chrome to rebuild the proposal PDF (through the
repository's `tools/md_to_pdf.py`). Everything else is the Python standard library (`hashlib`, `logging`,
`tracemalloc`).

## Run

All commands run from `FinalProject/` with `PYTHONPATH=src`:

```bash
cd FinalProject
```

```bash
PYTHONPATH=src python -m neardup.cli generate --out data/synthetic_corpus.tsv --n-base 400 --seed 42
```

```bash
PYTHONPATH=src python -m neardup.cli run --corpus data/synthetic_corpus.tsv --bands 32 --rows 4 --threshold 0.7
```

```bash
PYTHONPATH=src python -m neardup.cli bench --out results/early_benchmark.csv
```

- `generate` writes a seeded synthetic corpus (the committed `data/synthetic_corpus.tsv`, 581 documents).
- `run` prints the document count, candidate pairs, verified pairs, clusters and time, then the first 5 clusters.
  Add `--memory` for the `tracemalloc` peak. Each pipeline stage logs one INFO line.
- `bench` writes `results/early_benchmark.csv`, `results/s_curve.csv`, `results/memory_per_document.csv` and the three
  figures in about a minute.

## Test

```bash
cd FinalProject && pytest -q
```

`tests/conftest.py` puts `src` on the path, so no `PYTHONPATH` is needed for the tests. The suite runs in a few
seconds. It checks the spec anchors (shingle counts, s-curve values to 6 decimals, the union-find example), the
vectorized MinHash against a pure-Python big-integer reference, hashing determinism across processes, that pipeline
pairs are a subset of brute force with identical J (precision 1.0) and recall at least 0.9, and that the CLI runs.

## Notebook

`analysis/experiments.ipynb` is the experimental plan: questions, datasets, metrics, hardware assumptions, the
benchmark protocol, the early results with the three figures, the planned experiments E1-E6 and threats to validity.
It is committed with its outputs. To re-run it from `FinalProject/`:

```bash
jupyter nbconvert --to notebook --execute --inplace analysis/experiments.ipynb
```

## Proposal

- [`docs/proposal.pdf`](docs/proposal.pdf): the 11-page proposal (the main deliverable), with the architecture diagram
  and the early-result figures embedded.
- [`docs/proposal.md`](docs/proposal.md): its source. Rebuild the PDF with `python tools/build_proposal_pdf.py`, which
  also redraws the diagram and fails unless the PDF has 8 to 12 pages.
- [`docs/references.bib`](docs/references.bib): the 13 verified references, the same as the proposal's list.
- `python tools/proposal_facts.py` prints every number the proposal quotes, from the result CSVs.

## Folder tree

```
FinalProject/
├── src/neardup/             the prototype package
│   ├── ingest.py            load the TSV corpus, normalize text
│   ├── shingling.py         word k-shingles hashed to 64-bit ints (blake2b)
│   ├── minhash.py           MinHasher: vectorized signatures, Jaccard estimate
│   ├── lsh.py               LSHIndex: banding, buckets, candidate pairs, s-curve
│   ├── verify.py            exact Jaccard, brute-force all-pairs baseline
│   ├── clusters.py          UnionFind -> duplicate groups
│   ├── pipeline.py          NearDupPipeline: shingle -> sign -> index -> verify -> cluster
│   ├── synthetic.py         seeded corpus generator with planted near-duplicates
│   ├── metrics.py           precision, recall, F1, reduction ratio
│   ├── logging_setup.py     get_logger
│   ├── bench.py, figures.py the early benchmark and its figures
│   └── cli.py               python -m neardup.cli generate | run | bench
├── data/
│   ├── synthetic_corpus.tsv synthetic sample corpus (seed 42, under 1 MB)
│   └── README.md            how it was generated; the planned real datasets
├── docs/
│   ├── proposal.pdf         the proposal (8-12 pages)
│   ├── proposal.md          its source
│   ├── references.bib       BibTeX references
│   ├── architecture.png     the architecture diagram
│   └── make_architecture_diagram.py
├── analysis/
│   └── experiments.ipynb    the experimental plan, with early results
├── tests/                   pytest suite (conftest.py puts src on the path)
├── results/                 early_benchmark.csv, s_curve.csv, memory_per_document.csv and 3 PNGs
├── tools/                   build_proposal_pdf.py, proposal_facts.py
├── requirements.txt
├── pytest.ini
└── README.md
```

## Use of AI

I used Anthropic's Claude in two ways. Claude (Cowork) helped me choose the project topic and wrote the build
specification for this week's work. Claude Code wrote the prototype code, the tests, the notebook and the draft text
of the proposal and these documents from that specification, and checked the references against the publishers'
records. I reviewed the work. Every benchmark number comes from running the benchmark on my machine. The repository's
full disclosure is in [`../docs/AI_USE.md`](../docs/AI_USE.md).
