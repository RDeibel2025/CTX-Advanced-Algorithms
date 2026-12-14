#!/usr/bin/env bash
# Reproduce the final project from a fresh clone: tests, experiments, charts, notebook, report and slides.
#
# Usage, from anywhere:
#   bash FinalProject/tools/reproduce.sh          # quick experiments (about 2 minutes in total)
#   bash FinalProject/tools/reproduce.sh --full   # the full E1-E8 run (about 22 minutes more)
#
# Steps and expected times on the recorded machine (12-core arm64 Mac, Python 3.12):
#   1. create or check the venv algorithms_course and install requirements   (first time: a few minutes)
#   2. pytest -v                                                              (about 1.5 minutes)
#   3. experiments: --quick writes results/quick/ (seconds); --full rewrites results/raw and
#      results/processed (E1-E6 about 19 minutes, E7 and E8 about 3 minutes; downloads 20 Newsgroups,
#      about 15 MB, into the git-ignored data/cache/ on first use)
#   4. main.py report: charts, results/plots (PNG and PDF), tables, JSON, results/summary.md (about 10 s)
#   5. the notebook, executed in place (a few seconds)
#   6. the final report PDF (about 20 s, needs Google Chrome) and the final slides (a few seconds)
#
# Author: Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(dirname "$HERE")"
REPO="$(dirname "$PROJECT")"
VENV="$REPO/algorithms_course"
FULL=0
if [[ "${1:-}" == "--full" ]]; then
  FULL=1
fi

step() { printf '\n==== %s ====\n' "$1"; }

step "1. virtual environment"
if [[ ! -x "$VENV/bin/python" ]]; then
  python3.12 -m venv "$VENV"
fi
PY="$VENV/bin/python"
"$PY" --version
"$PY" -m pip install --quiet -r "$PROJECT/requirements.txt"

cd "$PROJECT"

step "2. tests (pytest -v)"
"$PY" -m pytest -v

step "3. experiments"
if [[ "$FULL" == 1 ]]; then
  "$PY" src/main.py experiments --config configs/default.yaml
else
  "$PY" src/main.py experiments --config configs/default.yaml --quick
  echo "quick results are in results/quick/; the committed full results in results/ are unchanged"
fi

step "4. charts, plots, tables and summary"
"$PY" src/main.py report --config configs/default.yaml

step "5. notebook"
"$PY" tools/build_notebook.py
"$VENV/bin/jupyter" nbconvert --to notebook --execute --inplace analysis/experiments.ipynb

step "6. final report and slides"
"$PY" tools/build_final_report_pdf.py
"$PY" slides/build_final_slides.py

step "done"
echo "report: docs/final_report.pdf; slides: slides/final_presentation.pptx; results: results/"
