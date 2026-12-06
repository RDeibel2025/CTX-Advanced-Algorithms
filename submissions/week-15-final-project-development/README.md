# Week 15 - Final Project Development

The Week 15 submission for Blackboard.

| File | What it is |
|---|---|
| `Deibel_CSC5300_Week15_Final_Report_Draft.pdf` | The final report draft (12 pages), with the project-folder URL as literal text on page 1 and every figure embedded. It is a copy of `FinalProject/docs/final_report_draft.pdf`. |
| `Deibel_CSC5300_Week15_Draft_Presentation.pptx` | The 12-slide draft presentation. It is a copy of `FinalProject/slides/draft_presentation.pptx`. |

No ZIP. The deliverables are in the public repository at
<https://github.com/RDeibel2025/CTX-Advanced-Algorithms>, in the
[`FinalProject/`](https://github.com/RDeibel2025/CTX-Advanced-Algorithms/tree/main/FinalProject) folder:

- the report draft (`docs/final_report_draft.md` and `.pdf`) and its references (`docs/references.bib`);
- the code (`src/algorithms`, `src/data_structures`, `src/utils`, `src/main.py`) with its tests (`tests/`);
- the configuration (`configs/default.yaml`);
- the experiment results (`results/raw`, `results/processed`, `results/summary.md`);
- the charts and tables (`analysis/charts`, `analysis/tables`) and the executed notebook (`analysis/experiments.ipynb`).

Regenerate the PDF from `FinalProject/` (this also refreshes the copy here) with:

```bash
python tools/build_report_draft_pdf.py
```

The draft slide deck is `Deibel_CSC5300_Week15_Draft_Presentation.pptx` (12 slides, 16:9, speaker notes on every
slide), a copy of `FinalProject/slides/draft_presentation.pptx`. Rebuild it (this also refreshes the copy here) with:

```bash
python slides/build_slides.py
```

No PDF export of the slides was made: LibreOffice is not installed, and Keynote cannot run headless.
