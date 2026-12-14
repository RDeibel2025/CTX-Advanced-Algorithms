# Week 16 - Final Project: Capstone Completion

The Week 16 submission for Blackboard. Rob uploads it manually; nothing here was submitted automatically.

## What to upload

| Item | Where it is |
|---|---|
| Final technical report (PDF) | `Deibel_CSC5300_Final_Report.pdf` in this folder, a copy of `FinalProject/docs/final_report.pdf` |
| Final slide deck | `Deibel_CSC5300_Final_Presentation.pptx` in this folder, a copy of `FinalProject/slides/final_presentation.pptx` |
| Recorded presentation (10-15 minutes, MP4) | recorded by Rob from the deck, reading the speaker notes; not in the repository |
| Signed academic integrity statement | prepared and signed by Rob; not in the repository |

`speaker_script.md` in this folder is the recording script (the same text as the speaker notes), with word counts and
estimated times per slide.

No PDF export of the slides was made: LibreOffice is not installed and Keynote cannot run headless.

## Text box

Repository: https://github.com/RDeibel2025/CTX-Advanced-Algorithms

Final project folder: https://github.com/RDeibel2025/CTX-Advanced-Algorithms/tree/main/FinalProject

The large dataset (20 Newsgroups, about 15 MB) is not committed; the code downloads it with scikit-learn into
`FinalProject/data/cache/` (see `FinalProject/data/README.md`). Leave the Global Reference Database box unchecked.

## Rebuilding these files

From `FinalProject/`:

```bash
python tools/build_final_report_pdf.py
```

```bash
python slides/build_final_slides.py
```

Both refresh the copies in this folder.
