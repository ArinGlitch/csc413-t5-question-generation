# Final report workspace

The finished report is [`final_report.pdf`](final_report.pdf): 8 pages of main content in the
NeurIPS 2026 template, with references on page 9, as the course requires. The outline below was
the plan it was written from.

1. Abstract and introduction: research question and motivation (~1.5 pages).
2. Background and related work (at most ~1 page); incorporate TA feedback.
3. Data (~1–1.5 pages): SQuAD source, cleaning, article-level splits, summary statistics.
4. Model (~1 page): architecture figure, parameter count and both prompt formats.
5. Results and discussion (~2–3 pages): baseline justification, BLEU/ROUGE-L/METEOR,
   hyperparameter search, training curves, actual success/failure cases, error analysis.
6. Limitations and ethics (~0.5 page): ambiguity, answerability, factual errors and dataset bias.
7. Conclusion (at most ~0.5 page); references afterward.

Do not describe planned runs as completed experiments. Copy real parameter counts from
`provenance.json`; populate `results.csv` only from evaluation outputs. Record contributions.

## Submission checklist

- [x] Verify the public repository link is accessible (the repository is public).
- [x] Apply proposal feedback throughout the paper.
- [x] Train both modes and compare using the same held-out test split.
- [x] Add real data statistics, curves, tuning details and successful/unsuccessful examples.
- [x] Complete exactly 8 main pages in the official NeurIPS template.
- [ ] Submit the repository link (`github.txt`) on Crowdmark by December 8, 2026.

## Building the report

`main.tex` is the full paper. It inputs each file in `sections/` (a missing section shows as a
red TODO placeholder, so the document always compiles), the tables in `tables/`, the figures in
`../figures/`, and `references.bib`. LaTeX is not needed locally:

1. `python scripts/bundle_report.py` writes `reports/report_bundle.zip` (main file, sections,
   tables, figures, bibliography and `neurips_2026.sty` in the layout `main.tex` expects).
2. On Overleaf, choose New project → Upload project, upload the zip, and compile `main.tex`
   with pdfLaTeX + BibTeX. With a local LaTeX install, run
   `pdflatex main && bibtex main && pdflatex main && pdflatex main` in `reports/`.
3. Search the PDF for "TODO" before submitting; every `\todo{}` must be gone.

Section owners and status are in [`submission_checklist.md`](submission_checklist.md).
Add new citations to `references.bib` (one shared file for all sections).

## Generated tables and figures

`python -m qg.evaluation.results` reads the files listed in `results_sources.json` and writes
`tables/` (results, tuning, question types and human-evaluation tables, in LaTeX and Markdown,
plus `tables/sources.json` with the SHA-256 of every input); `--csv reports/results.csv` also
rewrites the CSV. `python -m qg.evaluation.report_figures` draws `figures/loss_curves.pdf` from
the final runs' `log_history.json`. Rerun them instead of editing the outputs by hand.

See [`submission_checklist.md`](submission_checklist.md) for the course README requirements,
the section status, the runbook once the final runs are chosen, and where each kind of claim
must come from.
