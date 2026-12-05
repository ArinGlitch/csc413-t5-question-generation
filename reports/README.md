# Final report workspace

Use the official NeurIPS LaTeX template for the final submission. The supplied course
handout requires exactly **8 pages of main content**, with additional pages only for references.
This outline is a planning scaffold, not a finished paper or a bundled NeurIPS template.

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

- [ ] Verify the public repository link is accessible; if changed to private, email instructors by December 1, 2026.
- [ ] Apply proposal feedback throughout the paper.
- [ ] Train both modes and compare using the same held-out test split.
- [ ] Add real data statistics, curves, tuning details and successful/unsuccessful examples.
- [ ] Complete exactly 8 main pages in the official NeurIPS template.
- [ ] Submit report and root `github.txt` by December 8, 2026.

## Building the report

`main.tex` is the full paper. It inputs each file in `sections/` (a missing section shows as a
red TODO placeholder, so the document always compiles), the tables in `tables/`, the figures in
`../figures/`, and `references.bib`. LaTeX is not needed locally:

1. `python scripts/bundle_report.py` writes `reports/report_bundle.zip` (main file, sections,
   tables, figures and bibliography in the layout `main.tex` expects).
2. On Overleaf, start from the official NeurIPS 2026 template, upload the zip's contents, keep
   the template's `neurips_2026.sty`, and compile `main.tex` with pdfLaTeX + BibTeX.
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
