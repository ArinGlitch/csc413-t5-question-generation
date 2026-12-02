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

## Drafted sections

- `sections/data.tex`: Data section; numbers come from `data_stats.json`.
- `sections/abstract.tex`: Abstract; the data facts are final, and the result sentences are
  marked `\todo{}` until real results exist.
- `sections/results.tex`, `discussion.tex`, `limitations.tex`, `ethics.tex`, `conclusion.tex`:
  skeletons with headings, figure/table slots and the evidence for each point; the prose is
  marked `\todo{}`.

## Generated tables

`python -m qg.evaluation.results` reads the files listed in `results_sources.json` (start from
`results_sources.template.json`) and writes `results.csv` and `tables/` (results, tuning,
question types and human-evaluation tables, in LaTeX and Markdown, plus `tables/sources.json`
with the SHA-256 of every input). Rerun it instead of editing the tables by hand.

See [`submission_checklist.md`](submission_checklist.md) for the course README requirements,
the section status, the runbook once the final runs are chosen, and where each kind of claim
must come from.
