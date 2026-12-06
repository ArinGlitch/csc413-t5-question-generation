# Submission checklist and evidence map

Status as of **2026-12-06**. The final report and `github.txt` are due **2026-12-08**. Update the
status column as items are finished. "Waiting on" names the artifact an item depends on,
not a person to blame.

## 1. Course README requirements

| # | Required in README | README section | Status | Waiting on |
| --- | --- | --- | --- | --- |
| 1 | Project introduction and the deep learning model | top, Architecture and parameters | Done | – |
| 2 | Architecture diagram of the forward pass | Architecture and parameters (Mermaid) | Done; paper figure in progress | Model section |
| 3 | Parameter count and where parameters come from | Architecture and parameters | Done (60,506,624 per model) | – |
| 4 | One successful and one unsuccessful actual test example | Evaluation and results; `reports/qualitative_examples.md` | Done (from the scored sample) | – |
| 5 | Data source | Data and experimental design | Done | – |
| 6 | Summary statistics | Data and experimental design | Done (`reports/data_stats.json`) | – |
| 7 | Transformations / augmentation | Data and experimental design | Done (cleaning; no augmentation) | – |
| 8 | Train/validation/test split method | Data and experimental design | Done (article-level, leakage checked) | – |
| 9 | Training curve of the final model | Training and tuning | Done (per-run figures; combined `figures/loss_curves.pdf`) | – |
| 10 | Hyperparameter-tuning method | Training and tuning | Done (learning rate 1e-4 / 3e-4 / 5e-4, validation only) | – |
| 11 | Quantitative measures | Evaluation and results | Done (metric definitions) | – |
| 12 | Quantitative and qualitative results | Evaluation and results | Done (human evaluation of 50 examples) | – |
| 13 | Justification of reasonable performance | Evaluation and results ("Is the performance reasonable?") | Done | – |n and results; report Discussion | Done (report Discussion; README summary) | – |
| 14 | Ethical issues and limitations | Ethics and limitations | Done | – |
| 15 | Authors and actual work division | Team and structure | Done (team to confirm) | – |

Repository: preprocessing and training code (done, including the Windows trainer settings),
weights in a GitHub Release (done), no dataset files committed, `github.txt` (done).

Verified by Urja on 2026-12-03: all six test scores recompute exactly from the committed
predictions; the learning-rate selection matches the raw logs of all six runs (identical
settings apart from the learning rate); split hashes and parameter counts match; Andy's
analysis (`qg.evaluation.analysis`, PR #5) reproduces his JSON with no differences. Andy
separately regenerated all 10,535 predictions per model from the released checkpoints
(`reports/reproducibility_check.md`, PR #5).

## 2. Report sections (NeurIPS 2026 template, exactly 8 main pages)

`reports/main.tex` assembles everything; `python scripts/bundle_report.py` zips it for
Overleaf. A section file that does not exist yet compiles as a red placeholder.

| Section | Marks | File | Owner | Status |
| --- | ---: | --- | --- | --- |
| Abstract | 4 | `sections/abstract.tex` | team | Shortened 2026-12-06 |
| Introduction | 4 | `sections/introduction.tex` | team | Shortened 2026-12-06 |
| Background and related work | 4 | `sections/related_work.tex` | team | Shortened 2026-12-06 |
| Data | 4 | `sections/data.tex` | John | Trimmed by John 2026-12-04; wording fixes 2026-12-06 |
| Model architecture + figure | 4 + 2 | `sections/model.tex`, `figures/model_architecture.pdf` | Aaryan | Taken from Aaryan's compiled draft; replace with his source if he pushes it |
| Results: training, human evaluation, examples | 4 | `sections/results.tex` | Urja | Done |
| Results: quantitative | (above) | `sections/results_quantitative.tex` | Andy | Done (PR #5 merged into this branch) |
| Discussion | 4 | `sections/discussion.tex` | team | Shortened 2026-12-06 |
| Limitations | 2 | `sections/limitations.tex` | Urja | Done |
| Ethical considerations | 2 | `sections/ethics.tex` | Urja | Done |
| Conclusion | 2 | `sections/conclusion.tex` | team | Shortened 2026-12-06 |

**Length:** Aaryan's compile on 2026-12-05 was about 9.8 main pages. After the 2026-12-06 cuts the
estimate is about 7.5 to 7.8 pages; it has not been compiled yet. The course asks for exactly 8. If
the compiled PDF is short, uncomment the word-length figure at the end of `sections/data.tex`;
if it is long, shorten the Discussion first.

Proposal feedback (the only deduction, 0.5): figure text must be about the same size as
the body text. Data figures and `figures/loss_curves.pdf` are drawn 5.5 in wide with 9 pt
text; include them at `\linewidth`. The architecture figure still needs the same treatment.

## 3. Runbook once the final runs are chosen

1. **Final runs.** Done: `reports/results_sources.json` points at the selected 3e-4 runs and
   lists all six learning-rate runs.
2. **Blinded sheet.** Done (2026-12-03): `outputs/qualitative/scoring_sheet.csv` was built from
   the final prediction files, which passed every check.
3. **Blind scoring.** Done (2026-12-03; see the protocol's scoring record): score `outputs/qualitative/scoring_sheet.csv`, then
   `python -m qg.evaluation.qualitative unblind` and `... summarize`. Commit
   `reports/qualitative/summary.json` and the unblinded scores.
4. **Tables.** Done: add `"qualitative_summary": "reports/qualitative/summary.json"` to the
   manifest, then `python -m qg.evaluation.results`. This writes `reports/results.csv` and
   `reports/tables/*.tex|md`, and refuses if the runs are not comparable or the final runs
   are not the validation winners.
5. **Figure.** Done: `figures/loss_curves.pdf|png` from the final runs' logs.
6. **README examples.** Done: pick one success and one failure from the scored sample and write
   them in `reports/qualitative_examples.md` with their recorded scores and tags.
7. **Write.** Drafted: Results, Discussion, Limitations, Ethics and Conclusion from the generated
   tables; then fill the abstract TODOs.

## 4. Evidence map: where each kind of claim must come from

| Claim | Source |
| --- | --- |
| Data counts and statistics | `reports/data_stats.json` |
| Parameter count | final run `provenance.json` |
| Training settings | final run `run_config.json` and the committed `train.py` |
| Tuning | `reports/tables/tuning.tex` (from each candidate's `validation_metrics.json`) |
| Training behaviour | final run `log_history.json` → `figures/loss_curves.pdf` |
| BLEU / ROUGE-L / METEOR | `reports/tables/results.tex` (from each run's test metrics JSON) |
| Question types, distinct questions | `reports/tables/question_types.tex` |
| Human ratings, preferences, failure tags | `reports/qualitative/summary.json` → `reports/tables/qualitative.tex` |
| Example success / failure | a test ID from `reports/qualitative/sample_manifest.json` with its scored record |
| Work division | Git history and the team's record of actual contributions |

Do not write "improved" without naming the metric, "significantly" without a test, or any
planned run as completed.

## 5. Final checks before submitting

- [ ] Exactly 8 main pages in the NeurIPS 2026 template; references may go beyond.
- [ ] All figure text about body size at actual print size.
- [ ] Every number in the report appears in a generated file listed above.
- [ ] No dummy/pilot data anywhere in results, README, figures or report.
- [ ] README covers every item in section 1.
- [ ] Repository can be understood and run from a fresh clone; weights link works.
- [ ] `github.txt` contains the accessible repository URL.
- [ ] Actual contribution statement agreed by all four members.
