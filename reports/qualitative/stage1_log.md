# Qualitative evaluation: setup log

Record of the checks done before any model predictions were available.

## 2026-12-01: environment, tests and data

| Item | Value |
| --- | --- |
| Base commit | `bfd7ad4` (main, "Article-level splits, leakage checks, truncation audit...") |
| Platform | Linux x86_64, CPU only |
| Python | 3.11.18 |
| Key packages | torch 2.15.0+cpu, transformers 4.57.6, datasets 3.6.0, nltk 3.10.4, sacrebleu 2.6.0 |
| Existing tests (`tests/test_pipeline.py`) | 12 run, all passed on `bfd7ad4` before any change |
| Tests after this branch | 26 run (12 existing + 14 in `tests/test_qualitative.py`), all passed |

Processed data was rebuilt locally with `python -m qg.data.preprocess`. Every split matched
the committed `reports/data_stats.json` exactly:

| Split | Examples | Articles | Passages | SHA-256 matches `data_stats.json` |
| --- | ---: | ---: | ---: | --- |
| Train | 79,052 | 398 | 16,999 | yes |
| Validation | 8,372 | 44 | 1,892 | yes |
| Test | 10,535 | 48 | 2,067 | yes |

Dropped rows: 175 train duplicates and 35 test duplicates. Leakage check passed.

## 2026-12-01: sample frozen

`python -m qg.evaluation.qualitative sample` wrote `sample_manifest.json`: 50 test IDs, seed
42, one example per passage, covering 29 of the 48 test articles. No model predictions existed
on `main` or had been viewed when the sample was drawn.

## 2026-12-01: workflow rehearsal (mechanics only)

The full sample, prepare, unblind and summarize sequence was run on 8 validation rows with
dummy questions (see protocol section 7), all inside the Git-ignored `outputs/` folder. Scores
in that rehearsal were filled in by a script purely to exercise the code; they are not human
judgments and are not kept. The rehearsal confirmed that:

- a blank or partly filled sheet is rejected with a list of the missing fields;
- dummy prediction files are refused for the real test sample;
- prediction files with duplicate, missing or unknown IDs, a wrong `mode`, or a changed
  reference are refused;
- the scoring sheet and reading view do not reveal which model wrote which question.

## 2026-12-02: re-checked on macOS

On macOS (Apple silicon, Python 3.12.14, torch 2.15.0, transformers 4.57.6) all 26 tests
passed, the three processed splits again matched the SHA-256 values in
`reports/data_stats.json`, and re-running `sample` with the default seed reproduced exactly the
50 IDs in `sample_manifest.json`.

## To do

- [x] Human rubric pilot on the validation pilot sheet (2026-12-02, Urja); rubric
      clarifications recorded as protocol version 1.1, protocol marked frozen.
- [ ] Optional: a second teammate scores the same pilot sheet independently (not done).
- [ ] Receive both final prediction files (see `handoff_requests.md`), then run the real
      evaluation as in protocol section 8.
