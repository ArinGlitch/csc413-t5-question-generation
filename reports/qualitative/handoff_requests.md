# Handoff requests for the qualitative evaluation

The qualitative workflow (see `protocol.md`) is ready and the 50-example test sample is
frozen. The Windows prediction files, generation metadata, run records, and test metrics
are now archived under `reports/windows_4090_answer_agnostic_records/` and
`reports/windows_4090_answer_aware_records/`. Use the scoring command in the
[project README](../../README.md#evaluation-and-results) with those predictions.
The original handoff requirements are recorded below.

## From Aaryan (training)

For **both** modes, either the complete run directories or, if the checkpoints are too large
to share, the prediction files:

1. Preferred: `checkpoints/answer_agnostic/` and `checkpoints/answer_aware/`, each with
   `best/`, `run_config.json`, `provenance.json`, `train_metrics.json`,
   `validation_metrics.json` and `log_history.json`.
2. Otherwise: `outputs/answer_agnostic.jsonl` and `outputs/answer_aware.jsonl` from
   `python -m qg.models.generate` over the **full** `data/processed/test.jsonl`, each with its
   `.meta.json`, plus each run's `run_config.json` and `provenance.json`.

Both prediction files must use the same decoding settings (the default four beams, no
sampling). `prepare` checks this from the `.meta.json` files and stops if they differ.

Please also note, for the report and README:

- the commit hash each run was trained from, and any local changes to the scripts;
- the final config of each run and the data split hashes recorded in `provenance.json`;
- hardware and runtime;
- any tuning runs tried and the validation criterion used to choose between them;
- confirmation that the test split was not used for tuning or checkpoint selection;
- any interrupted, resumed or restarted runs.

## From Andy (metrics)

- `outputs/answer_agnostic_metrics.json` and `outputs/answer_aware_metrics.json` from
  `python -m qg.evaluation.evaluate` on the same two prediction files used for the
  qualitative review (so both analyses describe the same outputs);
- the SacreBLEU signature recorded in those files;
- which script or notebook produces the results table and any figures, so every number in
  the report can be traced to a generated file;
- any extra baseline or decoding comparisons, with their settings.

## Checks before comparing the two models

- [ ] Same cleaned splits (test SHA-256 `775fc9e3...d56e`, as in `reports/data_stats.json`).
- [ ] Both prediction files cover all 10,535 test IDs exactly once.
- [ ] Same maximum input/target lengths (512/64) and the same decoding settings.
- [ ] Comparable tuning effort for both modes, with selection on validation loss only.
- [ ] Two independent fine-tuning runs, both starting from `google-t5/t5-small`.
