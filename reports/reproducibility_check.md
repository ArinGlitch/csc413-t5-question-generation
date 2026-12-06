# Reproducibility check (Andy, 2026-12-02)

Everything below was rerun on a CPU-only machine (2 cores, iGPU) from a fresh clone at
commit e9d0e79, with Python 3.13, torch 2.15.0 (CPU) and transformers 4.57.6.

| Check | How | Result |
| --- | --- | --- |
| Data splits | `python -m qg.data.preprocess` from the official SQuAD v1.1 JSON | train / validation / test SHA-256 all match `reports/data_stats.json` |
| Saved metrics | `qg.evaluation.evaluate` on the archived prediction files | BLEU identical; ROUGE-L and METEOR differ only at about 1e-15 (float rounding) |
| Predictions | `qg.models.generate` with the released checkpoints, 4 beams, CPU | 10,535 / 10,535 identical for both models |
| Scores from new predictions | `qg.evaluation.evaluate` | agnostic 7.60 / 0.260 / 0.261, aware 21.53 / 0.474 / 0.480 (BLEU / ROUGE-L / METEOR), same as `reports/results.csv` |
| Learning-rate pick | min validation loss in `validation_results.csv`, checked against each trial's `log_history.json` | 3e-4 has the lowest validation loss for both modes; CSV values match the raw logs |
| Parameter count | `provenance.json` for both runs | 60,506,624 trainable parameters each |

Not rerun: training itself (needs a GPU; the checkpoints were taken as given), and Urja's
qualitative scores.
Note: CPU generation took about 40 minutes per model on 2 cores.
