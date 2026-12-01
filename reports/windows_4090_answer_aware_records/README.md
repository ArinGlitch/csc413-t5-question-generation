# Windows answer-aware T5 run

T5-small was fine-tuned on the Windows RTX 4090 Laptop GPU with the answer included in each input. The model reloaded on CPU with zero missing weights.

## Training setup

The PowerShell launch command, cross-checked against the recorded training arguments, was

```powershell
.\.venv\Scripts\python.exe -m qg.models.train --config configs/answer_aware_windows.json
```

Base Git commit **e9a1d5e7fb79e54bb4552f8d4641a1aacef2d9b6** was verified against local Git history at the run time. The [local trainer patch](training/trainer-local.patch) and [Windows config](training/configs/answer_aware_windows.json) record the working files.

The saved arguments record BF16 mixed precision, TF32 enabled, FP16 disabled, pinned memory, length grouping, and fused AdamW. The run used seed 42, batch size 8, accumulation 2, an initial learning rate of 0.0003 with linear decay, and three epochs.

## Training records

- [Run config](training/run_config.json), [provenance](training/provenance.json), [training metrics](training/train_metrics.json), [final validation metrics](training/validation_metrics.json), and [full log history](training/log_history.json).
- [Final numbered trainer state](training/checkpoint-14823/trainer_state.json). The selected model was step 14,823, at validation loss 1.530825.
- Training took 2062.00 seconds and used 60,506,624 trainable parameters.
- [Loss curve (PDF)](figures/windows_4090_answer_aware_loss.pdf) and [PNG](figures/windows_4090_answer_aware_loss.png).
- [Machine-readable run evidence](training/windows_4090_answer_aware_evidence.json), including package versions and data hashes.

| Epoch | Optimizer step | Validation loss |
| ---: | ---: | ---: |
| 1 | 4,941 | 1.569238 |
| 2 | 9,882 | 1.540381 |
| 3 | 14,823 | 1.530825 |

The separate evaluation after reloading the selected checkpoint returned 1.530951.

## Test results

Both models used the same 10,535 test examples, batch size 8, four beams, deterministic decoding, and the same evaluation versions.

| Windows model | BLEU-4 (0-100) | ROUGE-L F1 (0-1) | METEOR (0-1) |
| --- | ---: | ---: | ---: |
| Answer-agnostic | 7.6026 | 0.260340 | 0.260781 |
| Answer-aware | 21.5274 | 0.473881 | 0.480196 |

- [Original predictions](test/windows_4090_answer_aware_test.jsonl) and [generation metadata](test/windows_4090_answer_aware_test.jsonl.meta.json).
- [Evaluator output](test/windows_4090_answer_aware_test_metrics.json) and [two verified qualitative examples](test/examples.md).

This is the answer-aware comparison run. No hyperparameter trials are included in this run record.
