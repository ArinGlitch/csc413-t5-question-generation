# Windows answer-aware baseline

The original Windows experiment ran one completed baseline per mode. Neither baseline was restarted or interrupted. Both used the RTX 4090 Laptop GPU.

The later learning-rate search is separate from this baseline record.

## Training setup

The original PowerShell command was

```powershell
.\.venv\Scripts\python.exe -m qg.models.train --config configs/answer_aware_windows.json
```

The base Git commit was **e9a1d5e7fb79e54bb4552f8d4641a1aacef2d9b6**, recovered from the local branch history at training time. The other baseline used **bfd7ad4f1a448359fb1ec3e38ad1eb64e34e32da**. The two commits have identical source files under src/, and both runs used the same local trainer changes.

The [historical trainer patch](training/trainer-local.patch) and [historical config](training/configs/answer_aware_windows.json) preserve the working files used in this run. The [runnable Windows config](../../configs/answer_aware_windows.json) now enables the GPU settings directly.

The saved arguments show BF16 mixed precision, TF32 enabled, FP16 disabled, pinned memory, length grouping, and fused AdamW. The run used learning rate 0.0003 with linear decay, batch size 8, gradient accumulation 2, weight decay 0.01, three epochs, and seed 42. These baseline settings were fixed for the comparison.

The [Windows dependency freeze](training/environment-lock.txt) was captured afterward from the same virtual environment. Its four recorded training package versions match the original provenance.

## Split hashes

The original Windows JSONL files used CRLF line endings. Converting them to LF reproduces all three hashes in [data_stats.json](../data_stats.json) exactly. The row content is identical. Future preprocessing writes LF on every platform.

| Split | Original Windows SHA-256 (CRLF) | Canonical SHA-256 (LF) |
| --- | --- | --- |
| train | 60f2072860edf6474910269aa589a6b0cfa7ff560cf0286893988db9c897a25d | 88fa59a9b424548f4ead4e7b93d06491af645000d71533042bb5fe9f63ac6950 |
| validation | 4afec0f99651b9a843501e7012b662261f9fe62042534c4f85a20a57338961c2 | 846c7f7f00f820e673ca6fa5bdc8f99333aaa66b60b92480346492e19bbd3f6e |
| test | f193dda1bea0afeef32144ad53104a2c3b9a8870c6a0832e2081a07d7a24f5c0 | 775fc9e3326cb50ce59e97503a1ad745f59a47aa124bed54d43cffbad056d56e |

## Training records

- [Run config](training/run_config.json), [original provenance](training/provenance.json), [training metrics](training/train_metrics.json), [final validation metrics](training/validation_metrics.json), and [full loss history](training/log_history.json).
- [Last numbered trainer state](training/checkpoint-14823/trainer_state.json) retains the checkpoint selection and other trainer fields. Its duplicate history is stored once in the full loss history.
- The model has 60,506,624 parameters. Training took 2062.00 seconds and recorded overall training loss 1.680565.
- [Loss curve (PDF)](figures/windows_4090_answer_aware_loss.pdf), [loss curve (PNG)](figures/windows_4090_answer_aware_loss.png), and [machine-readable run evidence](training/windows_4090_answer_aware_evidence.json).

| Epoch | Optimizer step | Validation loss |
| ---: | ---: | ---: |
| 1 | 4,941 | 1.569238 |
| 2 | 9,882 | 1.540381 |
| 3 | 14,823 | 1.530825 |

Checkpoint selection used the epoch-end loss of **1.530825**. A separate validation pass after reloading that checkpoint measured **1.530951** (difference 0.000126). The logs identify the two passes and leave the numerical cause of the difference undetermined.

## Test evidence

- [Original predictions](test/windows_4090_answer_aware_test.jsonl) and [generation metadata](test/windows_4090_answer_aware_test.jsonl.meta.json). The run used CUDA, batch size 8, four beams, and deterministic decoding.
- [Evaluator output](test/windows_4090_answer_aware_test_metrics.json) records 10,535 rows, 21.5274 BLEU-4, 0.473881 ROUGE-L F1, and 0.480196 METEOR.
- [Preliminary examples](test/examples.md) illustrate one grounded question and one failure.
