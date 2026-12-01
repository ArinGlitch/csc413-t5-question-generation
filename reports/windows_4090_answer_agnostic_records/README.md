# Windows answer-agnostic baseline

This is the completed T5-small baseline trained on the Windows RTX 4090 Laptop GPU. One Windows answer-agnostic run was found in this checkout, with no saved hyperparameter trials.

## Exact Windows setup

The command from the original PowerShell training console was

```powershell
.\.venv\Scripts\python.exe -m qg.models.train --config configs/answer_agnostic_windows.json
```

The base Git commit was bfd7ad4f1a448359fb1ec3e38ad1eb64e34e32da on feature/windows-bf16. This was recovered from local branch history at the run time, since the run provenance did not record a Git SHA.

The [exact trainer patch](training/trainer-local.patch) matches the trainer blob c5dbaccaa771717a207c322c9f39f36cdb83cc56 verified before training. It includes the pre-existing byte-order mark and trailing blank lines alongside the training flags. The [Windows config](training/configs/answer_agnostic_windows.json) matches the stored run config.

**Precision** BF16 mixed precision enabled, FP16 disabled, and TF32 enabled for eligible FP32 operations. These values were verified from the saved training arguments. The run also used pinned memory, length grouping, and fused AdamW.

The run used three epochs, batch size 8, gradient accumulation 2, seed 42, and learning rate 0.0003 with linear decay. torch 2.14.1+cu126, transformers 4.57.6, datasets 3.6.0, accelerate 1.16.0.

## Original training records

- [Run config](training/run_config.json), [provenance](training/provenance.json), [training metrics](training/train_metrics.json), [final validation metrics](training/validation_metrics.json), and [full log history](training/log_history.json).
- [Last trainer state](training/checkpoint-14823/trainer_state.json). Epoch 3, step 14,823, was selected at validation loss **1.800750**.
- The model has **60,506,624 parameters**. Training took **2249.83 seconds** and recorded overall training loss **1.948454**.
- [Training and validation loss plot (PDF)](figures/windows_4090_answer_agnostic_loss.pdf).
- [Machine-readable run evidence](../windows_4090_answer_agnostic_evidence.json) includes data hashes, precision flags, and evaluator versions.

## Test evidence

- [Original predictions](test/windows_4090_mac_test.jsonl) and [generation metadata](test/windows_4090_mac_test.jsonl.meta.json). The original filename contains mac_test, and its metadata records CUDA generation. All 10,535 IDs and references were verified against the original test split.
- [Evaluator output](test/windows_4090_answer_agnostic_test_metrics.json) records **10,535** rows, **7.6026** BLEU-4, **0.260340** ROUGE-L F1, and **0.260781** METEOR.
- [One grounded output and one failure](test/examples.md) include the original ID, passage, generated question, reference question, and explanation.

For the answer-aware comparison, use the same 10,535-example test split, four-beam deterministic decoding, generation batch size 8, and the same evaluator.

[PR #3](https://github.com/ArinGlitch/csc413-t5-question-generation/pull/3) holds the model, tokenizer, and published summary.
