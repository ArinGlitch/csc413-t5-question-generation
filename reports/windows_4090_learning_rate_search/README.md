# Windows learning-rate search

The grid compared three learning rates for each model. Each of the six completed runs started from T5-small and used the same fixed three-epoch budget, data splits, seed, batch settings, hardware, precision and optimizer. The existing two 3e-4 runs were the comparators.

## Validation results

| Mode | 1e-4 | 3e-4 | 5e-4 |
| --- | ---: | ---: | ---: |
| Answer-agnostic | 1.816060 | **1.800750** | 1.811221 |
| Answer-aware | 1.552728 | **1.530825** | 1.535676 |

Each number is the lowest epoch-end validation loss in that run. Both modes selected 3e-4 at epoch 3. The same previously evaluated checkpoints and predictions therefore remain the selected models and test results.

[Full validation CSV](validation_results.csv) · [Original queue output](validation_search.json) · [Selected test results](../results.csv)

## Additional run records

- answer-agnostic 1e-4 [run files](trials/answer_agnostic_lr_1e-4/evidence.json) · [loss PDF](trials/answer_agnostic_lr_1e-4/figures/loss.pdf)
- answer-agnostic 5e-4 [run files](trials/answer_agnostic_lr_5e-4/evidence.json) · [loss PDF](trials/answer_agnostic_lr_5e-4/figures/loss.pdf)
- answer-aware 1e-4 [run files](trials/answer_aware_lr_1e-4/evidence.json) · [loss PDF](trials/answer_aware_lr_1e-4/figures/loss.pdf)
- answer-aware 5e-4 [run files](trials/answer_aware_lr_5e-4/evidence.json) · [loss PDF](trials/answer_aware_lr_5e-4/figures/loss.pdf)

Each trial folder includes its exact config, commit and clean-tree status, effective training arguments, package freeze, split hashes, runtime, epoch validation, original loss history, and checkpoint selection. The saved trainer state omits the duplicate loss history.

## Attempt count

Answer-agnostic had three completed runs and [one interrupted attempt](interrupted/answer_agnostic_lr_1e-4/attempt.json). Answer-aware had three completed runs. The interrupted attempt was preserved and excluded from the validation comparison. Its replacement started from T5-small in a fresh directory.
