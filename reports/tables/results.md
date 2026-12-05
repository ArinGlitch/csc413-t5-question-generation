Test results on all 10,535 test examples (single SQuAD reference question).

| Model | Validation loss | BLEU-4 (0-100) | ROUGE-L F1 (0-1) | METEOR (0-1) |
| --- | ---: | ---: | ---: | ---: |
| Answer-agnostic | 1.801 | 7.60 | 0.260 | 0.261 |
| Answer-aware | 1.531 | 21.53 | 0.474 | 0.480 |

Validation loss at the end of each epoch:

| Model | Epoch 1 | Epoch 2 | Epoch 3 |
| --- | ---: | ---: | ---: |
| Answer-agnostic | 1.844 | 1.816 | 1.801 |
| Answer-aware | 1.569 | 1.540 | 1.531 |

Hyperparameter search (validation loss; selected run in bold):

| Model | Learning rate | Validation loss |
| --- | ---: | ---: |
| Answer-agnostic | 0.0001 | 1.816 |
| Answer-agnostic | 0.0003 | **1.801** |
| Answer-agnostic | 0.0005 | 1.811 |
| Answer-aware | 0.0001 | 1.553 |
| Answer-aware | 0.0003 | **1.531** |
| Answer-aware | 0.0005 | 1.536 |

Question types, % of test examples (first question word):

| Type | Reference | Answer-agnostic | Answer-aware |
| --- | ---: | ---: | ---: |
| what | 57.0 | 56.4 | 57.6 |
| how | 11.5 | 14.9 | 10.5 |
| who | 11.2 | 14.9 | 15.1 |
| when | 6.8 | 11.2 | 8.0 |
| which | 6.6 | 0.2 | 1.4 |
| where | 4.5 | 2.2 | 5.6 |
| why | 1.5 | 0.1 | 1.6 |
| other | 0.9 | 0.1 | 0.3 |
| distinct questions | 10,533 | 2,064 | 9,772 |

Human ratings on 50 frozen test examples (counts of scores 0 / 1 / 2):

| | Answer-agnostic | Answer-aware |
| --- | :---: | :---: |
| Relevance (0 / 1 / 2) | 3 / 3 / 44 | 0 / 3 / 47 |
| Answerability (0 / 1 / 2) | 3 / 8 / 39 | 0 / 8 / 42 |
| Grammar (0 / 1 / 2) | 1 / 4 / 45 | 1 / 6 / 43 |
| All three scored 2 | 38 | 38 |
| Targets the given answer | 5 | 42 |

Preferred question: answer-agnostic 10, answer-aware 37, tie 3, neither 0 (two-sided sign test p = 9.85e-5).
