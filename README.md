# Study Question Generation with T5

UTM CSC413 four-person project comparing independently fine-tuned **T5-small** models:

- **Answer-agnostic baseline:** `generate question: context: [passage]`
- **Answer-aware:** `generate question: answer: [answer] context: [passage]`

Status: implementation scaffold; no training runs or measured results yet. Public repository.

## Setup and run

Use Python 3.10–3.12 (3.11 recommended) in a virtual environment. Full training benefits from a GPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
python -m nltk.downloader wordnet omw-1.4
python -m qg.data.preprocess
python -m qg.data.stats
python -m qg.models.train --config configs/answer_agnostic.json
python -m qg.models.train --config configs/answer_aware.json
python -m qg.models.generate --run-dir checkpoints/answer_agnostic --output outputs/answer_agnostic.jsonl
python -m qg.models.generate --run-dir checkpoints/answer_aware --output outputs/answer_aware.jsonl
python -m qg.evaluation.evaluate --predictions outputs/answer_agnostic.jsonl --output outputs/answer_agnostic_metrics.json
python -m qg.evaluation.evaluate --predictions outputs/answer_aware.jsonl --output outputs/answer_aware_metrics.json
python -m qg.evaluation.plot_curves --run-dir checkpoints/answer_agnostic --output figures/answer_agnostic_loss.png
python -m qg.evaluation.plot_curves --run-dir checkpoints/answer_aware --output figures/answer_aware_loss.png
pip freeze > outputs/environment-lock.txt
```

For a smoke run, copy a config, give it a new `output_dir`, and use
`--max-train-samples 16 --max-eval-samples 8 --max-steps 2` with the training command.
Existing run directories are protected from accidental overwriting. To repeat an experiment,
use a new output directory. Checkpoints and datasets are ignored by Git.

## Architecture and parameters

```mermaid
flowchart LR
  P[Passage + task prefix + optional answer] --> T[SentencePiece tokenizer]
  T --> E[Shared token embeddings]
  E --> ENC[T5 encoder: self-attention + feed-forward]
  ENC --> DEC[T5 decoder: causal attention + cross-attention + feed-forward]
  Q[Shifted target question during training] --> DEC
  DEC --> V[Vocabulary logits]
  V --> L[Token cross-entropy during training]
  V --> B[Beam search during generation]
  B --> O[Generated question]
```

Both runs start from `google-t5/t5-small` independently. All parameters are fine-tuned.
The script counts actual total/trainable parameters in each run's `provenance.json`.
Parameters come from shared embeddings, encoder/decoder attention projections,
feed-forward layers, layer normalization and relative position biases; tied weights are
counted once. Add the measured count and final architecture figure after training.

## Data and experimental design

Source: [SQuAD 1.1](https://huggingface.co/datasets/rajpurkar/squad), English Wikipedia
passages with human-written questions and extractive answers. Download via Hugging Face;
do not commit the data. Review the source's terms before redistributing examples.

The official training split is partitioned by **whole Wikipedia article** (grouped by title)
into train/validation: 44 of its 442 articles are held out for validation (10%, seed 42), and
the held-out titles are listed in `articles.json`. Official validation is reserved as our
held-out test set; training articles or passages that also appear in test would be removed
(there are none). Invalid answer offsets and empty
questions/answers are removed; question whitespace is stripped; the first annotated answer
is used. Repeated (passage, stripped question) pairs keep only their first copy. Answers such
as `None` or `null` are real passage spans and are kept; load the JSONL with a reader that does
not turn these strings into missing values. Every removed row is logged with its reason in
`dropped.jsonl`.
No augmentation is applied. The manifest records counts, per-split drop counts by reason,
average passage word lengths, fingerprints, file hashes and a leakage check (no article,
passage or passage–question pair is shared between any two splits; preprocessing stops if one is).

Final splits: 79,052 train / 8,372 validation / 10,535 test examples from 398 / 44 / 48
articles. `python -m qg.data.stats` recomputes the dataset statistics and truncation audit
into `reports/data_stats.json` and draws `figures/data_word_lengths.pdf` and
`figures/data_token_lengths.pdf`; cite numbers from that file.

Both modes use identical splits. The answer-agnostic mode is the baseline for testing the
value of explicit answer conditioning. A passage may have multiple target questions,
which makes answer-agnostic targets ambiguous.

**Truncation policy:** inputs are right-truncated to 512 tokens and target questions to 64,
identically for both modes, with no filtering or windowing. Both training and generation call
`qg.common.encode_sources`, so they cannot drift apart. The audit found 0.35% of answer-aware
training inputs exceed 512 tokens and the answer span is cut off in 22 of 79,052 training
examples (0.03%); one training question exceeds 64 tokens. On test, the answer span is cut off
in 13 of 10,535 examples (0.12%). The answer prefix itself is never truncated.

## Training and tuning

Starter settings: learning rate 0.0003, batch size 8, gradient accumulation 2, three epochs,
weight decay 0.01, seed 42. These are initial settings, not tuned results. Trainer uses
AdamW by default and selects the checkpoint with lowest validation loss. Training records
config, versions, data hashes, parameter counts, losses and validation metrics.

Tune on validation only, save each configuration in a separate run directory, record the
search and hardware/runtime, then freeze settings before test evaluation. Export real loss
curves into `figures/`. Repeat seeds if resources permit.

## Evaluation and results

- BLEU: corpus BLEU-4 with SacreBLEU, 13a tokenization, exponential smoothing, scale 0–100.
- ROUGE-L: mean per-example F1 with stemming, scale 0–1.
- METEOR: mean NLTK METEOR with word-punctuation tokenization and WordNet, scale 0–1.

Evaluation aligns examples by ID and rejects missing/duplicate predictions. Generation
uses four beams and no sampling by default. All runs must use the same decoding settings.
Metrics compare each generated question with that example's single reference question;
alternative valid questions may score poorly. Supplement overlap metrics with human
judgments of relevance, answerability and grammar.

Human evaluation follows [`reports/qualitative/protocol.md`](reports/qualitative/protocol.md):
both models are scored blind (outputs shown as A/B) on 50 test examples frozen in advance in
`reports/qualitative/sample_manifest.json`, using `python -m qg.evaluation.qualitative`.

Result tables and `reports/results.csv` are generated from the run records with
`python -m qg.evaluation.results` (see `reports/README.md`); the report's loss figure comes
from `python -m qg.evaluation.report_figures`.

**Results pending.** Fill `reports/results.csv` from real outputs. Add one successful and
one unsuccessful actual test example in `reports/qualitative_examples.md`, then summarize
both here. Discuss whether answer conditioning helps and explain observed failures.

## Ethics and limitations

Generated questions may be misleading, unanswerable or factually wrong; a teacher should
review them before assessment use. Wikipedia coverage and English-only training limit
representativeness. Do not use scores as a proxy for pedagogical value. Avoid committing
private student data, secrets, model checkpoints or entire downloaded datasets.

## Team and structure

| Member | Planned responsibilities |
| --- | --- |
| Aaryan | T5 model development, training and experiment records |
| John | SQuAD preprocessing, splits and data checks |
| Andy | BLEU, ROUGE-L, METEOR and quantitative analysis |
| Urja | Model debugging, qualitative evaluation and report integration |

Update planned responsibilities to reflect actual contributions before submission.

`src/qg/data/` contains preprocessing; `src/qg/models/` training and generation;
`src/qg/evaluation/` scoring, plotting and the blinded qualitative review; `configs/` run
settings; `figures/` reviewed figures; `reports/` report outline, results table and
qualitative review (`reports/qualitative/`).

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Collaboration and submission

See [CONTRIBUTING.md](CONTRIBUTING.md) for branches and teammate invitations. Public read
access does not grant write access: invite John, Andy and Urja once their GitHub usernames
are known. The provided course handout requires a NeurIPS report of exactly eight main
pages (references may be extra) plus `github.txt`, due **December 8, 2026**. The December 1
instructor-access email requirement applies only if the repository becomes private.
