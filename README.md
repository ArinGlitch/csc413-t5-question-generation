# Study Question Generation with T5

UTM CSC413 four-person project. Practice questions help students check their understanding,
but writing them takes instructors time. We fine-tune T5-small, a pretrained encoder–decoder
Transformer, to draft a question from a text passage for an instructor to review, and compare
two independently fine-tuned **T5-small** models:

- **Answer-agnostic baseline:** `generate question: context: [passage]`
- **Answer-aware:** `generate question: answer: [answer] context: [passage]`

**Final report:** [`reports/final_report.pdf`](reports/final_report.pdf)

Both models are trained on the same article-level splits and evaluated on the held-out SQuAD test split.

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
use a new output directory. Datasets and locally generated checkpoints stay out of Git.
The small inference configs and tokenizers and the reviewed test predictions under `reports/`
are tracked as evaluation evidence. The optional trained weights are release assets.

### Windows reproduction and optional inference weights

To retrain both models on a CUDA-capable Windows machine, first install the CUDA build of
PyTorch, because a plain `pip install` on Windows gets the CPU-only build and the BF16 training
settings need a GPU. The recorded runs used `torch==2.14.1+cu126`
(`reports/windows_4090_*_records/training/environment-lock.txt`):

```powershell
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The check must print a `+cu126` version and `True`; if it prints `False`, update the NVIDIA
driver or pick the wheel for your CUDA version at <https://pytorch.org/get-started/locally/>.
Then install the project dependencies (`pip install -e .` keeps the CUDA build) and run
`python -m qg.data.preprocess`. Finally, run this in PowerShell from the repository root with
the project environment active:

```powershell
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) { throw "PyTorch cannot see a CUDA GPU; install the CUDA build first." }
$runStamp = Get-Date -Format 'yyyyMMdd-HHmmssfff'
New-Item -ItemType Directory -Path outputs -Force | Out-Null

foreach ($mode in 'answer_agnostic', 'answer_aware') {
    $config = Get-Content -Raw -LiteralPath "configs/${mode}_windows.json" | ConvertFrom-Json
    $config.output_dir = "checkpoints/windows_4090/reproductions/$runStamp/$mode"
    $runConfig = Join-Path $PWD.Path "outputs/reproduce_${mode}_$runStamp.json"
    [System.IO.File]::WriteAllText($runConfig, ($config | ConvertTo-Json -Depth 10))
    python -m qg.models.train --config $runConfig
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $mode." }
}
```

This copies the recorded training settings into new config files and saves each run
under `checkpoints/windows_4090/reproductions/`. The published checkpoint folders
are separate. The standard configs above use portable defaults for Mac and CPU runs.
The Windows run records include the exact config and a dependency freeze captured
from the same Windows virtual environment after training.

To generate with the published Windows checkpoints on Mac or another machine, download
the two optional assets from the [Windows T5-small checkpoints release](https://github.com/ArinGlitch/csc413-t5-question-generation/releases/tag/windows-t5-checkpoints-v1)
that correspond to the models you want to use. Save each file at the matching path in a
checkout set aside for the Windows runs.

| Release asset | Save as |
| --- | --- |
| `answer-agnostic-model.safetensors` | `checkpoints/windows_4090/answer_agnostic/best/model.safetensors` |
| `answer-aware-model.safetensors` | `checkpoints/windows_4090/answer_aware/best/model.safetensors` |

```bash
python -m qg.models.generate --run-dir checkpoints/windows_4090/answer_agnostic --output outputs/windows_4090_answer_agnostic_test.jsonl
python -m qg.models.generate --run-dir checkpoints/windows_4090/answer_aware --output outputs/windows_4090_answer_aware_test.jsonl
```

Both commands read `data/processed/test.jsonl` by default. Use `--input` to point to an
existing copy in another checkout. Generation uses CUDA, then Apple MPS, then CPU,
according to availability.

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

Detailed forward pass (also Figure 3 of the report):

![T5-small encoder-decoder used for both models](figures/model_architecture.png)

Both runs start from `google-t5/t5-small` independently. Each has **60,506,624
trainable parameters**, measured with the trainer's parameter count in each run's
`provenance.json`.
Where they come from (six encoder and six decoder blocks, model width 512, 8 heads,
feed-forward width 2048):

| Component | Parameters |
| --- | ---: |
| Token embeddings (32,128 × 512), shared by the encoder input, decoder input and output projection, counted once | 16,449,536 |
| Feed-forward layers (12 blocks × 2 × 512 × 2048) | 25,165,824 |
| Attention projections (query, key, value and output: 6 encoder self-attention, 6 decoder self-attention, 6 decoder cross-attention) | 18,874,368 |
| RMS normalization weights and relative position biases | 16,896 |
| **Total** | **60,506,624** |

All of them start from the pretrained checkpoint and are fine-tuned; none are trained from
scratch.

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

Summary statistics of the training split (`reports/data_stats.json`):

- Passages average 116.7 words (median 107, max 653); questions 10.1 words (median 10);
  answers have a median of 2 words, and 75.0% have at most 3.
- Each passage has 4.65 questions on average (max 24), so one input has several valid targets.
- Question types: 58.0% "what", 10.8% "who", 10.6% "how", 6.8% "which", 6.5% "when",
  4.2% "where", 1.4% "why".
- 64.5% of a question's words also appear in its passage.

Both modes use identical splits. The answer-agnostic mode is the baseline for testing the
value of explicit answer conditioning. A passage may have multiple target questions,
which makes answer-agnostic targets ambiguous.

**Truncation policy:** inputs are right-truncated to 512 tokens and target questions to 64,
identically for both modes, with no filtering or windowing. Both training and generation call
`qg.common.encode_sources`, so they cannot drift apart. The audit found 0.35% of answer-aware
training inputs exceed 512 tokens and the answer span is cut off in 22 of 79,052 training
examples (0.03%); one training question exceeds 64 tokens. On test, the answer span is cut off
in 13 answer-aware and 12 answer-agnostic examples of 10,535 (about 0.1%). The answer prefix itself is never truncated.

## Training and tuning

The two models used the same fixed settings to isolate the effect of answer
conditioning. Both ran for three epochs with initial learning rate `3e-4`, linear decay,
per-device batch size 8, gradient accumulation 2, weight decay 0.01, and seed 42.
The RTX 4090 Laptop GPU runs used BF16 mixed precision, TF32, pinned memory, batching
by length, and fused AdamW. The trainer selects the checkpoint with lowest validation
loss and records the Git commit, dirty-tree flag, config, package versions, split hashes,
parameter counts, and training metrics.

We tuned the learning rate on the validation split only, comparing `1e-4`, `3e-4` and
`5e-4` with the same three-epoch budget for each mode. The two original runs supply the
`3e-4` entries, and the other two rates were trained separately for both modes with every
other setting fixed. For each mode we kept the learning rate and checkpoint with the lowest
epoch-end validation loss (an exact tie would have kept the original run). The test set was
not used for any of these choices.

In the Windows project environment, queue the four additional runs with
`python -u scripts/run_windows_lr_search.py`. The script records its validation losses
and selections in `checkpoints/windows_4090/tuning/validation_search.json`. The completed
search selected **3e-4 at epoch 3 for both modes**. The original models and their test
results are the final selections. The [search records](reports/windows_4090_learning_rate_search/README.md) include configs, environments, losses, report plots, and the interrupted attempt.

| Mode | 1e-4 | 3e-4 | 5e-4 |
| --- | ---: | ---: | ---: |
| Answer-agnostic | 1.816060 | **1.800750** | 1.811221 |
| Answer-aware | 1.552728 | **1.530825** | 1.535676 |

| Model | Selected epoch | Validation loss | Run record | Report figure |
| --- | ---: | ---: | --- | --- |
| Answer-agnostic | 3 | 1.800750 | [run record](reports/windows_4090_answer_agnostic_records/README.md) | [PDF](reports/windows_4090_answer_agnostic_records/figures/windows_4090_answer_agnostic_loss.pdf) |
| Answer-aware | 3 | 1.530825 | [run record](reports/windows_4090_answer_aware_records/README.md) | [PDF](reports/windows_4090_answer_aware_records/figures/windows_4090_answer_aware_loss.pdf) |

![Answer-agnostic training loss and three epoch-end validation points](reports/windows_4090_answer_agnostic_records/figures/windows_4090_answer_agnostic_loss.png)

![Answer-aware training loss and three epoch-end validation points](reports/windows_4090_answer_aware_records/figures/windows_4090_answer_aware_loss.png)

## Evaluation and results

- BLEU: corpus BLEU-4 with SacreBLEU, 13a tokenization, exponential smoothing, scale 0–100.
- ROUGE-L: mean per-example F1 with stemming, scale 0–1.
- METEOR: mean NLTK METEOR with word-punctuation tokenization and WordNet, scale 0–1.

Evaluation aligns examples by ID and rejects missing/duplicate predictions. Generation
uses four beams and no sampling by default. All runs must use the same decoding settings.
Metrics compare each generated question with that example's single reference question;
alternative valid questions may score poorly. Supplement overlap metrics with human
judgments of relevance, answerability and grammar.

| Selected Windows model | BLEU-4 (0–100) | ROUGE-L F1 (0–1) | METEOR (0–1) |
| --- | ---: | ---: | ---: |
| Answer-agnostic | 7.6026 | 0.260340 | 0.260781 |
| Answer-aware | 21.5274 | 0.473881 | 0.480196 |

Both rows cover 10,535 test IDs using batch size 8, four beams, and deterministic
decoding. The answer-aware model scored higher on all three reference-overlap
metrics when given the dataset answer. The [results CSV](reports/results.csv) records
the measured scores. The run records' hand-picked examples are preliminary. The
report's qualitative examples come from the separate blinded evaluation.

### Human evaluation

Both models were rated blind (A/B in random order) on the same
[50 frozen test examples](reports/qualitative/sample_manifest.json), following the
[protocol](reports/qualitative/protocol.md); one rater, 2026-12-03.

| | Answer-agnostic | Answer-aware |
| --- | :---: | :---: |
| Relevance (0 / 1 / 2) | 3 / 3 / 44 | 0 / 3 / 47 |
| Answerability (0 / 1 / 2) | 3 / 8 / 39 | 0 / 8 / 42 |
| Grammar (0 / 1 / 2) | 1 / 4 / 45 | 1 / 6 / 43 |
| All three scored 2 | 38 | 38 |
| Asks for the target answer | 5 | 42 |

The answer-aware question was preferred 37 times to 10 (3 ties; sign test p < 0.001), mainly
because it asks for the intended answer: both models wrote 38 fully acceptable questions. When
every question on the passage counts as a reference, the BLEU gap falls from 13.9 to 2.0
(`reports/results_analysis.json`), so most of the single-reference gap reflects which fact a
question asks about rather than its quality. Full records:
[`records.csv`](reports/qualitative/records.csv), [`summary.json`](reports/qualitative/summary.json).

### Is the performance reasonable?

Yes, for a 60M-parameter model trained for three epochs. Validation loss fell after every
epoch with no sign of overfitting (see the curves above). In the blind rating, 38 of 50
questions from each model (76%; 95% Wilson interval 63–86%) were fully acceptable, and only
3 answer-agnostic and 2 answer-aware questions were wrong about the passage or unanswerable;
the rest of the rejected ones were ambiguous or awkward. The answer-agnostic model's low
single-reference BLEU (7.6) is mostly a property of the metric: it asks one question per
passage while the passage has 5.1 reference questions, and with all of them as references it
scores 27.4 BLEU against the answer-aware model's 29.3. The main weakness is variety: both
models mostly ask recall questions and rarely ask "why", like SQuAD itself.

### One successful and one unsuccessful test example

Both are from the rated sample; full passages, scores and tags are in
[`reports/qualitative_examples.md`](reports/qualitative_examples.md).

**Success** (`56f7fde8a6d7ea1400e17368`). Passage: "In 1516, Johann Tetzel … was sent to Germany …
to sell indulgences to raise money to rebuild St. Peter's Basilica in Rome." Target answer:
*rebuild St. Peter's Basilica*. Reference: "Why was Tetzel seeking money in Germany?"
Answer-aware: "What did Tetzel sell indulgences to raise money for?" (relevance 2, answerability
2, grammar 2, asks for the answer, preferred). The question is correct but worded differently
from the reference, so its sentence BLEU is only 5.5.

**Failure** (`57266193dd62a815002e832b`). Passage: "… a layered model of the Earth, with a crust
and lithosphere on top, the mantle below …" Target answer: *crust*. Reference: "In the layered
model of the Earth, the outermost layer is what?" Answer-aware: "What part of the earth is on top
of the lithosphere?" (relevance 1, answerability 1, grammar 2; unsupported, wrong relation). The
model reverses the passage's relation even though it was given the answer; the answer-agnostic
question ("What are seismologists able to use in reverse to image the interior of the Earth?",
2 / 2 / 2) was preferred.

To reproduce the sheet: `python -m qg.evaluation.qualitative prepare --agnostic
reports/windows_4090_answer_agnostic_records/test/windows_4090_answer_agnostic_test.jsonl
--aware reports/windows_4090_answer_aware_records/test/windows_4090_answer_aware_test.jsonl`,
then `unblind` and `summarize` as described in the protocol.

The report's tables of tuning and human-evaluation results are generated from these run
records with `python -m qg.evaluation.results`, and its combined loss figure with
`python -m qg.evaluation.report_figures` (see `reports/README.md`).

## Ethics and limitations

Generated questions may be misleading, unanswerable or factually wrong; a teacher should
review them before assessment use. In the blind rating, 3 of 50 answer-agnostic questions had
no answer in the passage and 3 of the 100 rated questions assumed something it does not say.

Limitations: each automatic score uses one reference question; the human rating covers 50
examples with one rater; the answer-aware model is given the gold answer, so its results are
an upper bound for real use; each model was trained once (one seed) with a three-value
learning-rate search; and we did not test on real course material. Wikipedia coverage and English-only training limit
representativeness. Do not use scores as a proxy for pedagogical value. Keep private
student data, secrets, model weights, and full downloaded datasets out of Git. The
reviewed prediction files contain evaluation evidence and live in the run records
under `reports/`.

## Team and structure

| Member | Actual contributions |
| --- | --- |
| Aaryan Gupta | Project setup; training and generation code; trained both T5-small models and ran the learning-rate search on the RTX 4090; run records and released weights; Model Architecture section and figure |
| John Luc | SQuAD cleaning, article-level splits, leakage checks, truncation audit, data statistics and figures; Data section |
| Andy Tran | Metric analysis (multi-reference scores, paired bootstrap, question types, copying); regenerated all test predictions from the released weights as a reproducibility check; Quantitative Results section |
| Urja Sood | Blinded human-evaluation protocol, tool, pilot and scoring of the 50 test examples; review and verification of the trained models and scores; report tables, loss figure and assembly; Results (training, human evaluation, examples), Limitations and Ethics sections; first drafts of the shared sections |
| All | Abstract, Introduction, Related Work, Discussion and Conclusion (reviewed and edited together) |

The Git history and pull requests #1–#6 record who wrote what.

`src/qg/data/` contains preprocessing; `src/qg/models/` training and generation;
`src/qg/evaluation/` scoring, plotting and the blinded qualitative review; `configs/` run
settings; `figures/` reviewed figures; `reports/` report outline, results table and
qualitative review (`reports/qualitative/`).

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Collaboration and submission

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch and pull-request workflow. The report
follows the NeurIPS 2026 template with exactly eight main pages (references may run over) and
is due **December 8, 2026**; this repository's link is submitted on Crowdmark. The repository
is public, so no instructor-access email was needed.
