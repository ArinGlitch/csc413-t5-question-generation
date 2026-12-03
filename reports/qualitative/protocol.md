# Qualitative evaluation protocol

Protocol version: 1.1
Status: **frozen** on 2026-12-02, after the rubric pilot (section 7) and before any real model
predictions were viewed. Nothing in this file may change from here on; any later problem is
recorded as a deviation in the change log, not fixed by editing the rules.

This protocol defines how the two models (answer-agnostic baseline and answer-aware) are
compared by human judgment. It complements the reference-overlap metrics (BLEU, ROUGE-L,
METEOR), which compare each output with a single SQuAD reference question and so can penalize
a valid question that is worded differently.

Tooling: `src/qg/evaluation/qualitative.py` (`python -m qg.evaluation.qualitative --help`).

## 1. Sample

- File: [`sample_manifest.json`](sample_manifest.json). Committed before any model outputs
  were available, so the selection cannot depend on how either model performed.
- Source: `data/processed/test.jsonl` (official SQuAD 1.1 development split, our held-out test
  set). The manifest records the file's SHA-256, which matches `split_sha256.test` in
  `reports/data_stats.json`; the tooling refuses a test file with a different hash.
- Size: 50 examples, 100 generated questions in total (two per example).
- Method: seeded (`seed = 42`) simple random sample of 50 distinct passages, then one example
  drawn at random from each chosen passage. No stratification, so the sample keeps the natural
  mix of question types; the manifest compares the sample's reference question types with the
  full test split.
- Why one example per passage: the answer-agnostic model receives exactly the same input for
  every question on a passage, so two sampled examples from one passage would score the same
  agnostic output twice.
- Both models are judged on exactly these 50 IDs. Examples are never replaced or dropped after
  predictions are seen. If an example turns out to be problematic (for example, a broken
  passage), it is still scored and the problem is described in `notes`.

## 2. Blinding

`prepare` writes three files to `outputs/qualitative/` (ignored by Git):

| File | Purpose |
| --- | --- |
| `scoring_sheet.csv` | One row per example. The two generated questions appear as **Question A** and **Question B**. Scores are entered here. |
| `scoring_view.md` | The same items laid out for easy reading. The reference question is folded away. |
| `blind_key.json` | Which model produced A and which produced B. **Do not open until every row is scored.** |

Labels are assigned at random with exactly half of the answer-agnostic questions labelled A.
Both questions are judged against the passage with the same rubric, so the reviewer does not
need to know which model wrote which. The reference question is placed last in the sheet and
is read only after A and B are scored, and only to decide the `valid_alternative_to_reference`
tag.

## 3. Rubric (0-2 per criterion, applied identically to A and B)

Judge each question **against the passage only**. Do not reward or penalize word overlap with
the SQuAD reference question: it is one valid question, not the only one.

| Criterion | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Relevance | Unrelated to the passage, or asks about content the passage does not contain | Related to the passage topic but vague, poorly focused or partly unsupported | Clearly focused on information in the passage |
| Answerability | Cannot be answered from the passage, contradicts it, or has no defensible answer | Partly answerable or ambiguous; several different answers are plausible | Has one clear, defensible answer in the passage |
| Grammar | Not usable as a question because of broken or severely ungrammatical wording | Understandable, with minor grammar or fluency problems | Fluent, complete and grammatically acceptable |

Decision rules (added after the pilot):

- **Relevance, same topic but missing content.** Sharing the passage's topic is not enough:
  if the information the question asks for is not in the passage, relevance is 0. Relevance 1
  is for questions about content that *is* in the passage but that are vague or poorly focused.
- **Answerability, several correct answers.** If the passage supports several different
  correct answers (for example "Where are some weather stations near Cork?" when the passage
  lists several), answerability is 1 and the question is tagged `ambiguous_or_underspecified`:
  a study question should have one determinate answer. Whether the given target answer is one
  of the correct answers is recorded separately in "targets answer".

**Targets answer (yes/no), recorded for both A and B.** Would the given target answer be a
correct answer to this question, according to the passage? This is recorded separately from
answerability so that answerability means the same thing for both models. For the
answer-aware model it measures whether the model asked about the answer it was given; for the
answer-agnostic model (which never saw the answer) it shows how often it happens to pick the
same target.

Scoring order for each example: read the passage and target answer; score A; score B; record
the preference; then read the reference question and add `valid_alternative_to_reference` if
it applies.

## 4. Pairwise preference

`A`, `B`, `tie` or `neither`: which question would you rather hand to an instructor for
approval? Use `tie` when both are acceptable and equally good, and `neither` when neither is
acceptable.

## 5. Failure tags

Any number of tags per question, separated by `;`. Leave empty for a question with no
problems. `other` requires an explanation in `notes`. The list below is the controlled
vocabulary enforced by the tooling. Tags are not mutually exclusive: apply every tag that
fits.

`unanswerable` and `unsupported_or_hallucinated` describe different things and are judged
separately. `unanswerable` is about the **answer**: the passage does not contain it.
`unsupported_or_hallucinated` is about the **question's own wording**: it introduces or
presupposes a fact, entity or detail that the passage does not support. A question copied from
another passage has both problems and gets both tags. A question built only from passage
content whose answer is not given (for example "Why...?" when no reason is stated) gets
`unanswerable` only. A question that misstates a passage detail but can still be answered gets
`unsupported_or_hallucinated` only (plus `wrong_entity_or_relation` if it swaps entities).

| Tag | Use when the question... |
| --- | --- |
| `unanswerable` | cannot be answered from the passage (its answer is not in the passage) |
| `wrong_target_answer` | is answerable but its answer is not the given target answer |
| `unsupported_or_hallucinated` | itself states or presupposes a fact, entity or detail the passage does not support |
| `ambiguous_or_underspecified` | could refer to several things (for example an unresolved pronoun or missing time/place), or has several different correct answers in the passage |
| `too_broad` | asks something so general that a short passage-based answer is impossible |
| `duplicate_or_near_copy` | copies a passage sentence with minimal change, or is identical to the other question |
| `fragment_or_ungrammatical` | is cut off or broken |
| `awkward_but_understandable` | is clear in meaning but unnatural in wording |
| `truncation_related` | appears to fail because the input passage was cut at 512 tokens |
| `wrong_entity_or_relation` | mixes up who/what/when, or links the wrong entities |
| `repeats_answer_in_question` | gives away its own answer |
| `valid_alternative_to_reference` | is a good question that differs from the SQuAD reference (would score poorly on overlap metrics) |
| `other` | has a problem not covered above (explain in `notes`) |

`notes`: one or two factual sentences about what was observed, for example "Asks about the
1998 merger but the passage dates it 1989". Avoid judgments that are not tied to the text.

## 6. Pre-registered analysis

Computed by `summarize` from the unblinded record, for each model:

1. Counts of 0, 1 and 2 for each criterion (primary, because the scale is ordinal), with the
   mean as a secondary number.
2. Fully acceptable questions: relevance, answerability and grammar all scored 2.
3. How many questions target the given answer.
4. Failure tag frequencies.
5. Pairwise preference counts, and a two-sided exact sign test on decisive preferences
   (A or B; ties and `neither` excluded). With 50 examples this test has limited power; a
   non-significant result means "no detectable difference", not "no difference".
6. How many examples have identical outputs from the two models.

Optional second reviewer: scores the same blinded sheet independently (a separate copy).
`summarize --second` reports exact agreement and Cohen's kappa (linearly weighted for the 0-2
scores). Disagreements are then discussed and resolved into a consensus record, which becomes
the primary record; the agreement numbers are reported as they were before discussion.

Rules: no example is replaced, the rubric and tags do not change after unblinding, results are
reported with the sample size and selection method, and patterns are not claimed from single
examples. The README's one successful and one unsuccessful example are chosen from the scored
sample and are described as illustrations, not as representative.

## 7. Pilot (rehearsal with dummy data)

The pilot checks that the rubric and sheet are usable. It uses **validation** rows and dummy
"predictions" (one real SQuAD question for the passage and one question taken from another
passage of the same article), so it never exposes test data and can never be mistaken for
model output. Pilot files are written under `outputs/qualitative_pilot/` (ignored by Git), are
named `*.PILOT_DUMMY.*`, and carry `"dummy": true`; `prepare` refuses dummy rows unless
`--pilot` is given and refuses `--pilot` on the test sample. Pilot results are never used in
`results.csv`, the README, figures or the report.

Pilot done on 2026-12-02 by Urja (8 items, 16 questions, blind key not opened until the sheet
was complete). The completed sheet passed every `unblind` check with no contradiction
warnings. The three points where the reviewer hesitated became the decision rules in sections
3 and 5 (version 1.1); no second reviewer scored the pilot.

```bash
python -m qg.evaluation.qualitative sample --input data/processed/validation.jsonl \
  --split validation --size 8 --seed 1 --output outputs/qualitative_pilot/sample_manifest.json
python -m qg.evaluation.qualitative pilot
python -m qg.evaluation.qualitative prepare --pilot \
  --sample outputs/qualitative_pilot/sample_manifest.json \
  --agnostic outputs/qualitative_pilot/answer_agnostic.PILOT_DUMMY.jsonl \
  --aware outputs/qualitative_pilot/answer_aware.PILOT_DUMMY.jsonl \
  --output-dir outputs/qualitative_pilot
# score outputs/qualitative_pilot/scoring_sheet.csv, then:
python -m qg.evaluation.qualitative unblind --sheet outputs/qualitative_pilot/scoring_sheet.csv \
  --key outputs/qualitative_pilot/blind_key.json \
  --output outputs/qualitative_pilot/scores_unblinded.csv
python -m qg.evaluation.qualitative summarize \
  --records outputs/qualitative_pilot/scores_unblinded.csv \
  --output outputs/qualitative_pilot/summary.json
```

## 8. Real evaluation (after both final runs exist)

Inputs: `outputs/answer_agnostic.jsonl` and `outputs/answer_aware.jsonl` from
`qg.models.generate` over the **complete** test split, each with its `.meta.json`.
`prepare` checks that each file covers every test ID exactly once, that each row's `mode` is
right, that each `reference` matches the test split, and that both runs used the same beam
count, input file, model and length limits.

```bash
python -m qg.evaluation.qualitative prepare
# score outputs/qualitative/scoring_sheet.csv (Excel or Google Sheets; keep dates as YYYY-MM-DD)
python -m qg.evaluation.qualitative unblind
python -m qg.evaluation.qualitative summarize
```

`unblind` refuses an incomplete sheet, out-of-range scores, unknown tags, `other` without a
note, edited questions or IDs, and malformed dates. It also warns about contradictions such as
answerability 2 together with `unanswerable`.

What is committed: this protocol, `sample_manifest.json` and, after scoring,
`summary.json` and the unblinded scores. Raw prediction files, the full scoring sheet and the
blind key stay in `outputs/` unless the team reviews them for inclusion.

## Scoring record

Scored on 2026-12-03 by Urja (one reviewer), with the blind key unopened until the sheet was
complete. All 50 rows were filled; no example was replaced or rescored after unblinding.

Handling note: in the downloaded copy of the sheet, the ID, passage and question columns were
damaged when it was imported into the spreadsheet used for the pilot. Rows 1–8 carried the
pilot's example IDs and text, and rows 9–50 had these columns blank. The score, tag, preference and note
columns were intact and in the original item order (1–50). The scored sheet was rebuilt from
the original `scoring_sheet.csv` (IDs, passages, questions) and the downloaded score columns,
matched by row position. We checked the alignment by matching each row's free-text note to
that item's passage and questions; all 50 matched. Both the downloaded file and the rebuilt
sheet are kept in `outputs/qualitative/`. `unblind` validated the rebuilt sheet with no errors
or warnings. Records: `records.csv`; summary: `summary.json`.

Timing note: the sample was frozen (2026-12-02) before the rater viewed any test outputs. The
selected models' predictions already existed in an open pull request but were not opened
before scoring, and the sample is a seeded random draw that does not read predictions.

## Change log

| Version | Date | Change |
| --- | --- | --- |
| 1.0 | 2026-12-01 | Initial protocol and frozen 50-example test sample. |
| 1.1 | 2026-12-02 | After the rubric pilot (8 validation items, one reviewer, blind key not opened): added decision rules for relevance of same-topic questions with missing content and for answerability of questions with several correct answers; clarified that `unanswerable` (answer) and `unsupported_or_hallucinated` (question wording) are judged separately and can co-occur; widened `ambiguous_or_underspecified` to cover several correct answers. All 8 pilot items already follow these rules, so none were rescored. Scale, criteria, tag list, sample and analysis plan are unchanged. Protocol frozen. |
