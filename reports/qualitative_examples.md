# Qualitative evaluation: examples and summary

Method: [`qualitative/protocol.md`](qualitative/protocol.md) (v1.1, frozen before the test outputs
were viewed). Sample: the 50 test examples in
[`qualitative/sample_manifest.json`](qualitative/sample_manifest.json). Scores:
[`qualitative/records.csv`](qualitative/records.csv) (unblinded) and
[`qualitative/summary.json`](qualitative/summary.json). One rater (Urja), 2026-12-03, blind key
not opened until scoring was finished.

## Summary

| | Answer-agnostic | Answer-aware |
| --- | :---: | :---: |
| Relevance (0 / 1 / 2) | 3 / 3 / 44 | 0 / 3 / 47 |
| Answerability (0 / 1 / 2) | 3 / 8 / 39 | 0 / 8 / 42 |
| Grammar (0 / 1 / 2) | 1 / 4 / 45 | 1 / 6 / 43 |
| All three scored 2 | 38 | 38 |
| Asks for the target answer | 5 | 42 |

Preferred question: answer-aware 37, answer-agnostic 10, tie 3 (two-sided sign test on the 47
decisive preferences, p = 9.8e-5). In all 16 examples where only one question scored 2 on every
criterion, that question was preferred; when both did (30 examples), the answer-aware question
was preferred 27 times and the rest were ties.

The two examples below were chosen from the scored sample to illustrate these patterns. They
are illustrations, not a representative sample. Sentence BLEU is SacreBLEU's sentence-level
score against the single reference, shown only for comparison with the ratings.

## Successful example: test example `56f7fde8a6d7ea1400e17368`

**Passage.** In 1516, Johann Tetzel, a Dominican friar and papal commissioner for indulgences, was sent to Germany by the Roman Catholic Church to sell indulgences to raise money to rebuild St. Peter's Basilica in Rome. Roman Catholic theology stated that faith alone, whether fiduciary or dogmatic, cannot justify man; justification rather depends only on such faith as is active in charity and good works (fides caritate formata). The benefits of good works could be obtained by donating money to the church.

**Target answer.** rebuild St. Peter's Basilica

**Reference question.** Why was Tetzel seeking money in Germany?

| Model | Generated question | Relevance / answerability / grammar | Asks for the target answer | Failure tags | Sentence BLEU vs. reference |
| --- | --- | :---: | :---: | --- | ---: |
| Answer-agnostic | In what year was Johann Tetzel sent to Germany to sell indulgences? | 2 / 2 / 2 | no | wrong_target_answer, valid_alternative_to_reference | 4.4 |
| Answer-aware | What did Tetzel sell indulgences to raise money for? | 2 / 2 / 2 | yes | valid_alternative_to_reference | 5.5 |

Preferred: answer-aware. Rater's note, written blind (A = answer-agnostic, B = answer-aware): "A asks for 1516, while B asks why the indulgences were sold and is answered by rebuilding St. Peter's Basilica."

**Why it is a success.** The answer-aware question asks exactly for the target answer, is answerable from the passage and is well formed (2 / 2 / 2). It is worded differently from the reference, so its sentence-level BLEU is only 5.5; this is the kind of valid question that single-reference metrics undervalue. The answer-agnostic question is also fully acceptable but asks for a different fact (the year).

## Unsuccessful example: test example `57266193dd62a815002e832b`

**Passage.** Seismologists can use the arrival times of seismic waves in reverse to image the interior of the Earth. Early advances in this field showed the existence of a liquid outer core (where shear waves were not able to propagate) and a dense solid inner core. These advances led to the development of a layered model of the Earth, with a crust and lithosphere on top, the mantle below (separated within itself by seismic discontinuities at 410 and 660 kilometers), and the outer core and inner core below that. More recently, seismologists have been able to create detailed images of wave speeds inside the earth in the same way a doctor images a body in a CT scan. These images have led to a much more detailed view of the interior of the Earth, and have replaced the simplified layered model with a much more dynamic model.

**Target answer.** crust

**Reference question.** In the layered model of the Earth, the outermost layer is what?

| Model | Generated question | Relevance / answerability / grammar | Asks for the target answer | Failure tags | Sentence BLEU vs. reference |
| --- | --- | :---: | :---: | --- | ---: |
| Answer-agnostic | What are seismologists able to use in reverse to image the interior of the Earth? | 2 / 2 / 2 | no | wrong_target_answer, valid_alternative_to_reference | 10.3 |
| Answer-aware | What part of the earth is on top of the lithosphere? | 1 / 1 / 2 | no | unsupported_or_hallucinated, wrong_entity_or_relation, ambiguous_or_underspecified | 7.2 |

Preferred: answer-agnostic. Rater's note, written blind (A = answer-agnostic, B = answer-aware): "A is clearly answered by seismic-wave arrival times, but the passage does not say that the crust is on top of the lithosphere."

**Why it is a failure.** Even though it was given the answer, the answer-aware model reverses a relation in the passage. The passage puts "a crust and lithosphere on top" of the mantle; the question asks what is on top of the lithosphere, which the passage does not say. It was rated 1 for relevance and answerability and tagged as unsupported and as a wrong relation, and the answer-agnostic question was preferred. Its overlap with the reference is similar to the answer-agnostic question's, so the metrics do not flag the error.
