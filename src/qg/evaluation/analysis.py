"""CPU-only analysis of the two test prediction files for the Results section.

Recomputes the headline metrics from the archived predictions (sanity check against the
*_test_metrics.json files), then adds breakdowns that the three headline scores hide:
paired bootstrap intervals, multi-reference scores, per-passage diversity of the
answer-agnostic model, question-type and length statistics, copying from the passage and
answer leakage. Writes everything to one JSON file so every number in the report can be
traced to it.

    python -m qg.evaluation.analysis --output reports/results_analysis.json
"""
import argparse
import random
import re
from collections import Counter, defaultdict

from qg.common import read_jsonl, write_json
from qg.data.stats import question_type

RECORDS = "reports/windows_4090_{m}_records/test/windows_4090_{m}_test.jsonl"
MODES = ("answer_agnostic", "answer_aware")


def norm(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def words(text):
    return re.findall(r"\w+", text.lower())


def pct(x):
    return round(100 * x, 2)


def copying(P, test, ids):
    """Share of question words found in the passage, longest copied span, answer leakage."""
    copy_rate, longest, leak = [], [], 0
    for k, p in enumerate(P):
        ctx = words(test[ids[k]]["context"])
        ctx_set, pw = set(ctx), words(p)
        copy_rate.append(sum(w in ctx_set for w in pw) / max(len(pw), 1))
        ctx_str = " " + " ".join(ctx) + " "
        best = 0
        for a in range(len(pw)):
            for b in range(a + best + 1, len(pw) + 1):
                if " " + " ".join(pw[a:b]) + " " in ctx_str:
                    best = b - a
                else:
                    break
        longest.append(best)
        ans = norm(test[ids[k]]["answer"])
        if ans and f" {ans} " in f" {norm(p)} ":
            leak += 1
    n = len(P)
    return dict(word_copy_rate_pct=pct(sum(copy_rate) / n),
                mean_longest_copied_span_words=sum(longest) / n,
                longest_copied_span_ge_5_pct=pct(sum(x >= 5 for x in longest) / n),
                answer_in_question_pct=pct(leak / n))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", default="data/processed/test.jsonl")
    parser.add_argument("--output", default="reports/results_analysis.json")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from sacrebleu.metrics import BLEU
    from rouge_score.rouge_scorer import RougeScorer
    from nltk.translate.meteor_score import meteor_score
    from nltk.tokenize import wordpunct_tokenize

    test = {r["id"]: r for r in read_jsonl(args.test)}
    ids = sorted(test)
    preds = {}
    for m in ("reference",) + MODES:
        if m == "reference":
            preds[m] = [test[i]["question"] for i in ids]
            continue
        rows = {r["id"]: r for r in read_jsonl(RECORDS.format(m=m))}
        if rows.keys() != test.keys():
            raise SystemExit(f"{m}: prediction IDs do not match the test split")
        for i in ids:  # the archived reference must be the test question
            if rows[i]["reference"].strip() != test[i]["question"]:
                raise SystemExit(f"{m}: reference mismatch for {i}")
        preds[m] = [rows[i]["prediction"] for i in ids]
    refs = [test[i]["question"] for i in ids]

    # Passage grouping: all test questions that share a passage.
    by_passage = defaultdict(list)
    for k, i in enumerate(ids):
        by_passage[test[i]["context"]].append(k)
    passage_of = [None] * len(ids)
    for p, (_, ks) in enumerate(by_passage.items()):
        for k in ks:
            passage_of[k] = p
    passage_refs = {p: [refs[k] for k in ks] for p, ks in enumerate(by_passage.values())}

    rouge = RougeScorer(["rougeL"], use_stemmer=True)
    bleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=False)

    out = dict(count=len(ids), passages=len(by_passage), articles=len({test[i]["title"] for i in ids}),
               modes={})
    per_example = {}
    for m in MODES:
        P = preds[m]
        r_l = [rouge.score(r, p)["rougeL"].fmeasure for p, r in zip(P, refs)]
        met = [meteor_score([wordpunct_tokenize(r)], wordpunct_tokenize(p)) for p, r in zip(P, refs)]
        per_example[m] = dict(rougeL=r_l, meteor=met)

        # Multi-reference: any question asked about the same passage counts as a reference.
        r_multi, met_multi = [], []
        for k, p in enumerate(P):
            cands = passage_refs[passage_of[k]]
            r_multi.append(max(rouge.score(c, p)["rougeL"].fmeasure for c in cands))
            met_multi.append(meteor_score([wordpunct_tokenize(c) for c in cands], wordpunct_tokenize(p)))
        maxn = max(len(v) for v in passage_refs.values())
        multi_refs = [[(passage_refs[passage_of[k]] + [None] * maxn)[j] for k in range(len(P))]
                      for j in range(maxn)]
        bleu_multi = bleu.corpus_score(P, multi_refs).score

        # Per-passage diversity: distinct generated questions per passage.
        distinct = [len({norm(P[k]) for k in ks}) for ks in by_passage.values()]
        sizes = [len(ks) for ks in by_passage.values()]

        # Question types and lengths.
        t_pred = Counter(question_type(p) for p in P)
        type_match = sum(question_type(p) == question_type(r) for p, r in zip(P, refs)) / len(P)

        if m == MODES[0]:
            bleu.corpus_score(P, [refs])
            out["bleu_signature"] = str(bleu.get_signature())
        by_type = defaultdict(list)
        for k, r in enumerate(refs):
            by_type[question_type(r)].append(k)

        out["modes"][m] = dict(
            corpus_bleu=bleu.corpus_score(P, [refs]).score,
            mean_rougeL=sum(r_l) / len(P),
            mean_meteor=sum(met) / len(P),
            multi_reference=dict(corpus_bleu=bleu_multi, mean_rougeL=sum(r_multi) / len(P),
                                 mean_meteor=sum(met_multi) / len(P)),
            exact_match_pct=pct(sum(norm(p) == norm(r) for p, r in zip(P, refs)) / len(P)),
            rougeL_zero_pct=pct(sum(x == 0 for x in r_l) / len(P)),
            rougeL_ge_0_5_pct=pct(sum(x >= 0.5 for x in r_l) / len(P)),
            rougeL_quartiles=[sorted(r_l)[int(q * (len(P) - 1))] for q in (0.25, 0.5, 0.75)],
            distinct_questions_per_passage=sum(distinct) / len(distinct),
            questions_per_passage=sum(sizes) / len(sizes),
            passages_with_one_distinct_question_pct=pct(sum(d == 1 for d in distinct) / len(distinct)),
            distinct_questions_total=len({norm(p) for p in P}),
            mean_words=sum(len(words(p)) for p in P) / len(P),
            question_type_pct={t: pct(c / len(P)) for t, c in t_pred.most_common()},
            question_type_match_pct=pct(type_match),
            **copying(P, test, ids),
            by_reference_type={t: dict(n=len(ks), mean_rougeL=sum(r_l[k] for k in ks) / len(ks),
                                       mean_meteor=sum(met[k] for k in ks) / len(ks))
                               for t, ks in sorted(by_type.items(), key=lambda kv: -len(kv[1]))},
        )
    t_ref = Counter(question_type(r) for r in refs)
    out["reference"] = dict(**copying(refs, test, ids), mean_words=sum(len(words(r)) for r in refs) / len(refs),
                            question_type_pct={t: pct(c / len(refs)) for t, c in t_ref.most_common()})

    # Paired bootstrap over passages (examples on one passage are not independent).
    rng = random.Random(args.seed)
    groups = list(by_passage.values())
    a, w = MODES
    import numpy as np
    stats = {m: np.array(bleu._extract_corpus_statistics(preds[m], [refs]), dtype=np.int64)
             for m in MODES}
    diffs = defaultdict(list)
    for _ in range(args.bootstrap):
        sample = [k for _ in groups for k in rng.choice(groups)]
        diffs["bleu"].append(bleu._compute_score_from_stats(stats[w][sample].sum(0).tolist()).score
                             - bleu._compute_score_from_stats(stats[a][sample].sum(0).tolist()).score)
        for metric in ("rougeL", "meteor"):
            diffs[metric].append(sum(per_example[w][metric][k] - per_example[a][metric][k]
                                     for k in sample) / len(sample))
    ci = {}
    for metric, v in diffs.items():
        v.sort()
        ci[metric] = dict(lo=v[int(0.025 * len(v))], hi=v[int(0.975 * len(v)) - 1],
                          aware_minus_agnostic_never_le_0=all(x > 0 for x in v))
    out["paired_bootstrap_aware_minus_agnostic"] = dict(resamples=args.bootstrap, unit="passage",
                                                        ci95=ci)
    wins = sum(per_example[w]["rougeL"][k] > per_example[a]["rougeL"][k] for k in range(len(ids)))
    ties = sum(per_example[w]["rougeL"][k] == per_example[a]["rougeL"][k] for k in range(len(ids)))
    out["rougeL_head_to_head_pct"] = dict(aware_better=pct(wins / len(ids)), tie=pct(ties / len(ids)),
                                          agnostic_better=pct((len(ids) - wins - ties) / len(ids)))
    write_json(args.output, out)


if __name__ == "__main__":
    main()
