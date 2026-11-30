"""SQuAD 1.1: article-grouped validation; official validation reserved for test."""
import argparse
import hashlib
import random
from collections import Counter
from pathlib import Path
from qg.common import write_json, write_jsonl


def normalize(rows, dropped=None, split=None):
    """Clean raw SQuAD rows, keeping the first answer and the first copy of each question.

    Rows are removed for an empty question or answer, an answer offset that does not match
    the passage, or a repeated (passage, stripped question) pair. Answers such as "None" or
    "null" are real extractive spans ("None of the children came back") and are kept. When
    `dropped` is a list, one record per removed row is appended to it.
    """
    cleaned, seen_ids, first_id = [], set(), {}

    def drop(row, reason, **extra):
        if dropped is not None:
            texts = row["answers"]["text"]
            dropped.append(dict(split=split, id=row["id"], reason=reason, title=row["title"],
                                question=row["question"], answer=texts[0] if texts else None,
                                **extra))

    for row in rows:
        if row["id"] in seen_ids:
            raise ValueError(f"Duplicate example ID: {row['id']}")
        seen_ids.add(row["id"])
        question, answers = row["question"].strip(), row["answers"]
        if not question:
            drop(row, "empty_question")
            continue
        if not answers["text"] or not answers["text"][0]:
            drop(row, "empty_answer")
            continue
        answer, start = answers["text"][0], answers["answer_start"][0]
        if row["context"][start:start + len(answer)] != answer:
            drop(row, "bad_answer_offset")
            continue
        key = (row["context"], question)
        if key in first_id:
            drop(row, "duplicate", duplicate_of=first_id[key])
            continue
        first_id[key] = row["id"]
        cleaned.append(dict(id=row["id"], title=row["title"], context=row["context"],
                            question=question, answer=answer, answer_start=start))
    return cleaned


def split_articles(rows, validation_fraction=0.1, seed=42):
    """Hold out whole Wikipedia articles (grouped by title) for validation.

    With SQuAD's 442 training articles and the default fraction, 44 articles are held out.
    Splitting by article keeps passages about the same topic out of both splits.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    titles = sorted({r["title"] for r in rows})
    if len(titles) < 2:
        raise ValueError("Need at least two distinct articles")
    random.Random(seed).shuffle(titles)
    count = min(len(titles)-1, max(1, round(len(titles)*validation_fraction)))
    val_titles = set(titles[:count])
    return ([r for r in rows if r["title"] not in val_titles],
            [r for r in rows if r["title"] in val_titles])


def leakage_report(splits):
    """Count articles, passages and questions shared between every pair of splits.

    Shared articles, passages or (passage, question) pairs are leakage and fail the check.
    Identical question strings on different passages (e.g. "What year was it founded?") are
    recorded for information only.
    """
    keys = dict(shared_articles=lambda r: r["title"], shared_passages=lambda r: r["context"],
                shared_passage_questions=lambda r: (r["context"], r["question"]),
                shared_question_strings=lambda r: r["question"])
    sets = {name: {k: {f(r) for r in rows} for k, f in keys.items()}
            for name, rows in splits.items()}
    names, pairs = list(splits), {}
    for i, a in enumerate(names):
        for b in names[i+1:]:
            pairs[f"{a}/{b}"] = {k: len(sets[a][k] & sets[b][k]) for k in keys}
    passed = all(p[k] == 0 for p in pairs.values() for k in keys if k != "shared_question_strings")
    return dict(passed=passed, pairs=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", default="data/processed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validation-fraction", type=float, default=0.1)
    args = p.parse_args()
    from datasets import load_dataset
    raw = load_dataset("rajpurkar/squad")
    dropped = []
    test = normalize(raw["validation"], dropped, split="test")
    test_titles, test_contexts = {r["title"] for r in test}, {r["context"] for r in test}
    original_train = normalize(raw["train"], dropped, split="train")
    overlaps = lambda r: r["title"] in test_titles or r["context"] in test_contexts
    pool = [r for r in original_train if not overlaps(r)]
    dropped += [dict(split="train", id=r["id"], reason="test_overlap", title=r["title"],
                     question=r["question"], answer=r["answer"])
                for r in original_train if overlaps(r)]
    train, validation = split_articles(pool, args.validation_fraction, args.seed)
    splits = dict(train=train, validation=validation, test=test)
    leakage = leakage_report(splits)
    if not leakage["passed"]:
        raise SystemExit(f"Data leakage between splits: {leakage['pairs']}")
    if not all(isinstance(r["answer"], str) and r["answer"] for rows in splits.values() for r in rows):
        raise SystemExit("Every row needs a non-empty plain-string answer for prompt()")
    out = Path(args.output_dir)
    stats = {}
    for name, rows in splits.items():
        write_jsonl(out / f"{name}.jsonl", rows)
        stats[name] = dict(examples=len(rows), articles=len({r["title"] for r in rows}),
                           passages=len({r["context"] for r in rows}),
                           mean_context_words=sum(len(r["context"].split()) for r in rows)/len(rows),
                           sha256=hashlib.sha256((out / f"{name}.jsonl").read_bytes()).hexdigest())
    write_json(out / "articles.json", {name: sorted({r["title"] for r in rows})
                                       for name, rows in splits.items()})
    write_jsonl(out / "dropped.jsonl", dropped)
    dropped_counts = {}
    for d in dropped:
        dropped_counts.setdefault(d["split"], Counter())[d["reason"]] += 1
    write_json(out / "manifest.json", dict(dataset="rajpurkar/squad", seed=args.seed,
               validation_fraction=args.validation_fraction, splits=stats,
               raw_examples={k: len(v) for k, v in raw.items()},
               dropped={k: dict(sorted(v.items())) for k, v in dropped_counts.items()},
               removed_train_test_overlap=len(original_train)-len(pool),
               leakage=leakage,
               dataset_fingerprints={k: v._fingerprint for k,v in raw.items()}))
    print(stats)
    print("leakage check passed:", leakage["passed"])
    print("dropped:", {k: dict(v) for k, v in dropped_counts.items()})

if __name__ == "__main__":
    main()
