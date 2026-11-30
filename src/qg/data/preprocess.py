"""SQuAD 1.1: passage-grouped validation; official validation reserved for test."""
import argparse
import hashlib
import random
from collections import Counter
from pathlib import Path
from qg.common import write_json, write_jsonl

# Answers that pandas' default CSV/JSON reader turns into NaN. In SQuAD they are real
# extractive spans ("None of the children came back"), but the team chose to drop them so
# the cleaned data never depends on how a loader interprets them. Lowercase "none" is kept.
NULL_ANSWERS = frozenset({"None", "null"})


def normalize(rows, dropped=None, split=None):
    """Clean raw SQuAD rows, keeping the first answer and the first copy of each question.

    Rows are removed for an empty question or answer, a null-like answer, an answer offset
    that does not match the passage, or a repeated (passage, stripped question) pair. When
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
        if answer in NULL_ANSWERS:
            drop(row, "null_answer")
            continue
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


def split_passages(rows, validation_fraction=0.1, seed=42):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    contexts = sorted({r["context"] for r in rows})
    if len(contexts) < 2:
        raise ValueError("Need at least two distinct passages")
    random.Random(seed).shuffle(contexts)
    count = min(len(contexts)-1, max(1, round(len(contexts)*validation_fraction)))
    val_contexts = set(contexts[:count])
    return ([r for r in rows if r["context"] not in val_contexts],
            [r for r in rows if r["context"] in val_contexts])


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
    test_contexts = {r["context"] for r in test}
    original_train = normalize(raw["train"], dropped, split="train")
    pool = [r for r in original_train if r["context"] not in test_contexts]
    dropped += [dict(split="train", id=r["id"], reason="test_passage_overlap", title=r["title"],
                     question=r["question"], answer=r["answer"])
                for r in original_train if r["context"] in test_contexts]
    train, validation = split_passages(pool, args.validation_fraction, args.seed)
    splits = dict(train=train, validation=validation, test=test)
    context_sets = [{r["context"] for r in rows} for rows in splits.values()]
    assert all(not a & b for i, a in enumerate(context_sets) for b in context_sets[i+1:])
    out = Path(args.output_dir)
    stats = {}
    for name, rows in splits.items():
        write_jsonl(out / f"{name}.jsonl", rows)
        stats[name] = dict(examples=len(rows), passages=len({r["context"] for r in rows}),
                           mean_context_words=sum(len(r["context"].split()) for r in rows)/len(rows),
                           sha256=hashlib.sha256((out / f"{name}.jsonl").read_bytes()).hexdigest())
    write_jsonl(out / "dropped.jsonl", dropped)
    dropped_counts = {}
    for d in dropped:
        dropped_counts.setdefault(d["split"], Counter())[d["reason"]] += 1
    write_json(out / "manifest.json", dict(dataset="rajpurkar/squad", seed=args.seed,
               validation_fraction=args.validation_fraction, splits=stats,
               raw_examples={k: len(v) for k, v in raw.items()},
               dropped={k: dict(sorted(v.items())) for k, v in dropped_counts.items()},
               removed_train_test_overlap=len(original_train)-len(pool),
               dataset_fingerprints={k: v._fingerprint for k,v in raw.items()}))
    print(stats)
    print("dropped:", {k: dict(v) for k, v in dropped_counts.items()})

if __name__ == "__main__":
    main()
