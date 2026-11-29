"""SQuAD 1.1: passage-grouped validation; official validation reserved for test."""
import argparse
import hashlib
import random
from pathlib import Path
from qg.common import write_json, write_jsonl


def normalize(rows):
    cleaned, seen = [], set()
    for row in rows:
        answers = row["answers"]
        if not answers["text"] or not row["question"].strip():
            continue
        answer, start = answers["text"][0], answers["answer_start"][0]
        if not answer or row["context"][start:start + len(answer)] != answer:
            continue
        if row["id"] in seen:
            raise ValueError(f"Duplicate example ID: {row['id']}")
        seen.add(row["id"])
        cleaned.append(dict(id=row["id"], title=row["title"], context=row["context"],
                            question=row["question"].strip(), answer=answer, answer_start=start))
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
    test = normalize(raw["validation"])
    test_contexts = {r["context"] for r in test}
    original_train = normalize(raw["train"])
    pool = [r for r in original_train if r["context"] not in test_contexts]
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
    write_json(out / "manifest.json", dict(dataset="rajpurkar/squad", seed=args.seed,
               validation_fraction=args.validation_fraction, splits=stats,
               removed_train_test_overlap=len(original_train)-len(pool),
               dataset_fingerprints={k: v._fingerprint for k,v in raw.items()}))
    print(stats)

if __name__ == "__main__":
    main()
