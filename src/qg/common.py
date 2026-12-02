import json
from pathlib import Path

MODES = ("answer_agnostic", "answer_aware")

def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]

def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def encode_sources(tokenizer, rows, mode, max_source_length, **kwargs):
    """Build and truncate model inputs; shared by training and generation.

    Truncation policy: plain right truncation to max_source_length tokens (</s> kept), the
    same for both modes, with no filtering or windowing. The data audit in qg.data.stats
    found the answer span is cut off in 0.03% of training examples.
    """
    return tokenizer([prompt(r, mode) for r in rows], max_length=max_source_length,
                     truncation=True, **kwargs)

def prompt(row, mode):
    if mode == "answer_agnostic":
        return f"generate question: context: {row['context']}"
    if mode == "answer_aware":
        return f"generate question: answer: {row['answer']} context: {row['context']}"
    raise ValueError(f"Unknown mode: {mode}")
