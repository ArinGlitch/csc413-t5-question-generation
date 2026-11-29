import json
from pathlib import Path

MODES = ("answer_agnostic", "answer_aware")

def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]

def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def prompt(row, mode):
    if mode == "answer_agnostic":
        return f"generate question: context: {row['context']}"
    if mode == "answer_aware":
        return f"generate question: answer: {row['answer']} context: {row['context']}"
    raise ValueError(f"Unknown mode: {mode}")
