"""Generate questions using the mode and lengths recorded by training."""
import argparse
import json
from pathlib import Path
from qg.common import prompt, read_jsonl, write_jsonl, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--input", default="data/processed/test.jsonl")
    p.add_argument("--output", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-beams", type=int, default=4)
    args = p.parse_args()
    if args.batch_size < 1 or args.num_beams < 1:
        p.error("batch-size and num-beams must be positive")
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    run = Path(args.run_dir)
    cfg = json.loads((run / "run_config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(run / "best")
    model = AutoModelForSeq2SeqLM.from_pretrained(run / "best")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    rows, predictions = read_jsonl(args.input), []
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset:offset+args.batch_size]
        inputs = tokenizer([prompt(r, cfg["mode"]) for r in batch], return_tensors="pt", padding=True,
                           truncation=True, max_length=cfg["max_source_length"]).to(device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=cfg["max_target_length"],
                                 num_beams=args.num_beams, do_sample=False)
        for row, question in zip(batch, tokenizer.batch_decode(ids, skip_special_tokens=True)):
            predictions.append(dict(id=row["id"], prediction=question, reference=row["question"],
                                    mode=cfg["mode"]))
    write_jsonl(args.output, predictions)
    write_json(str(args.output) + ".meta.json", dict(cli=vars(args), config=cfg, device=device))

if __name__ == "__main__":
    main()
