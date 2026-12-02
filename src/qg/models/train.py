"""Fine-tune an independent T5 checkpoint for one input mode."""
import argparse
import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path
from qg.common import encode_sources, write_json


def git_provenance():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "--no-optional-locks", "status", "--porcelain"], text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--max-train-samples", type=int)
    p.add_argument("--max-eval-samples", type=int)
    p.add_argument("--max-steps", type=int, default=-1)
    args = p.parse_args()
    from datasets import load_dataset
    from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    set_seed(cfg["seed"])
    out = Path(cfg["output_dir"])
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing to overwrite an existing run: {out}. Choose a new output_dir.")
    source = git_provenance()
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_name"])
    paths = {s: str(Path(cfg["data_dir"]) / f"{s}.jsonl") for s in ("train", "validation")}
    data = load_dataset("json", data_files=paths)
    for split, limit in (("train", args.max_train_samples), ("validation", args.max_eval_samples)):
        if limit is not None:
            if limit < 1:
                raise ValueError("Sample limits must be positive")
            data[split] = data[split].select(range(min(limit, len(data[split]))))
    def encode(batch):
        rows = [dict(context=c, answer=a) for c,a in zip(batch["context"], batch["answer"])]
        features = encode_sources(tokenizer, rows, cfg["mode"], cfg["max_source_length"])
        features["labels"] = tokenizer(text_target=batch["question"],
                                       max_length=cfg["max_target_length"], truncation=True)["input_ids"]
        return features
    encoded = data.map(encode, batched=True, remove_columns=data["train"].column_names)
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out), learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        num_train_epochs=cfg["epochs"], max_steps=args.max_steps, weight_decay=cfg["weight_decay"],
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=10, report_to="none", seed=cfg["seed"], data_seed=cfg["seed"],
        dataloader_pin_memory=cfg.get("dataloader_pin_memory", False),
        fp16=False, bf16=cfg.get("bf16", False), tf32=cfg.get("tf32", False),
        group_by_length=cfg.get("group_by_length", False),
        optim=cfg.get("optim", "adamw_torch"))
    trainer = Seq2SeqTrainer(model=model, args=training_args,
        train_dataset=encoded["train"], eval_dataset=encoded["validation"],
        processing_class=tokenizer, data_collator=DataCollatorForSeq2Seq(tokenizer, model=model))
    write_json(out / "run_config.json", cfg)
    write_json(out / "provenance.json", dict(cli=vars(args), git=source,
        examples={k: len(v) for k,v in data.items()},
        sha256={k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in paths.items()},
        versions={k: importlib.metadata.version(k) for k in ("torch", "transformers", "datasets", "accelerate")},
        parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    result = trainer.train()
    trainer.save_model(str(out / "best"))
    tokenizer.save_pretrained(out / "best")
    write_json(out / "train_metrics.json", result.metrics)
    write_json(out / "validation_metrics.json", trainer.evaluate())
    write_json(out / "log_history.json", trainer.state.log_history)

if __name__ == "__main__":
    main()
