"""Run the matched Windows learning-rate search and rank it on validation loss."""

import json
import subprocess
import sys
from pathlib import Path


MODES = ("answer_agnostic", "answer_aware")
ALTERNATIVES = ("1e-4", "5e-4")
RESULTS = Path("checkpoints/windows_4090/tuning/validation_search.json")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validation_result(run, config, status):
    epochs = {}
    for row in read_json(run / "log_history.json"):
        if "eval_loss" in row:
            epochs.setdefault(row["epoch"], row["eval_loss"])
    if sorted(epochs) != list(range(1, config["epochs"] + 1)):
        raise ValueError(f"Expected all epoch-end validation losses in {run}.")
    selected = min(epochs, key=epochs.get)
    return {
        "learning_rate": config["learning_rate"],
        "output_dir": config["output_dir"],
        "status": status,
        "validation_loss_by_epoch": epochs,
        "best_epoch": selected,
        "best_validation_loss": epochs[selected],
    }


def run_trial(config_file, environment_lock):
    config = read_json(config_file)
    run = Path(config["output_dir"])
    if (run / "log_history.json").is_file() and (run / "best/model.safetensors").is_file():
        if read_json(run / "run_config.json") != config:
            raise ValueError(f"Existing run has a different config: {run}")
        print(f"Using completed trial {run}", flush=True)
    elif run.is_dir() and any(run.iterdir()):
        raise ValueError(f"Trial folder is already in use or incomplete: {run}. Preserve it and choose a new output_dir.")
    else:
        print(f"\nTraining {config['mode']} at learning rate {config['learning_rate']:.0e}", flush=True)
        subprocess.run(
            [sys.executable, "-u", "-m", "qg.models.train", "--config", str(config_file)],
            check=True,
        )
        (run / "environment-lock.txt").write_text(environment_lock, encoding="utf-8", newline="\n")
    return validation_result(run, config, "trial")


def main():
    environment_lock = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze", "--exclude-editable"], text=True,
    )
    summary = {}
    for mode in MODES:
        baseline = Path("reports", f"windows_4090_{mode}_records", "training")
        config = read_json(baseline / "run_config.json")
        results = [validation_result(baseline, config, "baseline")]
        for rate in ALTERNATIVES:
            candidate = Path("configs/tuning", f"{mode}_windows_lr_{rate}.json")
            results.append(run_trial(candidate, environment_lock))
        # A tie keeps the original 3e-4 baseline because it appears first.
        winner = min(results, key=lambda row: row["best_validation_loss"])
        summary[mode] = {"runs": results, "selected_learning_rate": winner["learning_rate"]}

    print("\nValidation-only learning rate selection")
    for mode, record in summary.items():
        print(mode)
        for trial in sorted(record["runs"], key=lambda row: row["learning_rate"]):
            print(f"  {trial['learning_rate']:.0e}  {trial['best_validation_loss']:.6f}")
        print(f"  Selected {record['selected_learning_rate']:.0e}")
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nSaved {RESULTS}")


if __name__ == "__main__":
    main()
