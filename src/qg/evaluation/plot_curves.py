import argparse
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    import matplotlib.pyplot as plt
    history = json.loads((Path(args.run_dir) / "log_history.json").read_text())
    for key, label in (("loss", "Training"), ("eval_loss", "Validation")):
        points = [r for r in history if key in r]
        if points:
            plt.plot([r["epoch"] for r in points], [r[key] for r in points], label=label)
    plt.xlabel("Epoch")
    plt.ylabel("Token cross-entropy loss")
    plt.legend()
    plt.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=200)

if __name__ == "__main__":
    main()
