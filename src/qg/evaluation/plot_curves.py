import argparse
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--title")
    args = p.parse_args()
    import matplotlib.pyplot as plt

    run = Path(args.run_dir)
    history = json.loads((run / "log_history.json").read_text(encoding="utf-8"))
    training = [row for row in history if "loss" in row]
    validation = {}
    for row in history:
        if "eval_loss" in row:
            # The best-checkpoint re-evaluation repeats the final epoch and step.
            validation.setdefault(row.get("step", row["epoch"]), row)

    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
        config_file = run / "run_config.json"
        if config_file.is_file():
            mode = json.loads(config_file.read_text(encoding="utf-8")).get("mode")
            if mode:
                ax.set_title(f"T5-small {mode.replace('_', '-')} loss")
        if args.title:
            ax.set_title(args.title)
        if training:
            ax.plot([row["epoch"] for row in training], [row["loss"] for row in training],
                    color="#256196", linewidth=0.8, alpha=0.8, label="Training")
        if validation:
            points = list(validation.values())
            ax.scatter([row["epoch"] for row in points], [row["eval_loss"] for row in points],
                       color="#9f3707", marker="D", s=30, edgecolors="white",
                       linewidths=0.6, zorder=3, label="Validation at epoch end")
        ax.set(xlabel="Epoch", ylabel="Token cross-entropy loss")
        ax.grid(axis="y", color="#dbdfe4", linewidth=0.5)
        ax.set_axisbelow(True)
        if training or validation:
            ax.legend(frameon=False)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200)
        plt.close(fig)

if __name__ == "__main__":
    main()
