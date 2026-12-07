"""Paper figure: training and validation loss of both selected runs, side by side.

Drawn 5.5 in wide with 9 pt text (the same style as the data figures), so include the PDF at
\\linewidth in the NeurIPS template. Each panel shows the raw training loss as logged every 10
optimizer steps (thin, light), a centred moving average of it (solid), and the validation loss
at the end of each epoch (markers). The caption must state the moving-average window.

    python -m qg.evaluation.report_figures \\
        --agnostic-log <answer-agnostic log_history.json> \\
        --aware-log <answer-aware log_history.json>
"""
import argparse
import json
from pathlib import Path
from qg.data.stats import style
from qg.evaluation.results import epoch_validation

TRAIN = "#257de0"      # categorical slot 1 (matches the data figures)
TRAIN_RAW = "#84b9f3"  # lighter step of the same hue for the unsmoothed series
VALID = "#f47230"      # categorical slot 2; markers and the legend carry identity as well
TITLES = (("answer_agnostic", "Answer-agnostic"), ("answer_aware", "Answer-aware"))


def training_series(history):
    points = [(r["epoch"], r["loss"]) for r in history if "loss" in r]
    if not points:
        raise ValueError("log_history has no training loss entries")
    return [p[0] for p in points], [p[1] for p in points]


def centred_mean(values, window):
    """Centred moving average; near either end the window is cut off at the data boundary."""
    half = window // 2
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - half):i + half + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def plot(histories, output_stem, window=50):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.2), sharey=True, layout="constrained")
    for ax, (mode, title) in zip(axes, TITLES):
        history = histories[mode]
        epochs, losses = training_series(history)
        val = epoch_validation(history)
        ax.plot(epochs, losses, color=TRAIN_RAW, linewidth=0.5, label="training (raw)")
        ax.plot(epochs, centred_mean(losses, window), color=TRAIN, linewidth=1.3,
                label="training (moving average)")
        ax.plot([v["epoch"] for v in val], [v["loss"] for v in val], color=VALID,
                linewidth=1.3, marker="o", markersize=4, markeredgecolor="white",
                markeredgewidth=0.8, label="validation (end of epoch)")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_xticks(range(0, int(round(max(epochs))) + 1))
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("loss (token cross-entropy)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False,
               handlelength=1.6, columnspacing=1.2)
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    for ext in ("pdf", "png"):
        path = output_stem.with_suffix(f".{ext}")
        fig.savefig(path, dpi=300)
        outputs.append(path)
    plt.close(fig)
    return outputs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agnostic-log", required=True)
    p.add_argument("--aware-log", required=True)
    p.add_argument("--output", default="figures/loss_curves",
                   help="Output path without extension; writes .pdf and .png")
    p.add_argument("--window", type=int, default=50,
                   help="Moving-average window in logged points (one point = 10 steps)")
    args = p.parse_args(argv)
    if args.window < 1:
        p.error("--window must be positive")
    histories = {"answer_agnostic": json.loads(Path(args.agnostic_log).read_text()),
                 "answer_aware": json.loads(Path(args.aware_log).read_text())}
    for path in plot(histories, args.output, args.window):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
