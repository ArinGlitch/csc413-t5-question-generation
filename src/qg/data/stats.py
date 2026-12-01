"""Dataset statistics, truncation audit and data figures for the processed SQuAD splits.

Reads the JSONL files written by `qg.data.preprocess` and writes a JSON summary plus two
figures sized for a NeurIPS text column (5.5 in wide, 9 pt text to match the body).
"""
import argparse
import re
import statistics
from collections import Counter
from pathlib import Path
from qg.common import MODES, prompt, read_jsonl, write_json

SPLITS = ("train", "validation", "test")
# Ordered so "whom"/"whose" are counted as "who"; a question takes the first of these
# words that appears anywhere in it, or "other" when none does.
QUESTION_WORDS = dict(what="what", who="who", whom="who", whose="who", how="how",
                      which="which", when="when", where="where", why="why")
WORD = re.compile(r"\w+")


def summary(values):
    values = sorted(values)
    median = statistics.median(values)
    return dict(mean=round(statistics.fmean(values), 2),
                median=int(median) if median == int(median) else median,
                p95=values[min(len(values) - 1, int(0.95 * len(values)))], max=values[-1])


def question_type(question):
    for word in WORD.findall(question.lower()):
        if word in QUESTION_WORDS:
            return QUESTION_WORDS[word]
    return "other"


def word_overlap(question, context):
    """Share of the question's word tokens that also occur in the passage."""
    q, passage = WORD.findall(question.lower()), set(WORD.findall(context.lower()))
    return sum(w in passage for w in q) / len(q) if q else 0.0


def text_stats(rows):
    passages = {r["context"] for r in rows}
    per_passage = Counter(r["context"] for r in rows)
    types = Counter(question_type(r["question"]) for r in rows)
    thirds = Counter(min(2, int(3 * r["answer_start"] / len(r["context"]))) for r in rows)
    share = lambda n: round(100 * n / len(rows), 1)
    return dict(
        examples=len(rows), articles=len({r["title"] for r in rows}), passages=len(passages),
        context_words_per_passage=summary([len(c.split()) for c in passages]),
        question_words=summary([len(r["question"].split()) for r in rows]),
        answer_words=summary([len(r["answer"].split()) for r in rows]),
        answers_one_word_pct=share(sum(len(r["answer"].split()) == 1 for r in rows)),
        answers_at_most_three_words_pct=share(sum(len(r["answer"].split()) <= 3 for r in rows)),
        questions_per_passage=summary(list(per_passage.values())),
        question_type_pct={k: share(v) for k, v in types.most_common()},
        answer_position_pct=dict(first_third=share(thirds[0]), middle_third=share(thirds[1]),
                                 last_third=share(thirds[2])),
        question_passage_word_overlap_pct=round(
            100 * statistics.fmean(word_overlap(r["question"], r["context"]) for r in rows), 1))


def token_audit(rows, tokenizer, max_source_length, max_target_length):
    """Untruncated token lengths, overflow rates and whether the answer span survives.

    Truncation keeps the first max_source_length - 1 tokens plus </s>, which is what the
    tokenizer does with truncation=True. The answer survives when its whole span in the
    passage ends before the last kept token does.
    """
    result, lengths = {}, {}
    for mode in MODES:
        prompts = [prompt(r, mode) for r in rows]
        enc = tokenizer(prompts, return_offsets_mapping=True)
        kept = max_source_length - 1
        lost, n_long, src_lengths = 0, 0, []
        for r, text, ids, offsets in zip(rows, prompts, enc["input_ids"], enc["offset_mapping"]):
            src_lengths.append(len(ids))
            if len(ids) <= max_source_length:
                continue
            n_long += 1
            context_start = text.rindex(r["context"])
            answer_end = context_start + r["answer_start"] + len(r["answer"])
            if answer_end > offsets[kept - 1][1]:
                lost += 1
        lengths[mode] = src_lengths
        result[mode] = dict(source_tokens=summary(src_lengths), over_limit=n_long,
                            over_limit_pct=round(100 * n_long / len(rows), 3),
                            answer_span_truncated=lost,
                            answer_span_truncated_pct=round(100 * lost / len(rows), 3))
    targets = [len(ids) for ids in tokenizer(text_target=[r["question"] for r in rows])["input_ids"]]
    lengths["target"] = targets
    over = sum(n > max_target_length for n in targets)
    result["target"] = dict(target_tokens=summary(targets), over_limit=over,
                            over_limit_pct=round(100 * over / len(rows), 3))
    return result, lengths


def check_truncation_matches_tokenizer(rows, tokenizer, max_source_length):
    """Confirm the audit's truncation model matches the tokenizer on the longest prompt."""
    longest = max(rows, key=lambda r: len(r["context"]))
    text = prompt(longest, "answer_aware")
    full = tokenizer(text)["input_ids"]
    cut = tokenizer(text, max_length=max_source_length, truncation=True)["input_ids"]
    if len(full) > max_source_length and cut != full[:max_source_length - 1] + [full[-1]]:
        raise AssertionError("Tokenizer truncation differs from the audit's assumption")


def style(plt):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.labelcolor": "#191919", "text.color": "#191919", "pdf.fonttype": 42})


BAR = "#257de0"     # single series: one hue, no legend needed
LIMIT = "#191919"   # reference lines in the text ink, labelled in place


def histogram(ax, values, title, xlabel, bins, limit=None, label_left=False):
    """One-hue histogram; values beyond the last bin edge are counted in the last bin."""
    bins = list(bins)
    ax.hist([min(v, bins[-1] - 1e-9) for v in values], bins=bins, color=BAR,
            edgecolor="white", linewidth=0.4)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y / 1000:g}k" if y else "0")
    if limit is not None:
        ax.axvline(limit, color=LIMIT, linestyle="--", linewidth=1)
        ax.annotate(f"limit {limit}", xy=(limit, 1), xycoords=("data", "axes fraction"),
                    xytext=(-3 if label_left else 3, -2), textcoords="offset points",
                    ha="right" if label_left else "left", va="top")


def plot(rows, lengths, cfg, figures_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    figures_dir.mkdir(parents=True, exist_ok=True)
    passages = list({r["context"]: None for r in rows})

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.9), constrained_layout=True)
    histogram(axes[0], [len(c.split()) for c in passages], "Passage", "words",
              range(0, 701, 20))
    histogram(axes[1], [len(r["question"].split()) for r in rows], "Question", "words",
              range(0, 41))
    histogram(axes[2], [len(r["answer"].split()) for r in rows], "Answer", "words",
              range(0, 21))
    axes[0].set_ylabel("count")
    for ext in ("pdf", "png"):
        fig.savefig(figures_dir / f"data_word_lengths.{ext}", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.9), constrained_layout=True)
    axes[1].sharey(axes[0])
    src_bins = range(0, 1025, 16)
    histogram(axes[0], lengths["answer_agnostic"], "Answer-agnostic input", "tokens", src_bins,
              cfg["max_source_length"])
    histogram(axes[1], lengths["answer_aware"], "Answer-aware input", "tokens", src_bins,
              cfg["max_source_length"])
    histogram(axes[2], lengths["target"], "Target question", "tokens", range(0, 73, 2),
              cfg["max_target_length"], label_left=True)
    axes[0].set_ylabel("count")
    for ext in ("pdf", "png"):
        fig.savefig(figures_dir / f"data_token_lengths.{ext}", dpi=300)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--config", default="configs/answer_aware.json",
                   help="Run config supplying model_name and the token limits")
    p.add_argument("--output", default="reports/data_stats.json")
    p.add_argument("--figures-dir", default="figures")
    args = p.parse_args()
    import json
    from transformers import AutoTokenizer
    cfg = json.loads(Path(args.config).read_text())
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    splits = {s: read_jsonl(Path(args.data_dir) / f"{s}.jsonl") for s in SPLITS}
    check_truncation_matches_tokenizer(splits["train"], tokenizer, cfg["max_source_length"])
    stats, lengths = {}, {}
    for name, rows in splits.items():
        audit, lengths[name] = token_audit(rows, tokenizer, cfg["max_source_length"],
                                           cfg["max_target_length"])
        stats[name] = dict(text_stats(rows), tokens=audit)
    manifest = json.loads((Path(args.data_dir) / "manifest.json").read_text())
    write_json(args.output, dict(
        tokenizer=cfg["model_name"], max_source_length=cfg["max_source_length"],
        max_target_length=cfg["max_target_length"],
        split_sha256={k: v["sha256"] for k, v in manifest["splits"].items()},
        cleaning=dict(raw_examples=manifest["raw_examples"], dropped=manifest["dropped"]),
        leakage=manifest["leakage"], figures_from="train", splits=stats))
    plot(splits["train"], lengths["train"], cfg, Path(args.figures_dir))
    for name in SPLITS:
        t = stats[name]["tokens"]
        print(name, {m: (t[m]["over_limit_pct"], t[m]["answer_span_truncated"]) for m in MODES},
              "target over:", t["target"]["over_limit"])


if __name__ == "__main__":
    main()
