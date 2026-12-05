"""Build the results CSV and the report's result tables from generated files only.

Every number written here is read from a file produced by training, generation, evaluation or
the qualitative review; nothing is typed by hand. Each output records the files it came from
and their SHA-256, so every number in the report can be traced to its source.

The sources manifest (default reports/results_sources.json; see
reports/results_sources.template.json) names those files:

  test_split           the processed test split the metrics were computed on
  runs                 for answer_agnostic and answer_aware, the final (selected) run:
                       run_config, provenance, log_history, validation_metrics, test_metrics
  tuning               optional list of candidate runs, each with mode, run_config and
                       log_history (or validation_metrics); the final runs must be among
                       them and must be
                       the candidate with the lowest validation loss for their mode
  qualitative_summary  optional; summary.json from `qg.evaluation.qualitative summarize`
  runs.<mode>.predictions  optional; the generated test questions, for the question-type table

Outputs, in reports/tables/: results.tex, results.md, plus tuning.tex, qualitative.tex and
question_types.tex when those sources are given, and sources.json; with --csv, also a results
CSV in the reports/results.csv format.
Nothing is written unless every check passes.
"""
import argparse
import csv
import datetime
import hashlib
import json
from collections import Counter
from pathlib import Path
from qg.common import MODES, read_jsonl, write_json

MODE_NAMES = {"answer_agnostic": "Answer-agnostic", "answer_aware": "Answer-aware"}
RUN_FILES = ("run_config", "provenance", "log_history", "validation_metrics", "test_metrics")
# Settings that must match for the comparison to isolate the input format.
SHARED = ("model_name", "max_source_length", "max_target_length", "seed")
# Settings a tuning search may vary; shown as columns when they differ between candidates.
TUNABLE = ("learning_rate", "epochs", "batch_size", "gradient_accumulation_steps",
           "weight_decay")
CRITERIA = ("relevance", "answerability", "grammar")
CSV_COLUMNS = ("run", "mode", "seed", "bleu_0_100", "rougeL_0_1", "meteor_0_1", "notes")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def count_lines(path):
    with open(path, encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def epoch_validation(history):
    """Validation loss at the end of each epoch, as logged during training.

    train.py runs one more evaluation after reloading the best checkpoint; it repeats the last
    epoch number, so only the first evaluation logged for each epoch is kept.
    """
    out = {}
    for row in history:
        if "eval_loss" in row and row["epoch"] not in out:
            out[row["epoch"]] = dict(epoch=row["epoch"], step=row["step"], loss=row["eval_loss"])
    return list(out.values())


def without_output_dir(config):
    return {k: v for k, v in config.items() if k != "output_dir"}


# ----------------------------------------------------------------------------- checks

def load_runs(sources, base):
    runs = sources.get("runs", {})
    if set(runs) != set(MODES):
        raise ValueError(f"runs must contain exactly {MODES}, got {sorted(runs)}")
    loaded = {}
    for mode in MODES:
        entry = runs[mode]
        missing = [k for k in RUN_FILES if k not in entry]
        if missing:
            raise ValueError(f"runs.{mode} is missing {missing}")
        paths = {k: base / entry[k] for k in RUN_FILES}
        loaded[mode] = dict(name=entry.get("name", mode), paths=paths,
                            predictions=entry.get("predictions"),
                            **{k: load(p) for k, p in paths.items()})
    return loaded


def check_runs(runs, test_count):
    """Raise if the two final runs are not a like-for-like comparison; return notes."""
    notes = []
    for mode, run in runs.items():
        if run["run_config"].get("mode") != mode:
            raise ValueError(f"runs.{mode}: run_config records mode "
                             f"{run['run_config'].get('mode')!r}")
        if run["test_metrics"].get("count") != test_count:
            raise ValueError(f"runs.{mode}: test metrics cover {run['test_metrics'].get('count')}"
                             f" examples, but the test split has {test_count}")
        if not epoch_validation(run["log_history"]):
            raise ValueError(f"runs.{mode}: log_history has no validation losses")
    one, two = (runs[m] for m in MODES)
    for key in SHARED:
        if one["run_config"].get(key) != two["run_config"].get(key):
            raise ValueError(f"The runs differ in {key}: {one['run_config'].get(key)!r} vs "
                             f"{two['run_config'].get(key)!r}")
    for key in ("bleu_signature", "meteor_tokenizer", "scales"):
        if one["test_metrics"].get(key) != two["test_metrics"].get(key):
            raise ValueError(f"The test metrics were computed differently ({key} differs)")
    if one["provenance"].get("sha256") != two["provenance"].get("sha256"):
        raise ValueError("The runs were trained on different train/validation files "
                         "(provenance sha256 differs)")
    if one["provenance"].get("parameters") != two["provenance"].get("parameters"):
        raise ValueError("The runs report different parameter counts")
    differing = sorted(k for k in TUNABLE
                       if one["run_config"].get(k) != two["run_config"].get(k))
    if differing:
        notes.append("Final runs use different " + ", ".join(differing)
                     + " (chosen separately by validation loss for each mode)")
    return notes


def check_tuning(tuning, runs, base):
    """Load the candidates and confirm each final run is its mode's lowest validation loss."""
    candidates, notes = [], []
    for i, entry in enumerate(tuning):
        mode = entry.get("mode")
        if mode not in MODES:
            raise ValueError(f"tuning[{i}] has unknown mode {mode!r}")
        config = load(base / entry["run_config"])
        if config.get("mode") != mode:
            raise ValueError(f"tuning[{i}]: run_config records mode {config.get('mode')!r}")
        # Selection uses the lowest epoch-end validation loss from the training log, as the
        # search did; validation_metrics (a separate pass after reloading) is the fallback.
        if "log_history" in entry:
            source = base / entry["log_history"]
            loss = min(e["loss"] for e in epoch_validation(load(source)))
        else:
            source = base / entry["validation_metrics"]
            loss = load(source)["eval_loss"]
        candidates.append(dict(mode=mode, name=entry.get("name", f"candidate {i + 1}"),
                               config=config, loss=loss,
                               paths=[base / entry["run_config"], source]))
    for mode in MODES:
        mine = [c for c in candidates if c["mode"] == mode]
        if not mine:
            raise ValueError(f"tuning has no candidates for {mode}; list the final run too")
        best = min(mine, key=lambda c: c["loss"])
        final = without_output_dir(runs[mode]["run_config"])
        if without_output_dir(best["config"]) != final:
            raise ValueError(f"{mode}: the final run is not the tuning candidate with the "
                             f"lowest validation loss ({best['name']}, {best['loss']:.4f})")
        for c in mine:
            c["selected"] = c is best
    counts = {m: sum(c["mode"] == m for c in candidates) for m in MODES}
    if len(set(counts.values())) > 1:
        notes.append(f"Unequal tuning effort between modes: {counts}")
    return candidates, notes


def varying_keys(candidates):
    return [k for k in TUNABLE if len({json.dumps(c["config"].get(k)) for c in candidates}) > 1]


def question_types(runs, test_split, base):
    """Share of each question type (first wh-word, as in the data statistics) among the
    reference questions and each model's generated questions, plus distinct-question counts.
    Returns None unless both runs list a predictions file."""
    from qg.data.stats import question_type
    entries = {m: runs[m].get("predictions") for m in MODES}
    if not all(entries.values()):
        return None
    refs = read_jsonl(test_split)
    ids = {r["id"] for r in refs}
    counts = {"reference": Counter(question_type(r["question"]) for r in refs)}
    distinct = {"reference": len({r["question"].strip() for r in refs})}
    paths = []
    for mode in MODES:
        path = base / entries[mode]
        rows = read_jsonl(path)
        if len(rows) != len(ids) or {r["id"] for r in rows} != ids:
            raise ValueError(f"runs.{mode}.predictions does not cover each test ID exactly once")
        if any(r.get("mode") != mode for r in rows):
            raise ValueError(f"runs.{mode}.predictions contains rows from another mode")
        counts[mode] = Counter(question_type(r["prediction"]) for r in rows)
        distinct[mode] = len({r["prediction"].strip() for r in rows})
        paths.append(path)
    order = [t for t, _ in counts["reference"].most_common() if t != "other"]
    order += sorted({t for c in counts.values() for t in c} - set(order) - {"other"}) + ["other"]
    pct = {k: {t: 100 * c[t] / len(refs) for t in order} for k, c in counts.items()}
    return dict(order=order, pct=pct, distinct=distinct, examples=len(refs),
                passages=len({r["context"] for r in refs}), paths=paths)


# ----------------------------------------------------------------------------- formatting

def bold_best(values, fmt):
    best = max(values.values())
    return {m: (r"\textbf{" + fmt(v) + "}" if v == best and len(values) > 1 else fmt(v))
            for m, v in values.items()}


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def header(sources_path, files):
    lines = [f"% Generated by `python -m qg.evaluation.results --sources {sources_path}` on "
             f"{datetime.date.today().isoformat()}. Do not edit by hand; rerun instead.",
             "% Sources (SHA-256 prefix):"]
    lines += [f"%   {path} {sha256(path)[:12]}" for path in files]
    return "\n".join(lines) + "\n"


def results_rows(runs):
    rows = {}
    for mode, run in runs.items():
        m, val = run["test_metrics"], epoch_validation(run["log_history"])
        rows[mode] = dict(val=min(e["loss"] for e in val), bleu=m["bleu"],
                          rougeL=m["rougeL"], meteor=m["meteor"], epochs=val)
    return rows


def results_tex(runs, sources_path):
    rows, count = results_rows(runs), runs[MODES[0]]["test_metrics"]["count"]
    cols = {k: bold_best({m: rows[m][k] for m in MODES}, f) for k, f in
            (("bleu", f2), ("rougeL", f3), ("meteor", f3))}
    body = "\n".join(f"    {MODE_NAMES[m]} & {f3(rows[m]['val'])} & {cols['bleu'][m]} & "
                     f"{cols['rougeL'][m]} & {cols['meteor'][m]} \\\\" for m in MODES)
    files = [p for m in MODES for p in runs[m]["paths"].values()]
    return header(sources_path, files) + rf"""\begin{{table}}[t]
  \caption{{Results on all {count:,} test examples. Validation loss is the token-level
    cross-entropy on the validation split at the end of the selected epoch. BLEU-4 is corpus-level
    SacreBLEU (0--100); ROUGE-L F1 and METEOR are means over examples (0--1). Each generated
    question is compared with the single SQuAD reference question. Best test score in bold.}}
  \label{{tab:results}}
  \centering
  \begin{{tabular}}{{lrrrr}}
    \toprule
    Model & Val.\ loss & BLEU-4 & ROUGE-L & METEOR \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}
\end{{table}}
"""


def tuning_tex(candidates, sources_path):
    varying = varying_keys(candidates)
    names = dict(learning_rate="Learning rate", epochs="Epochs", batch_size="Batch size",
                 gradient_accumulation_steps="Grad.\\ accum.", weight_decay="Weight decay")
    lines = []
    for mode in MODES:
        for c in sorted((c for c in candidates if c["mode"] == mode),
                        key=lambda c: [json.dumps(c["config"].get(k)) for k in varying]):
            cells = [MODE_NAMES[mode]] + [f"{c['config'].get(k):g}" for k in varying]
            loss = f3(c["loss"])
            cells.append(r"\textbf{" + loss + "}" if c["selected"] else loss)
            lines.append("    " + " & ".join(cells) + r" \\")
        lines.append(r"    \midrule")
    lines.pop()
    spec = "l" + "r" * (len(varying) + 1)
    head = " & ".join(["Model"] + [names[k] for k in varying] + [r"Val.\ loss"])
    files = [p for c in candidates for p in c["paths"]]
    return header(sources_path, files) + rf"""\begin{{table}}[t]
  \caption{{Hyperparameter search on the validation split. Each row is a separate fine-tuning
    run; the checkpoint with the lowest validation loss (bold) was selected for each model.
    The test split was not used for any choice.}}
  \label{{tab:tuning}}
  \centering
  \begin{{tabular}}{{{spec}}}
    \toprule
    {head} \\
    \midrule
{chr(10).join(lines)}
    \bottomrule
  \end{{tabular}}
\end{{table}}
"""


def qualitative_rows(summary):
    rows = []
    for criterion in CRITERIA:
        counts = {m: summary["models"][m]["score_counts"][criterion] for m in MODES}
        rows.append((criterion.capitalize() + " (0 / 1 / 2)",
                     {m: " / ".join(str(counts[m][s]) for s in ("0", "1", "2")) for m in MODES}))
    rows.append(("All three scored 2", {m: str(summary["models"][m]["fully_acceptable"])
                                        for m in MODES}))
    rows.append(("Targets the given answer",
                 {m: str(summary["models"][m]["targets_supplied_answer_yes"]) for m in MODES}))
    return rows


def p_value(pv, tex=True):
    """Three significant figures; below 0.001 as a power of ten (9.85\\times10^{-5} in LaTeX)."""
    if pv >= 1e-3:
        return f"{pv:.3g}"
    mantissa, exponent = f"{pv:.2e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}" if tex else f"{mantissa}e{int(exponent)}"


def preference_text(summary, tex=True):
    p, pv = summary["pairwise_preference"], summary["sign_test_two_sided_p"]
    if pv is None:
        test = "no decisive preferences"
    else:
        value = p_value(pv, tex)
        test = f"two-sided sign test $p = {value}$" if tex else f"two-sided sign test p = {value}"
    return (f"answer-agnostic {p['answer_agnostic']}, answer-aware {p['answer_aware']}, "
            f"tie {p['tie']}, neither {p['neither']} ({test})")


def qualitative_tex(summary, summary_path, sources_path):
    n = summary["examples"]
    body = "\n".join(f"    {label} & {v['answer_agnostic']} & {v['answer_aware']} \\\\"
                     for label, v in qualitative_rows(summary))
    return header(sources_path, [summary_path]) + rf"""\begin{{table}}[t]
  \caption{{Human ratings of the {n} questions from each model on a sample of {n} test
    examples fixed before any test outputs were viewed. Each criterion is scored 0--2 and shown
    as counts of 0 / 1 / 2. The two questions for each example were rated blind, labelled A
    and B in random order. Preferred question: {preference_text(summary)}.}}
  \label{{tab:qualitative}}
  \centering
  \begin{{tabular}}{{lcc}}
    \toprule
    & Answer-agnostic & Answer-aware \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}
\end{{table}}
"""


MD_NAMES = dict(learning_rate="Learning rate", epochs="Epochs", batch_size="Batch size",
                gradient_accumulation_steps="Gradient accumulation", weight_decay="Weight decay")
QT_COLUMNS = (("reference", "Reference"), ("answer_agnostic", "Answer-agnostic"),
              ("answer_aware", "Answer-aware"))


def question_types_tex(qt, sources_path):
    body = "\n".join(f"    \\emph{{{t}}} & " + " & ".join(f"{qt['pct'][k][t]:.1f}"
                                                         for k, _ in QT_COLUMNS) + r" \\"
                     for t in qt["order"])
    distinct = " & ".join(f"{qt['distinct'][k]:,}" for k, _ in QT_COLUMNS)
    return header(sources_path, qt["paths"]) + rf"""\begin{{table}}[t]
  \caption{{Question types (first question word) as a percentage of the {qt['examples']:,} test
    examples, for the SQuAD reference questions and each model's generated questions. The last
    row counts distinct question strings; the test set has {qt['passages']:,} passages, and with
    deterministic decoding the answer-agnostic model receives the same input for every question
    on a passage.}}
  \label{{tab:question-types}}
  \centering
  \begin{{tabular}}{{lrrr}}
    \toprule
    Type (\%) & Reference & Answer-agnostic & Answer-aware \\
    \midrule
{body}
    \midrule
    Distinct questions & {distinct} \\
    \bottomrule
  \end{{tabular}}
\end{{table}}
"""


def results_md(runs, candidates, summary, qt=None):
    rows, count = results_rows(runs), runs[MODES[0]]["test_metrics"]["count"]
    out = [f"Test results on all {count:,} test examples (single SQuAD reference question).", "",
           "| Model | Validation loss | BLEU-4 (0-100) | ROUGE-L F1 (0-1) | METEOR (0-1) |",
           "| --- | ---: | ---: | ---: | ---: |"]
    out += [f"| {MODE_NAMES[m]} | {f3(rows[m]['val'])} | {f2(rows[m]['bleu'])} | "
            f"{f3(rows[m]['rougeL'])} | {f3(rows[m]['meteor'])} |" for m in MODES]
    out += ["", "Validation loss at the end of each epoch:", "",
            "| Model | " + " | ".join(f"Epoch {e['epoch']:g}" for e in rows[MODES[0]]["epochs"])
            + " |", "| --- |" + " ---: |" * len(rows[MODES[0]]["epochs"])]
    out += [f"| {MODE_NAMES[m]} | " + " | ".join(f3(e["loss"]) for e in rows[m]["epochs"]) + " |"
            for m in MODES]
    if candidates:
        varying = varying_keys(candidates)
        out += ["", "Hyperparameter search (validation loss; selected run in bold):", "",
                "| Model | " + " | ".join(MD_NAMES.get(k, k) for k in varying)
                + " | Validation loss |",
                "| --- |" + " ---: |" * (len(varying) + 1)]
        for c in sorted(candidates, key=lambda c: (MODES.index(c["mode"]),
                                                   [c["config"].get(k) for k in varying])):
            loss = f"**{f3(c['loss'])}**" if c["selected"] else f3(c["loss"])
            out.append(f"| {MODE_NAMES[c['mode']]} | "
                       + " | ".join(f"{c['config'].get(k):g}" for k in varying) + f" | {loss} |")
    if qt:
        out += ["", "Question types, % of test examples (first question word):", "",
                "| Type | Reference | Answer-agnostic | Answer-aware |",
                "| --- | ---: | ---: | ---: |"]
        out += [f"| {t} | " + " | ".join(f"{qt['pct'][k][t]:.1f}" for k, _ in QT_COLUMNS) + " |"
                for t in qt["order"]]
        out.append("| distinct questions | "
                   + " | ".join(f"{qt['distinct'][k]:,}" for k, _ in QT_COLUMNS) + " |")
    if summary:
        out += ["", f"Human ratings on {summary['examples']} frozen test examples "
                "(counts of scores 0 / 1 / 2):", "",
                "| | Answer-agnostic | Answer-aware |", "| --- | :---: | :---: |"]
        out += [f"| {label} | {v['answer_agnostic']} | {v['answer_aware']} |"
                for label, v in qualitative_rows(summary)]
        out += ["", "Preferred question: " + preference_text(summary, tex=False) + "."]
    return "\n".join(out) + "\n"


def csv_rows(runs, notes):
    out = []
    for mode in MODES:
        run = runs[mode]
        cfg, m = run["run_config"], run["test_metrics"]
        best = min(epoch_validation(run["log_history"]), key=lambda e: e["loss"])
        note = (f"lr {cfg['learning_rate']:g}; {cfg['epochs']} epochs; selected epoch "
                f"{best['epoch']:g} (val loss {best['loss']:.4f}); "
                f"{run['provenance']['parameters']:,} parameters; n={m['count']}")
        out.append(dict(run=run["name"], mode=mode, seed=cfg["seed"], bleu_0_100=f"{m['bleu']:.4f}",
                        rougeL_0_1=f"{m['rougeL']:.6f}", meteor_0_1=f"{m['meteor']:.6f}",
                        notes="; ".join([note] + notes)))
    return out


# ----------------------------------------------------------------------------- main

def build(sources_path, csv_path, tables_dir, test_split=None):
    sources_path = Path(sources_path)
    sources = load(sources_path)
    base = Path(sources.get("base_dir", "."))
    test_split = Path(test_split or base / sources.get("test_split", "data/processed/test.jsonl"))
    runs = load_runs(sources, base)
    notes = check_runs(runs, count_lines(test_split))
    candidates = []
    if sources.get("tuning"):
        candidates, tuning_notes = check_tuning(sources["tuning"], runs, base)
        notes += tuning_notes
        if not varying_keys(candidates):
            notes.append("Every tuning candidate uses the same settings: no search to tabulate")
            candidates = []
    summary_path = sources.get("qualitative_summary")
    summary = load(base / summary_path) if summary_path else None
    if summary and summary["examples"] < 1:
        raise ValueError("The qualitative summary has no examples")

    qt = question_types(runs, test_split, base)

    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    written = {"results.tex": results_tex(runs, sources_path),
               "results.md": results_md(runs, candidates, summary, qt)}
    if qt:
        written["question_types.tex"] = question_types_tex(qt, sources_path)
    if candidates:
        written["tuning.tex"] = tuning_tex(candidates, sources_path)
    if summary:
        written["qualitative.tex"] = qualitative_tex(summary, base / summary_path, sources_path)
    for name, text in written.items():
        (tables_dir / name).write_text(text, encoding="utf-8")
    outputs = [str(tables_dir / n) for n in written]
    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(csv_rows(runs, notes))
        outputs.insert(0, str(csv_path))
    files = ([test_split] + [p for m in MODES for p in runs[m]["paths"].values()]
             + [p for c in candidates for p in c["paths"]]
             + ([base / summary_path] if summary else []) + (qt["paths"] if qt else []))
    write_json(tables_dir / "sources.json", dict(
        generated=datetime.date.today().isoformat(), manifest=str(sources_path),
        notes=notes, files={str(p): sha256(p) for p in files},
        outputs=outputs))
    return notes, outputs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", default="reports/results_sources.json")
    p.add_argument("--csv", help="Also write a results CSV in the reports/results.csv format "
                   "(off by default: that file is maintained with the run records)")
    p.add_argument("--tables-dir", default="reports/tables")
    p.add_argument("--test-split", help="Override the manifest's test_split path")
    args = p.parse_args(argv)
    try:
        notes, outputs = build(args.sources, args.csv, args.tables_dir, args.test_split)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise SystemExit(f"Not written: {exc}") from exc
    for note in notes:
        print("NOTE:", note)
    print("Wrote " + ", ".join(outputs))


if __name__ == "__main__":
    main()
