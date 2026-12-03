"""Blinded human evaluation of generated questions on a frozen sample of held-out examples.

The protocol is described in reports/qualitative/protocol.md. Subcommands, in order of use:

  sample     freeze the example IDs to review, before any predictions are viewed
  pilot      write clearly labelled dummy predictions on validation rows to rehearse the rubric
  prepare    join both models' predictions to the split by ID and write a blinded scoring sheet
             plus a separate key that maps labels A/B back to the two models
  unblind    validate a completed scoring sheet and map A/B back to the two models
  summarize  count score levels, preferences and failure tags; report agreement between
             two reviewers when a second record is given
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import random
import secrets
import subprocess
from collections import Counter
from pathlib import Path
from qg.common import MODES, read_jsonl, write_json, write_jsonl
from qg.data.stats import question_type

PROTOCOL_VERSION = "1.1"
CRITERIA = ("relevance", "answerability", "grammar")
SCORES = (0, 1, 2)
LABELS = ("A", "B")
PREFERENCES = ("A", "B", "tie", "neither")
FAILURE_TAGS = (
    "unanswerable",
    "wrong_target_answer",
    "unsupported_or_hallucinated",
    "ambiguous_or_underspecified",
    "too_broad",
    "duplicate_or_near_copy",
    "fragment_or_ungrammatical",
    "awkward_but_understandable",
    "truncation_related",
    "wrong_entity_or_relation",
    "repeats_answer_in_question",
    "valid_alternative_to_reference",
    "other",
)
# A tag that contradicts a top score is reported as a warning, not an error.
CONTRADICTIONS = (("answerability", "unanswerable"), ("grammar", "fragment_or_ungrammatical"),
                  ("relevance", "unsupported_or_hallucinated"))
SHEET_NAME, VIEW_NAME, KEY_NAME = "scoring_sheet.csv", "scoring_view.md", "blind_key.json"


# ----------------------------------------------------------------------------- helpers

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def index_by_id(rows, what):
    index = {}
    for row in rows:
        if row["id"] in index:
            raise ValueError(f"Duplicate ID {row['id']!r} in {what}")
        index[row["id"]] = row
    return index


def refuse_overwrite(path, force):
    if Path(path).exists() and not force:
        raise SystemExit(f"{path} already exists; it is frozen. Pass --force only if you are "
                         "certain no predictions have been viewed or no scoring has started.")


def sheet_columns():
    columns = ["item", "example_id", "passage", "target_answer", "question_A", "question_B"]
    for label in LABELS:
        columns += [f"{label}_{c}_0_2" for c in CRITERIA]
        columns += [f"{label}_targets_answer_yes_no", f"{label}_failure_tags"]
    return columns + ["preference_A_B_tie_neither", "notes", "reviewer", "review_date",
                      "reference_question"]


def record_columns():
    columns = ["example_id", "passage", "target_answer", "reference_question",
               "answer_agnostic_prediction", "answer_aware_prediction"]
    for prefix in ("agnostic", "aware"):
        columns += [f"{prefix}_{c}_0_2" for c in CRITERIA]
        columns += [f"{prefix}_targets_supplied_answer_yes_no", f"{prefix}_failure_tags"]
    return columns + ["pairwise_preference", "human_notes", "reviewer", "review_date",
                      "answer_agnostic_label"]


def read_csv(path):
    # utf-8-sig accepts files saved with or without a byte-order mark (Excel adds one).
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, columns, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------------------- sample

def select_sample(rows, size, seed):
    """Draw `size` distinct passages at random, then one example from each.

    One example per passage: the answer-agnostic model sees the same input for every question
    on a passage, so two sampled questions from one passage would score the same output twice.
    """
    by_passage = {}
    for row in rows:
        by_passage.setdefault(row["context"], []).append(row)
    passages = list(by_passage)
    if not 0 < size <= len(passages):
        raise ValueError(f"size must be between 1 and the number of passages ({len(passages)})")
    rng = random.Random(seed)
    chosen = rng.sample(passages, size)
    return [rng.choice(sorted(by_passage[p], key=lambda r: r["id"])) for p in chosen]


def composition(rows):
    types = Counter(question_type(r["question"]) for r in rows)
    return dict(examples=len(rows), articles=len({r["title"] for r in rows}),
                passages=len({r["context"] for r in rows}),
                reference_question_type_pct={k: round(100 * v / len(rows), 1)
                                             for k, v in types.most_common()})


def cmd_sample(args):
    refuse_overwrite(args.output, args.force)
    expected = json.loads(Path(args.stats).read_text())["split_sha256"][args.split]
    actual = sha256(args.input)
    if actual != expected:
        raise SystemExit(f"{args.input} has SHA-256 {actual}, but {args.stats} records "
                         f"{expected} for the {args.split} split. Rebuild the processed data.")
    rows = read_jsonl(args.input)
    index_by_id(rows, args.input)
    sample = select_sample(rows, args.size, args.seed)
    write_json(args.output, dict(
        protocol_version=PROTOCOL_VERSION, created=datetime.date.today().isoformat(),
        split=args.split, source=str(args.input), source_sha256=actual, seed=args.seed,
        size=args.size, git_commit=git_commit(),
        method=("Seeded simple random sample of distinct passages (random.Random(seed).sample "
                "over passages in file order), then one example per chosen passage drawn with "
                "the same generator from that passage's examples sorted by ID. No "
                "stratification. Drawn before any model predictions were viewed."),
        sample_composition=composition(sample),
        split_composition=composition(rows),
        ids=[r["id"] for r in sample]))
    print(f"Froze {len(sample)} {args.split} IDs in {args.output}")


# ----------------------------------------------------------------------------- pilot

def cmd_pilot(args):
    manifest = json.loads(Path(args.sample).read_text())
    if manifest["split"] == "test":
        raise SystemExit("Pilot rows must come from a non-test split (use validation).")
    rows = read_jsonl(args.references)
    if sha256(args.references) != manifest["source_sha256"]:
        raise SystemExit("Reference file does not match the pilot sample manifest")
    index = index_by_id(rows, args.references)
    rng = random.Random(args.seed)
    out = {mode: [] for mode in MODES}
    for example_id in manifest["ids"]:
        row = index[example_id]
        others = [r for r in rows if r["title"] == row["title"] and r["context"] != row["context"]]
        distractor = rng.choice(others or [r for r in rows if r["context"] != row["context"]])
        variants = [row["question"], distractor["question"]]
        rng.shuffle(variants)
        for mode, text in zip(MODES, variants):
            out[mode].append(dict(id=example_id, prediction=text, reference=row["question"],
                                  mode=mode, dummy=True))
    for mode in MODES:
        path = Path(args.output_dir) / f"{mode}.PILOT_DUMMY.jsonl"
        write_jsonl(path, out[mode])
        print(f"Wrote dummy pilot predictions (not model outputs): {path}")


# ----------------------------------------------------------------------------- prepare

def check_predictions(rows, mode, references, needed_ids, pilot, allow_partial, path):
    """Validate one prediction file against the reference split and return {id: question}."""
    index = index_by_id(rows, path)
    unknown = index.keys() - references.keys()
    if unknown:
        raise ValueError(f"{path}: {len(unknown)} IDs are not in the reference split")
    missing = (needed_ids if allow_partial else references.keys()) - index.keys()
    if missing:
        raise ValueError(f"{path}: {len(missing)} required IDs have no prediction "
                         f"(e.g. {sorted(missing)[0]!r})")
    for example_id, row in index.items():
        if row.get("mode") != mode:
            raise ValueError(f"{path}: row {example_id!r} has mode {row.get('mode')!r}, "
                             f"expected {mode!r}")
        if row.get("reference") != references[example_id]["question"]:
            raise ValueError(f"{path}: reference for {example_id!r} differs from the split")
        if not isinstance(row.get("prediction"), str):
            raise ValueError(f"{path}: row {example_id!r} has no string prediction")
        if row.get("dummy") and not pilot:
            raise ValueError(f"{path}: contains dummy rows; dummy predictions are only "
                             "allowed with --pilot")
    return {i: index[i]["prediction"] for i in needed_ids}


def compare_meta(paths, *, pilot=False):
    """Check that both runs were decoded the same way, using generate.py's .meta.json files."""
    metas = {}
    for mode, path in paths.items():
        meta_path = Path(str(path) + ".meta.json")
        if not meta_path.exists():
            message = f"No {meta_path}; decoding settings could not be compared"
            if pilot:
                return [message]
            raise ValueError(message)
        metas[mode] = json.loads(meta_path.read_text())
    fields = dict(num_beams=lambda m: m.get("cli", {}).get("num_beams"),
                  input_file=lambda m: Path(m.get("cli", {}).get("input") or "").name,
                  model_name=lambda m: m.get("config", {}).get("model_name"),
                  max_source_length=lambda m: m.get("config", {}).get("max_source_length"),
                  max_target_length=lambda m: m.get("config", {}).get("max_target_length"))
    settings = {mode: {key: read(meta) for key, read in fields.items()}
                for mode, meta in metas.items()}
    for mode, values in settings.items():
        missing = [key for key, value in values.items() if value is None or value == ""]
        if missing:
            raise ValueError(f"{paths[mode]}.meta.json is missing settings: {', '.join(missing)}")
    mismatched = {key: {mode: values[key] for mode, values in settings.items()}
                  for key in fields if len({values[key] for values in settings.values()}) > 1}
    if mismatched:
        raise ValueError(f"Runs are not comparable; settings differ: {mismatched}")
    for mode, meta in metas.items():
        if meta["config"].get("mode") != mode:
            raise ValueError(f"{paths[mode]}.meta.json records mode {meta['config'].get('mode')!r}")
    return []


def blind_labels(n, seed):
    """Balanced random assignment: which label (A or B) the answer-agnostic question gets."""
    labels = ["A"] * math.ceil(n / 2) + ["B"] * (n // 2)
    random.Random(seed).shuffle(labels)
    return labels


def cmd_prepare(args):
    manifest = json.loads(Path(args.sample).read_text())
    if args.pilot and manifest["split"] == "test":
        raise SystemExit("--pilot cannot be used with the test sample")
    if not args.pilot and manifest["split"] != "test":
        raise SystemExit("Real evaluation must use the frozen test sample")
    references_path = args.references or manifest["source"]
    if sha256(references_path) != manifest["source_sha256"]:
        raise SystemExit(f"{references_path} does not match the sample manifest's hash")
    out_dir = Path(args.output_dir)
    for name in (SHEET_NAME, KEY_NAME):
        refuse_overwrite(out_dir / name, args.force)
    references = index_by_id(read_jsonl(references_path), references_path)
    ids = manifest["ids"]
    if set(ids) - references.keys():
        raise SystemExit("Sample IDs are missing from the reference split")
    paths = dict(answer_agnostic=args.agnostic, answer_aware=args.aware)
    # Pilot files only cover the pilot sample, so --pilot implies --allow-partial.
    partial = args.allow_partial or args.pilot
    preds = {mode: check_predictions(read_jsonl(path), mode, references, set(ids), args.pilot,
                                     partial, path)
             for mode, path in paths.items()}
    notes = compare_meta(paths, pilot=args.pilot)
    for note in notes:
        print("WARNING:", note)
    blind_seed = args.blind_seed if args.blind_seed is not None else secrets.randbits(32)
    sheet, view, items = [], [], []
    for item, (example_id, agnostic_label) in enumerate(zip(ids, blind_labels(len(ids),
                                                                                blind_seed)), 1):
        ref = references[example_id]
        by_label = {agnostic_label: preds["answer_agnostic"][example_id],
                    ("B" if agnostic_label == "A" else "A"): preds["answer_aware"][example_id]}
        sheet.append(dict({c: "" for c in sheet_columns()}, item=item, example_id=example_id,
                          passage=ref["context"], target_answer=ref["answer"],
                          question_A=by_label["A"], question_B=by_label["B"],
                          reference_question=ref["question"]))
        items.append(dict(item=item, example_id=example_id, answer_agnostic_label=agnostic_label,
                          question_A=by_label["A"], question_B=by_label["B"],
                          passage=ref["context"], target_answer=ref["answer"],
                          reference_question=ref["question"]))
        view.append(f"## Item {item} (`{example_id}`)\n\n**Passage.** {ref['context']}\n\n"
                    f"**Target answer.** {ref['answer']}\n\n"
                    f"**Question A.** {by_label['A']}\n\n**Question B.** {by_label['B']}\n\n"
                    f"<details><summary>Reference question (open only after scoring A and B)"
                    f"</summary>\n\n{ref['question']}\n\n</details>\n")
    pilot_banner = ("PILOT ONLY: dummy questions, not model outputs. Never use in results.\n\n"
                    if args.pilot else "")
    write_csv(out_dir / SHEET_NAME, sheet_columns(), sheet)
    (out_dir / VIEW_NAME).write_text(f"# Scoring view ({len(ids)} items)\n\n{pilot_banner}"
                                     "Score in scoring_sheet.csv. Do not open blind_key.json "
                                     "until every row is scored.\n\n" + "\n".join(view),
                                     encoding="utf-8")
    write_json(out_dir / KEY_NAME, dict(
        protocol_version=PROTOCOL_VERSION, created=datetime.date.today().isoformat(),
        pilot=args.pilot, sample_sha256=sha256(args.sample), references=str(references_path),
        predictions={mode: dict(path=str(p), sha256=sha256(p)) for mode, p in paths.items()},
        warnings=notes, blind_seed=blind_seed, items=items))
    print(f"Wrote {out_dir / SHEET_NAME}, {out_dir / VIEW_NAME} and {out_dir / KEY_NAME} "
          "(do not open the key until scoring is finished)")


# ----------------------------------------------------------------------------- unblind

def parse_tags(value):
    return [t.strip().lower() for t in value.replace(",", ";").split(";") if t.strip()]


def validate_sheet(rows, key):
    """Return (errors, warnings) for a completed scoring sheet checked against its key."""
    errors, warnings = [], []
    items = {str(i["item"]): i for i in key["items"]}
    seen = Counter(r.get("item", "").strip() for r in rows)
    errors += [f"item {i} appears {n} times" for i, n in seen.items() if n > 1]
    errors += [f"item {i} is missing" for i in items if i not in seen]
    errors += [f"item {i!r} is not in the key" for i in seen if i not in items]
    for row in rows:
        item = row.get("item", "").strip()
        expected = items.get(item)
        if expected is None:
            continue
        where = f"item {item}"
        for field in ("example_id", "question_A", "question_B", "passage",
                      "target_answer", "reference_question"):
            if field in expected and (row.get(field) or "").strip() != str(expected[field]).strip():
                errors.append(f"{where}: {field} was changed after the sheet was prepared")
        for label in LABELS:
            scores = {}
            for criterion in CRITERIA:
                value = row.get(f"{label}_{criterion}_0_2", "").strip()
                if value not in {str(s) for s in SCORES}:
                    errors.append(f"{where}: {label} {criterion} must be 0, 1 or 2 (got {value!r})")
                scores[criterion] = value
            if row.get(f"{label}_targets_answer_yes_no", "").strip().lower() not in ("yes", "no"):
                errors.append(f"{where}: {label} targets_answer must be yes or no")
            tags = parse_tags(row.get(f"{label}_failure_tags", ""))
            unknown = [t for t in tags if t not in FAILURE_TAGS]
            if unknown:
                errors.append(f"{where}: {label} has unknown failure tags {unknown}")
            if "other" in tags and not row.get("notes", "").strip():
                errors.append(f"{where}: {label} uses tag 'other' without an explanation in notes")
            warnings += [f"{where}: {label} {c} is 2 but tagged {t}"
                         for c, t in CONTRADICTIONS if scores.get(c) == "2" and t in tags]
        if row.get("preference_A_B_tie_neither", "").strip() not in PREFERENCES:
            errors.append(f"{where}: preference must be one of {PREFERENCES}")
        if not row.get("reviewer", "").strip():
            errors.append(f"{where}: reviewer is empty")
        try:
            datetime.date.fromisoformat(row.get("review_date", "").strip())
        except ValueError:
            errors.append(f"{where}: review_date must be YYYY-MM-DD")
    return errors, warnings


def unblind_rows(rows, key):
    items = {str(i["item"]): i for i in key["items"]}
    out = []
    for row in sorted(rows, key=lambda r: int(r["item"])):
        agnostic = items[row["item"].strip()]["answer_agnostic_label"]
        label_of = dict(agnostic=agnostic, aware="B" if agnostic == "A" else "A")
        preference = row["preference_A_B_tie_neither"].strip()
        record = dict(example_id=row["example_id"].strip(), passage=row["passage"],
                      target_answer=row["target_answer"],
                      reference_question=row["reference_question"],
                      answer_agnostic_prediction=row[f"question_{label_of['agnostic']}"],
                      answer_aware_prediction=row[f"question_{label_of['aware']}"],
                      pairwise_preference={label_of["agnostic"]: "answer_agnostic",
                                           label_of["aware"]: "answer_aware"}.get(preference,
                                                                                    preference),
                      human_notes=row["notes"].strip(), reviewer=row["reviewer"].strip(),
                      review_date=row["review_date"].strip(), answer_agnostic_label=agnostic)
        for prefix, label in label_of.items():
            for criterion in CRITERIA:
                record[f"{prefix}_{criterion}_0_2"] = int(row[f"{label}_{criterion}_0_2"])
            record[f"{prefix}_targets_supplied_answer_yes_no"] = \
                row[f"{label}_targets_answer_yes_no"].strip().lower()
            record[f"{prefix}_failure_tags"] = ";".join(parse_tags(row[f"{label}_failure_tags"]))
        out.append(record)
    return out


def cmd_unblind(args):
    key = json.loads(Path(args.key).read_text())
    rows = read_csv(args.sheet)
    errors, warnings = validate_sheet(rows, key)
    for warning in warnings:
        print("WARNING:", warning)
    if errors:
        raise SystemExit("Scoring sheet is not complete or valid:\n  " + "\n  ".join(errors))
    write_csv(args.output, record_columns(), unblind_rows(rows, key))
    print(f"Unblinded {len(rows)} items into {args.output}"
          + (" (PILOT: dummy questions)" if key.get("pilot") else ""))


# ----------------------------------------------------------------------------- summarize

def sign_test(wins, losses):
    """Two-sided exact binomial (sign) test with p = 0.5 on decisive preferences."""
    n = wins + losses
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def kappa(a, b, categories, weighted=False):
    """Cohen's kappa; linear weights when `weighted` (for ordered categories)."""
    k, n = len(categories), len(a)
    pos = {c: i for i, c in enumerate(categories)}
    observed = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        observed[pos[x]][pos[y]] += 1
    rows = [sum(r) for r in observed]
    cols = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    weight = (lambda i, j: abs(i - j) / (k - 1)) if weighted else (lambda i, j: float(i != j))
    disagree = sum(weight(i, j) * observed[i][j] for i in range(k) for j in range(k)) / n
    chance = sum(weight(i, j) * rows[i] * cols[j] for i in range(k) for j in range(k)) / n ** 2
    return None if chance == 0 else round(1 - disagree / chance, 3)


def summarize(records):
    n = len(records)
    models = {}
    for prefix, mode in (("agnostic", "answer_agnostic"), ("aware", "answer_aware")):
        scores = {c: [int(r[f"{prefix}_{c}_0_2"]) for r in records] for c in CRITERIA}
        tags = Counter(t for r in records for t in parse_tags(r[f"{prefix}_failure_tags"]))
        models[mode] = dict(
            score_counts={c: {str(s): v.count(s) for s in SCORES} for c, v in scores.items()},
            score_means={c: round(sum(v) / n, 3) for c, v in scores.items()},
            fully_acceptable=sum(all(scores[c][i] == 2 for c in CRITERIA) for i in range(n)),
            targets_supplied_answer_yes=sum(r[f"{prefix}_targets_supplied_answer_yes_no"]
                                            == "yes" for r in records),
            failure_tag_counts={t: tags[t] for t in FAILURE_TAGS if tags[t]},
            questions_without_tags=sum(not parse_tags(r[f"{prefix}_failure_tags"])
                                       for r in records))
    prefs = Counter(r["pairwise_preference"] for r in records)
    return dict(
        examples=n, reviewers=sorted({r["reviewer"] for r in records}), models=models,
        pairwise_preference={k: prefs[k] for k in ("answer_agnostic", "answer_aware", "tie",
                                                   "neither")},
        sign_test_two_sided_p=sign_test(prefs["answer_aware"], prefs["answer_agnostic"]),
        identical_predictions=sum(r["answer_agnostic_prediction"].strip()
                                  == r["answer_aware_prediction"].strip() for r in records),
        notes=["Scores are ordinal (0-2); report the counts, with means as secondary.",
               "fully_acceptable = relevance, answerability and grammar all scored 2.",
               "The sign test uses only decisive preferences (ties and 'neither' excluded)."])


def agreement(first, second):
    one = {r["example_id"]: r for r in first}
    two = {r["example_id"]: r for r in second}
    if one.keys() != two.keys():
        raise ValueError("The two reviewers' records cover different examples")
    ids = sorted(one)
    result = {}
    for prefix in ("agnostic", "aware"):
        for criterion in CRITERIA:
            field = f"{prefix}_{criterion}_0_2"
            a, b = [int(one[i][field]) for i in ids], [int(two[i][field]) for i in ids]
            result[field] = dict(exact_agreement=round(sum(x == y for x, y in zip(a, b)) / len(ids), 3),
                                 linear_weighted_kappa=kappa(a, b, SCORES, weighted=True))
        field = f"{prefix}_targets_supplied_answer_yes_no"
        a, b = [one[i][field] for i in ids], [two[i][field] for i in ids]
        result[field] = dict(exact_agreement=round(sum(x == y for x, y in zip(a, b)) / len(ids), 3),
                             kappa=kappa(a, b, ("yes", "no")))
    a = [one[i]["pairwise_preference"] for i in ids]
    b = [two[i]["pairwise_preference"] for i in ids]
    result["pairwise_preference"] = dict(
        exact_agreement=round(sum(x == y for x, y in zip(a, b)) / len(ids), 3),
        kappa=kappa(a, b, ("answer_agnostic", "answer_aware", "tie", "neither")))
    return result


def cmd_summarize(args):
    records = read_csv(args.records)
    summary = dict(protocol_version=PROTOCOL_VERSION, records=str(args.records),
                   records_sha256=sha256(args.records), **summarize(records))
    if args.second:
        summary["second_reviewer_records"] = str(args.second)
        summary["agreement"] = agreement(records, read_csv(args.second))
    write_json(args.output, summary)
    print(json.dumps(summary, indent=2))


# ----------------------------------------------------------------------------- CLI

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sample", help="freeze the example IDs to review")
    s.add_argument("--input", default="data/processed/test.jsonl")
    s.add_argument("--split", default="test", choices=("train", "validation", "test"))
    s.add_argument("--stats", default="reports/data_stats.json",
                   help="Records the expected SHA-256 of each processed split")
    s.add_argument("--size", type=int, default=50)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--output", default="reports/qualitative/sample_manifest.json")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_sample)

    s = sub.add_parser("pilot", help="dummy predictions on validation rows for a rubric pilot")
    s.add_argument("--sample", default="outputs/qualitative_pilot/sample_manifest.json")
    s.add_argument("--references", default="data/processed/validation.jsonl")
    s.add_argument("--output-dir", default="outputs/qualitative_pilot")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_pilot)

    s = sub.add_parser("prepare", help="join predictions by ID and write a blinded sheet")
    s.add_argument("--sample", default="reports/qualitative/sample_manifest.json")
    s.add_argument("--references", help="Defaults to the split recorded in the sample manifest")
    s.add_argument("--agnostic", default="outputs/answer_agnostic.jsonl")
    s.add_argument("--aware", default="outputs/answer_aware.jsonl")
    s.add_argument("--output-dir", default="outputs/qualitative")
    s.add_argument("--blind-seed", type=int, help="Default: a fresh random seed, saved in the key")
    s.add_argument("--allow-partial", action="store_true",
                   help="Accept prediction files that cover only the sampled IDs")
    s.add_argument("--pilot", action="store_true", help="Allow dummy rows on a non-test split")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("unblind", help="validate a scored sheet and map A/B to the models")
    s.add_argument("--sheet", default=f"outputs/qualitative/{SHEET_NAME}")
    s.add_argument("--key", default=f"outputs/qualitative/{KEY_NAME}")
    s.add_argument("--output", default="outputs/qualitative/scores_unblinded.csv")
    s.set_defaults(func=cmd_unblind)

    s = sub.add_parser("summarize", help="score counts, preferences, tags and agreement")
    s.add_argument("--records", default="outputs/qualitative/scores_unblinded.csv")
    s.add_argument("--second", help="A second reviewer's unblinded records, for agreement")
    s.add_argument("--output", default="reports/qualitative/summary.json")
    s.set_defaults(func=cmd_summarize)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
