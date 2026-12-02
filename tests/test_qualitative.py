import csv
import json
import re
import tempfile
import unittest
from pathlib import Path
from qg.common import write_jsonl
from qg.evaluation import qualitative as q

ROOT = Path(__file__).resolve().parents[1]


def split_rows(passages=6, per_passage=3):
    return [dict(id=f"id{p}_{k}", title=f"T{p % 2}", context=f"Passage {p} text.",
                 question=f"What is {p}-{k}?", answer=f"ans{p}{k}", answer_start=0)
            for p in range(passages) for k in range(per_passage)]


def predictions(rows, mode, **extra):
    return [dict(id=r["id"], prediction=f"Q-{mode.split('_')[1]} {r['id']}?", reference=r["question"],
                 mode=mode, **extra) for r in rows]


class Workspace:
    """Temporary split, stats file and frozen sample written through the real CLI."""

    def __init__(self, split="test", size=4):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.rows = split_rows()
        self.split_path = self.dir / f"{split}.jsonl"
        write_jsonl(self.split_path, self.rows)
        stats = self.dir / "stats.json"
        stats.write_text(json.dumps(dict(split_sha256={split: q.sha256(self.split_path)})))
        self.sample = self.dir / "sample.json"
        q.main(["sample", "--input", str(self.split_path), "--split", split, "--stats",
                str(stats), "--size", str(size), "--output", str(self.sample)])
        self.manifest = json.loads(self.sample.read_text())

    def write_predictions(self, agnostic=None, aware=None):
        paths = {}
        for mode, rows in (("answer_agnostic", agnostic), ("answer_aware", aware)):
            paths[mode] = self.dir / f"{mode}.jsonl"
            write_jsonl(paths[mode], rows if rows is not None else predictions(self.rows, mode))
            meta = dict(cli=dict(num_beams=4, input=str(self.split_path)),
                        config=dict(mode=mode, model_name="google-t5/t5-small",
                                    max_source_length=512, max_target_length=64))
            Path(str(paths[mode]) + ".meta.json").write_text(json.dumps(meta))
        return paths

    def prepare(self, paths, *extra):
        out = self.dir / "qual"
        q.main(["prepare", "--sample", str(self.sample), "--agnostic",
                str(paths["answer_agnostic"]), "--aware", str(paths["answer_aware"]),
                "--output-dir", str(out), "--blind-seed", "7", *extra])
        return out

    def close(self):
        self.tmp.cleanup()


def fill_sheet(sheet_path, edit=None):
    rows = q.read_csv(sheet_path)
    for row in rows:
        for label in q.LABELS:
            for criterion in q.CRITERIA:
                row[f"{label}_{criterion}_0_2"] = "2"
            row[f"{label}_targets_answer_yes_no"] = "yes"
        row["A_failure_tags"] = "too_broad; awkward_but_understandable"
        row["preference_A_B_tie_neither"] = "B"
        row.update(reviewer="R1", review_date="2026-12-04")
        if edit:
            edit(row)
    q.write_csv(sheet_path, q.sheet_columns(), rows)


class SampleTests(unittest.TestCase):
    def test_one_example_per_passage_and_reproducible(self):
        rows = split_rows()
        sample = q.select_sample(rows, 5, 42)
        self.assertEqual(len({r["context"] for r in sample}), 5)
        self.assertEqual(sample, q.select_sample(rows, 5, 42))
        with self.assertRaises(ValueError):
            q.select_sample(rows, 7, 42)

    def test_sample_rejects_wrong_hash_and_refuses_overwrite(self):
        ws = Workspace()
        try:
            self.assertEqual(len(ws.manifest["ids"]), 4)
            self.assertEqual(ws.manifest["source_sha256"], q.sha256(ws.split_path))
            with self.assertRaises(SystemExit):  # frozen: no silent re-draw
                q.main(["sample", "--input", str(ws.split_path), "--stats", "x",
                        "--output", str(ws.sample)])
            bad = ws.dir / "bad.json"
            bad.write_text(json.dumps(dict(split_sha256=dict(test="0" * 64))))
            with self.assertRaises(SystemExit):
                q.main(["sample", "--input", str(ws.split_path), "--stats", str(bad),
                        "--output", str(ws.dir / "other.json")])
        finally:
            ws.close()


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.ws = Workspace()

    def tearDown(self):
        self.ws.close()

    def test_join_by_id_ignores_row_order_and_blinds_both_models(self):
        agnostic = list(reversed(predictions(self.ws.rows, "answer_agnostic")))
        out = self.ws.prepare(self.ws.write_predictions(agnostic=agnostic))
        sheet = q.read_csv(out / q.SHEET_NAME)
        key = json.loads((out / q.KEY_NAME).read_text())
        self.assertEqual([r["example_id"] for r in sheet], self.ws.manifest["ids"])
        labels = [i["answer_agnostic_label"] for i in key["items"]]
        self.assertEqual(sorted(labels), ["A", "A", "B", "B"])  # balanced
        for row, item in zip(sheet, key["items"]):
            agnostic_q = row[f"question_{item['answer_agnostic_label']}"]
            self.assertEqual(agnostic_q, f"Q-agnostic {row['example_id']}?")
            source = {r["id"]: r for r in self.ws.rows}[row["example_id"]]
            self.assertEqual((row["passage"], row["target_answer"], row["reference_question"]),
                             (source["context"], source["answer"], source["question"]))
        for name in (q.SHEET_NAME, q.VIEW_NAME):  # nothing but the key reveals the models
            text = (out / name).read_text(encoding="utf-8-sig")
            self.assertFalse(re.search(r"answer_(agnostic|aware)|agnostic_label", text))

    def test_rejects_duplicate_missing_unknown_and_wrong_mode(self):
        good = predictions(self.ws.rows, "answer_agnostic")
        bad_cases = [good + good[:1], good[1:],
                     good + [dict(good[0], id="not_in_split")],
                     predictions(self.ws.rows, "answer_aware"),
                     [dict(good[0], reference="Changed?")] + good[1:],
                     [{k: v for k, v in good[0].items() if k != "reference"}] + good[1:]]
        for case in bad_cases:
            with self.subTest(case=len(case)), self.assertRaises(SystemExit):
                self.ws.prepare(self.ws.write_predictions(agnostic=case))

    def test_partial_files_need_flag_and_still_cover_sample(self):
        sampled = [r for r in self.ws.rows if r["id"] in self.ws.manifest["ids"]]
        paths = self.ws.write_predictions(agnostic=predictions(sampled, "answer_agnostic"))
        with self.assertRaises(SystemExit):
            self.ws.prepare(paths)
        self.ws.prepare(paths, "--allow-partial")
        missing_one = predictions(sampled[1:], "answer_agnostic")
        with self.assertRaises(SystemExit):
            self.ws.prepare(self.ws.write_predictions(agnostic=missing_one), "--allow-partial",
                            "--force")

    def test_dummy_rows_rejected_outside_pilot_and_pilot_rejected_on_test(self):
        dummy = predictions(self.ws.rows, "answer_agnostic", dummy=True)
        with self.assertRaises(SystemExit):
            self.ws.prepare(self.ws.write_predictions(agnostic=dummy))
        with self.assertRaises(SystemExit):
            self.ws.prepare(self.ws.write_predictions(agnostic=dummy), "--pilot")

    def test_decoding_settings_must_match(self):
        paths = self.ws.write_predictions()
        for mode, beams in (("answer_agnostic", 4), ("answer_aware", 1)):
            meta = dict(cli=dict(num_beams=beams, input="data/processed/test.jsonl"),
                        config=dict(mode=mode, model_name="google-t5/t5-small",
                                    max_source_length=512, max_target_length=64))
            Path(str(paths[mode]) + ".meta.json").write_text(json.dumps(meta))
        with self.assertRaises(SystemExit):
            self.ws.prepare(paths)

    def test_real_evaluation_requires_complete_decoding_metadata(self):
        paths = self.ws.write_predictions()
        meta_path = Path(str(paths["answer_aware"]) + ".meta.json")
        complete = json.loads(meta_path.read_text())
        meta_path.unlink()
        with self.assertRaisesRegex(SystemExit, "decoding settings could not be compared"):
            self.ws.prepare(paths)
        del complete["cli"]["num_beams"]
        meta_path.write_text(json.dumps(complete))
        with self.assertRaisesRegex(SystemExit, "missing settings: num_beams"):
            self.ws.prepare(paths)

    def test_existing_sheet_is_not_overwritten(self):
        paths = self.ws.write_predictions()
        self.ws.prepare(paths)
        with self.assertRaises(SystemExit):
            self.ws.prepare(paths)


class UnblindAndSummaryTests(unittest.TestCase):
    def setUp(self):
        self.ws = Workspace()
        self.out = self.ws.prepare(self.ws.write_predictions())
        self.sheet, self.key = self.out / q.SHEET_NAME, self.out / q.KEY_NAME

    def tearDown(self):
        self.ws.close()

    def unblind(self):
        target = self.out / "records.csv"
        q.main(["unblind", "--sheet", str(self.sheet), "--key", str(self.key),
                "--output", str(target)])
        return target

    def test_incomplete_or_invalid_sheet_is_rejected(self):
        with self.assertRaises(SystemExit):
            self.unblind()  # blank sheet
        edits = [lambda r: r.update(A_relevance_0_2="3"),
                 lambda r: r.update(B_failure_tags="made_up_tag"),
                 lambda r: r.update(B_failure_tags="other"),
                 lambda r: r.update(preference_A_B_tie_neither="aware"),
                 lambda r: r.update(review_date="12/04/2026"),
                 lambda r: r.update(question_A="Edited?"),
                 lambda r: r.update(passage="Edited passage"),
                 lambda r: r.update(target_answer="Edited answer"),
                 lambda r: r.update(reference_question="Edited reference?")]
        for edit in edits:
            with self.subTest():
                fill_sheet(self.sheet, edit)
                with self.assertRaises(SystemExit):
                    self.unblind()

    def test_unblind_maps_labels_to_models_and_summary_counts(self):
        fill_sheet(self.sheet)
        key = json.loads(self.key.read_text())
        records = q.read_csv(self.unblind())
        self.assertEqual(list(records[0]), q.record_columns())
        for record, item in zip(records, key["items"]):
            label = item["answer_agnostic_label"]
            self.assertTrue(record["answer_agnostic_prediction"].startswith("Q-agnostic"))
            # Label A always got the tags and B always won, whichever model they were.
            expected_tags = "too_broad;awkward_but_understandable"
            self.assertEqual(record["agnostic_failure_tags"], expected_tags if label == "A" else "")
            self.assertEqual(record["pairwise_preference"],
                             "answer_agnostic" if label == "B" else "answer_aware")
        summary = q.summarize(records)
        self.assertEqual(summary["examples"], 4)
        self.assertEqual(summary["pairwise_preference"],
                         dict(answer_agnostic=2, answer_aware=2, tie=0, neither=0))
        self.assertEqual(summary["sign_test_two_sided_p"], 1.0)
        agnostic = summary["models"]["answer_agnostic"]
        self.assertEqual(agnostic["score_counts"]["relevance"], {"0": 0, "1": 0, "2": 4})
        self.assertEqual(agnostic["fully_acceptable"], 4)
        self.assertEqual(agnostic["failure_tag_counts"],
                         dict(too_broad=2, awkward_but_understandable=2))
        agreement = q.agreement(records, records)
        self.assertEqual(agreement["pairwise_preference"]["exact_agreement"], 1.0)


class StatisticsTests(unittest.TestCase):
    def test_sign_test(self):
        self.assertIsNone(q.sign_test(0, 0))
        self.assertAlmostEqual(q.sign_test(10, 0), 2 / 1024)
        self.assertEqual(q.sign_test(3, 3), 1.0)

    def test_kappa(self):
        self.assertEqual(q.kappa([0, 1, 2, 2], [0, 1, 2, 2], q.SCORES, weighted=True), 1.0)
        # Classic 2x2 example: po = 0.7, pe = 0.5 -> kappa = 0.4
        a = ["yes"] * 5 + ["no"] * 5
        b = ["yes"] * 4 + ["no"] + ["no"] * 3 + ["yes"] * 2
        self.assertEqual(q.kappa(a, b, ("yes", "no")), 0.4)


class ProtocolDocumentTests(unittest.TestCase):
    def test_protocol_lists_exactly_the_code_tags_and_version(self):
        text = (ROOT / "reports" / "qualitative" / "protocol.md").read_text(encoding="utf-8")
        section = text.split("Failure tags\n", 1)[1].split("\n## ", 1)[0]
        self.assertEqual(tuple(re.findall(r"^\| `([a-z_]+)` \|", section, re.M)), q.FAILURE_TAGS)
        self.assertIn(f"Protocol version: {q.PROTOCOL_VERSION}", text)

    def test_frozen_sample_is_one_per_passage_and_matches_recorded_test_hash(self):
        manifest = json.loads((ROOT / "reports" / "qualitative" / "sample_manifest.json")
                              .read_text())
        stats = json.loads((ROOT / "reports" / "data_stats.json").read_text())
        self.assertEqual(manifest["split"], "test")
        self.assertEqual(manifest["source_sha256"], stats["split_sha256"]["test"])
        self.assertEqual(len(manifest["ids"]), manifest["size"])
        self.assertEqual(len(set(manifest["ids"])), manifest["size"])
        self.assertEqual(manifest["sample_composition"]["passages"], manifest["size"])


if __name__ == "__main__":
    unittest.main()
