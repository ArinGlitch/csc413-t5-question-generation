import csv
import json
import tempfile
import unittest
from pathlib import Path
from qg.evaluation import report_figures, results

MODES = ("answer_agnostic", "answer_aware")
CONFIG = dict(model_name="google-t5/t5-small", seed=42, data_dir="data/processed",
              max_source_length=512, max_target_length=64, learning_rate=3e-4, batch_size=8,
              gradient_accumulation_steps=2, epochs=3, weight_decay=0.01)


def history(val_losses, start=3.0):
    """Synthetic Trainer log: training loss every 10 steps, one evaluation per epoch, then the
    extra evaluation train.py runs after reloading the best checkpoint."""
    rows, step = [], 0
    for epoch, val in enumerate(val_losses, 1):
        for k in range(1, 6):
            step += 10
            rows.append(dict(epoch=epoch - 1 + k / 5, step=step, loss=start - step / 100))
        rows.append(dict(epoch=float(epoch), step=step, eval_loss=val))
    rows.append(dict(epoch=float(len(val_losses)), step=step, eval_loss=val_losses[-1] + 0.001))
    return rows


class Workspace:
    """Two synthetic final runs plus a test split, written as the real pipeline writes them."""

    def __init__(self, test_rows=5):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.test_rows = [dict(id=f"x{i}", context=f"Passage {i // 2}.",
                               question=("What is it?" if i % 2 else "Who did it?"))
                          for i in range(test_rows)]
        (self.dir / "test.jsonl").write_text("".join(json.dumps(r) + "\n"
                                                     for r in self.test_rows))
        self.metrics = dict(answer_agnostic=(7.6, 0.26, 0.27), answer_aware=(21.5, 0.47, 0.48))
        self.runs = {}
        for mode, losses in zip(MODES, ([1.9, 1.85, 1.80], [1.6, 1.55, 1.53])):
            self.runs[mode] = self.write_run(mode, dict(CONFIG), losses, test_rows)
        self.sources = dict(base_dir=str(self.dir), test_split="test.jsonl", runs=self.runs)

    def write_run(self, mode, config, losses, count, name=None):
        name = name or mode
        run = self.dir / name
        run.mkdir()
        config.update(mode=mode, output_dir=f"checkpoints/{name}")
        bleu, rouge, meteor = self.metrics.get(mode, (1.0, 0.1, 0.1))
        files = dict(
            run_config=config,
            provenance=dict(parameters=60506624, sha256=dict(train="t", validation="v")),
            log_history=history(losses),
            validation_metrics=dict(eval_loss=losses[-1] + 0.001),
            test_metrics=dict(count=count, bleu=bleu, rougeL=rouge, meteor=meteor,
                              bleu_signature="sig", meteor_tokenizer="wp",
                              scales=dict(bleu="0-100", rougeL="0-1", meteor="0-1")))
        for key, value in files.items():
            (run / f"{key}.json").write_text(json.dumps(value))
        return dict(name=name, **{k: f"{name}/{k}.json" for k in files})

    def build(self):
        path = self.dir / "sources.json"
        path.write_text(json.dumps(self.sources))
        return results.build(path, self.dir / "results.csv", self.dir / "tables")

    def table(self, name):
        return (self.dir / "tables" / name).read_text()


class WorkspaceTest(unittest.TestCase):
    def make(self):
        ws = Workspace()
        self.addCleanup(ws.tmp.cleanup)
        return ws


class EpochValidationTests(unittest.TestCase):
    def test_keeps_the_training_time_evaluation_for_each_epoch(self):
        rows = results.epoch_validation(history([1.9, 1.85, 1.80]))
        self.assertEqual([r["loss"] for r in rows], [1.9, 1.85, 1.80])
        self.assertEqual([r["epoch"] for r in rows], [1.0, 2.0, 3.0])


class BuildTests(WorkspaceTest):
    def test_writes_csv_and_tables_from_the_source_files(self):
        ws = self.make()
        notes, outputs = ws.build()
        self.assertEqual(notes, [])
        with open(ws.dir / "results.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([r["mode"] for r in rows], list(MODES))
        self.assertEqual(rows[1]["bleu_0_100"], "21.5000")
        self.assertIn("selected epoch 3 (val loss 1.5300)", rows[1]["notes"])
        tex = ws.table("results.tex")
        self.assertIn(r"Answer-aware & 1.530 & \textbf{21.50} & \textbf{0.470} & "
                      r"\textbf{0.480} \\", tex)
        self.assertIn("Results on all 5 test examples", tex)
        self.assertIn("| Answer-agnostic | 1.900 | 1.850 | 1.800 |", ws.table("results.md"))
        sources = json.loads(ws.table("sources.json"))
        self.assertEqual(len(sources["files"]), 11)
        self.assertFalse((ws.dir / "tables" / "tuning.tex").exists())

    def test_refuses_incomparable_runs_and_writes_nothing(self):
        ws = self.make()
        config = json.loads((ws.dir / "answer_aware/run_config.json").read_text())
        config["max_source_length"] = 256
        (ws.dir / "answer_aware/run_config.json").write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "max_source_length"):
            ws.build()
        self.assertFalse((ws.dir / "results.csv").exists())

    def test_refuses_metrics_that_do_not_cover_the_whole_test_split(self):
        ws = self.make()
        (ws.dir / "test.jsonl").write_text('{"id": "only"}\n')
        with self.assertRaisesRegex(ValueError, "test split has 1"):
            ws.build()

    def test_refuses_different_training_data(self):
        ws = self.make()
        prov = json.loads((ws.dir / "answer_aware/provenance.json").read_text())
        prov["sha256"]["train"] = "other"
        (ws.dir / "answer_aware/provenance.json").write_text(json.dumps(prov))
        with self.assertRaisesRegex(ValueError, "different train/validation"):
            ws.build()


class CsvTests(WorkspaceTest):
    def test_csv_is_only_written_when_asked(self):
        ws = self.make()
        path = ws.dir / "sources.json"
        path.write_text(json.dumps(ws.sources))
        _, outputs = results.build(path, None, ws.dir / "tables")
        self.assertFalse(any(o.endswith(".csv") for o in outputs))
        self.assertFalse((ws.dir / "results.csv").exists())


class TuningTests(WorkspaceTest):
    def add_candidates(self, ws, aware_final_is_best=True):
        tuning = []
        for mode in MODES:
            final = ws.runs[mode]
            tuning.append(dict(mode=mode, name="lr 3e-4", run_config=final["run_config"],
                               validation_metrics=final["validation_metrics"]))
            worse = 0.5 if (mode == "answer_agnostic" or aware_final_is_best) else -0.5
            losses = [l + worse for l in (1.9, 1.85, 1.80)]
            other = ws.write_run(mode, dict(CONFIG, learning_rate=1e-4), losses, 5,
                                 name=f"{mode}_lr1e-4")
            tuning.append(dict(mode=mode, name="lr 1e-4", run_config=other["run_config"],
                               validation_metrics=other["validation_metrics"]))
        ws.sources["tuning"] = tuning

    def test_tuning_table_marks_the_selected_runs(self):
        ws = self.make()
        self.add_candidates(ws)
        ws.build()
        tex = ws.table("tuning.tex")
        self.assertIn(r"Answer-agnostic & 0.0003 & \textbf{1.801} \\", tex)
        self.assertIn(r"Answer-agnostic & 0.0001 & 2.301 \\", tex)
        self.assertIn("| Answer-aware | 0.0001 | 2.301 |", ws.table("results.md"))

    def test_final_run_must_be_the_lowest_validation_loss(self):
        ws = self.make()
        self.add_candidates(ws, aware_final_is_best=False)
        with self.assertRaisesRegex(ValueError, "answer_aware: the final run is not"):
            ws.build()

    def test_log_history_gives_the_epoch_end_loss(self):
        ws = self.make()
        self.add_candidates(ws)
        for entry in ws.sources["tuning"]:
            entry["log_history"] = entry.pop("validation_metrics").replace(
                "validation_metrics", "log_history")
        ws.build()
        self.assertIn(r"Answer-agnostic & 0.0003 & \textbf{1.800} \\", ws.table("tuning.tex"))

    def test_a_single_configuration_is_not_reported_as_a_search(self):
        ws = self.make()
        ws.sources["tuning"] = [dict(mode=m, run_config=ws.runs[m]["run_config"],
                                     validation_metrics=ws.runs[m]["validation_metrics"])
                                for m in MODES]
        notes, _ = ws.build()
        self.assertIn("no search to tabulate", " ".join(notes))
        self.assertFalse((ws.dir / "tables" / "tuning.tex").exists())


class QualitativeTableTests(WorkspaceTest):
    def test_counts_and_preferences_come_from_the_summary(self):
        ws = self.make()
        model = lambda c0, c1, c2: dict(
            score_counts={c: {"0": c0, "1": c1, "2": c2} for c in results.CRITERIA},
            fully_acceptable=c2 - 1, targets_supplied_answer_yes=c1 + c2)
        summary = dict(examples=10, models=dict(answer_agnostic=model(3, 3, 4),
                                                answer_aware=model(1, 2, 7)),
                       pairwise_preference=dict(answer_agnostic=2, answer_aware=6, tie=1,
                                                neither=1), sign_test_two_sided_p=0.289)
        (ws.dir / "summary.json").write_text(json.dumps(summary))
        ws.sources["qualitative_summary"] = "summary.json"
        ws.build()
        tex = ws.table("qualitative.tex")
        self.assertIn(r"Relevance (0 / 1 / 2) & 3 / 3 / 4 & 1 / 2 / 7 \\", tex)
        self.assertIn("answer-aware 6, tie 1, neither 1 (two-sided sign test $p = 0.289$)", tex)
        self.assertIn("| All three scored 2 | 3 | 6 |", ws.table("results.md"))

    def test_small_p_values_are_written_as_powers_of_ten(self):
        self.assertEqual(results.p_value(0.0123), "0.0123")
        self.assertEqual(results.p_value(9.848878e-05), r"9.85\times10^{-5}")
        self.assertEqual(results.p_value(9.848878e-05, tex=False), "9.85e-5")


class QuestionTypeTests(WorkspaceTest):
    def write_predictions(self, ws, mode, questions):
        path = ws.dir / f"{mode}_predictions.jsonl"
        path.write_text("".join(json.dumps(dict(id=r["id"], prediction=q, mode=mode)) + "\n"
                                for r, q in zip(ws.test_rows, questions)))
        ws.runs[mode]["predictions"] = path.name

    def test_type_shares_and_distinct_counts(self):
        ws = self.make()
        self.write_predictions(ws, "answer_agnostic", ["What is X?"] * 5)
        self.write_predictions(ws, "answer_aware", ["Why?", "When?", "What?", "What?", "How?"])
        ws.build()
        tex = ws.table("question_types.tex")
        self.assertIn(r"\emph{what} & 40.0 & 100.0 & 40.0 \\", tex)
        self.assertIn(r"\emph{why} & 0.0 & 0.0 & 20.0 \\", tex)
        self.assertIn(r"Distinct questions & 2 & 1 & 4 \\", tex)
        self.assertIn("test set has 3 passages", tex)
        self.assertIn("| distinct questions | 2 | 1 | 4 |", ws.table("results.md"))

    def test_predictions_must_cover_the_test_split(self):
        ws = self.make()
        self.write_predictions(ws, "answer_agnostic", ["What?"] * 4)
        self.write_predictions(ws, "answer_aware", ["What?"] * 5)
        with self.assertRaisesRegex(ValueError, "answer_agnostic.predictions"):
            ws.build()

    def test_skipped_without_predictions(self):
        ws = self.make()
        ws.build()
        self.assertFalse((ws.dir / "tables" / "question_types.tex").exists())


class FigureTests(unittest.TestCase):
    def test_moving_average_is_cut_off_at_the_ends(self):
        self.assertEqual(report_figures.centred_mean([0, 0, 3, 0, 0], 2), [0, 1, 1, 1, 0])

    def test_writes_pdf_and_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            histories = {m: history([1.9, 1.85, 1.80]) for m in MODES}
            paths = report_figures.plot(histories, Path(tmp) / "loss", window=3)
            self.assertEqual([p.suffix for p in paths], [".pdf", ".png"])
            self.assertTrue(all(p.stat().st_size > 0 for p in paths))


if __name__ == "__main__":
    unittest.main()
