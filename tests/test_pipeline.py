import json
import unittest
from qg.common import encode_sources, prompt
from qg.data.preprocess import leakage_report, normalize, split_articles
from qg.data.stats import question_type, word_overlap
from qg.evaluation.evaluate import align

class PipelineTests(unittest.TestCase):
    def test_article_split_no_leakage_and_reproducible(self):
        # 10 articles, each with 3 passages of 2 questions.
        rows = [dict(id=str(i), title=f"A{i // 6}", context=f"P{i // 2}", question=f"Q{i}?")
                for i in range(60)]
        a, b = split_articles(rows, 0.2, 42)
        self.assertEqual(len({r["title"] for r in b}), 2)
        self.assertFalse({r["title"] for r in a} & {r["title"] for r in b})
        self.assertFalse({r["context"] for r in a} & {r["context"] for r in b})
        self.assertEqual(len(a) + len(b), len(rows))
        self.assertEqual((a, b), split_articles(rows, 0.2, 42))
        self.assertNotEqual(b, split_articles(rows, 0.2, 7)[1])

    def test_article_split_holds_out_44_of_442(self):
        rows = [dict(id=str(i), title=f"A{i}", context=f"P{i}", question="Q?") for i in range(442)]
        self.assertEqual(len(split_articles(rows, 0.1, 42)[1]), 44)

    def test_leakage_report_flags_shared_articles_and_passages(self):
        row = dict(id="a", title="T", context="P", question="Q?")
        clean = leakage_report(dict(train=[row], test=[dict(row, id="b", title="U", context="R")]))
        self.assertTrue(clean["passed"])
        report = leakage_report(dict(train=[row], test=[dict(row, id="b")]))
        self.assertFalse(report["passed"])
        self.assertEqual(report["pairs"]["train/test"]["shared_articles"], 1)
        self.assertEqual(report["pairs"]["train/test"]["shared_passage_questions"], 1)

    def test_invalid_answer_is_removed(self):
        base = dict(id="a", title="Example", context="An apple", question="What?",
                    answers=dict(text=["apple"], answer_start=[3]))
        self.assertEqual(len(normalize([base])),1)
        base["answers"]["answer_start"] = [0]
        self.assertEqual(normalize([base]), [])

    def test_cleaning_drops_duplicates_and_logs_them(self):
        def row(id_, question, answer="apple", start=3):
            return dict(id=id_, title="T", context="An apple", question=question,
                        answers=dict(text=[answer], answer_start=[start]))
        rows = [row("a", "What fruit?"), row("b", "What fruit? "),  # whitespace-only duplicate
                row("c", "What fruit?", "An", 0),                   # same question, other answer
                row("d", "Valid?", "An", 0), row("e", "Bad offset?", "apple", 0)]
        dropped = []
        cleaned = normalize(rows, dropped, split="train")
        self.assertEqual([r["id"] for r in cleaned], ["a", "d"])
        self.assertEqual(cleaned[0]["question"], "What fruit?")
        reasons = {d["id"]: d["reason"] for d in dropped}
        self.assertEqual(reasons, dict(b="duplicate", c="duplicate", e="bad_answer_offset"))
        self.assertEqual({d["duplicate_of"] for d in dropped if d["reason"] == "duplicate"}, {"a"})
        self.assertTrue(all(d["split"] == "train" for d in dropped))

    def test_none_and_null_answers_are_kept(self):
        rows = [dict(id=i, title="T", context=f"{word} of them came back", question="How many?",
                     answers=dict(text=[word], answer_start=[0]))
                for i, word in enumerate(["None", "null", "none"])]
        self.assertEqual([r["answer"] for r in normalize(rows)], ["None", "null", "none"])

    def test_duplicate_ids_raise(self):
        r = dict(id="a", title="T", context="An apple", question="What?",
                 answers=dict(text=["apple"], answer_start=[3]))
        with self.assertRaises(ValueError):
            normalize([r, dict(r, question="Other?")])

    def test_processed_rows_build_both_prompts(self):
        raw = dict(id="a", title="T", context="An apple a day", question=" What fruit? ",
                   answers=dict(text=["apple"], answer_start=[3]))
        row = json.loads(json.dumps(normalize([raw])[0]))  # round-trip as JSONL does
        self.assertIsInstance(row["answer"], str)
        self.assertEqual(prompt(row, "answer_agnostic"),
                         "generate question: context: An apple a day")
        self.assertEqual(prompt(row, "answer_aware"),
                         "generate question: answer: apple context: An apple a day")

    def test_encode_sources_truncates_identically_for_any_caller(self):
        calls = []
        tokenizer = lambda texts, **kw: calls.append((texts, kw)) or kw
        rows = [dict(context="An apple", answer="apple")]
        encode_sources(tokenizer, rows, "answer_aware", 512)
        encode_sources(tokenizer, rows, "answer_aware", 512, padding=True, return_tensors="pt")
        for texts, kw in calls:
            self.assertEqual(texts, ["generate question: answer: apple context: An apple"])
            self.assertEqual((kw["max_length"], kw["truncation"]), (512, True))

    def test_question_type_and_overlap(self):
        self.assertEqual(question_type("In what year?"), "what")
        self.assertEqual(question_type("Whose idea was it?"), "who")
        self.assertEqual(question_type("Name the river."), "other")
        self.assertEqual(word_overlap("What river?", "The river flows."), 0.5)

    def test_prompt_modes(self):
        r = dict(context="An apple", answer="apple")
        self.assertNotIn("answer:", prompt(r,"answer_agnostic"))
        self.assertIn("answer: apple context:", prompt(r,"answer_aware"))
        with self.assertRaises(ValueError):
            prompt(r,"unknown")

    def test_alignment_reorders_and_rejects_missing_ids(self):
        preds=[dict(id="b",prediction="B"),dict(id="a",prediction="A")]
        refs=[dict(id="a",question="a"),dict(id="b",question="b")]
        self.assertEqual(align(preds, refs), (["A","B"],["a","b"]))
        with self.assertRaises(ValueError):
            align(preds[:1], refs)
        with self.assertRaises(ValueError):
            align(preds + preds, refs)

if __name__ == "__main__":
    unittest.main()
