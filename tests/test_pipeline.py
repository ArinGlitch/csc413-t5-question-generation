import unittest
from qg.common import prompt
from qg.data.preprocess import normalize, split_passages
from qg.evaluation.evaluate import align

class PipelineTests(unittest.TestCase):
    def test_group_split_no_leakage_and_reproducible(self):
        rows = [dict(id=str(i), context=str(i//3)) for i in range(30)]
        a,b = split_passages(rows, 0.2, 42)
        self.assertFalse({r["context"] for r in a} & {r["context"] for r in b})
        self.assertEqual(len(a)+len(b), len(rows))
        self.assertEqual((a,b), split_passages(rows,0.2,42))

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
