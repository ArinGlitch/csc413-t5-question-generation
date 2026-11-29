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
