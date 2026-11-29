"""Offline unit tests: python -m unittest discover -s tests -v."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preprocess_helpsteer2 import build, convert, clean_rows


def rec(i, split="train", strength=1, prompt=None):
    return {"prompt": prompt or f"Question {i}", "response_1": f"Wrong {i}",
            "response_2": f"Right {i}", "preference_strength": strength, "split": split}


class TestPipeline(unittest.TestCase):
    def test_official_val_label(self):
        self.assertEqual(convert(rec(1, split="val"))["source_split"], "validation")
        rows = [rec(i) for i in range(10)] + [rec(11, split="val")]
        with tempfile.TemporaryDirectory() as folder:
            manifest = build(rows, Path(folder), .2, 329, (3,), (0,))
        self.assertEqual(manifest["partition_sizes"]["validation"], 1)

    def test_sign_orientation(self):
        left = convert(rec(1, strength=-2))
        right = convert(rec(1, strength=2))
        self.assertEqual(left["chosen"], "Wrong 1")
        self.assertEqual(right["chosen"], "Right 1")
        self.assertEqual(left["magnitude"], 2)

    def test_ties_and_duplicates(self):
        rows = [rec(1), rec(1), rec(2, strength=0), rec(3, strength=-1)]
        usable, ties, counts = clean_rows(rows)
        self.assertEqual((len(usable), len(ties)), (2, 1))
        self.assertEqual(counts["exact_duplicates"], 1)

    def test_split_nesting_and_reproducibility(self):
        rows = [rec(i) for i in range(30)]
        rows += [rec(100 + i, split="validation") for i in range(5)]
        # Another pair with an original-validation prompt must not enter train/test.
        rows.append(rec(999, prompt="Question 100"))
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            m1 = build(rows, Path(a), .2, 329, (3, 5, 100), (0, 1))
            m2 = build(rows, Path(b), .2, 329, (3, 5, 100), (0, 1))
            self.assertEqual(m1, m2)
            self.assertEqual(m1["official_train_pairs_dropped_for_validation_prompt_overlap"], 1)
            self.assertEqual((Path(a)/"train.jsonl").read_bytes(), (Path(b)/"train.jsonl").read_bytes())
            def load(file):
                return [json.loads(x) for x in file.read_text().splitlines()]
            train, val, test = [load(Path(a)/f"{x}.jsonl") for x in ("train", "validation", "test")]
            self.assertEqual(len(val), 5)
            self.assertFalse(set(x["prompt_id"] for x in train) & set(x["prompt_id"] for x in test))
            self.assertFalse(set(x["prompt_id"] for x in train) & set(x["prompt_id"] for x in val))
            s3 = load(Path(a)/"subsets/seed_0/budget_3.jsonl")
            s5 = load(Path(a)/"subsets/seed_0/budget_5.jsonl")
            self.assertEqual([r["pair_id"] for r in s3], [r["pair_id"] for r in s5[:3]])
            self.assertEqual(len(load(Path(a)/"subsets/seed_0/budget_100.jsonl")), len(train))


if __name__ == "__main__":
    unittest.main()
