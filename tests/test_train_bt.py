import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cache_embeddings import EmbeddingCache, configuration, writer_lock
from train_bt import run, select_regularization, differences, validate_splits
from preprocess_helpsteer2 import convert, write_jsonl


class Encoder:
    def encode(self, texts, **kwargs):
        return np.array([[1., 1.] if t.endswith("Good") else [-1., 1.] for t in texts])


class TestTrainBT(unittest.TestCase):
    def test_selects_validation_accuracy_and_stronger_l2_on_tie(self):
        x = np.array([[1., 0.]])
        with patch("train_bt.fit_bt", return_value=np.array([1., 0.])):
            _, selected, trials = select_regularization(x, x, [1e-3, 1e-5])
        self.assertEqual(selected, 1e-3)
        self.assertEqual(len(trials), 2)

        x = np.eye(2)
        weights = [np.array([.01, .01]), np.array([10., -.01])]
        with patch("train_bt.fit_bt", side_effect=weights):
            _, selected, trials = select_regularization(x, x, [1e-5, 1e-3])
        self.assertLess(trials[1]["validation"]["nll"], trials[0]["validation"]["nll"])
        self.assertEqual(selected, 1e-5)

    def test_end_to_end_and_leakage_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, cache_dir, output = root / "data", root / "cache", root / "run"
            def row(i, split="train"):
                return convert({"prompt": f"Q{i}", "response_1": "Bad", "response_2": "Good",
                                "split": split, "preference_strength": 1})
            partitions = {"train": [row(i) for i in range(6)],
                          "validation": [row(7, "val"), row(8, "val")],
                          "test": [row(9), row(10)]}
            with writer_lock(cache_dir):
                cache = EmbeddingCache(cache_dir, configuration("test-commit"))
                for name, rows in partitions.items():
                    write_jsonl(data / f"{name}.jsonl", rows)
                    cache.add(name, rows, Encoder)
            subset = partitions["train"][:4]
            write_jsonl(data / "subsets/seed_0/budget_4.jsonl", subset)
            report = run(data, cache_dir, output, budget=4, l2_grid=[1e-3, 1e-4])
            self.assertEqual(report["alpha"], 0)
            self.assertEqual(report["test"]["accuracy"], 1.)
            self.assertFalse(report["refit_on_validation"])
            with np.load(output / "model.npz", allow_pickle=False) as saved:
                self.assertEqual(saved["weights"].shape, (2,))
            self.assertEqual(len((output / "test_predictions.jsonl").read_text().splitlines()), 2)
            changed = [dict(subset[0], chosen="Changed")]
            with self.assertRaisesRegex(ValueError, "stale"):
                differences(cache, "train", changed)
            partitions["test"][0]["prompt"] = partitions["train"][0]["prompt"]
            with self.assertRaisesRegex(ValueError, "leakage"):
                validate_splits(partitions, subset, 4)
            partitions["validation"] = []
            with self.assertRaisesRegex(ValueError, "empty"):
                validate_splits(partitions, subset, 4)
