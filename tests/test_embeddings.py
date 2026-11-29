"""Offline tests for pair formatting, orientation and inference calls."""
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from embed_helpsteer2 import QwenEmbedder, MODEL_ID, embed_pairs, format_input


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, *, batch_size):
        self.calls.append((texts, batch_size))
        return np.arange(len(texts) * 3).reshape(len(texts), 3)


class TestEmbeddings(unittest.TestCase):
    def test_frozen_model_and_normalized_encoding(self):
        model = MagicMock()
        model.encode.return_value = np.ones((2, 1024))
        factory = MagicMock(return_value=model)
        with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(SentenceTransformer=factory)}):
            encoder = QwenEmbedder(device="cpu", max_length=64, revision="commit")
        factory.assert_called_once_with(
            MODEL_ID, device="cpu", revision="commit",
            tokenizer_kwargs={"padding_side": "left", "truncation_side": "right"})
        model.eval.assert_called_once()
        model.requires_grad_.assert_called_once_with(False)
        self.assertEqual(model.max_seq_length, 64)
        self.assertEqual(encoder.encode(["A", "B"], batch_size=1).shape, (2, 1024))
        model.encode.assert_called_once_with(
            ["A", "B"], batch_size=1, prompt="", normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=True)

    def test_orientation_and_no_reuse(self):
        rows = [{"pair_id": "b", "prompt": "Question", "chosen": "Good", "rejected": "Bad"},
                {"pair_id": "a", "prompt": "Question", "chosen": "Bad", "rejected": "Good"}]
        encoder = FakeEncoder()
        result = embed_pairs(rows, encoder, batch_size=2)
        self.assertEqual(result["pair_ids"].tolist(), ["b", "a"])
        np.testing.assert_array_equal(result["chosen"], [[0, 1, 2], [6, 7, 8]])
        np.testing.assert_array_equal(result["rejected"], [[3, 4, 5], [9, 10, 11]])
        self.assertEqual(encoder.calls[0], ([format_input("Question", r)
                                          for r in ["Good", "Bad", "Bad", "Good"]], 2))
        embed_pairs(rows, encoder)
        self.assertEqual(len(encoder.calls), 2)
        self.assertEqual(result["chosen"].dtype, np.float32)

    def test_invalid_candidates_fail_before_inference(self):
        for value in (None, "", "   ", 1):
            encoder = FakeEncoder()
            with self.assertRaises(ValueError):
                embed_pairs([{"pair_id": "a", "prompt": "Q", "chosen": value,
                              "rejected": "B"}], encoder)
            self.assertEqual(encoder.calls, [])

    def test_invalid_encoder_output(self):
        class BrokenEncoder:
            def encode(self, texts, **kwargs):
                return np.full((len(texts), 3), np.nan)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            embed_pairs([{"pair_id": "a", "prompt": "Q", "chosen": "A", "rejected": "B"}],
                        BrokenEncoder())


if __name__ == "__main__":
    unittest.main()
