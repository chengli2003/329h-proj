"""Offline cache persistence and invalidation tests; no model downloads."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cache_embeddings import EmbeddingCache, configuration, writer_lock


def row(key, chosen="A", rejected="B"):
    return {"pair_id": key, "prompt": "Q", "chosen": chosen, "rejected": rejected}


class Encoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(texts)
        return np.asarray([[len(t), sum(map(ord, t))] for t in texts], dtype=np.float32)


class TestCache(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "cache"
        self.config = configuration("immutable-test-commit")

    def test_persistence_deduplication_and_subset_alignment(self):
        encoder = Encoder()
        with writer_lock(self.root):
            cache = EmbeddingCache(self.root, self.config)
            stats = cache.add("train", [row("a"), row("b", "B", "A")], lambda: encoder)
            self.assertEqual(stats["computed_vectors"], 2)
        cache = EmbeddingCache(self.root)
        expected = cache.get_pairs("train", ["b", "a"])
        self.assertEqual(expected["pair_ids"].tolist(), ["b", "a"])
        np.testing.assert_array_equal(expected["chosen"][0], expected["rejected"][1])
        with writer_lock(self.root):
            cache.add("train", [row("a"), row("b", "B", "A")],
                      lambda: self.fail("Cache hit loaded the encoder"))
            stats = cache.add("test", [row("c", "A", "C")], lambda: encoder)
        self.assertEqual(stats["computed_vectors"], 1)
        self.assertEqual(len(encoder.calls), 2)
        self.assertEqual(len(encoder.calls[1]), 1)
        reloaded = EmbeddingCache(self.root)
        self.assertEqual(set(reloaded.pairs), {"train", "test"})
        np.testing.assert_array_equal(expected["chosen"], reloaded.get_pairs("train", ["b", "a"])["chosen"])

    def test_mismatch_and_failed_inference_preserve_published_cache(self):
        with writer_lock(self.root):
            cache = EmbeddingCache(self.root, self.config)
            cache.add("train", [row("a")], Encoder)
        with self.assertRaisesRegex(ValueError, "settings differ"):
            EmbeddingCache(self.root, configuration("different-commit"))
        with self.assertRaisesRegex(ValueError, "settings differ"):
            EmbeddingCache(self.root, configuration("immutable-test-commit", 64))
        pointer = (self.root / "CURRENT").read_text()

        class Broken:
            def encode(self, texts, **kwargs):
                raise RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"), writer_lock(self.root):
            cache.add("validation", [row("new", "C")], Broken)
        self.assertEqual((self.root / "CURRENT").read_text(), pointer)
        self.assertNotIn("validation", EmbeddingCache(self.root).pairs)

    def test_single_writer_and_invalid_rows(self):
        with writer_lock(self.root):
            with self.assertRaisesRegex(RuntimeError, "lock exists"):
                with writer_lock(self.root):
                    pass
            cache = EmbeddingCache(self.root, self.config)
            for rows in ([row("a", None)], [row("a"), row("a")]):
                with self.assertRaises(ValueError):
                    cache.add("train", rows, lambda: self.fail("Invalid rows loaded encoder"))
        self.assertFalse((self.root / "CURRENT").exists())


if __name__ == "__main__":
    unittest.main()
