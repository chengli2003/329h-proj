#!/usr/bin/env python3
"""Build and read a persistent, configuration-specific prompt-response cache."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np

from embed_helpsteer2 import INPUT_TEMPLATE, MODEL_ID, QwenEmbedder, format_input, load_rows


def configuration(revision: str, max_length: int = 8192) -> dict:
    if not revision or not 1 <= max_length <= 32768:
        raise ValueError("A resolved model commit and max_length in [1, 32768] are required")
    return {"schema": 1, "model": MODEL_ID, "model_commit": revision,
            "input_template": INPUT_TEMPLATE, "instruction": "", "pooling": "last_token",
            "normalize": True, "dtype": "float32", "max_length": max_length,
            "padding_side": "left", "truncation_side": "right"}


def text_id(text: str, config: dict) -> str:
    payload = json.dumps([config, text], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@contextmanager
def writer_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".writer.lock"
    try:
        handle = lock.open("x")
    except FileExistsError as exc:
        raise RuntimeError(f"Cache writer lock exists: {lock}. If a writer crashed, remove it only after confirming no writer is running.") from exc
    try:
        with handle:
            handle.write(str(os.getpid()))
        yield
    finally:
        lock.unlink()


class EmbeddingCache:
    """Load one immutable snapshot. Only CURRENT is replaced when publishing.

    Readers can keep using their snapshot while a writer publishes a new one.
    Older snapshots are retained, so interruption never destroys a valid cache.
    """

    def __init__(self, root: Path, config: dict | None = None):
        self.root = Path(root)
        self.snapshot_id = None
        self.config = config
        self.index: dict[str, int] = {}
        self.pairs: dict[str, list[dict]] = {}
        self.vectors = np.empty((0, 0), dtype=np.float32)
        current = self.root / "CURRENT"
        if current.exists():
            name = current.read_text(encoding="utf-8").strip()
            if not name or Path(name).name != name or name in (".", ".."):
                raise ValueError("Invalid cache snapshot pointer")
            snapshot = self.root / "snapshots" / name
            self.snapshot_id = name
            stored = json.loads((snapshot / "metadata.json").read_text(encoding="utf-8"))
            if config is not None and stored != config:
                raise ValueError("Cache encoder settings differ; select a new --cache-dir")
            self.config = stored
            self.index = json.loads((snapshot / "index.json").read_text(encoding="utf-8"))
            self.vectors = np.load(snapshot / "embeddings.npy", allow_pickle=False)
            if (self.vectors.ndim != 2 or self.vectors.dtype != np.float32
                    or sorted(self.index.values()) != list(range(len(self.vectors)))
                    or not np.isfinite(self.vectors).all()):
                raise ValueError("Invalid cache vectors/index")
            self.pairs = {p.stem: load_rows(p) for p in (snapshot / "pairs").glob("*.jsonl")}
        elif config is None:
            raise FileNotFoundError(f"No published cache at {self.root}")

    def add(self, name: str, rows: list[dict], encoder_factory, *, batch_size: int = 8) -> dict:
        """Encode missing unique texts, then replace this partition's mapping.

        Factory is lazy: a complete cache hit never loads model weights.
        Call under writer_lock when persisting changes.
        """
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
            raise ValueError("Partition name must contain only letters, digits, underscores or hyphens")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        pending, pairs, seen = {}, [], set()
        for row in rows:
            pair_id = row.get("pair_id")
            if not isinstance(pair_id, str) or not pair_id or pair_id in seen:
                raise ValueError("Missing or duplicate pair_id in partition")
            seen.add(pair_id)
            pair = {"pair_id": pair_id}
            for candidate in ("chosen", "rejected"):
                text = format_input(row["prompt"], row[candidate])
                key = text_id(text, self.config)
                pair[candidate] = key
                if key not in self.index:
                    pending[key] = text
            pairs.append(pair)
        if pending:
            encoder = encoder_factory()
            vectors = np.asarray(encoder.encode(list(pending.values()), batch_size=batch_size), dtype=np.float32)
            if (vectors.ndim != 2 or vectors.shape[0] != len(pending) or vectors.shape[1] < 1
                    or not np.isfinite(vectors).all()):
                raise ValueError("Invalid encoder output")
            if len(self.vectors) and vectors.shape[1] != self.vectors.shape[1]:
                raise ValueError("Encoder dimension differs from existing cache")
            offset = len(self.index)
            updated = np.concatenate((self.vectors, vectors)) if offset else vectors
            self.index.update({key: offset + i for i, key in enumerate(pending)})
            self.vectors = updated
        self.pairs[name] = pairs
        self.publish()
        return {"pairs": len(pairs), "computed_vectors": len(pending), "total_vectors": len(self.index)}

    def publish(self):
        snapshot_id = uuid.uuid4().hex
        snapshot = self.root / "snapshots" / snapshot_id
        (snapshot / "pairs").mkdir(parents=True)
        np.save(snapshot / "embeddings.npy", self.vectors, allow_pickle=False)
        for filename, value in (("metadata.json", self.config), ("index.json", self.index)):
            (snapshot / filename).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        for name, rows in self.pairs.items():
            (snapshot / "pairs" / f"{name}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        pointer = self.root / f".CURRENT-{snapshot_id}"
        pointer.write_text(snapshot_id, encoding="utf-8")
        os.replace(pointer, self.root / "CURRENT")

    def get_pairs(self, name: str, pair_ids: list[str] | None = None) -> dict:
        """Select a full partition or a budget subset in requested ID order."""
        rows = self.pairs[name]
        if pair_ids is not None:
            by_id = {r["pair_id"]: r for r in rows}
            rows = [by_id[key] for key in pair_ids]
        return {"pair_ids": np.asarray([r["pair_id"] for r in rows], dtype=str),
                **{c: self.vectors[[self.index[r[c]] for r in rows]] for c in ("chosen", "rejected")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/helpsteer2"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/embeddings/qwen3-0.6b"))
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"],
                        choices=["train", "validation", "test"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--revision", default=None, help="Model commit/tag; existing caches reuse their pinned commit")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.batch_size < 1 or not 1 <= args.max_length <= 32768:
        parser.error("batch-size must be positive; max-length must be in [1, 32768]")
    with writer_lock(args.cache_dir):
        existing = EmbeddingCache(args.cache_dir) if (args.cache_dir / "CURRENT").exists() else None
        if args.revision is None and existing is not None:
            commit = existing.config["model_commit"]
        else:
            from huggingface_hub import model_info
            commit = model_info(MODEL_ID, revision=args.revision).sha
        config = configuration(commit, args.max_length)
        cache = EmbeddingCache(args.cache_dir, config)
        encoder = None

        def factory():
            nonlocal encoder
            if encoder is None:
                encoder = QwenEmbedder(device=args.device, max_length=args.max_length, revision=commit)
            return encoder

        for split in args.splits:
            stats = cache.add(split, load_rows(args.data_dir / f"{split}.jsonl"), factory,
                              batch_size=args.batch_size)
            print(f"{split}: {stats}")


if __name__ == "__main__":
    main()
