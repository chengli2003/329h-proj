#!/usr/bin/env python3
"""Compute frozen Qwen3 prompt-response embeddings without an embedding cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
INPUT_TEMPLATE = "Prompt:\n{prompt}\n\nResponse:\n{response}"


def format_input(prompt: str, response: str) -> str:
    """Use identical formatting for both candidates; never include labels."""
    for name, value in (("prompt", prompt), ("response", response)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string")
    return INPUT_TEMPLATE.format(prompt=prompt, response=response)


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                rows.append(row)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    return rows


class QwenEmbedder:
    """Frozen encoder. Every encode call runs inference again, including repeats.

    Sentence Transformers loads Qwen's last-token pooling configuration. Outputs
    are L2-normalized float32 arrays on CPU, ready for a separate reward head.
    """

    def __init__(self, *, device: str | None = None, max_length: int = 8192,
                 revision: str | None = None):
        if not 1 <= max_length <= 32768:
            raise ValueError("max_length must be between 1 and 32768")
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            MODEL_ID, device=device, revision=revision,
            tokenizer_kwargs={"padding_side": "left", "truncation_side": "right"},
        )
        self.model.max_seq_length = max_length
        self.model.eval()
        self.model.requires_grad_(False)
        self.max_length = max_length
        self.revision = revision

    def encode(self, texts: list[str], *, batch_size: int = 8) -> np.ndarray:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not texts:
            return np.empty((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        # Explicit empty prompt prevents applying a retrieval-specific query prompt.
        return np.asarray(self.model.encode(
            texts, batch_size=batch_size, prompt="", normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=True,
        ), dtype=np.float32)


def embed_pairs(rows: list[dict[str, Any]], encoder: Any, *, batch_size: int = 8
                ) -> dict[str, np.ndarray]:
    """Return aligned chosen/rejected matrices and IDs in original row order.

    The encoder exposes encode(texts, batch_size=...). There is no deduplication,
    disk lookup, or reuse across calls. Ties are rejected rather than dropped.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    texts, ids = [], []
    for index, row in enumerate(rows):
        try:
            pair_id = row["pair_id"]
            if not isinstance(pair_id, str) or not pair_id:
                raise ValueError("pair_id must be a nonempty string")
            for candidate in ("chosen", "rejected"):
                texts.append(format_input(row["prompt"], row[candidate]))
            ids.append(pair_id)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid non-tied comparison at row {index + 1}: {exc}") from exc
    vectors = np.asarray(encoder.encode(texts, batch_size=batch_size), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != 2 * len(rows):
        raise ValueError("Encoder returned an incorrectly shaped embedding matrix")
    if not np.isfinite(vectors).all():
        raise ValueError("Encoder returned nonfinite embeddings")
    return {"pair_ids": np.asarray(ids, dtype=str),
            "chosen": vectors[0::2], "rejected": vectors[1::2]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", type=Path, required=True,
                        help="One processed split or budget subset (non-tied comparisons)")
    parser.add_argument("--output", type=Path, required=True, help="Output .npz file; recomputed on every run")
    parser.add_argument("--batch-size", type=int, default=8, help="Number of individual texts per inference batch")
    parser.add_argument("--max-length", type=int, default=8192,
                        help="Token limit including prompt and response; longer inputs are right-truncated")
    parser.add_argument("--device", default=None, help="e.g. cpu, cuda, or cuda:0; automatically selected by default")
    parser.add_argument("--revision", default=None, help="Hugging Face model commit for reproducibility")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    if args.batch_size < 1 or not 1 <= args.max_length <= 32768:
        parser.error("batch-size must be positive and max-length must be in [1, 32768]")
    rows = load_rows(args.input_jsonl)
    if not rows:
        parser.error("input contains no comparisons")
    encoder = QwenEmbedder(device=args.device, max_length=args.max_length, revision=args.revision)
    result = embed_pairs(rows, encoder, batch_size=args.batch_size)
    metadata = {
        "model": MODEL_ID, "revision_requested": args.revision,
        "model_commit": getattr(encoder.model[0].auto_model.config, "_commit_hash", None),
        "input_template": INPUT_TEMPLATE, "instruction": "", "pooling": "last_token",
        "normalize": True, "dtype": "float32", "max_length": args.max_length,
        "truncation_side": encoder.model.tokenizer.truncation_side,
        "input_jsonl": str(args.input_jsonl.resolve()), "pairs": len(rows),
        "dimension": result["chosen"].shape[1],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **result, metadata=np.asarray(json.dumps(metadata)))
    print(f"Wrote {len(rows)} pairs to {args.output}; shape per candidate: {result['chosen'].shape}")


if __name__ == "__main__":
    main()
