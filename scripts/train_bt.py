#!/usr/bin/env python3
"""Fit standard linear BT on a fixed budget; tune L2 on validation, then test."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cache_embeddings import EmbeddingCache, text_id
from check_linear_probe import fit_bt, metrics
from embed_helpsteer2 import format_input, load_rows

DEFAULT_L2 = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


def validate_splits(partitions: dict[str, list[dict]], subset: list[dict], budget: int):
    """Check whole partitions, not just the sampled training comparisons."""
    for name, rows in partitions.items():
        if not rows:
            raise ValueError(f"{name} is empty; use the corrected validation data")
        ids = [r["pair_id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate pair IDs in {name}")
        for row in rows:
            expected = "train" if name in ("train", "test") else "validation"
            if row["source_split"] != expected:
                raise ValueError(f"Unexpected source split in {name}")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        # Recompute normalized prompts instead of trusting prompt_id alone.
        lp = {" ".join(r["prompt"].split()) for r in partitions[left]}
        rp = {" ".join(r["prompt"].split()) for r in partitions[right]}
        if lp & rp:
            raise ValueError(f"Prompt leakage between {left} and {right}")
    if len(subset) != budget or len({r["pair_id"] for r in subset}) != budget:
        raise ValueError(f"Expected exactly {budget} distinct training comparisons")
    by_id = {r["pair_id"]: r for r in partitions["train"]}
    if any(by_id.get(r["pair_id"]) != r for r in subset):
        raise ValueError("Budget subset does not match the training partition")


def differences(cache: EmbeddingCache, name: str, rows: list[dict]) -> np.ndarray:
    """Reject stale mappings even if pair IDs happen to be unchanged."""
    mapping = {r["pair_id"]: r for r in cache.pairs.get(name, [])}
    for row in rows:
        stored = mapping.get(row["pair_id"])
        for candidate in ("chosen", "rejected"):
            expected = text_id(format_input(row["prompt"], row[candidate]), cache.config)
            if stored is None or stored[candidate] != expected:
                raise ValueError(f"Missing/stale {name} cache mapping for {row['pair_id']}; rerun cache_embeddings.py --splits {name}")
    result = cache.get_pairs(name, [r["pair_id"] for r in rows])
    # Subtract in float64, matching the numerical precision of the optimizer.
    return result["chosen"].astype(np.float64) - result["rejected"].astype(np.float64)


def select_regularization(train: np.ndarray, validation: np.ndarray, l2_grid):
    candidates = sorted(set(l2_grid))
    if not candidates or any(not np.isfinite(v) or v <= 0 for v in candidates):
        raise ValueError("L2 candidates must be finite and strictly positive")
    trials, weights = [], []
    for l2 in candidates:
        w = fit_bt(train, l2)
        trials.append({"l2": l2, "train": metrics(train, w), "validation": metrics(validation, w)})
        weights.append(w)
    # Prefer stronger L2 on an exact validation accuracy tie.
    selected = max(range(len(trials)), key=lambda i: (trials[i]["validation"]["accuracy"], trials[i]["l2"]))
    return weights[selected], trials[selected]["l2"], trials


def run(data_dir: Path, cache_dir: Path, output_dir: Path, *, budget=4000, seed=0,
        l2_grid=DEFAULT_L2):
    if budget < 1 or seed < 0:
        raise ValueError("budget must be positive; seed must be nonnegative")
    partitions = {name: load_rows(data_dir / f"{name}.jsonl") for name in ("train", "validation", "test")}
    subset_path = data_dir / "subsets" / f"seed_{seed}" / f"budget_{budget}.jsonl"
    subset = load_rows(subset_path)
    validate_splits(partitions, subset, budget)
    cache = EmbeddingCache(cache_dir)
    train = differences(cache, "train", subset)
    validation = differences(cache, "validation", partitions["validation"])
    # Verify test availability before fitting; it is never passed to model selection.
    test = differences(cache, "test", partitions["test"])
    w, l2, trials = select_regularization(train, validation, l2_grid)
    test_metrics = metrics(test, w)
    test_metrics["by_strength"] = {
        str(m): metrics(test[mask], w)
        for m in (1, 2, 3)
        if (mask := np.array([r["magnitude"] == m for r in partitions["test"]])).any()
    }
    report = {
        "method": "standard Bradley-Terry", "alpha": 0, "budget": budget, "seed": seed,
        "objective": "mean(softplus(-(chosen-rejected) @ w)) + l2/2 * ||w||^2",
        "optimizer": "deterministic full-batch L-BFGS-B; no intercept (cancels in differences)",
        "selection": "maximum validation pairwise accuracy; strongest L2 on exact ties",
        "selected_l2": l2, "validation_trials": trials, "test": test_metrics,
        "test_tie_policy": "strict positive margin required; exact score ties count as incorrect",
        "encoder": cache.config, "data_dir": str(data_dir.resolve()),
        "cache_snapshot": cache.snapshot_id,
        "source_sha256": {
            str(path.relative_to(data_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [subset_path, *(data_dir / f"{n}.jsonl" for n in partitions)]
        },
        "refit_on_validation": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / "model.npz", weights=w, metadata=np.asarray(json.dumps(report)))
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    margins = test @ w
    with (output_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row, margin in zip(partitions["test"], margins):
            handle.write(json.dumps({"pair_id": row["pair_id"], "prompt_id": row["prompt_id"],
                                     "magnitude": row["magnitude"], "margin": float(margin),
                                     "correct": bool(margin > 0)}) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/helpsteer2_validation_audit"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/embeddings/qwen3-0.6b"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/runs/bt_budget4000_seed0"))
    parser.add_argument("--budget", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0, help="Selects the preprocessed subset; optimization is deterministic")
    parser.add_argument("--l2-grid", nargs="+", type=float, default=DEFAULT_L2)
    args = parser.parse_args()
    report = run(args.data_dir, args.cache_dir, args.output_dir, budget=args.budget,
                 seed=args.seed, l2_grid=args.l2_grid)
    print(json.dumps({"selected_l2": report["selected_l2"], "test": report["test"],
                      "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
