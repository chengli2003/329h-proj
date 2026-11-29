#!/usr/bin/env python3
"""Training-only frozen-representation sanity check; never reads test labels.

This is a diagnostic, not the planned official-validation pilot or RewardBench
evaluation. A prompt-disjoint holdout is drawn from the training partition only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from cache_embeddings import EmbeddingCache
from embed_helpsteer2 import load_rows


def fit_bt(x, l2=1e-4):
    x = np.asarray(x, dtype=np.float64)
    if not len(x) or l2 < 0 or not np.isfinite(x).all():
        raise ValueError("Invalid training features or regularization")

    def objective(w):
        logits = x @ w
        return (np.logaddexp(0, -logits).mean() + l2 * (w @ w) / 2,
                -(x.T @ expit(-logits)) / len(x) + l2 * w)

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 2000, "gtol": 1e-8, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"BT optimization did not converge: {result.message}")
    return result.x


def metrics(x, w):
    logits = x @ w
    return {"pairs": len(x), "accuracy": float(np.mean(logits > 0)),
            "nll": float(np.logaddexp(0, -logits).mean()),
            "score_ties": int(np.sum(logits == 0))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/embeddings/qwen3-0.6b"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/helpsteer2"))
    parser.add_argument("--output", type=Path, default=Path("data/diagnostics/linear_probe.json"))
    args = parser.parse_args()
    cache = EmbeddingCache(args.cache_dir)
    rows = load_rows(args.data_dir / "train.jsonl")
    features = cache.get_pairs("train", [r["pair_id"] for r in rows])
    x = (features["chosen"] - features["rejected"]).astype(np.float64)
    groups = np.array(sorted({r["prompt_id"] for r in rows}))
    np.random.default_rng(329).shuffle(groups)
    if len(groups) < 10:
        raise ValueError("Need at least 10 training prompt groups")
    held = set(groups[:max(1, len(groups) // 5)])
    mask = np.array([r["prompt_id"] in held for r in rows])
    train, holdout = x[~mask], x[mask]
    rng = np.random.default_rng(0)
    tiny = train[:min(32, len(train))]
    tiny_w = fit_bt(tiny, 1e-8)
    trials = []
    for l2 in (1e-5, 1e-4, 1e-3):
        w = fit_bt(train, l2)
        trials.append({"l2": l2, "train": metrics(train, w), "training_holdout": metrics(holdout, w)})
    shuffled = train * rng.choice([-1, 1], len(train))[:, None]
    shuffled_w = fit_bt(shuffled)
    result = {
        "scope": "training-only exploratory sanity check; not official validation or RewardBench",
        "encoder": cache.config, "split_seed": 329,
        "official_validation_pairs": len(load_rows(args.data_dir / "validation.jsonl")),
        "zero_difference_pairs": int(np.sum(np.linalg.norm(x, axis=1) == 0)),
        "tiny_overfit": metrics(tiny, tiny_w), "trials": trials,
        "shuffled_label_control_holdout": metrics(holdout, shuffled_w),
        "rewardbench": "NOT EVALUATED; no external embeddings provided",
        "full_grid": "DO NOT RUN until nonempty official validation and a prespecified external pilot are available",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
