#!/usr/bin/env python3
"""Report test results for the objective comparison experiment.

Reporting structure
-------------------
500-pair runs (3 seeds, primary replicated result)
  - Per seed: test accuracy for each objective and its gap vs BT in pp.
  - Summary across seeds: mean gap, range, and how many seeds favor each objective.
  - Bootstrap CI for the mean gap: resample test prompts jointly across all three
    seeds, compute each seed's gap on that draw, average them.  This captures
    test-prompt uncertainty conditional on the three trained runs.

2,000- and 4,000-pair runs (seed 0 only, single-seed comparison)
  - Each objective's test accuracy and gap vs BT.
  - 95% paired prompt-bootstrap CI for the gap.
  - Labelled as seed 0.

Usage
-----
    python scripts/bootstrap_test_comparison.py --root <run_root>

The script expects test results at:
    <root>/test/budget<B>/seed<N>/<objective>/metrics.json
    <root>/test/budget<B>/seed<N>/<objective>/selected_test_predictions.jsonl
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OBJECTIVES = ("bt", "weighted-bt", "ordinal")
MULTI_SEED_BUDGET = 500
SINGLE_SEED_BUDGETS = (2000, 4000)
N_DRAWS = 10_000
BOOTSTRAP_SEED = 42


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_predictions(test_dir: Path, objective: str) -> dict:
    """Return {pair_id: (prompt_id, correct)} from selected_test_predictions.jsonl."""
    path = test_dir / objective / "selected_test_predictions.jsonl"
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        pair_id = row["pair_id"]
        if pair_id in rows:
            raise ValueError(f"Duplicate pair_id {pair_id} in {path}")
        rows[pair_id] = (row["prompt_id"], int(row["correct"]))
    return rows


def load_accuracy(test_dir: Path, objective: str) -> float:
    """Return test accuracy from metrics.json."""
    path = test_dir / objective / "metrics.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    return report["test"]["accuracy"]


# ---------------------------------------------------------------------------
# Bootstrap helpers
# ---------------------------------------------------------------------------

def _prompt_level_differences(baseline: dict, candidate: dict) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate per-prompt difference sums and pair counts."""
    if baseline.keys() != candidate.keys():
        raise ValueError("Mismatched pair IDs between baseline and candidate")
    by_prompt: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for pair_id, (prompt_id, bt_correct) in baseline.items():
        other_prompt, cand_correct = candidate[pair_id]
        if other_prompt != prompt_id:
            raise ValueError(f"Prompt mismatch for pair {pair_id}")
        by_prompt[prompt_id][0] += cand_correct - bt_correct
        by_prompt[prompt_id][1] += 1
    arr = np.array(list(by_prompt.values()))   # shape (n_prompts, 2)
    return arr[:, 0], arr[:, 1]               # differences, counts


def observed_gap(diffs: np.ndarray, counts: np.ndarray) -> float:
    """Gap in percentage points (candidate minus baseline)."""
    return 100.0 * diffs.sum() / counts.sum()


def single_run_bootstrap_ci(
    baseline: dict,
    candidate: dict,
    n_draws: int = N_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float, int, int]:
    """
    Returns (observed_pp, ci_low, ci_high, n_pairs, n_prompts).
    Resamples prompts with replacement.
    """
    diffs, counts = _prompt_level_differences(baseline, candidate)
    obs = observed_gap(diffs, counts)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws)
    for i in range(n_draws):
        idx = rng.integers(len(counts), size=len(counts))
        draws[i] = 100.0 * diffs[idx].sum() / counts[idx].sum()
    low, high = np.percentile(draws, [2.5, 97.5])
    return obs, low, high, sum(counts), len(counts)


def multi_seed_mean_gap_ci(
    seed_diffs: list[np.ndarray],
    seed_counts: list[np.ndarray],
    n_draws: int = N_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """
    Bootstrap CI for the mean gap across seeds.

    On each draw, resample the same prompt indices jointly for all seeds,
    compute each seed's gap on that draw, then average.  The prompt arrays
    must be aligned (same prompt ordering) across seeds; this is guaranteed
    when all seeds share the same test set.
    """
    n_prompts = len(seed_diffs[0])
    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws)
    for i in range(n_draws):
        idx = rng.integers(n_prompts, size=n_prompts)
        per_seed_gaps = [
            100.0 * d[idx].sum() / c[idx].sum()
            for d, c in zip(seed_diffs, seed_counts)
        ]
        draws[i] = float(np.mean(per_seed_gaps))
    obs_gaps = [observed_gap(d, c) for d, c in zip(seed_diffs, seed_counts)]
    obs_mean = float(np.mean(obs_gaps))
    low, high = np.percentile(draws, [2.5, 97.5])
    return obs_mean, low, high


# ---------------------------------------------------------------------------
# Reporting sections
# ---------------------------------------------------------------------------

def report_500(root: Path) -> None:
    """Primary replicated result: 500-pair runs across 3 seeds."""
    budget = MULTI_SEED_BUDGET
    test_root = root / "test" / f"budget{budget}"
    seeds = sorted(
        int(p.name.replace("seed", ""))
        for p in test_root.iterdir()
        if p.is_dir() and p.name.startswith("seed")
    )
    if not seeds:
        print(f"\n[budget {budget}] No seed directories found under {test_root}")
        return

    print(f"\n{'='*70}")
    print(f"Budget {budget} pairs — primary replicated result ({len(seeds)} seeds)")
    print(f"{'='*70}")

    # Collect per-seed data
    per_seed_gaps: dict[str, list[float]] = {obj: [] for obj in OBJECTIVES[1:]}
    # For the joint bootstrap we need prompt-level arrays per seed
    seed_diffs_by_obj: dict[str, list[np.ndarray]] = {obj: [] for obj in OBJECTIVES[1:]}
    seed_counts_by_obj: dict[str, list[np.ndarray]] = {obj: [] for obj in OBJECTIVES[1:]}

    for seed in seeds:
        seed_dir = test_root / f"seed{seed}"
        print(f"\n  Seed {seed}")
        try:
            bt_preds = load_predictions(seed_dir, "bt")
            bt_acc = load_accuracy(seed_dir, "bt")
        except FileNotFoundError as e:
            print(f"    Missing bt data: {e}")
            continue
        print(f"    bt            accuracy = {bt_acc:.4f}")

        for objective in OBJECTIVES[1:]:
            try:
                cand_preds = load_predictions(seed_dir, objective)
                cand_acc = load_accuracy(seed_dir, objective)
            except FileNotFoundError as e:
                print(f"    {objective}: missing data ({e})")
                continue
            gap = 100.0 * (cand_acc - bt_acc)
            print(f"    {objective:<14} accuracy = {cand_acc:.4f}   gap vs bt = {gap:+.2f} pp")
            per_seed_gaps[objective].append(gap)

            # Prompt-level arrays for joint bootstrap
            diffs, counts = _prompt_level_differences(bt_preds, cand_preds)
            seed_diffs_by_obj[objective].append(diffs)
            seed_counts_by_obj[objective].append(counts)

    # Cross-seed summary
    print(f"\n  Cross-seed summary (budget {budget})")
    for objective in OBJECTIVES[1:]:
        gaps = per_seed_gaps[objective]
        if not gaps:
            continue
        mean_gap = float(np.mean(gaps))
        gap_range = (min(gaps), max(gaps))
        n_favor = sum(g > 0 for g in gaps)
        print(f"\n    {objective} vs bt")
        print(f"      per-seed gaps : {', '.join(f'{g:+.2f}' for g in gaps)} pp")
        print(f"      mean gap      : {mean_gap:+.2f} pp")
        print(f"      range         : [{gap_range[0]:+.2f}, {gap_range[1]:+.2f}] pp")
        print(f"      seeds in favor: {n_favor}/{len(gaps)}")

        # Bootstrap CI for the mean gap (joint resampling across seeds)
        if len(seed_diffs_by_obj[objective]) == len(seeds):
            obs_mean, low, high = multi_seed_mean_gap_ci(
                seed_diffs_by_obj[objective],
                seed_counts_by_obj[objective],
            )
            print(f"      bootstrap CI for mean gap (95%, joint prompt resampling):")
            print(f"        {obs_mean:+.2f} pp  [{low:+.2f}, {high:+.2f}]")


def report_single_seed(root: Path, budget: int) -> None:
    """Single-seed comparison with bootstrap CI."""
    seed = 0
    seed_dir = root / "test" / f"budget{budget}" / f"seed{seed}"
    print(f"\n{'='*70}")
    print(f"Budget {budget} pairs — seed {seed} (single-seed comparison)")
    print(f"{'='*70}")

    try:
        bt_preds = load_predictions(seed_dir, "bt")
        bt_acc = load_accuracy(seed_dir, "bt")
    except FileNotFoundError as e:
        print(f"  Missing bt data: {e}")
        return

    print(f"\n  bt            accuracy = {bt_acc:.4f}")
    for objective in OBJECTIVES[1:]:
        try:
            cand_preds = load_predictions(seed_dir, objective)
            cand_acc = load_accuracy(seed_dir, objective)
        except FileNotFoundError as e:
            print(f"  {objective}: missing data ({e})")
            continue
        obs, low, high, n_pairs, n_prompts = single_run_bootstrap_ci(bt_preds, cand_preds)
        print(f"  {objective:<14} accuracy = {cand_acc:.4f}   "
              f"gap vs bt = {obs:+.2f} pp  "
              f"95% CI [{low:+.2f}, {high:+.2f}]  "
              f"({n_pairs} pairs, {n_prompts} prompts)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse command-line options and run the workflow."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, required=True,
        help="Run root; test results expected at <root>/test/budget<B>/seed<N>/<objective>/",
    )
    args = p.parse_args()

    report_500(args.root)
    for budget in SINGLE_SEED_BUDGETS:
        report_single_seed(args.root, budget)
    print()


if __name__ == "__main__":
    main()
