#!/usr/bin/env python3
"""Compare held-out objective accuracy by preference strength."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import re

import numpy as np


RUN_NAME = re.compile(r'test_budget(\d+)_lr([^_]+)_seed(\d+)')
PREDICTIONS = 'selected_test_predictions.jsonl'


def load_predictions(path):
    """Index saved correctness flags by pair ID and validate the strength labels."""
    rows = {}
    with path.open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            pair_id = row['pair_id']
            if pair_id in rows or row['magnitude'] not in (1, 2, 3):
                raise ValueError(f'Invalid strength or duplicate pair {pair_id} in {path}')
            if not isinstance(row['correct'], bool):
                raise ValueError(f'Expected boolean correctness for {pair_id} in {path}')
            rows[pair_id] = (row['prompt_id'], row['magnitude'], row['correct'])
    if not rows:
        raise ValueError(f'No predictions in {path}')
    return rows


def analyze(trials, strength, resamples, rng):
    # Every column contains the predictions of one matched training seed.
    """Estimate the mean matched accuracy gap within one preference strength."""
    pairs = defaultdict(list)
    bt_correct, candidate_correct = [], []
    for pair_id, (prompt, magnitude, _) in next(iter(trials.values()))[0].items():
        if magnitude != strength:
            continue
        bt = [baseline[pair_id][2] for baseline, _ in trials.values()]
        candidate = [model[pair_id][2] for _, model in trials.values()]
        bt_correct.append(bt)
        candidate_correct.append(candidate)
        pairs[prompt].append(len(bt_correct) - 1)
    if not pairs:
        return None
    bt = np.asarray(bt_correct, dtype=int)
    candidate = np.asarray(candidate_correct, dtype=int)
    differences = candidate - bt
    gaps = 100 * differences.mean(axis=0)
    counts = np.array([len(indices) for indices in pairs.values()])
    totals = np.array([differences[indices].mean(axis=1).sum()
                       for indices in pairs.values()])
    # Draw the same prompts for both objectives and every seed. The denominator
    # counts sampled pairs, matching the evaluator's pairwise accuracy.
    draws = np.empty(resamples)
    for start in range(0, resamples, 256):
        stop = min(start + 256, resamples)
        indices = rng.integers(len(counts), size=(stop - start, len(counts)))
        draws[start:stop] = 100 * totals[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return {
        'strength': strength, 'pairs': len(bt), 'prompts': len(counts),
        'bt_accuracy_pct': float(100 * bt.mean()),
        'candidate_accuracy_pct': float(100 * candidate.mean()),
        'mean_gap_pp': float(gaps.mean()),
        'gap_range_pp': [float(gaps.min()), float(gaps.max())],
        'prompt_bootstrap_ci95_pp': np.percentile(draws, [2.5, 97.5]).tolist(),
        'per_seed': [
            {'seed': seed, 'bt_accuracy_pct': float(100 * bt[:, i].mean()),
             'candidate_accuracy_pct': float(100 * candidate[:, i].mean()),
             'gap_pp': float(gaps[i])}
            for i, seed in enumerate(trials)
        ],
    }


def main():
    """Parse command-line options and run the workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True,
                        help='Parent of test_budget*_lr*_seed* directories')
    parser.add_argument('--resamples', type=int, default=10_000)
    parser.add_argument('--bootstrap-seed', type=int, default=42)
    parser.add_argument('--output', type=Path, help='Optional JSON report path')
    args = parser.parse_args()
    if args.resamples < 1 or args.bootstrap_seed < 0:
        parser.error('Expected positive resamples and a nonnegative bootstrap seed')

    groups = defaultdict(dict)
    reference = None
    for folder in sorted(args.root.glob('test_budget*_lr*_seed*')):
        match = RUN_NAME.fullmatch(folder.name)
        if match is None or not folder.is_dir():
            continue
        budget, lr, seed = match.groups()
        baseline = load_predictions(folder / 'bt' / PREDICTIONS)
        metadata = {pair: row[:2] for pair, row in baseline.items()}
        if reference is None:
            reference = metadata
        if metadata != reference:
            raise ValueError(f'Test pair, prompt, or strength mismatch in {folder}')
        candidates = sorted(folder.glob(f'*/{PREDICTIONS}'))
        for path in candidates:
            objective = path.parent.name
            if objective == 'bt':
                continue
            candidate = load_predictions(path)
            if {pair: row[:2] for pair, row in candidate.items()} != metadata:
                raise ValueError(f'Test pair, prompt, or strength mismatch in {path}')
            trials = groups[int(budget), float(lr), objective]
            if int(seed) in trials:
                raise ValueError(f'Duplicate trial in {folder}')
            trials[int(seed)] = (baseline, candidate)
    if not groups:
        parser.error('No test directories with BT and candidate predictions found under --root')

    rng = np.random.default_rng(args.bootstrap_seed)
    results = []
    for (budget, lr, objective), trials in sorted(groups.items()):
        trials = dict(sorted(trials.items()))
        print(f'\nBudget {budget}, LR {lr:g}, {objective} vs BT, seeds {list(trials)}')
        for strength in (1, 2, 3):
            result = analyze(trials, strength, args.resamples, rng)
            if result is None:
                continue
            results.append(dict(result, budget=budget, learning_rate=lr, objective=objective))
            low, high = result['prompt_bootstrap_ci95_pp']
            gaps = ', '.join(f"{row['seed']}: {row['gap_pp']:+.2f}" for row in result['per_seed'])
            print(f"  Strength {strength}: {result['pairs']} pairs, {result['prompts']} prompts | "
                  f"BT {result['bt_accuracy_pct']:.2f}%, {objective} "
                  f"{result['candidate_accuracy_pct']:.2f}% | "
                  f"gap {result['mean_gap_pp']:+.2f} pp, 95% CI [{low:+.2f}, {high:+.2f}] | "
                  f"seed gaps (pp): {gaps}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = {'resamples': args.resamples, 'bootstrap_seed': args.bootstrap_seed,
                  'interval_scope': 'Test-prompt uncertainty conditional on the trained seeds',
                  'results': results}
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
