#!/usr/bin/env python3
"""Four validation-only ordinal runs changing threshold initialization only."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from run_objective_comparison import build_command, trial_name, write_json

ROOT = Path('data/runs/ordinal_frequency_initialization')
BASELINE = Path('data/runs/objective_lr_comparison')


def configurations():
    """Enumerate the trial configurations for this experiment."""
    return [dict(budget=b, seed=s, objective='ordinal', learning_rate=3e-4)
            for b in (500, 4000) for s in (0, 1)]


def selected(report):
    """Retrieve the validation-selected checkpoint information for a completed trial."""
    return next(h for h in report['validation_history'] if h['step'] == report['selected_step'])


def summarize(status, active=None, failure=None):
    """Write or return the experiment metrics used for reporting."""
    trials = []
    for c in configurations():
        name = trial_name(c['budget'], c['objective'], c['learning_rate'], c['seed'])
        baseline = json.loads((BASELINE / name / 'metrics.json').read_text())
        target = ROOT / name / 'metrics.json'
        if target.exists():
            m = json.loads(target.read_text())
            old, new = selected(baseline), selected(m)
            trials.append(dict(c, validation=new['validation'], baseline_validation=old['validation'],
                               accuracy_delta_pp=100*(new['validation']['accuracy']-old['validation']['accuracy']),
                               selected_epoch=new['fractional_epoch'], initialization=m['ordinal_initialization'],
                               selected_threshold_gaps=m['ordinal_threshold_gaps'],
                               run_dir=str(target.parent), test=m['test']))
    aggregate = []
    for budget in (500, 4000):
        group = [t for t in trials if t['budget'] == budget]
        if len(group) == 2:
            aggregate.append({'budget': budget,
                              'mean_frequency_accuracy': statistics.mean(t['validation']['accuracy'] for t in group),
                              'mean_baseline_accuracy': statistics.mean(t['baseline_validation']['accuracy'] for t in group),
                              'mean_delta_pp': statistics.mean(t['accuracy_delta_pp'] for t in group)})
    write_json(ROOT / 'summary.json', {'status': status, 'active': active, 'failure': failure,
                                      'completed_runs': len(trials), 'total_runs': 4,
                                      'trials': trials, 'aggregate': aggregate, 'test': 'not evaluated'})


def plot():
    """Export learning curves for available runs and their selected validation metrics."""
    import os
    cache = ROOT.resolve() / 'plot_cache'
    cache.mkdir(exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for budget in (500, 4000):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for seed, color in ((0, '#2166ac'), (1, '#b35806')):
            name = trial_name(budget, 'ordinal', 3e-4, seed)
            for location, label, style in ((BASELINE, 'constant init', '--'), (ROOT, 'frequency init', '-')):
                path = location / name / 'progress.jsonl'
                if not path.exists():
                    continue
                history = {}
                for line in path.read_text().splitlines():
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if 'validation' in event:
                        history[event['step']] = event
                values = [history[s] for s in sorted(history)]
                for ax, key in zip(axes, ('accuracy', 'nll', 'ordinal_nll')):
                    ax.plot([v['fractional_epoch'] for v in values], [v['validation'][key] for v in values],
                            color=color, linestyle=style, label=f'{label}, seed {seed}')
                    ax.set_xlabel('Epoch')
                    ax.set_title(key)
                    ax.grid(alpha=.2)
        axes[0].legend(fontsize=8)
        fig.suptitle(f'Ordinal threshold initialization, {budget} pairs')
        fig.tight_layout()
        fig.savefig(ROOT / f'curves_budget{budget}.png', dpi=150)
        plt.close(fig)


def main():
    """Parse command-line options and run the workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    from train_lora_bt import frequency_ordinal_initialization
    initializers = {}
    baseline_hashes = {}
    for c in configurations():
        subset = Path(f'data/processed/helpsteer2/subsets/seed_{c["seed"]}/budget_{c["budget"]}.jsonl')
        rows = [json.loads(line) for line in subset.read_text(encoding='utf-8').splitlines()]
        initializers[f'{c["budget"]}_{c["seed"]}'] = frequency_ordinal_initialization([r['magnitude'] for r in rows])
        name = trial_name(c['budget'], c['objective'], c['learning_rate'], c['seed'])
        baseline_path = BASELINE / name / 'metrics.json'
        baseline = json.loads(baseline_path.read_text())
        if (baseline['budget'], baseline['seed'], baseline['learning_rate'], baseline['epochs']) != (
                c['budget'], c['seed'], 3e-4, 10 if c['budget'] == 500 else 2):
            raise ValueError('Unexpected baseline protocol')
        baseline_hashes[str(baseline_path)] = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    sources = [Path('scripts') / name for name in
               ('train_lora_bt.py', 'reward_inputs.py', 'run_objective_comparison.py', 'run_ordinal_frequency.py')]
    protocol = {'change': 'ordinal threshold initialization only: symmetric training-frequency quantiles',
                'initializer_version': 'symmetric-training-frequency-v1', 'initializers': initializers,
                'baseline_protocol': json.loads((BASELINE / 'protocol.json').read_text()),
                'baseline_metrics_sha256': baseline_hashes,
                'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                'training': 'LR 3e-4 for adapters, score head and threshold gaps; no separate threshold LR',
                'epochs': {'500': 10, '4000': 2}, 'seeds': [0, 1],
                'selection': 'maximum validation pairwise accuracy; earlier checkpoint on exact tie',
                'test': 'not evaluated'}
    p = ROOT / 'protocol.json'
    if p.exists() and json.loads(p.read_text()) != protocol:
        raise ValueError('Protocol or source files changed; refusing to mix runs')
    write_json(p, protocol)
    if args.prepare_only:
        summarize('prepared')
        print(json.dumps({'prepared_runs': 4, 'initializers': initializers}))
        return
    try:
        for c in configurations():
            name = trial_name(c['budget'], c['objective'], c['learning_rate'], c['seed'])
            folder = ROOT / name
            folder.mkdir(exist_ok=True)
            if (folder / 'metrics.json').exists():
                continue
            epochs = 10 if c['budget'] == 500 else 2
            command = build_command(c, epochs, folder) + ['--ordinal-initialization', 'train-frequency']
            print(json.dumps({'starting': name, 'command': command}), flush=True)
            summarize('running', dict(c, epochs=epochs))
            with (folder / 'console.log').open('a', encoding='utf-8') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
                write_json(ROOT / 'active.json', dict(c, epochs=epochs, pid=child.pid, command=command))
                last_step = None
                try:
                    while child.poll() is None:
                        time.sleep(10)
                        progress = folder / 'progress.jsonl'
                        if progress.exists():
                            history = []
                            for line in progress.read_text().splitlines():
                                try:
                                    event = json.loads(line)
                                except json.JSONDecodeError:
                                    continue
                                if 'validation' in event:
                                    history.append(event)
                            if history and history[-1]['step'] != last_step:
                                last_step = history[-1]['step']
                                summarize('running', dict(c, latest_validation=history[-1]))
                                plot()
                finally:
                    if child.poll() is None:
                        child.terminate()
                        child.wait()
                if child.returncode:
                    raise RuntimeError(f'{name} failed; see {folder / "console.log"}')
            report = json.loads((folder / 'metrics.json').read_text())
            if report['test'] is not None or report['ordinal_initialization']['method'] != 'train-frequency':
                raise ValueError('Unexpected training result')
            summarize('running')
            plot()
        summarize('complete')
    except BaseException as exc:
        summarize('failed', failure=str(exc))
        raise


if __name__ == '__main__':
    main()
