#!/usr/bin/env python3
"""Four fresh 500-pair BT runs at 1e-4, compared to existing 3e-4 runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from run_objective_comparison import build_command, trial_name, write_json

ROOT = Path('data/runs/low_lr_500_comparison')
BASELINE = Path('data/runs/objective_lr_comparison')


def configurations():
    return [dict(budget=500, objective=o, learning_rate=1e-4, seed=s)
            for o in ('bt', 'weighted-bt') for s in (0, 1)]


def selected(report):
    return next(h for h in report['validation_history'] if h['step'] == report['selected_step'])


def baseline_path(config):
    return BASELINE / trial_name(500, config['objective'], 3e-4, config['seed']) / 'metrics.json'


def summarize(status, active=None, failure=None):
    trials = []
    for c in configurations():
        name = trial_name(500, c['objective'], 1e-4, c['seed'])
        path = ROOT / name / 'metrics.json'
        if path.exists():
            report = json.loads(path.read_text())
            baseline = json.loads(baseline_path(c).read_text())
            a, b = selected(baseline), selected(report)
            trials.append(dict(c, selected_epoch=b['fractional_epoch'], validation=b['validation'],
                               baseline_validation=a['validation'],
                               accuracy_delta_pp=100*(b['validation']['accuracy']-a['validation']['accuracy']),
                               minimum_validation_nll=min(h['validation']['nll'] for h in report['validation_history']),
                               baseline_minimum_validation_nll=min(h['validation']['nll'] for h in baseline['validation_history']),
                               selected_at_epoch_cap=b['fractional_epoch'] == 10,
                               run_dir=str(path.parent), test=report['test']))
    aggregate = []
    for objective in ('bt', 'weighted-bt'):
        group = [t for t in trials if t['objective'] == objective]
        if len(group) == 2:
            aggregate.append({'objective': objective,
                              'mean_accuracy_1e4': statistics.mean(t['validation']['accuracy'] for t in group),
                              'mean_accuracy_3e4': statistics.mean(t['baseline_validation']['accuracy'] for t in group),
                              'mean_accuracy_delta_pp': statistics.mean(t['accuracy_delta_pp'] for t in group),
                              'mean_selected_nll_1e4': statistics.mean(t['validation']['nll'] for t in group),
                              'mean_selected_nll_3e4': statistics.mean(t['baseline_validation']['nll'] for t in group)})
    write_json(ROOT / 'summary.json', {'status': status, 'active': active, 'failure': failure,
                                      'completed_runs': len(trials), 'total_runs': 4,
                                      'trials': trials, 'aggregate': aggregate, 'test': 'not evaluated'})


def plot():
    cache = ROOT.resolve() / 'plot_cache'
    cache.mkdir(exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for row, objective in enumerate(('bt', 'weighted-bt')):
        for seed, style in ((0, '-'), (1, '--')):
            for root, lr, color in ((ROOT, 1e-4, '#2166ac'), (BASELINE, 3e-4, '#b35806')):
                path = root / trial_name(500, objective, lr, seed) / 'progress.jsonl'
                if not path.exists():
                    continue
                train, validation = {}, {}
                for line in path.read_text().splitlines():
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if 'train_objective_loss' in event:
                        train[event['step']] = event
                    if 'validation' in event:
                        validation[event['step']] = event
                for col, observations, key in ((0, train, 'train_objective_loss'),
                                                (1, validation, 'accuracy'), (2, validation, 'nll')):
                    values = [observations[s] for s in sorted(observations)]
                    axes[row, col].plot([v['fractional_epoch'] for v in values],
                                        [v[key] if col == 0 else v['validation'][key] for v in values],
                                        color=color, linestyle=style, label=f'LR {lr:g}, seed {seed}')
        for col, title in enumerate(('Training objective (dropout enabled)', 'Validation accuracy', 'Validation pairwise NLL')):
            axes[row, col].set_title(f'{objective}: {title}', fontsize=10)
            axes[row, col].set_xlabel('Epoch')
            axes[row, col].grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('500-pair BT comparison: 1e-4 vs 3e-4; 10 epochs')
    fig.tight_layout()
    fig.savefig(ROOT / 'curves.png', dpi=150)
    fig.savefig(ROOT / 'curves.pdf')
    plt.close(fig)


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    hashes = {}
    fixed = {'budget': 500, 'epochs': 10, 'max_length': 2048, 'rank': 8,
             'lora_alpha': 16, 'lora_dropout': .05, 'weight_decay': .01,
             'effective_comparisons_per_step': 16, 'comparison_microbatch': 2,
             'gradient_clip_norm': 1., 'optimizer': 'AdamW'}
    for c in configurations():
        path = baseline_path(c)
        baseline = json.loads(path.read_text())
        if any(baseline[k] != value for k, value in fixed.items()):
            raise ValueError(f'Unexpected baseline training settings: {path}')
        if baseline['objective'] != c['objective'] or baseline['seed'] != c['seed'] or baseline['learning_rate'] != 3e-4:
            raise ValueError('Unexpected baseline identity')
        if baseline['preprocessing']['input_format'] != 'qwen-chat' or baseline['preprocessing']['truncation_policy'] != 'preserve-response':
            raise ValueError('Unexpected baseline preprocessing')
        for data_path, expected in baseline['source_sha256'].items():
            if hashlib.sha256(Path(data_path).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Data changed since baseline: {data_path}')
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    sources = [Path('scripts') / name for name in
               ('train_lora_bt.py', 'reward_inputs.py', 'run_objective_comparison.py', 'run_low_lr_500.py')]
    protocol = {'change': 'learning rate only: 1e-4 versus existing 3e-4 baselines',
                'initialization': 'fresh training from the same base checkpoint and seed, not continuation of 3e-4 models',
                'configurations': configurations(), 'fixed': fixed, 'weighted_bt_alpha': 1,
                'preprocessing': json.loads(baseline_path(configurations()[0]).read_text())['preprocessing'],
                'base_model': 'data/models/Qwen3-0.6B', 'targets': 'broad',
                'eval_steps': 16, 'epoch_extensions': 'disabled',
                'selection': 'maximum validation pairwise accuracy; earliest checkpoint on exact tie',
                'baseline_metrics_sha256': hashes,
                'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                'test': 'no test inference; partition hashes checked for consistency only'}
    path = ROOT / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Protocol or source files changed; use a fresh output directory')
    write_json(path, protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    prepare()
    if args.prepare_only:
        summarize('prepared')
        plot()
        print('Prepared four fresh 1e-4 runs at 500 pairs; baseline settings and data verified')
        return
    try:
        for c in configurations():
            name = trial_name(500, c['objective'], 1e-4, c['seed'])
            folder = ROOT / name
            folder.mkdir(exist_ok=True)
            if (folder / 'metrics.json').exists():
                continue
            command = build_command(c, 10, folder)
            print(json.dumps({'starting': name, 'command': command}), flush=True)
            summarize('running', c)
            with (folder / 'console.log').open('a', encoding='utf-8') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
                write_json(ROOT / 'active.json', dict(c, pid=child.pid, command=command))
                last_step = None
                try:
                    while child.poll() is None:
                        time.sleep(10)
                        progress = folder / 'progress.jsonl'
                        if progress.exists():
                            observations = []
                            for line in progress.read_text().splitlines():
                                try:
                                    event = json.loads(line)
                                except json.JSONDecodeError:
                                    continue
                                if 'validation' in event:
                                    observations.append(event)
                            if observations and observations[-1]['step'] != last_step:
                                last_step = observations[-1]['step']
                                summarize('running', dict(c, latest_validation=observations[-1]))
                                plot()
                finally:
                    if child.poll() is None:
                        child.terminate()
                        child.wait()
                if child.returncode:
                    raise RuntimeError(f'{name} failed; see {folder / "console.log"}')
            report = json.loads((folder / 'metrics.json').read_text())
            if report['test'] is not None or report['epochs'] != 10 or report['learning_rate'] != 1e-4:
                raise ValueError('Unexpected training result')
            summarize('running')
            plot()
        summarize('complete')
    except BaseException as exc:
        summarize('failed', failure=str(exc))
        raise


if __name__ == '__main__':
    main()
