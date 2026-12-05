#!/usr/bin/env python3
"""Resumable validation-only objective/budget/seed comparison at fixed LR."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

DEFAULT_MODEL = Path('data/models/Qwen3-0.6B')
DEFAULT_ROOT = Path('data/runs/objective_lr_comparison')
OBJECTIVES = ('bt', 'weighted-bt', 'ordinal')
LEARNING_RATES = (3e-4,)
SEEDS = (1, 2)
INITIAL_EPOCHS = {500: 10}


def write_json(path, value):
    """Write a JSON artifact for later analysis or resumption."""
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def trial_name(budget, objective, lr, seed):
    """Build the output directory name for one budget, objective, rate, and seed."""
    return f'budget{budget}_{objective}_lr{lr:g}_seed{seed}'


def configurations(budget):
    """Enumerate the trial configurations for this experiment."""
    return [dict(budget=budget, objective=o, learning_rate=lr, seed=s)
            for o in OBJECTIVES for lr in LEARNING_RATES for s in SEEDS]


def curve_diagnostic(report):
    """Conservative, predeclared signal to try a longer allowance, not convergence proof."""
    epochs = report['epochs']
    history = report['validation_history']
    early = [h for h in history if h['fractional_epoch'] <= .75 * epochs]
    late = [h for h in history if h['fractional_epoch'] > .75 * epochs]
    if not early or not late:
        raise ValueError('Need validation observations in both parts of the allowance')
    accuracy_gain = max(h['validation']['accuracy'] for h in late) - max(h['validation']['accuracy'] for h in early)
    loss_gain = min(h['validation']['objective_loss'] for h in early) - min(h['validation']['objective_loss'] for h in late)
    tolerance = 1 / history[0]['validation']['pairs']
    # Any new ranking best, or a material new objective-loss best, warrants a
    # longer common allowance for every configuration at this budget.
    needs_more = accuracy_gain >= tolerance - 1e-12 or loss_gain > .005
    best = max(history, key=lambda h: h['validation']['accuracy'])
    return {'late_accuracy_gain': accuracy_gain, 'late_objective_loss_improvement': loss_gain,
            'late_learning_signal': needs_more, 'selected_epoch': best['fractional_epoch'],
            'selected_step': best['step'], 'selected_validation': best['validation'],
            'minimum_pairwise_nll': min(h['validation']['nll'] for h in history),
            'minimum_objective_loss': min(h['validation']['objective_loss'] for h in history)}


def build_command(config, epochs, folder, model=DEFAULT_MODEL):
    """Construct the trainer command and request resume when a checkpoint exists."""
    command = [sys.executable, '-u', 'scripts/train_lora_bt.py',
               '--budget', str(config['budget']), '--seed', str(config['seed']),
               '--objective', config['objective'], '--learning-rate', str(config['learning_rate']),
               '--epochs', str(epochs), '--input-format', 'qwen-chat',
               '--truncation-policy', 'preserve-response', '--max-length', '2048',
               '--targets', 'broad', '--rank', '8', '--microbatch', '4',
               '--accumulation', '16', '--eval-steps', '16' if config['budget'] == 500 else '50',
               '--validation-only', '--output-dir', str(folder),
               '--model', str(model)]
    if config['objective'] == 'weighted-bt':
        command.extend(['--alpha', '1'])
    if (folder / 'last.pt').exists():
        command.extend(['--resume', '--revise-epochs'])
    return command


def aggregate(trials):
    """Combine trial statistics for matched seeds within each budget and objective."""
    groups = []
    for budget in INITIAL_EPOCHS:
        for objective in OBJECTIVES:
            rows = []
            for lr in LEARNING_RATES:
                selected = [t for t in trials if (t['budget'], t['objective'], t['learning_rate']) == (budget, objective, lr)]
                if len(selected) != len(SEEDS):
                    continue
                accuracies = [t['diagnostic']['selected_validation']['accuracy'] for t in selected]
                rows.append({'learning_rate': lr, 'mean_validation_accuracy': statistics.mean(accuracies),
                             'seed_accuracy_sample_std': statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0,
                             'mean_pairwise_nll_at_selected_checkpoint': statistics.mean(
                                 t['diagnostic']['selected_validation']['nll'] for t in selected),
                             'selected_epochs': [t['diagnostic']['selected_epoch'] for t in selected]})
            if rows:
                winner = max(rows, key=lambda r: (r['mean_validation_accuracy'], -r['learning_rate']))
                groups.append({'budget': budget, 'objective': objective, 'learning_rates': rows,
                               'fixed_learning_rate': LEARNING_RATES[0] if len(LEARNING_RATES) == 1 else None,
                               'preferred_learning_rate': winner['learning_rate'] if
                                   len(LEARNING_RATES) > 1 and len(rows) == len(LEARNING_RATES) else None})
    return groups


def summarize(root, status, active=None, failure=None):
    """Write or return the experiment metrics used for reporting."""
    trials = []
    for budget in INITIAL_EPOCHS:
        for config in configurations(budget):
            folder = root / trial_name(budget, config['objective'], config['learning_rate'], config['seed'])
            path = folder / 'metrics.json'
            if path.exists():
                report = json.loads(path.read_text())
                training = [json.loads(line) for line in (folder / 'progress.jsonl').read_text().splitlines()
                            if '"train_objective_loss"' in line]
                losses = [event['train_objective_loss'] for event in training]
                trials.append(dict(config, epochs=report['epochs'], diagnostic=curve_diagnostic(report),
                                   training_loss_first_intervals=statistics.mean(losses[:3]) if losses else None,
                                   training_loss_last_intervals=statistics.mean(losses[-3:]) if losses else None,
                                   elapsed_seconds=report['elapsed_seconds'], run_dir=str(folder)))
    allowances = []
    for budget in INITIAL_EPOCHS:
        rows = [t for t in trials if t['budget'] == budget]
        if len(rows) == len(configurations(budget)):
            maximum = max(t['diagnostic']['selected_epoch'] for t in rows)
            ceiling = min(t['epochs'] for t in rows)
            grace = 2 if budget == 500 else 1
            suggested = min(ceiling, math.ceil(maximum) + grace)
            allowances.append({'budget': budget, 'observed_epoch_allowance': ceiling,
                               'latest_selected_epoch': maximum, 'recommended_epoch_allowance': suggested,
                               'late_learning_signal': any(t['diagnostic']['late_learning_signal'] for t in rows),
                               'decision': 'provisional: late learning remains; inspect curves' if
                                   any(t['diagnostic']['late_learning_signal'] for t in rows) else
                                   'observed peaks covered with epoch grace; convergence is not guaranteed'})
    result = {'status': status, 'active': active, 'failure': failure, 'completed_cells': len(trials),
              'total_cells': sum(len(configurations(b)) for b in INITIAL_EPOCHS),
              'trials': trials, 'comparisons': aggregate(trials),
              'epoch_allowances': allowances, 'test': 'not evaluated',
              'updated': datetime.now().astimezone().isoformat()}
    write_json(root / 'summary.json', result)
    return result


def prepare(root, model):
    """Validate splits and record a protocol fingerprint before launching training."""
    from reward_data import load_rows, validate_splits
    data = Path('data/processed/helpsteer2')
    partitions = {n: load_rows(data / f'{n}.jsonl') for n in ('train', 'validation', 'test')}
    paths = [data / f'{n}.jsonl' for n in partitions]
    for seed in SEEDS:
        subsets = {}
        for budget in INITIAL_EPOCHS:
            path = data / f'subsets/seed_{seed}/budget_{budget}.jsonl'
            subset = load_rows(path)
            validate_splits(partitions, subset, budget)
            if any(r['magnitude'] not in (1, 2, 3) or abs(r['preference_strength']) != r['magnitude'] for r in subset):
                raise ValueError('Invalid strength labels')
            subsets[budget] = {r['pair_id'] for r in subset}
            paths.append(path)
    paths.extend(Path('scripts') / n for n in
                 ('train_lora_bt.py', 'reward_inputs.py', 'reward_data.py', 'run_objective_comparison.py', 'plot_objective_comparison.py'))
    paths.extend(Path(model) / n for n in ('config.json', 'tokenizer_config.json'))
    protocol = {'model': str(model), 'objectives': list(OBJECTIVES),
                'weighted_bt_alpha': 1, 'weighted_bt_normalization': 'mean magnitude over training subset',
                'ordinal': 'symmetric cumulative logit, learned positive threshold gaps, zero central threshold',
                'learning_rates': list(LEARNING_RATES), 'seeds': list(SEEDS), 'budgets': list(INITIAL_EPOCHS),
                'initial_epoch_allowances': INITIAL_EPOCHS,
                'extension': 'disabled: user-requested hard ceilings of 10 epochs at 500 pairs and 2 at 4000 pairs',
                'late_curve_rule': 'last quarter beats earlier best accuracy by >=1 validation pair OR objective loss by >0.005',
                'allowance_recommendation': 'latest accuracy-selected epoch across all cells at a budget, rounded up, plus 2 epochs at 500 or 1 at 4000; bounded by observed allowance',
                'fixed': {'rank': 8, 'targets': 'broad', 'lora_alpha': 16, 'dropout': .05,
                          'weight_decay': .01, 'gradient_clip_norm': 1., 'max_length': 2048,
                          'input_format': 'qwen-chat', 'truncation_policy': 'preserve-response',
                          'microbatch': 2, 'effective_batch': 16, 'optimizer': 'AdamW',
                          'scheduler': 'constant', 'eval_steps': {'500': 16, '4000': 50}},
                'checkpoint_selection': 'maximum validation pairwise accuracy; earliest checkpoint on exact tie',
                'lr_selection': 'disabled: fixed user-requested learning rate 3e-4; summarize both seeds per objective/budget',
                'test': 'never evaluated by this comparison',
                'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    # JSON round trip normalizes integer dictionary keys for the resume check.
    protocol = json.loads(json.dumps(protocol))
    root.mkdir(parents=True, exist_ok=True)
    target = root / 'protocol.json'
    if target.exists() and json.loads(target.read_text()) != protocol:
        raise ValueError('Protocol or source files changed: use a fresh root')
    write_json(target, protocol)


def run_trial(root, config, epochs, model):
    """Run or resume one trial and refresh progress artifacts during training."""
    name = trial_name(config['budget'], config['objective'], config['learning_rate'], config['seed'])
    folder = root / name
    folder.mkdir(exist_ok=True)
    metrics = folder / 'metrics.json'
    if metrics.exists():
        report = json.loads(metrics.read_text())
        if report['test'] is not None:
            raise ValueError('Candidate unexpectedly evaluated test')
        if report['epochs'] >= epochs:
            return report
        write_json(folder / f'metrics_epochs_{report["epochs"]}.json', report)
    command = build_command(config, epochs, folder, model)
    write_json(root / 'active.json', dict(config, epochs=epochs, command=command))
    summarize(root, 'running', dict(config, epochs=epochs))
    print(json.dumps({'starting': name, 'epochs': epochs, 'command': command}), flush=True)
    with (folder / 'console.log').open('a', encoding='utf-8') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
        write_json(root / 'active.json', dict(config, epochs=epochs, command=command, pid=child.pid))
        previous_validation_step = None
        try:
            while child.poll() is None:
                time.sleep(10)
                progress = folder / 'progress.jsonl'
                if progress.exists():
                    events = []
                    for line in progress.read_text().splitlines():
                        try:
                            events.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
                    observations = [event for event in events if 'validation' in event]
                    if observations and observations[-1]['step'] != previous_validation_step:
                        previous_validation_step = observations[-1]['step']
                        live = dict(config, epochs=epochs, pid=child.pid,
                                    latest_validation=observations[-1])
                        summarize(root, 'running', live)
                        from plot_objective_comparison import plot
                        plot(root)
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
        if child.returncode:
            raise RuntimeError(f'{name} failed with exit {child.returncode}; inspect {folder / "console.log"}')
    report = json.loads(metrics.read_text())
    if report['test'] is not None or report['epochs'] != epochs:
        raise ValueError('Unexpected training result')
    print(json.dumps({'completed': name, 'diagnostic': curve_diagnostic(report)}), flush=True)
    from plot_objective_comparison import plot
    plot(root)
    return report


def main():
    """Parse command-line options and run the workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL,
                        help='Path to the base model directory (default: data/models/Qwen3-0.6B)')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    prepare(args.root, args.model)
    if args.prepare_only:
        summarize(args.root, 'prepared')
        print(f'Prepared {sum(len(configurations(b)) for b in INITIAL_EPOCHS)} configurations; no training launched')
        return
    try:
        for budget, initial in INITIAL_EPOCHS.items():
            reports = [run_trial(args.root, config, initial, args.model) for config in configurations(budget)]
            decision = {'budget': budget, 'epoch_cap': initial, 'extended_epochs': None,
                        'reason': 'User-requested fixed ceiling; automatic extension disabled',
                        'diagnostics': [curve_diagnostic(r) for r in reports]}
            write_json(args.root / f'epoch_decision_budget{budget}.json', decision)
            summarize(args.root, 'running')
        summarize(args.root, 'complete')
        from plot_objective_comparison import plot
        plot(args.root)
    except BaseException as exc:
        summarize(args.root, 'failed', failure=str(exc))
        raise


if __name__ == '__main__':
    main()
