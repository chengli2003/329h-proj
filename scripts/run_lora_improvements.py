#!/usr/bin/env python3
"""Sequential, resumable validation-only LoRA improvement experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

DEFAULT_ROOT = Path('data/runs/lora_improvements_accuracy')


def best_trial(trials):
    """Stable tie break is experiment order; never read test results."""
    return max(trials, key=lambda t: t['best_validation']['accuracy'])


def main():
    """Parse command-line options and run the workflow."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    protocol = {
        'budget': 4000, 'seed': 0, 'loss_alpha': 0, 'epochs': 2,
        'selection': 'maximum official validation pairwise accuracy; ties resolved in run order',
        'stages': ['qv rank8 1024 tokens: learning rates 3e-5,1e-4,3e-4',
                   'broad rank8 1024 tokens at selected LR',
                   'rank16 1024 tokens with selected coverage and LR',
                   '2048 tokens with selected rank, coverage and LR'],
        'fixed': {'lora_alpha_over_rank': 2, 'dropout': .05, 'weight_decay': .01,
                  'effective_comparisons_per_step': 16, 'validation_every_steps': 50},
        'test_policy': 'no candidate test inference; lock validation winner then evaluate that model once',
        'scope': 'single seed staged search, not a full factorial or causal ablation',
    }
    protocol_path = args.root / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError('Existing protocol differs')
    protocol_path.write_text(json.dumps(protocol, indent=2)+'\n', encoding='utf-8')
    trials = []

    def run(name, lr, targets='qv', rank=8, length=1024):
        folder = args.root / name
        folder.mkdir(exist_ok=True)
        metrics = folder / 'metrics.json'
        settings = {'learning_rate': lr, 'targets': targets, 'rank': rank, 'max_length': length}
        if not metrics.exists():
            command = [sys.executable, '-u', 'scripts/train_lora_bt.py', '--epochs', '2',
                       '--validation-only', '--learning-rate', str(lr), '--rank', str(rank),
                       '--targets', targets, '--max-length', str(length),
                       '--microbatch', '2' if length == 2048 else '4',
                       '--output-dir', str(folder)]
            if (folder / 'last.pt').exists():
                command.append('--resume')
            print(json.dumps({'starting': name, **settings}), flush=True)
            with (folder / 'console.log').open('a', encoding='utf-8') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                previous = None
                try:
                    while child.poll() is None:
                        progress = folder / 'progress.jsonl'
                        if progress.exists():
                            lines = progress.read_text(encoding='utf-8').splitlines()
                            if lines and lines[-1] != previous:
                                try:
                                    event = json.loads(lines[-1])
                                except json.JSONDecodeError:
                                    event = None  # Writer may still be flushing this line.
                                if event is not None:
                                    previous = lines[-1]
                                    print(json.dumps({'run': name, 'event': event}), flush=True)
                        time.sleep(10)
                finally:
                    if child.poll() is None:
                        child.terminate()
                        child.wait()
                if child.returncode:
                    raise RuntimeError(f'{name} failed (exit {child.returncode}); see {folder / "console.log"}. Relaunch to resume a checkpoint.')
        report = json.loads(metrics.read_text(encoding='utf-8'))
        if report['test'] is not None:
            raise ValueError('Search candidate unexpectedly evaluated test')
        best = max(report['validation_history'], key=lambda h: h['validation']['accuracy'])
        if report['selected_step'] != best['step']:
            raise ValueError(f'{name} saved a different checkpoint than validation accuracy selects')
        trial = {'name': name, **settings, 'best_step': best['step'], 'best_epoch': best['epoch'],
                 'best_validation': best['validation'], 'elapsed_seconds': report['elapsed_seconds'],
                 'epoch1_best_accuracy': max(h['validation']['accuracy'] for h in report['validation_history'] if h['epoch'] == 1),
                 'epoch2_best_accuracy': max(h['validation']['accuracy'] for h in report['validation_history'] if h['epoch'] == 2),
                 'adapter': str(folder / 'best_adapter')}
        trials.append(trial)
        summary = {'protocol': protocol, 'completed_trials': trials, 'selected': best_trial(trials),
                   'status': 'in_progress', 'test': 'not evaluated'}
        (args.root / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
        print(json.dumps({'completed': trial}), flush=True)
        return trial

    for name, lr in [('lr_3e-5', 3e-5), ('lr_1e-4', 1e-4), ('lr_3e-4', 3e-4)]:
        run(name, lr)
    winner = best_trial(trials)
    run('broad_rank8', winner['learning_rate'], targets='broad')
    winner = best_trial(trials)
    run('rank16', winner['learning_rate'], targets=winner['targets'], rank=16)
    winner = best_trial(trials)
    run('length2048', winner['learning_rate'], targets=winner['targets'], rank=winner['rank'], length=2048)
    summary = {'protocol': protocol, 'completed_trials': trials, 'selected': best_trial(trials),
               'status': 'validation_complete', 'test': 'not evaluated',
               'training_script_sha256': hashlib.sha256(Path('scripts/train_lora_bt.py').read_bytes()).hexdigest()}
    (args.root / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    locked = {'selected': summary['selected'], 'criterion': 'maximum validation pairwise accuracy',
              'completed_candidates': len(trials)}
    (args.root / 'selection_locked.json').write_text(json.dumps(locked, indent=2)+'\n', encoding='utf-8')
    test_path = args.root / 'selected_test.json'
    if not test_path.exists():
        subprocess.run([sys.executable, '-u', 'scripts/evaluate_lora_run.py',
                        '--run-dir', str(args.root / summary['selected']['name']),
                        '--output', str(test_path)], check=True)
    summary['selected_test'] = json.loads(test_path.read_text())
    summary['test'] = 'selected winner evaluated once after validation selection'
    summary['status'] = 'complete'
    (args.root / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
