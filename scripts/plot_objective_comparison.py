#!/usr/bin/env python3
"""Export training/validation curves and seed-level results without reading test."""
import argparse
from collections import defaultdict
from itertools import cycle
import csv
import json
import os
from pathlib import Path


def plot(root):
    """Export learning curves for available runs and their selected validation metrics."""
    root = Path(root)
    cache = root.resolve() / 'plot_cache'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from run_objective_comparison import OBJECTIVES

    # Discover trials from the output tree so archived results and new grids
    # use their actual budgets, learning rates, and seeds.
    trials = defaultdict(list)
    for folder in sorted(root.glob('budget*_lr*_seed*')):
        budget_label, objective, lr_label, seed_label = folder.name.split('_', 3)
        if folder.is_dir() and objective in OBJECTIVES and (folder / 'progress.jsonl').is_file():
            budget = int(budget_label.removeprefix('budget'))
            learning_rate = float(lr_label.removeprefix('lr'))
            seed = int(seed_label.removeprefix('seed'))
            trials[budget, objective].append((learning_rate, seed, folder))

    tables = []
    budgets = sorted({budget for budget, _ in trials})
    for budget in budgets:
        budget_trials = [trial for objective in OBJECTIVES for trial in trials[budget, objective]]
        colors = dict(zip(sorted({lr for lr, _, _ in budget_trials}), cycle(('#2166ac', '#b35806', '#35978f'))))
        styles = dict(zip(sorted({seed for _, seed, _ in budget_trials}), cycle(('-', '--', ':', '-.'))))
        fig, axes = plt.subplots(3, 4, figsize=(19, 11), squeeze=False)
        found = False
        for row, objective in enumerate(OBJECTIVES):
            for lr, seed, folder in sorted(trials[budget, objective]):
                color = colors[lr]
                linestyle = styles[seed]
                progress = folder / 'progress.jsonl'
                events = []
                for line in progress.read_text().splitlines():
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue  # May be plotting an active writer.
                # Replayed steps after a crash replace the earlier observation.
                training = {e['step']: e for e in events if 'train_objective_loss' in e}
                validation = {e['step']: e for e in events if 'validation' in e}
                label = f'LR {lr:g}, seed {seed}'
                for col, observations, key in ((0, training, 'train_objective_loss'),
                                               (1, validation, 'objective_loss'),
                                               (2, validation, 'nll'),
                                               (3, validation, 'accuracy')):
                    values = [observations[s] for s in sorted(observations)]
                    if values:
                        found = True
                        axes[row, col].plot([v['fractional_epoch'] for v in values],
                                            [v[key] if col == 0 else v['validation'][key] for v in values],
                                            color=color, linestyle=linestyle, label=label, linewidth=1.3)
                metrics = folder / 'metrics.json'
                if metrics.exists():
                    report = json.loads(metrics.read_text())
                    best = next(h for h in report['validation_history'] if h['step'] == report['selected_step'])
                    tables.append({'budget': budget, 'objective': objective, 'learning_rate': lr,
                                   'seed': seed, 'epochs_trained': report['epochs'],
                                   'selected_epoch': best['fractional_epoch'], 'selected_step': best['step'],
                                   **best['validation']})
            for col, title in enumerate(('Training objective (dropout enabled)', 'Validation objective',
                                          'Validation pairwise NLL', 'Validation accuracy')):
                ax = axes[row, col]
                ax.set_title(f'{objective}: {title}', fontsize=10)
                ax.set_xlabel('Epoch')
                ax.grid(alpha=.25)
                if col == 3:
                    ax.axhline(.5, color='gray', linewidth=.7, alpha=.5)
        if found:
            legend = {}
            for axis in axes.flat:
                handles, labels = axis.get_legend_handles_labels()
                legend.update(zip(labels, handles))
            fig.legend(legend.values(), legend.keys(), loc='upper center', ncol=4,
                       bbox_to_anchor=(.5, .96))
            fig.suptitle(f'Objective comparison at {budget:,} training pairs')
            fig.tight_layout(rect=(0, 0, 1, .93))
            fig.savefig(root / f'curves_budget{budget}.png', dpi=150)
            fig.savefig(root / f'curves_budget{budget}.pdf')
        plt.close(fig)
    if tables:
        fields = list(dict.fromkeys(k for row in tables for k in row))
        with (root / 'validation_results.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(tables)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/runs/objective_lr_comparison'))
    plot(parser.parse_args().root)
