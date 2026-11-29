#!/usr/bin/env python3
"""Finish the fixed BT/weighted-BT grid; lock checkpoints, then evaluate test."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from run_objective_comparison import build_command, trial_name, write_json

ROOT = Path('data/runs/full_bt_grid_3e4')
PRIOR = Path('data/runs/objective_lr_comparison')
EPOCHS = {500: 10, 1000: 5, 2000: 3, 4000: 2}
EVAL_STEPS = {500: 16, 1000: 32, 2000: 50, 4000: 50}
OBJECTIVES = ('bt', 'weighted-bt')
SEEDS = (0, 1, 2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configurations():
    return [dict(budget=b, objective=o, learning_rate=3e-4, seed=s)
            for b in EPOCHS for o in OBJECTIVES for s in SEEDS]


def name(config):
    return trial_name(config['budget'], config['objective'], config['learning_rate'], config['seed'])


def verify_report(report, config, data_hashes):
    expected = {k: config[k] for k in ('budget','objective','learning_rate','seed')}
    expected.update(epochs=EPOCHS[config['budget']], max_length=2048, rank=8,
                    lora_alpha=16, lora_dropout=.05, weight_decay=.01,
                    effective_comparisons_per_step=16, comparison_microbatch=2,
                    gradient_clip_norm=1., optimizer='AdamW',
                    base_model='data/models/Qwen3-0.6B', alpha=1 if config['objective']=='weighted-bt' else 0)
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f'Incompatible {name(config)}: {key}={report.get(key)!r}, expected {value!r}')
    preprocessing = dict(input_format='qwen-chat', truncation_policy='preserve-response',
                         min_prompt_tokens=64, min_response_tokens=32,
                         prompt_retention='head-tail', response_retention='head')
    if report['preprocessing'] != preprocessing:
        raise ValueError('Incompatible preprocessing')
    if report['targets'] != ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']:
        raise ValueError('Incompatible LoRA coverage')
    if report['checkpoint_selection'] != 'maximum official validation pairwise accuracy; earlier checkpoint on exact tie':
        raise ValueError('Incompatible checkpoint selection')
    for path, expected_hash in report['source_sha256'].items():
        if data_hashes.get(str(Path(path))) != expected_hash:
            raise ValueError(f'Data changed since {name(config)}: {path}')
    best = max(report['validation_history'], key=lambda h: h['validation']['accuracy'])
    if best['step'] != report['selected_step']:
        raise ValueError('Saved checkpoint differs from predeclared selection')


def prepare():
    from embed_helpsteer2 import load_rows
    from train_bt import validate_splits
    ROOT.mkdir(parents=True, exist_ok=True)
    data = Path('data/processed/helpsteer2')
    partitions = {s: load_rows(data / f'{s}.jsonl') for s in ('train','validation','test')}
    paths = [data / f'{s}.jsonl' for s in partitions]
    for seed in SEEDS:
        previous = set()
        for budget in EPOCHS:
            path = data / f'subsets/seed_{seed}/budget_{budget}.jsonl'
            rows = load_rows(path)
            validate_splits(partitions, rows, budget)
            ids = {r['pair_id'] for r in rows}
            if not previous <= ids or any(r['magnitude'] not in (1,2,3) for r in rows):
                raise ValueError('Subsets must be nested and have valid strength labels')
            previous = ids
            paths.append(path)
    hashes = {str(p): digest(p) for p in paths}
    cells = []
    for config in configurations():
        prior = PRIOR / name(config)
        reused = (prior / 'metrics.json').exists()
        run_dir = prior if reused else ROOT / 'runs' / name(config)
        cell = dict(config, epochs=EPOCHS[config['budget']], eval_steps=EVAL_STEPS[config['budget']],
                    run_dir=str(run_dir), reused=reused,
                    test_output=str(ROOT/'evaluations'/name(config)/'test_metrics.json'))
        if reused:
            verify_report(json.loads((run_dir/'metrics.json').read_text()), config, hashes)
            cell['reused_metrics_sha256'] = digest(run_dir/'metrics.json')
        cells.append(cell)
    sources = [Path('scripts')/s for s in ('train_lora_bt.py','reward_inputs.py','run_objective_comparison.py',
                                         'evaluate_lora_run.py','run_full_bt_grid.py')]
    protocol = {'created_scope': 'user requested remaining budgets and all three seeds, followed by test evaluation',
                'cells': cells, 'data_sha256': hashes,
                'source_sha256': {str(p): digest(p) for p in sources},
                'weighted_bt_alpha': 1, 'ordinal': 'excluded by user',
                'selection': 'maximum validation pairwise accuracy, earliest exact tie; no test-driven selection',
                'test_phase': 'after every training run finishes, freeze all 24 checkpoint hashes, then evaluate each once',
                'runtime_environment': {'CUDA_LAUNCH_BLOCKING': '1'},
                'extensions': 'disabled', 'seeds': list(SEEDS), 'epochs': EPOCHS, 'validation_steps': EVAL_STEPS}
    protocol = json.loads(json.dumps(protocol))
    path = ROOT/'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Grid protocol, source, or reused artifacts changed; refusing to mix results')
    write_json(path, protocol)
    return protocol


def summarize(protocol, status, active=None, failure=None):
    cells = []
    for c in protocol['cells']:
        item = dict(c)
        run = Path(c['run_dir'])
        metrics = run/'metrics.json'
        if metrics.exists():
            m = json.loads(metrics.read_text())
            verify_report(m, c, protocol['data_sha256'])
            chosen = next(h for h in m['validation_history'] if h['step']==m['selected_step'])
            item.update(training_complete=True, selected_step=m['selected_step'],
                        selected_epoch=chosen['fractional_epoch'], validation=chosen['validation'])
        else:
            item['training_complete'] = False
        output = Path(c['test_output'])
        if output.exists():
            result = json.loads(output.read_text())
            if (result.get('adapter_sha256') != digest(run/'best_adapter/adapter_model.safetensors') or
                result.get('run_metrics_sha256') != digest(metrics) or
                result.get('test_source_sha256') != protocol['data_sha256'][str(Path('data/processed/helpsteer2/test.jsonl'))] or
                not output.with_name('selected_test_predictions.jsonl').exists()):
                raise ValueError('Test result provenance mismatch or incomplete predictions')
            item['test'] = result['test']
        cells.append(item)
    aggregate = []
    for budget in EPOCHS:
        for objective in OBJECTIVES:
            group = [c for c in cells if c['budget']==budget and c['objective']==objective]
            if all(c['training_complete'] for c in group):
                row = dict(budget=budget, objective=objective,
                           validation_mean_accuracy=statistics.mean(c['validation']['accuracy'] for c in group),
                           selected_epochs=[c['selected_epoch'] for c in group])
                if all('test' in c for c in group):
                    values = [c['test']['accuracy'] for c in group]
                    row.update(test_mean_accuracy=statistics.mean(values), test_seed_sample_std=statistics.stdev(values),
                               test_mean_nll=statistics.mean(c['test']['nll'] for c in group),
                               test_by_strength={str(k): statistics.mean(c['test']['by_strength'][str(k)]['accuracy'] for c in group) for k in (1,2,3)})
                aggregate.append(row)
    write_json(ROOT/'summary.json', {'status':status,'active':active,'failure':failure,'total_runs':len(cells),
                                    'training_complete':sum(c['training_complete'] for c in cells),
                                    'reused_runs':sum(c['reused'] for c in cells),
                                    'test_complete':sum('test' in c for c in cells),'cells':cells,'aggregate':aggregate,
                                    'updated':datetime.now().astimezone().isoformat()})


def execute(protocol, command, log_path, active):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    summarize(protocol, active['phase'], active)
    print(json.dumps({'starting':active,'command':command}),flush=True)
    with log_path.open('a',encoding='utf-8') as log:
        child = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        write_json(ROOT/'active.json',dict(active,pid=child.pid,command=command))
        last = None
        try:
            while child.poll() is None:
                time.sleep(10)
                if active['phase']=='training':
                    progress = Path(active['run_dir'])/'progress.jsonl'
                    if progress.exists():
                        observations=[]
                        for line in progress.read_text().splitlines():
                            try:
                                event=json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if 'validation' in event:
                                observations.append(event)
                        if observations and observations[-1]['step']!=last:
                            last=observations[-1]['step']
                            summarize(protocol,'training',dict(active,latest_validation=observations[-1]))
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
        if child.returncode:
            raise RuntimeError(f'{active} failed with exit {child.returncode}; see {log_path}')


def plot_results(protocol, include_test=False):
    cache=ROOT.resolve()/'plot_cache'
    cache.mkdir(exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(cache))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric in ('accuracy','nll','train_objective_loss'):
        fig,axes=plt.subplots(2,4,figsize=(17,7),squeeze=False)
        for c in protocol['cells']:
            path=Path(c['run_dir'])/'progress.jsonl'
            if not path.exists():
                continue
            observations={}
            for line in path.read_text().splitlines():
                try:
                    event=json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (metric=='train_objective_loss' and metric in event) or (metric!='train_objective_loss' and 'validation' in event):
                    observations[event['step']]=event
            values=[observations[s] for s in sorted(observations)]
            ax=axes[OBJECTIVES.index(c['objective']),list(EPOCHS).index(c['budget'])]
            ax.plot([v['fractional_epoch'] for v in values],
                    [v[metric] if metric=='train_objective_loss' else v['validation'][metric] for v in values],
                    label=f'seed {c["seed"]}')
        for i,o in enumerate(OBJECTIVES):
            for j,b in enumerate(EPOCHS):
                axes[i,j].set_title(f'{o}, {b} pairs')
                axes[i,j].set_xlabel('Epoch')
                axes[i,j].grid(alpha=.2)
                if axes[i,j].lines:
                    axes[i,j].legend(fontsize=8)
        fig.suptitle(f'Fixed 3e-4 BT grid: {metric}')
        fig.tight_layout()
        fig.savefig(ROOT/f'curves_{metric}.png',dpi=150)
        plt.close(fig)
    if include_test:
        summary=json.loads((ROOT/'summary.json').read_text())
        fig,ax=plt.subplots(figsize=(7,5))
        for objective in OBJECTIVES:
            rows=[r for r in summary['aggregate'] if r['objective']==objective]
            ax.errorbar([r['budget'] for r in rows],[r['test_mean_accuracy'] for r in rows],
                        yerr=[r['test_seed_sample_std'] for r in rows],marker='o',capsize=4,label=objective)
        ax.set_xscale('log',base=2)
        ax.set_xticks(list(EPOCHS),[str(b) for b in EPOCHS])
        ax.set_xlabel('Training pairs');ax.set_ylabel('Test accuracy')
        ax.set_title('Mean across 3 seeds; error bars show sample SD, not confidence intervals')
        ax.legend();ax.grid(alpha=.2);fig.tight_layout()
        fig.savefig(ROOT/'test_accuracy.png',dpi=160)
        fig.savefig(ROOT/'test_accuracy.pdf')
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    protocol=prepare()
    if args.prepare_only:
        summarize(protocol,'prepared')
        plot_results(protocol)
        print(json.dumps({'total_runs':24,'reused_runs':sum(c['reused'] for c in protocol['cells']),
                          'new_runs':sum(not c['reused'] for c in protocol['cells'])}))
        return
    os.environ['CUDA_LAUNCH_BLOCKING']='1'
    try:
        for c in protocol['cells']:
            run=Path(c['run_dir'])
            if not (run/'metrics.json').exists():
                command=build_command(c,c['epochs'],run)
                command[command.index('--eval-steps')+1]=str(c['eval_steps'])
                execute(protocol,command,run/'console.log',dict(c,phase='training'))
                summarize(protocol,'training')
                plot_results(protocol)
        # All validation-selected checkpoints are fixed before the first test call.
        frozen=[dict(c,adapter_sha256=digest(Path(c['run_dir'])/'best_adapter/adapter_model.safetensors'),
                     metrics_sha256=digest(Path(c['run_dir'])/'metrics.json')) for c in protocol['cells']]
        lock=ROOT/'locked_checkpoints.json'
        if lock.exists() and json.loads(lock.read_text())!=frozen:
            raise ValueError('Frozen checkpoints changed')
        write_json(lock,frozen)
        for c in frozen:
            run=Path(c['run_dir']);output=Path(c['test_output'])
            if digest(run/'best_adapter/adapter_model.safetensors')!=c['adapter_sha256'] or digest(run/'metrics.json')!=c['metrics_sha256']:
                raise ValueError('Checkpoint changed after locking')
            if not output.exists():
                command=[sys.executable,'-u','scripts/evaluate_lora_run.py','--run-dir',str(run),'--output',str(output)]
                execute(protocol,command,output.parent/'console.log',dict(c,phase='test_evaluation'))
            summarize(protocol,'test_evaluation')
        summarize(protocol,'complete')
        plot_results(protocol,include_test=True)
    except BaseException as exc:
        summarize(protocol,'failed',failure=str(exc))
        raise


if __name__=='__main__':
    main()
