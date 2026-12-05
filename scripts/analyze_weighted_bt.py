#!/usr/bin/env python3
"""Validation-only paired error and strength analysis of saved BT checkpoints."""
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import statistics


def digest(path):
    """Compute a stable SHA-256 identifier for the supplied input."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    """Write a JSON artifact for later analysis or resumption."""
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def paired_cases(rows, bt, weighted):
    """Align baseline and candidate scores on each comparison before counting outcomes."""
    ids = [r['pair_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate validation pair IDs')
    if set(bt) != set(ids) or set(weighted) != set(ids):
        raise ValueError('Prediction pair IDs differ from validation')
    cases = []
    for row in rows:
        a, b = bt[row['pair_id']], weighted[row['pair_id']]
        correct_a, correct_b = a > 0, b > 0
        outcome = ('both_correct' if correct_a else 'fix') if correct_b else (
            'break' if correct_a else 'both_incorrect')
        cases.append({'pair_id': row['pair_id'], 'prompt_id': row['prompt_id'],
                      'magnitude': row['magnitude'], 'bt_margin': a, 'weighted_margin': b,
                      'bt_correct': correct_a, 'weighted_correct': correct_b, 'outcome': outcome})
    return cases


def describe(cases):
    """Summarize counts and accuracy changes for the selected comparison cases."""
    counts = Counter(c['outcome'] for c in cases)
    n = len(cases)
    bt = sum(c['bt_correct'] for c in cases)
    weighted = sum(c['weighted_correct'] for c in cases)
    fixes, breaks = counts['fix'], counts['break']
    assert weighted - bt == fixes - breaks
    return {'pairs': n, 'both_correct': counts['both_correct'], 'both_incorrect': counts['both_incorrect'],
            'fixes': fixes, 'breaks': breaks, 'net_correct': fixes-breaks,
            'bt_accuracy': bt/n if n else None, 'weighted_accuracy': weighted/n if n else None,
            'accuracy_delta_pp': 100*(weighted-bt)/n if n else None,
            'bt_ties': sum(c['bt_margin'] == 0 for c in cases),
            'weighted_ties': sum(c['weighted_margin'] == 0 for c in cases)}


def predict(run, rows, validation_path, cache):
    """Score one saved reward adapter and retain pair-level margins."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed
    from train_lora_bt import encode_rows, evaluate
    from reward_inputs import template_hash
    report = json.loads((run / 'metrics.json').read_text())
    expected_hashes = {Path(k).name: v for k, v in report['source_sha256'].items()}
    if digest(validation_path) != expected_hashes['validation.jsonl']:
        raise ValueError('Validation data changed since training')
    selected = next(h['validation'] for h in report['validation_history'] if h['step'] == report['selected_step'])
    provenance = {'run': str(run), 'selected_step': report['selected_step'],
                  'validation_sha256': digest(validation_path),
                  'adapter_sha256': digest(run / 'best_adapter/adapter_model.safetensors'),
                  'metrics_sha256': digest(run / 'metrics.json'),
                  'evaluator_sha256': digest(Path('scripts/train_lora_bt.py')),
                  'preprocessing_sha256': digest(Path('scripts/reward_inputs.py')),
                  'tie_policy': 'margin > 0; zero margins count as incorrect',
                  'microbatch': report['comparison_microbatch'], 'split': 'validation'}
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved['provenance'] != provenance:
            raise ValueError(f'Stale prediction cache: {cache}')
        return saved
    set_seed(report['seed'])
    dtype = torch.bfloat16 if report['dtype'] == 'torch.bfloat16' else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(run / 'best_adapter', local_files_only=True)
    if template_hash(tokenizer) != report['chat_template_sha256']:
        raise ValueError('Saved template changed')
    base = AutoModelForSequenceClassification.from_pretrained(
        report['base_model'], num_labels=1, dtype=dtype, attn_implementation='sdpa', local_files_only=True)
    base.config.pad_token_id = tokenizer.pad_token_id
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, run / 'best_adapter', local_files_only=True).to('cuda')
    pairs, truncation = encode_rows(rows, tokenizer, report['max_length'], **report['preprocessing'])
    scores, margins = evaluate(model, pairs, tokenizer, dtype, report['comparison_microbatch'])
    if scores['accuracy'] != selected['accuracy'] or abs(scores['nll']-selected['nll']) > 1e-6:
        raise ValueError(f'Reloaded checkpoint does not reproduce selected validation metrics: {run}: {scores} vs {selected}')
    result = {'provenance': provenance, 'scores': scores, 'truncation': truncation,
              'predictions': [{'pair_id': row['pair_id'], 'margin': margin} for row, margin in zip(rows, margins)]}
    write_json(cache, result)
    del model, base
    torch.cuda.empty_cache()
    print(json.dumps({'evaluated': run.name, 'scores': scores, 'reproduced_training_metrics': True}), flush=True)
    return result


def build_report(rows, results, output):
    """Assemble the weighted-BT diagnostics across matched trials."""
    by_id = {r['pair_id']: r for r in rows}
    comparisons, all_cases = [], []
    for budget in (500, 4000):
        seed_cases = []
        for seed in (0, 1):
            predictions = [results[(budget, seed, objective)]['predictions'] for objective in ('bt', 'weighted-bt')]
            maps = [{p['pair_id']: p['margin'] for p in ps} for ps in predictions]
            cases = paired_cases(rows, *maps)
            seed_cases.append(cases)
            comparisons.append({'budget': budget, 'seed': seed, **describe(cases),
                                'by_strength': {str(m): describe([c for c in cases if c['magnitude'] == m])
                                                for m in (1, 2, 3)}})
            all_cases.extend(dict(c, budget=budget, seed=seed) for c in cases)
    aggregate = []
    for budget in (500, 4000):
        trials = [c for c in comparisons if c['budget'] == budget]
        case_maps = [{c['pair_id']: c for c in all_cases if c['budget'] == budget and c['seed'] == s} for s in (0, 1)]
        joint = Counter((case_maps[0][pid]['outcome'], case_maps[1][pid]['outcome']) for pid in by_id)
        aggregate.append({'budget': budget, 'unique_validation_pairs': len(rows), 'seeds': [0, 1],
                          'mean_bt_accuracy': statistics.mean(t['bt_accuracy'] for t in trials),
                          'mean_weighted_accuracy': statistics.mean(t['weighted_accuracy'] for t in trials),
                          'mean_delta_pp': statistics.mean(t['accuracy_delta_pp'] for t in trials),
                          'fixes_summed_over_seeds': sum(t['fixes'] for t in trials),
                          'breaks_summed_over_seeds': sum(t['breaks'] for t in trials),
                          'fixed_in_both_seeds': joint[('fix', 'fix')],
                          'broken_in_both_seeds': joint[('break', 'break')],
                          'opposite_direction_between_seeds': joint[('fix', 'break')] + joint[('break', 'fix')],
                          'by_strength': {str(m): {
                              'unique_pairs': trials[0]['by_strength'][str(m)]['pairs'],
                              'mean_bt_accuracy': statistics.mean(t['by_strength'][str(m)]['bt_accuracy'] for t in trials),
                              'mean_weighted_accuracy': statistics.mean(t['by_strength'][str(m)]['weighted_accuracy'] for t in trials),
                              'mean_delta_pp': statistics.mean(t['by_strength'][str(m)]['accuracy_delta_pp'] for t in trials),
                              'fixes_summed_over_seeds': sum(t['by_strength'][str(m)]['fixes'] for t in trials),
                              'breaks_summed_over_seeds': sum(t['by_strength'][str(m)]['breaks'] for t in trials)} for m in (1, 2, 3)}})
    summary = {'split': 'official validation', 'selection': 'existing maximum-validation-accuracy checkpoint per run',
               'models': 'standard BT vs weighted BT alpha=1; LR=3e-4; budgets 500/4000; seeds 0/1',
               'unique_pairs': len(rows), 'unique_prompts': len({r['prompt_id'] for r in rows}),
               'interpretation': 'Exploratory analysis on the checkpoint-selection set. Seed-summed counts repeat the same validation pairs; they are not independent additional examples.',
               'test': 'not loaded or evaluated', 'comparisons': comparisons, 'aggregate': aggregate}
    write_json(output / 'summary.json', summary)
    (output / 'paired_predictions.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in all_cases), encoding='utf-8')
    changes = [dict(c, prompt=by_id[c['pair_id']]['prompt'], chosen=by_id[c['pair_id']]['chosen'],
                    rejected=by_id[c['pair_id']]['rejected']) for c in all_cases if c['outcome'] in ('fix', 'break')]
    (output / 'changed_examples.jsonl').write_text(''.join(json.dumps(c, ensure_ascii=False)+'\n' for c in changes), encoding='utf-8')
    render_html(summary, changes, output / 'report.html')
    return summary


def render_html(summary, changes, path):
    """Render the diagnostic summary and examples as an HTML report."""
    e = html.escape
    body = ['<!doctype html><meta charset="utf-8"><title>Weighted BT validation analysis</title>',
            '<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#182433}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{padding:9px;border-bottom:1px solid #ddd;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:14px}summary{cursor:pointer;padding:12px}details{border:1px solid #ddd;margin:10px 0}select{padding:8px;margin-right:12px}.fix{border-left:5px solid #23855c}.break{border-left:5px solid #b54b41}</style>',
            '<h1>Weighted BT vs standard BT</h1><p>Official validation only. Existing accuracy-selected checkpoints. Zero margins count as incorrect.</p>',
            '<p>These examples were used for checkpoint selection. Results are exploratory; two seeds reuse the same validation examples.</p>',
            '<h2>Paired changes</h2><table><tr><th>Budget</th><th>Seed</th><th>Both correct</th><th>Both wrong</th><th>Fixes</th><th>Breaks</th><th>Net</th><th>Accuracy change (pp)</th></tr>']
    for c in summary['comparisons']:
        body.append('<tr>'+''.join(f'<td>{v}</td>' for v in [c['budget'],c['seed'],c['both_correct'],c['both_incorrect'],c['fixes'],c['breaks'],c['net_correct'],f"{c['accuracy_delta_pp']:+.2f}"])+'</tr>')
    body.append('</table><h2>Accuracy by strength, averaged over seeds</h2><table><tr><th>Budget</th><th>Strength</th><th>Unique pairs</th><th>BT</th><th>Weighted BT</th><th>Change (pp)</th><th>Fixes / breaks, summed over seeds</th></tr>')
    for a in summary['aggregate']:
        for m, s in a['by_strength'].items():
            body.append('<tr>'+''.join(f'<td>{v}</td>' for v in [a['budget'],m,s['unique_pairs'],f"{100*s['mean_bt_accuracy']:.2f}%",f"{100*s['mean_weighted_accuracy']:.2f}%",f"{s['mean_delta_pp']:+.2f}",f"{s['fixes_summed_over_seeds']} / {s['breaks_summed_over_seeds']}"])+'</tr>')
    body.append('</table><h2>Every fixed or broken example</h2><p>Chosen/rejected follow the dataset label. Margins are chosen reward minus rejected reward.</p>')
    for field, options in [('budget',['500','4000']),('seed',['0','1']),('outcome',['fix','break']),('strength',['1','2','3'])]:
        body.append(f'<label>{field} <select id="{field}" onchange="filter()"><option value="">all</option>'+''.join(f'<option>{x}</option>' for x in options)+'</select></label>')
    for c in changes:
        body.append(f'<details class="case {c["outcome"]}" data-budget="{c["budget"]}" data-seed="{c["seed"]}" data-outcome="{c["outcome"]}" data-strength="{c["magnitude"]}"><summary>{c["outcome"].upper()} · budget {c["budget"]} · seed {c["seed"]} · strength {c["magnitude"]} · {e(c["prompt"][:110])}</summary><p>Pair ID: {e(str(c["pair_id"]))}<br>BT margin: {c["bt_margin"]:.6g}; weighted margin: {c["weighted_margin"]:.6g}</p><h3>Prompt</h3><pre>{e(c["prompt"])}</pre><h3>Chosen response</h3><pre>{e(c["chosen"])}</pre><h3>Rejected response</h3><pre>{e(c["rejected"])}</pre></details>')
    body.append('<script>function filter(){for(const c of document.querySelectorAll(".case")){c.hidden=["budget","seed","outcome","strength"].some(k=>document.getElementById(k).value&&document.getElementById(k).value!==c.dataset[k]);}}</script>')
    path.write_text('\n'.join(body), encoding='utf-8')


def main():
    """Parse command-line options and run the workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/runs/objective_lr_comparison'))
    parser.add_argument('--output', type=Path, default=Path('data/diagnostics/weighted_bt_validation_analysis'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    validation_path = Path('data/processed/helpsteer2/validation.jsonl')
    rows = [json.loads(line) for line in validation_path.read_text(encoding='utf-8').splitlines()]
    results = {}
    for budget in (500, 4000):
        for seed in (0, 1):
            for objective in ('bt', 'weighted-bt'):
                name = f'budget{budget}_{objective}_lr0.0003_seed{seed}'
                results[(budget, seed, objective)] = predict(args.root / name, rows, validation_path,
                                                          args.output / f'{name}_predictions.json')
    summary = build_report(rows, results, args.output)
    print(json.dumps({'comparisons': summary['comparisons'], 'aggregate': summary['aggregate']}), flush=True)


if __name__ == '__main__':
    main()
