#!/usr/bin/env python3
"""Evaluate one validation-selected saved adapter, without further fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from reward_data import load_rows
from train_lora_bt import encode_rows, evaluate, ordinal_metrics, summarize
from reward_inputs import template_hash


def main():
    """Parse command-line options and run the workflow."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data-dir', type=Path, default=Path('data/processed/helpsteer2'))
    args = p.parse_args()
    if args.output.exists():
        print(f'Skipping {args.run_dir}: output already exists at {args.output}')
        return
    report = json.loads((args.run_dir / 'metrics.json').read_text())
    test_path = args.data_dir / 'test.jsonl'
    expected = {Path(k).name: v for k, v in report['source_sha256'].items()}
    if hashlib.sha256(test_path.read_bytes()).hexdigest() != expected['test.jsonl']:
        raise ValueError('Test data changed since training')
    # Transformers can initialize a temporary classification head before PEFT restores it.
    set_seed(report.get('seed', 0))
    dtype = torch.bfloat16 if report['dtype'] == 'torch.bfloat16' else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.run_dir / 'best_adapter', local_files_only=True)
    if report.get('chat_template_sha256') and template_hash(tokenizer) != report['chat_template_sha256']:
        raise ValueError('Saved chat template differs from the training template')
    model = AutoModelForSequenceClassification.from_pretrained(
        report['base_model'], num_labels=1, dtype=dtype, attn_implementation='sdpa', local_files_only=True)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, args.run_dir / 'best_adapter', local_files_only=True).to('cuda')
    rows = load_rows(test_path)
    pairs, truncation = encode_rows(rows, tokenizer, report['max_length'], **report.get('preprocessing', {}))
    scores, margins = evaluate(model, pairs, tokenizer, dtype, report['comparison_microbatch'])
    if report.get('objective') == 'ordinal':
        scores.update(ordinal_metrics(margins, rows, report['ordinal_threshold_gaps']))
    scores['by_strength'] = {str(m): summarize([v for r, v in zip(rows, margins) if r['magnitude'] == m])
                             for m in (1, 2, 3)}
    result = {'selected_run': str(args.run_dir),
              'selected_step': report['selected_step'],
              'run_metrics_sha256': hashlib.sha256((args.run_dir/'metrics.json').read_bytes()).hexdigest(),
              'test_source_sha256': hashlib.sha256(test_path.read_bytes()).hexdigest(),
              'selection': report.get('checkpoint_selection', 'validation NLL only, before test scoring'),
              'preprocessing': report.get('preprocessing', {'input_format': 'plain', 'truncation_policy': 'right'}),
              'test': scores, 'truncation': truncation,
              'adapter_sha256': hashlib.sha256((args.run_dir/'best_adapter/adapter_model.safetensors').read_bytes()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions = args.output.with_name('selected_test_predictions.jsonl')
    temporary_predictions = predictions.with_suffix('.tmp')
    temporary_predictions.write_text(''.join(json.dumps({'pair_id': r['pair_id'], 'prompt_id': r['prompt_id'],
                                               'magnitude': r['magnitude'], 'margin': v, 'correct': v > 0})+'\n'
                                   for r, v in zip(rows, margins)), encoding='utf-8')
    temporary_predictions.replace(predictions)
    temporary_result = args.output.with_suffix('.tmp')
    temporary_result.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    temporary_result.replace(args.output)  # completion marker follows complete predictions
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
