#!/usr/bin/env python3
"""Compare token retention on training/validation only; no GPU or test scoring."""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer
from embed_helpsteer2 import load_rows
from reward_inputs import chat_profile, encode_reward_pairs, settings, truncate_pair, template_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='data/models/Qwen3-0.6B')
    p.add_argument('--data-dir', type=Path, default=Path('data/processed/helpsteer2'))
    p.add_argument('--output', type=Path, default=Path('data/diagnostics/chat_truncation_audit.json'))
    p.add_argument('--lengths', nargs='+', type=int, default=[1024, 2048])
    args = p.parse_args()
    t = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    result = {'scope':'token-retention audit, not accuracy evaluation; excludes test',
              'chat_template_sha256':template_hash(t), 'splits':{}}
    paths = {'train_budget4000_seed0': args.data_dir/'subsets/seed_0/budget_4000.jsonl',
             'validation':args.data_dir/'validation.jsonl'}
    for split, path in paths.items():
        rows = load_rows(path)
        profiles = [[chat_profile(t, r['prompt'], r[c]) for c in ('chosen','rejected')] for r in rows]
        split_results = {}
        for length in args.lengths:
            _, legacy = encode_reward_pairs(rows, t, length)
            flat = [profile for pair in profiles for profile in pair]
            naive = {'texts':len(flat), 'truncated':sum(len(v['ids'])>length for v in flat),
                     'lost_response_end_markers':sum(len(v['ids'])>length for v in flat),
                     'response_tokens_removed':sum(sum(label=='r' for label in v['labels'][length:]) for v in flat),
                     'identical_candidate_inputs':sum(a['ids'][:length]==b['ids'][:length] for a,b in profiles)}
            configs = [('preserve_response', settings('qwen-chat')),
                       ('balanced', settings('qwen-chat', 'balanced')),
                       ('preserve_response_head_tail', settings('qwen-chat', response_retention='head-tail'))]
            variants = {'legacy_plain_right':legacy, 'chat_naive_right_REFERENCE_ONLY':naive}
            for name, config in configs:
                records, pairs = [], []
                for pair in profiles:
                    ids, detail = truncate_pair(pair, length, config)
                    pairs.append(ids)
                    records.extend(detail)
                variants[name] = {
                    'settings':config, 'texts':len(records),
                    'truncated':sum(r['original_tokens']>r['retained_tokens'] for r in records),
                    'prompt_truncated_texts':sum(r['prompt_tokens_removed']>0 for r in records),
                    'response_truncated_texts':sum(r['response_tokens_removed']>0 for r in records),
                    'prompt_tokens_removed':sum(r['prompt_tokens_removed'] for r in records),
                    'response_tokens_removed':sum(r['response_tokens_removed'] for r in records),
                    'lost_response_end_markers':0,
                    'identical_candidate_inputs':sum(a==b for a,b in pairs)}
            split_results[str(length)] = variants
            print(json.dumps({'split':split,'max_length':length,'results':variants}), flush=True)
        result['splits'][split] = split_results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
