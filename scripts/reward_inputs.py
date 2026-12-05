"""Versioned reward inputs: legacy text or native Qwen chat with paired truncation."""
import hashlib
from collections import Counter

from reward_data import format_input


def settings(input_format='plain', truncation_policy=None, min_prompt_tokens=64,
             min_response_tokens=32, prompt_retention='head-tail', response_retention='head'):
    """Return the effective input formatting and truncation settings."""
    policy = truncation_policy or ('right' if input_format == 'plain' else 'preserve-response')
    if input_format not in ('plain', 'qwen-chat'):
        raise ValueError('Unknown input format')
    if (input_format == 'plain' and policy != 'right') or (input_format == 'qwen-chat' and policy not in ('preserve-response', 'balanced', 'none')):
        raise ValueError('plain requires right; qwen-chat requires preserve-response, balanced or none')
    if min_prompt_tokens < 0 or min_response_tokens < 1:
        raise ValueError('Invalid minimum content budgets')
    if prompt_retention not in ('head', 'tail', 'head-tail') or response_retention not in ('head', 'head-tail'):
        raise ValueError('Invalid content retention mode')
    return dict(input_format=input_format, truncation_policy=policy,
                min_prompt_tokens=min_prompt_tokens, min_response_tokens=min_response_tokens,
                prompt_retention=prompt_retention, response_retention=response_retention)


def template_hash(tokenizer):
    """Fingerprint the tokenizer chat template for checkpoint compatibility."""
    return hashlib.sha256((tokenizer.chat_template or '').encode('utf-8')).hexdigest()


def retained_indices(size, count, mode):
    """Select which token indices survive the requested retention policy."""
    count = max(0, min(size, count))
    if count == 0:
        return set()
    if mode == 'head':
        return set(range(count))
    if mode == 'tail':
        return set(range(size-count, size))
    head = (count + 1) // 2
    return set(range(head)) | set(range(size-(count-head), size))


def chat_profile(tokenizer, prompt, response):
    """Render the installed template exactly, then locate content by offsets.

    Boundary-crossing BPE tokens are protected with the chat scaffold. No
    decode/re-encode occurs after truncation. Only the generated final EOS is
    used as the reward endpoint; literal EOS strings in content are not used.
    """
    format_input(prompt, response)  # shared nonempty-string validation
    if not tokenizer.is_fast or not tokenizer.chat_template:
        raise ValueError('Native chat preprocessing requires a fast tokenizer with a chat template')
    if tokenizer.eos_token_id is None or tokenizer.eos_token_id == tokenizer.pad_token_id:
        raise ValueError('Reward-end EOS must exist and differ from padding')
    pm, rm = 'REWARD_PROMPT_SENTINEL', 'REWARD_RESPONSE_SENTINEL'
    while pm in prompt or pm in response or rm in prompt or rm in response:
        pm += '_X'
        rm += '_X'
    skeleton = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': pm},
         {'role': 'assistant', 'content': rm, 'reasoning_content': ''}],
        tokenize=False, add_generation_prompt=False, enable_thinking=False)
    if skeleton.count(pm) != 1 or skeleton.count(rm) != 1:
        raise ValueError('Unsupported template: content markers must occur exactly once')
    before, rest = skeleton.split(pm)
    middle, after = rest.split(rm)
    # Qwen's supplied template removes initial assistant newlines. Explicitly
    # supplying reasoning_content prevents it from rewriting literal </think>.
    response = response.lstrip('\n')
    rendered = before + prompt + middle + response + after
    native = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': prompt},
         {'role': 'assistant', 'content': response, 'reasoning_content': ''}],
        tokenize=False, add_generation_prompt=False, enable_thinking=False)
    if rendered != native:
        raise ValueError('Template content handling changed; audit preprocessing before training')
    ps, pe = len(before), len(before)+len(prompt)
    rs, re = pe+len(middle), pe+len(middle)+len(response)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded['input_ids'], encoded['offset_mapping']
    endpoints = [i for i, (id_, (start, end)) in enumerate(zip(ids, offsets))
                 if id_ == tokenizer.eos_token_id and start >= re and end > start]
    if not endpoints:
        raise ValueError('No template-generated response-end EOS found')
    end = endpoints[0] + 1
    ids, offsets = ids[:end], offsets[:end]
    labels = ['p' if ps <= a < b <= pe else 'r' if rs <= a < b <= re else 's'
              for a, b in offsets]
    return {'ids': ids, 'labels': labels,
            'prompt': [id_ for id_, label in zip(ids, labels) if label == 'p'],
            'response': [id_ for id_, label in zip(ids, labels) if label == 'r'],
            'overhead': labels.count('s')}


def truncate_pair(profiles, max_length, config):
    """Apply a shared prompt budget while retaining both candidate responses."""
    if config['truncation_policy'] == 'none':
        longest = max(len(p['ids']) for p in profiles)
        if longest > max_length:
            raise ValueError(f'Untruncated input has {longest} tokens, exceeding safety limit {max_length}; no tokens were removed')
        return [list(p['ids']) for p in profiles], [
            {'original_tokens': len(p['ids']), 'retained_tokens': len(p['ids']),
             'prompt_tokens_removed': 0, 'response_tokens_removed': 0} for p in profiles]
    if profiles[0]['prompt'] != profiles[1]['prompt']:
        raise ValueError('Candidate tokenizations disagree on prompt content')
    plen = len(profiles[0]['prompt'])
    max_response = max(len(p['response']) for p in profiles)
    capacity = max_length - max(p['overhead'] for p in profiles)
    pmin = min(plen, config['min_prompt_tokens'])
    rmin = min(max_response, config['min_response_tokens'])
    if capacity < pmin + rmin:
        raise ValueError('Token limit is too small for chat structure and minimum prompt/response budgets')
    if max(len(p['ids']) for p in profiles) <= max_length:
        pkeep = plen
    else:
        allowance = capacity - max_response
        if config['truncation_policy'] == 'balanced':
            allowance = max(allowance, capacity // 2)
        pkeep = min(plen, max(pmin, allowance), capacity-rmin)
    kept_prompt = retained_indices(plen, pkeep, config['prompt_retention'])
    results, records = [], []
    for profile in profiles:
        rlen = len(profile['response'])
        rkeep = min(rlen, max_length-profile['overhead']-pkeep)
        kept_response = retained_indices(rlen, rkeep, config['response_retention'])
        counts = Counter()
        result = []
        for id_, label in zip(profile['ids'], profile['labels']):
            index = counts[label]
            counts[label] += 1
            if label == 's' or (label == 'p' and index in kept_prompt) or (label == 'r' and index in kept_response):
                result.append(id_)
        if len(result) > max_length or result[-1] != profile['ids'][-1]:
            raise AssertionError('Truncation damaged the reward endpoint or length constraint')
        results.append(result)
        records.append({'original_tokens': len(profile['ids']), 'retained_tokens': len(result),
                        'prompt_tokens_removed': plen-pkeep, 'response_tokens_removed': rlen-rkeep})
    return results, records


def encode_reward_pairs(rows, tokenizer, max_length, **kwargs):
    """Format and tokenize both candidates using the same pair-level policy."""
    config = settings(**kwargs)
    if max_length < 2:
        raise ValueError('max_length must be at least 2')
    if config['input_format'] == 'plain':
        texts = [format_input(r['prompt'], r[c]) for r in rows for c in ('chosen', 'rejected')]
        tokens = tokenizer(texts, truncation=False, padding=False)['input_ids']
        count = sum(len(t) > max_length for t in tokens)
        return [[tokens[i][:max_length], tokens[i+1][:max_length]] for i in range(0, len(tokens), 2)], {
            'texts': len(tokens), 'truncated': count, 'fraction': count / len(tokens) if tokens else 0.}
    pairs, records = [], []
    for row in rows:
        profiles = [chat_profile(tokenizer, row['prompt'], row[c]) for c in ('chosen', 'rejected')]
        pair, details = truncate_pair(profiles, max_length, config)
        pairs.append(pair)
        records.extend(details)
    count = sum(r['original_tokens'] > r['retained_tokens'] for r in records)
    return pairs, {'texts': len(records), 'truncated': count,
                   'max_original_tokens': max((r['original_tokens'] for r in records), default=0),
                   'fraction': count/len(records) if records else 0.,
                   'prompt_truncated_texts': sum(r['prompt_tokens_removed'] > 0 for r in records),
                   'response_truncated_texts': sum(r['response_tokens_removed'] > 0 for r in records),
                   'prompt_tokens_removed': sum(r['prompt_tokens_removed'] for r in records),
                   'response_tokens_removed': sum(r['response_tokens_removed'] for r in records),
                   'lost_response_end_markers': 0,
                   'identical_candidate_inputs': sum(a == b for a, b in pairs)}
