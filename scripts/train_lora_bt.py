#!/usr/bin/env python3
"""Train a LoRA reward model with BT, weighted BT, or ordinal supervision."""
import argparse
import sys
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from reward_data import INPUT_TEMPLATE, load_rows, validate_splits
from reward_inputs import encode_reward_pairs, settings as input_settings, template_hash

TARGETS = {'qv': ['q_proj', 'v_proj'],
           'broad': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']}


def epoch_orders(size, epochs, seed=0):
    """Generate repeatable training permutations from a local NumPy generator."""
    rng = np.random.default_rng(seed)
    return [rng.permutation(size) for _ in range(epochs)]


def atomic_torch_save(value, path):
    """Publish a complete checkpoint by replacing the previous file atomically."""
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def trainable_state(model):
    """Copy the trainable tensors to CPU for adapter checkpointing."""
    return {n: v.detach().cpu().clone() for n, v in model.named_parameters() if v.requires_grad}


def check_resume_fingerprint(saved, current, extend_epochs=False, revise_epochs=False):
    """Allow only explicitly requested epoch changes; preserve every other setting."""
    if not extend_epochs and not revise_epochs:
        if saved != current:
            raise ValueError('Resume settings/data differ from the saved run')
        return
    old_epochs = saved['settings']['epochs']
    if not revise_epochs and current['settings']['epochs'] < old_epochs:
        raise ValueError('Extended epochs cannot reduce the saved epoch allowance')
    expected = dict(saved, settings=dict(saved['settings'], epochs=current['settings']['epochs']))
    if expected != current:
        raise ValueError('Epoch extension cannot change any other settings or data')


def encode_rows(rows, tokenizer, max_length, **preprocessing):
    """Encode each comparison with the saved reward-input policy."""
    return encode_reward_pairs(rows, tokenizer, max_length, **preprocessing)


def batch_inputs(pairs, tokenizer, device):
    """Pad the chosen and rejected sequences for one comparison microbatch."""
    ids = [seq for pair in pairs for seq in pair]
    return tokenizer.pad({'input_ids': ids}, padding=True, return_tensors='pt').to(device)


def pair_margins(logits):
    """Subtract rejected scores from chosen scores in paired order."""
    rewards = logits.float().reshape(-1, 2)
    return rewards[:, 0] - rewards[:, 1]


def ordinal_log_probs(margins, gaps):
    """Log probabilities for labels -3, -2, -1, +1, +2, +3."""
    inner, outer = gaps.cumsum(0).unbind()
    cutoffs = torch.stack((-outer, -inner, inner.new_zeros(()), inner, outer))
    boundaries = cutoffs - margins.unsqueeze(-1)
    lower, upper = boundaries[..., :-1], boundaries[..., 1:]
    widths = torch.stack((gaps[1], gaps[0], gaps[0], gaps[1]))
    middle = F.logsigmoid(upper) + F.logsigmoid(-lower) + torch.log(-torch.expm1(-widths))
    return torch.cat((F.logsigmoid(boundaries[..., :1]), middle,
                      F.logsigmoid(-boundaries[..., -1:])), dim=-1)


def frequency_ordinal_initialization(magnitudes):
    """Match empirical magnitude frequencies at zero margin, with symmetric signs.

    Winner-first storage contains positive magnitudes only. Splitting each
    magnitude's mass equally across signs preserves the fixed zero threshold.
    Half-count smoothing is used only when a category is absent.
    """
    values = list(magnitudes)
    if not values or any(m not in (1, 2, 3) for m in values):
        raise ValueError('Initialization requires nonempty training magnitudes in {1,2,3}')
    counts = Counter(values)
    smoothing = .5 if any(counts[m] == 0 for m in (1, 2, 3)) else 0.
    frequencies = [(counts[m] + smoothing) / (len(values) + 3*smoothing) for m in (1, 2, 3)]
    q1, q2 = .5 + frequencies[0]/2, .5 + (frequencies[0]+frequencies[1])/2
    inner, outer = (math.log(q)-math.log1p(-q) for q in (q1, q2))
    gaps = [inner, outer-inner]
    if min(gaps) <= 1e-4:
        raise ValueError('Training frequencies imply gaps below the model minimum')
    return {'method': 'train-frequency', 'counts': {str(m): counts[m] for m in (1, 2, 3)},
            'magnitude_probabilities': frequencies, 'pseudocount_per_category': smoothing,
            'initial_gaps': gaps, 'initial_thresholds': [-outer, -inner, 0., inner, outer],
            'label_source': 'training subset only; signs symmetrized'}


def ordinal_metrics(margins, rows, gaps):
    """Summarize ordinal predictions against signed preference-strength labels."""
    strengths = torch.tensor([r['preference_strength'] for r in rows])
    signed_margins = torch.tensor(margins, dtype=torch.float64) * strengths.sign()
    targets = strengths + 3 - (strengths > 0).long()
    log_probs = ordinal_log_probs(signed_margins, torch.as_tensor(gaps, dtype=torch.float64))
    counts = torch.bincount(6 * targets + log_probs.argmax(dim=1), minlength=36)
    return {'ordinal_nll': -log_probs.gather(1, targets[:, None]).mean().item(),
            'ordinal_labels': [-3, -2, -1, 1, 2, 3],
            'ordinal_confusion_matrix': counts.reshape(6, 6).tolist()}


def objective_loss(margins, magnitudes, objective, weights=None, raw_gaps=None):
    """Compute the configured pairwise or ordinal training loss."""
    if objective == 'ordinal':
        gaps = F.softplus(raw_gaps) + 1e-4
        log_probs = ordinal_log_probs(margins, gaps)
        return -log_probs.gather(1, (magnitudes + 2)[:, None]).mean()
    per_pair = F.softplus(-margins)
    if objective == 'weighted-bt':
        per_pair = per_pair * weights
    return per_pair.mean()


def summarize(margins):
    """Compute strict pairwise accuracy, logistic NLL, and the score-tie count."""
    if len(margins) == 0:
        return {'pairs': 0, 'accuracy': None, 'nll': None, 'score_ties': 0}
    m = torch.tensor(margins, dtype=torch.float64)
    return {'pairs': len(m), 'accuracy': (m > 0).double().mean().item(),
            'nll': F.softplus(-m).mean().item(), 'score_ties': (m == 0).sum().item()}


@torch.inference_mode()
def evaluate(model, pairs, tokenizer, dtype, microbatch=4):
    """Score comparison margins without gradients and summarize pairwise performance."""
    model.eval()
    margins = []
    for i in range(0, len(pairs), microbatch):
        with torch.autocast('cuda', dtype=dtype):
            logits = model(**batch_inputs(pairs[i:i+microbatch], tokenizer, 'cuda')).logits
        margins.extend(pair_margins(logits).cpu().tolist())
    return summarize(margins), margins


def main():
    """Parse command-line options and run the workflow."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data/processed/helpsteer2'))
    p.add_argument('--model', default='data/models/Qwen3-0.6B')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--budget', type=int, default=4000)
    p.add_argument('--seed', type=int, default=0, help='Subset, model initialization, and epoch ordering seed')
    p.add_argument('--objective', choices=['bt', 'weighted-bt', 'ordinal'], default='bt')
    p.add_argument('--ordinal-initialization', choices=['constant', 'train-frequency'], default='train-frequency')
    p.add_argument('--alpha', type=float, help='Strength exponent for weighted BT (default: 1)')
    p.add_argument('--max-length', type=int, default=1024)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--accumulation', type=int, default=16)
    p.add_argument('--microbatch', type=int, default=4, help='Comparisons per GPU forward pass; accumulation is effective comparisons per optimizer step')
    p.add_argument('--eval-steps', type=int, default=50)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--targets', choices=TARGETS, default='qv')
    p.add_argument('--input-format', choices=['plain', 'qwen-chat'], default='plain')
    p.add_argument('--truncation-policy', choices=['right', 'preserve-response', 'balanced', 'none'])
    p.add_argument('--min-prompt-tokens', type=int, default=64)
    p.add_argument('--min-response-tokens', type=int, default=32)
    p.add_argument('--prompt-retention', choices=['head', 'tail', 'head-tail'], default='head-tail')
    p.add_argument('--response-retention', choices=['head', 'head-tail'], default='head')
    p.add_argument('--validation-only', action='store_true', help='Do not run test inference')
    p.add_argument('--resume', action='store_true', help='Resume a matching local optimizer checkpoint')
    p.add_argument('--extend-epochs', action='store_true', help='With --resume, increase only the epoch ceiling')
    p.add_argument('--revise-epochs', action='store_true', help='With --resume, change only the epoch ceiling; cannot undo completed updates')
    p.add_argument('--smoke-pairs', type=int, default=0, help='Training-only timing check; does not evaluate test')
    args = p.parse_args()
    if args.ordinal_initialization != 'constant' and args.objective != 'ordinal':
        if any(arg in sys.argv for arg in ('--ordinal-initialization',)):
            p.error('--ordinal-initialization train-frequency requires --objective ordinal')
        args.ordinal_initialization = 'constant'
    if args.extend_epochs and not args.resume:
        p.error('--extend-epochs requires --resume')
    if args.revise_epochs and (not args.resume or args.extend_epochs):
        p.error('--revise-epochs requires --resume and cannot combine with --extend-epochs')
    if args.budget < 1 or not 0 <= args.seed < 2**32:
        p.error('Budget must be positive and seed must be in [0, 2**32)')
    if args.alpha is not None and (args.objective != 'weighted-bt' or
                                   not math.isfinite(args.alpha) or args.alpha < 0):
        p.error('--alpha requires weighted-bt and a finite, nonnegative value')
    if args.alpha is None:
        args.alpha = {'bt': 0, 'weighted-bt': 1, 'ordinal': None}[args.objective]
    if args.output_dir is None:
        suffix = f'_alpha{args.alpha:g}' if args.objective == 'weighted-bt' else ''
        objective = args.objective.replace('-', '_')
        if args.ordinal_initialization == 'train-frequency':
            objective += '_frequency_init'
        args.output_dir = Path(f'data/runs/lora_{objective}{suffix}_budget{args.budget}_seed{args.seed}')
    try:
        preprocessing = input_settings(**{k: getattr(args, k) for k in input_settings().keys()})
    except ValueError as exc:
        p.error(str(exc))
    args.truncation_policy = preprocessing['truncation_policy']
    if args.max_length < 2 or args.accumulation < 1 or args.microbatch < 1 or args.eval_steps < 1 or args.learning_rate <= 0 or args.epochs < 1 or args.rank < 1 or args.smoke_pairs < 0:
        p.error('Invalid training settings')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA-enabled PyTorch and an NVIDIA GPU are required')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / 'metrics.json').exists() and not args.smoke_pairs and not args.extend_epochs:
        raise RuntimeError('Completed run already exists. Choose another output-dir intentionally to rerun.')
    if (args.output_dir / 'progress.jsonl').exists() and not args.resume and not args.smoke_pairs:
        raise RuntimeError('Interrupted output exists; use --resume or choose a new output directory')
    # Seed model/head initialization and dropout before loading the backbone.
    set_seed(args.seed)
    def log_event(event):
        with (args.output_dir / 'progress.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(event) + '\n')
        print(json.dumps(event), flush=True)
    partitions = {n: load_rows(args.data_dir / f'{n}.jsonl') for n in ('train', 'validation', 'test')}
    subset_path = args.data_dir / f'subsets/seed_{args.seed}/budget_{args.budget}.jsonl'
    train_rows = load_rows(subset_path)
    validate_splits(partitions, train_rows, args.budget)
    fingerprint = {'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                                if k not in ('resume', 'output_dir', 'extend_epochs', 'revise_epochs')},
                   'sources': {n: hashlib.sha256((args.data_dir / f'{n}.jsonl').read_bytes()).hexdigest()
                               for n in partitions},
                   'subset': hashlib.sha256(subset_path.read_bytes()).hexdigest(),
                   'model_config': hashlib.sha256((Path(args.model) / 'config.json').read_bytes()).hexdigest()}
    if args.ordinal_initialization == 'constant':
        fingerprint['settings'].pop('ordinal_initialization')  # legacy checkpoint compatibility
    # Preserve compatibility with legacy plain-text optimizer checkpoints.
    if preprocessing == input_settings():
        for key in preprocessing:
            fingerprint['settings'].pop(key, None)
    if (args.objective, args.budget, args.seed) == ('bt', 4000, 0):
        for key in ('objective', 'alpha', 'budget', 'seed'):
            fingerprint['settings'].pop(key)
    fingerprint['checkpoint_selection'] = 'validation_pairwise_accuracy'
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True,
                                             padding_side='right', truncation_side='right')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.input_format == 'qwen-chat':
        fingerprint['chat_template_sha256'] = template_hash(tokenizer)
        fingerprint['preprocessing_version'] = 'qwen-chat-v1'
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1, dtype=dtype, attn_implementation='sdpa', local_files_only=True)
    base.config.pad_token_id = tokenizer.pad_token_id
    base.config.use_cache = False
    if args.truncation_policy == 'none' and args.max_length > base.config.max_position_embeddings:
        raise ValueError('Untruncated safety limit exceeds the model context capacity')
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=args.rank, lora_alpha=2*args.rank, lora_dropout=0.05,
        target_modules=TARGETS[args.targets], modules_to_save=['score'], bias='none'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.to('cuda')
    ordinal_initialization = None
    if args.objective == 'ordinal':
        raw_gaps = torch.zeros(2)
        if args.ordinal_initialization == 'train-frequency':
            ordinal_initialization = frequency_ordinal_initialization([row['magnitude'] for row in train_rows])
            adjusted = torch.tensor(ordinal_initialization['initial_gaps'], dtype=torch.float32) - 1e-4
            raw_gaps = adjusted + torch.log(-torch.expm1(-adjusted))  # stable inverse softplus
        else:
            gaps = (F.softplus(raw_gaps) + 1e-4).tolist()
            ordinal_initialization = {'method': 'constant', 'initial_gaps': gaps,
                                      'initial_thresholds': [-sum(gaps), -gaps[0], 0., gaps[0], sum(gaps)]}
        model.register_parameter('ordinal_raw_gaps', torch.nn.Parameter(raw_gaps.to('cuda')))
        log_event({'ordinal_initialization': ordinal_initialization})
    trainable = sum(v.numel() for v in model.parameters() if v.requires_grad)
    print(json.dumps({'device': torch.cuda.get_device_name(0), 'dtype': str(dtype),
                      'trainable_parameters': trainable, 'total_parameters': sum(v.numel() for v in model.parameters())}), flush=True)
    train, train_truncation = encode_rows(train_rows, tokenizer, args.max_length, **preprocessing)
    magnitudes = torch.tensor([row['magnitude'] for row in train_rows], device='cuda')
    weights = None
    if args.objective == 'weighted-bt':
        weights = (magnitudes.double().log().sub(magnitudes.max().double().log()) * args.alpha).exp()
        weights = (weights / weights.mean()).float()
    if args.smoke_pairs:
        # Use actual token lengths so the memory check includes the longest inputs.
        longest = sorted(range(len(train)), key=lambda i: max(map(len, train[i])),
                         reverse=True)[:args.smoke_pairs]
        train = [train[i] for i in longest]
        magnitudes = magnitudes[longest]
        if weights is not None:
            weights = weights[longest]
    validation, val_truncation = encode_rows(partitions['validation'], tokenizer, args.max_length, **preprocessing)
    log_event({'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               'truncation': {'train': train_truncation, 'validation': val_truncation}})
    parameters = [v for v in model.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    orders = epoch_orders(len(train), args.epochs, args.seed)
    steps_per_epoch = (len(train) + args.accumulation - 1) // args.accumulation
    steps = steps_per_epoch * args.epochs
    history, best, best_step = [], float('inf'), None
    completed, previous_elapsed, previous_peak, best_path = 0, 0., 0., None
    if args.resume:
        # This is a checkpoint generated locally by this script, not an untrusted download.
        saved = torch.load(args.output_dir / 'last.pt', map_location='cpu', weights_only=True)
        check_resume_fingerprint(saved['fingerprint'], fingerprint, args.extend_epochs, args.revise_epochs)
        if saved['completed'] > steps:
            raise ValueError('New epoch ceiling is below the completed checkpoint; completed updates cannot be undone')
        model.load_state_dict(saved['trainable'], strict=False)
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        completed, history, best, best_step, best_path = (saved[k] for k in
            ('completed', 'history', 'best', 'best_step', 'best_path'))
        previous_elapsed, previous_peak = saved['elapsed'], saved['peak']
        del saved
        log_event({'resumed_step': completed})
    started = time.monotonic()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = []
    interval_loss, interval_nll, interval_correct, interval_pairs = 0., 0., 0., 0
    for step in range(completed + 1, steps + 1):
        epoch, within = divmod(step - 1, steps_per_epoch)
        indices = orders[epoch][within * args.accumulation:(within + 1) * args.accumulation]
        # Group similar lengths inside each effective batch to reduce padding.
        # Keep the effective batch fixed when sorting for padding efficiency.
        indices = sorted(indices, key=lambda i: max(map(len, train[i])))
        for offset in range(0, len(indices), args.microbatch):
            batch_indices = indices[offset:offset+args.microbatch]
            with torch.autocast('cuda', dtype=dtype):
                logits = model(**batch_inputs([train[index] for index in batch_indices], tokenizer, 'cuda')).logits
            margins = pair_margins(logits)
            # Symmetric ordinal cutoffs permit winner-first training: reversing
            # the pair reverses its six category probabilities exactly.
            loss = objective_loss(margins, magnitudes[batch_indices], args.objective,
                                  weights=weights[batch_indices] if weights is not None else None,
                                  raw_gaps=model.ordinal_raw_gaps if args.objective == 'ordinal' else None)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            losses.append(loss.item())
            count = len(batch_indices)
            interval_loss += loss.item() * count
            interval_nll += F.softplus(-margins.detach()).sum().item()
            interval_correct += (margins.detach() > 0).sum().item()
            interval_pairs += count
            scaler.scale(loss * len(batch_indices) / len(indices)).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        fractional_epoch = epoch + min((within + 1) * args.accumulation, len(train)) / len(train)
        if step % 10 == 0 or (within + 1) == steps_per_epoch or step == steps:
            log_event({'step': step, 'steps': steps, 'epoch': epoch + 1, 'mean_recent_train_loss': np.mean(losses[-160:]),
                              'fractional_epoch': fractional_epoch,
                              'train_objective_loss': interval_loss / interval_pairs,
                              'train_pairwise_nll': interval_nll / interval_pairs,
                              'train_pairwise_accuracy': interval_correct / interval_pairs,
                              'train_interval_pairs': interval_pairs,
                              'elapsed_seconds': previous_elapsed + time.monotonic() - started,
                              'peak_vram_gib': torch.cuda.max_memory_allocated() / 1024**3})
            interval_loss, interval_nll, interval_correct, interval_pairs = 0., 0., 0., 0
        if not args.smoke_pairs and (step % args.eval_steps == 0 or step == steps):
            scores, val_margins = evaluate(model, validation, tokenizer, dtype, args.microbatch)
            if args.objective == 'ordinal':
                gaps = (F.softplus(model.ordinal_raw_gaps.detach()) + 1e-4).cpu()
                scores.update(ordinal_metrics(val_margins, partitions['validation'], gaps))
                scores['objective_loss'] = scores['ordinal_nll']
            elif args.objective == 'weighted-bt':
                vm = torch.tensor(val_margins, dtype=torch.float64)
                # Use the training-subset normalization, never validation labels
                # to re-normalize the optimization objective.
                train_log_mean = torch.logsumexp(magnitudes.double().log() * args.alpha, 0) - math.log(len(magnitudes))
                vw = torch.tensor([r['magnitude'] for r in partitions['validation']], dtype=torch.float64)
                vw = (vw.log() * args.alpha - train_log_mean.cpu()).exp()
                scores['objective_loss'] = (F.softplus(-vm) * vw).mean().item()
            else:
                scores['objective_loss'] = scores['nll']
            history.append({'step': step, 'epoch': epoch + 1, 'fractional_epoch': fractional_epoch,
                            'validation': scores})
            log_event(history[-1])
            selection_loss = -scores['accuracy']
            if selection_loss < best:
                best, best_step = selection_loss, step
                best_path = f'checkpoints/step_{step:04d}.pt'
                (args.output_dir / 'checkpoints').mkdir(exist_ok=True)
                atomic_torch_save(trainable_state(model), args.output_dir / best_path)
            model.train()
            atomic_torch_save({'fingerprint': fingerprint, 'trainable': trainable_state(model),
                              'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                              'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                              'completed': step, 'history': history, 'best': best, 'best_step': best_step,
                              'best_path': best_path, 'elapsed': previous_elapsed + time.monotonic()-started,
                              'peak': max(previous_peak, torch.cuda.max_memory_allocated()/1024**3)},
                              args.output_dir / 'last.pt')
    if args.smoke_pairs:
        print(json.dumps({'smoke_only': True, 'pairs': len(train), 'seconds': time.monotonic()-started,
                          'truncation': train_truncation}), flush=True)
        return
    state = torch.load(args.output_dir / best_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=False)
    model.save_pretrained(args.output_dir / 'best_adapter')
    tokenizer.save_pretrained(args.output_dir / 'best_adapter')
    atomic_torch_save(state, args.output_dir / 'best_trainable.pt')
    ordinal_gaps = None
    if args.objective == 'ordinal':
        ordinal_gaps = (F.softplus(state['ordinal_raw_gaps']) + 1e-4).tolist()
    test_scores, test_truncation, margins = None, None, None
    if not args.validation_only:
        test, test_truncation = encode_rows(partitions['test'], tokenizer, args.max_length, **preprocessing)
        test_scores, margins = evaluate(model, test, tokenizer, dtype, args.microbatch)
        if ordinal_gaps is not None:
            test_scores.update(ordinal_metrics(margins, partitions['test'], ordinal_gaps))
        test_scores['by_strength'] = {
            str(m): summarize([v for r, v in zip(partitions['test'], margins) if r['magnitude'] == m])
            for m in (1, 2, 3)}
    revision_file = Path(args.model) / '.cache/huggingface/download/config.json.metadata'
    revision = revision_file.read_text().splitlines()[0] if revision_file.exists() else getattr(base.config, '_commit_hash', None)
    method = {'bt': 'LoRA standard BT', 'weighted-bt': 'LoRA strength-weighted BT',
              'ordinal': 'LoRA cumulative ordinal logit'}[args.objective]
    report = {'method': method, 'objective': args.objective, 'alpha': args.alpha,
              'budget': args.budget, 'seed': args.seed, 'epochs': args.epochs,
              'base_model': args.model, 'base_model_commit': revision,
              'input_template': INPUT_TEMPLATE if args.input_format == 'plain' else 'tokenizer.apply_chat_template; reward at final assistant EOS',
              'preprocessing': preprocessing, 'preprocessing_version': 'qwen-chat-v1' if args.input_format == 'qwen-chat' else 'legacy-v1',
              'chat_template_sha256': template_hash(tokenizer) if args.input_format == 'qwen-chat' else None,
              'max_length': args.max_length,
              'rank': args.rank, 'lora_alpha': 2*args.rank, 'lora_dropout': 0.05, 'targets': TARGETS[args.targets],
              'learning_rate': args.learning_rate, 'weight_decay': 0.01, 'optimizer': 'AdamW',
              'effective_comparisons_per_step': args.accumulation, 'comparison_microbatch': args.microbatch,
              'gradient_clip_norm': 1.0, 'dtype': str(dtype), 'trainable_parameters': trainable,
              'checkpoint_selection': 'maximum official validation pairwise accuracy; earlier checkpoint on exact tie',
              'selected_step': best_step, 'validation_history': history, 'test': test_scores,
              'truncation': {'train': train_truncation, 'validation': val_truncation, 'test': test_truncation},
              'elapsed_seconds': previous_elapsed + time.monotonic() - started,
              'peak_vram_gib': max(previous_peak, torch.cuda.max_memory_allocated() / 1024**3),
              'versions': {n: version(n) for n in ['torch', 'transformers', 'peft', 'accelerate']},
              'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in [subset_path, *(args.data_dir / f'{n}.jsonl' for n in partitions)]},
              'test_tie_policy': 'ties count as incorrect', 'rewardbench': 'not evaluated'}
    if ordinal_gaps is not None:
        report['ordinal_threshold_gaps'] = ordinal_gaps
        report['ordinal_initialization'] = ordinal_initialization
    (args.output_dir / 'metrics.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    if margins is not None:
        with (args.output_dir / 'test_predictions.jsonl').open('w', encoding='utf-8') as f:
            for row, margin in zip(partitions['test'], margins):
                f.write(json.dumps({'pair_id': row['pair_id'], 'prompt_id': row['prompt_id'],
                                    'magnitude': row['magnitude'], 'margin': margin, 'correct': margin > 0})+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
