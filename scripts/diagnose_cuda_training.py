"""Replay a local training checkpoint with synchronous CUDA error diagnostics."""
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

import json
import sys
import torch
import train_lora_bt as training


def memory():
    result = {'allocated_gib': torch.cuda.memory_allocated()/1024**3,
              'reserved_gib': torch.cuda.memory_reserved()/1024**3,
              'peak_allocated_gib': torch.cuda.max_memory_allocated()/1024**3,
              'peak_reserved_gib': torch.cuda.max_memory_reserved()/1024**3}
    try:
        free, total = torch.cuda.mem_get_info()
        result.update(free_gib=free/1024**3, total_gib=total/1024**3)
    except Exception as exc:
        result['memory_query_error'] = str(exc)
    return result


original_batch = training.batch_inputs
batch_number = 0


def diagnostic_batch(pairs, tokenizer, device):
    global batch_number
    batch_number += 1
    print(json.dumps({'diagnostic_batch': batch_number, 'pair_lengths': [list(map(len, p)) for p in pairs],
                      'memory_before_batch': memory()}), flush=True)
    return original_batch(pairs, tokenizer, device)


training.batch_inputs = diagnostic_batch
try:
    training.main()
except BaseException:
    print(json.dumps({'failure_memory': memory()}), flush=True)
    print(torch.cuda.memory_summary(), flush=True)
    raise
