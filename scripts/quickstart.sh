#!/usr/bin/env bash
# Exercise the reward-model workflow on a tiny, deterministic synthetic dataset.
set -euo pipefail

ROOT="${ROOT:-data/runs/quickstart}"
MODEL="${MODEL:-data/models/Qwen3-0.6B}"
MODEL_REVISION="${MODEL_REVISION:-main}"
DATA="$ROOT/processed"

python -c 'import torch; assert torch.cuda.is_available(), "CUDA PyTorch is required"'
if [[ -e "$ROOT" ]]; then
  printf 'Choose a fresh ROOT for the quickstart: %s\n' "$ROOT" >&2
  exit 1
fi
mkdir -p "$ROOT"

# Unique prompts let preprocessing exercise its normal split and leakage checks.
python - "$ROOT/source.jsonl" <<'PYTHON'
import json
import sys
from pathlib import Path

with Path(sys.argv[1]).open("w", encoding="utf-8") as source:
    for index in range(144):
        magnitude = index % 3 + 1
        preferred = f"{index + 1}."
        other = f"{index + 2}."
        first_is_preferred = index % 2 == 0
        row = {
            "split": "train" if index < 120 else "val",
            "prompt": f"What is {index} plus one?",
            "response_1": preferred if first_is_preferred else other,
            "response_2": other if first_is_preferred else preferred,
            "preference_strength": -magnitude if first_is_preferred else magnitude,
        }
        source.write(json.dumps(row) + "\n")
PYTHON

python scripts/preprocess_helpsteer2.py --input-jsonl "$ROOT/source.jsonl" \
  --out-dir "$DATA" --split-seed 329 --test-fraction 0.20 --budgets 32 --seeds 0
if [[ ! -f "$MODEL/config.json" ]]; then
  hf download Qwen/Qwen3-0.6B --revision "$MODEL_REVISION" --local-dir "$MODEL"
fi

TEST_ROOT="$ROOT/test_budget32_lr3e-4_seed0"
for objective in bt weighted-bt ordinal; do
  run_dir="$ROOT/budget32_${objective}_lr0.0003_seed0"
  python scripts/train_lora_bt.py --data-dir "$DATA" --model "$MODEL" \
    --output-dir "$run_dir" --budget 32 --seed 0 --objective "$objective" \
    --epochs 1 --learning-rate 3e-4 --eval-steps 2 --input-format qwen-chat \
    --truncation-policy preserve-response --max-length 256 --rank 8 --targets broad \
    --microbatch 1 --accumulation 8 --validation-only
  python scripts/evaluate_lora_run.py --data-dir "$DATA" --run-dir "$run_dir" \
    --output "$TEST_ROOT/$objective/metrics.json"
done

python scripts/plot_objective_comparison.py --root "$ROOT"
python scripts/analyze_test_by_strength.py --root "$ROOT" \
  --resamples 1000 --output "$ROOT/strength_analysis.json"
