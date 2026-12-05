#!/usr/bin/env bash
# Reproduce the HelpSteer2 objective comparison from the repository root.
set -euo pipefail

DATA="${DATA:-data/processed/helpsteer2}"
MODEL="${MODEL:-data/models/Qwen3-4B}"
ROOT="${ROOT:-data/runs/qwen3-4b-objectives}"
MODEL_REVISION="${MODEL_REVISION:-main}"
MICROBATCH="${MICROBATCH:-1}"
ORDINAL_INITIALIZATION="${ORDINAL_INITIALIZATION:-train-frequency}"

# Existing inputs allow the pipeline to run on an offline training machine.
if [[ ! -f "$DATA/manifest.json" ]]; then
  source_args=()
  if [[ -n "${SOURCE_JSONL:-}" ]]; then source_args=(--input-jsonl "$SOURCE_JSONL"); fi
  python scripts/preprocess_helpsteer2.py "${source_args[@]}" --out-dir "$DATA" \
    --split-seed 329 --test-fraction 0.20 --budgets 500 2000 4000 --seeds 0 1 2
fi
if [[ ! -f "$MODEL/config.json" ]]; then
  hf download Qwen/Qwen3-4B --revision "$MODEL_REVISION" --local-dir "$MODEL"
fi

# Record the actual environment, including the platform-specific PyTorch build.
mkdir -p "$ROOT"
python -m pip freeze > "$ROOT/environment.txt"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA PyTorch is required"'

(
  set -e
  for budget in 500 2000 4000; do
    case "$budget" in
      500) seeds=(0 1 2); epochs=10; eval_steps=16 ;;
      2000) seeds=(0); epochs=4; eval_steps=50 ;;
      4000) seeds=(0); epochs=2; eval_steps=50 ;;
    esac
    for seed in "${seeds[@]}"; do
      for objective in bt weighted-bt ordinal; do
        ordinal_args=()
        if [[ "$objective" == ordinal ]]; then
          ordinal_args=(--ordinal-initialization "$ORDINAL_INITIALIZATION")
        fi
        python scripts/train_lora_bt.py "${ordinal_args[@]}" --model "$MODEL" --data-dir "$DATA" \
          --output-dir "$ROOT/budget${budget}_${objective}_lr0.0003_seed${seed}" \
          --budget "$budget" --seed "$seed" --objective "$objective" \
          --learning-rate 3e-4 --epochs "$epochs" --eval-steps "$eval_steps" \
          --input-format qwen-chat --truncation-policy preserve-response \
          --max-length 2048 --rank 8 --targets broad --microbatch "$MICROBATCH" \
          --accumulation 16 --validation-only
      done
    done
  done
)

(
  set -e
  for budget in 500 2000 4000; do
    seeds=(0)
    if [[ "$budget" == 500 ]]; then seeds=(0 1 2); fi
    for seed in "${seeds[@]}"; do
      test_dir="$ROOT/test/budget${budget}/seed${seed}"
      for objective in bt weighted-bt ordinal; do
        python scripts/evaluate_lora_run.py \
          --run-dir "$ROOT/budget${budget}_${objective}_lr0.0003_seed${seed}" \
          --data-dir "$DATA" --output "$test_dir/$objective/metrics.json"
      done
      ln -s "test/budget${budget}/seed${seed}" \
        "$ROOT/test_budget${budget}_lr3e-4_seed${seed}"
    done
  done
)

python scripts/plot_objective_comparison.py --root "$ROOT"
python scripts/bootstrap_test_comparison.py --root "$ROOT" | tee "$ROOT/overall_bootstrap.txt"
python scripts/analyze_test_by_strength.py --root "$ROOT" --output "$ROOT/strength_analysis.json"
