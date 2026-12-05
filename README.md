# CS 329H — When Does Preference Strength Improve Sample-Efficient Reward Modeling?

This project trains Qwen3 reward models on HelpSteer2-Preference and compares
standard Bradley–Terry (BT), strength-weighted BT, and an ordinal objective.
The primary comparison uses 500 training pairs and seeds 0, 1, and 2. The
2,000- and 4,000-pair comparisons use seed 0. All runs share the same held-out
HelpSteer2 test pairs.

## Quickstart

Install the experiment dependencies in [environment setup](#1-set-up-the-environment),
then run this from the repo root on a CUDA GPU:

```bash
bash scripts/quickstart.sh
```

This generates a tiny synthetic preference dataset and trains Qwen3-0.6B for
one epoch on the same 32 pairs with each of the three objectives. It evaluates
the selected adapters on synthetic held-out pairs and writes a learning curve
and strength-stratified bootstrap report under `data/runs/quickstart/`.
It exercises the workflow with three short trials. Its scores are for a
synthetic dataset. The first run downloads the 0.6B checkpoint unless `MODEL`
points to an existing local copy. Set `ROOT` to a fresh path to run it again.

## Precomputed results

Read these archived aggregate reports without a GPU or model download:

| File | Contents |
|---|---|
| [Seed-0 validation results](results/helpsteer2_seed0_validation.json) | Validation-selected accuracy, loss, and training times for the nine original trials at `3e-4`, covering all three objectives and budgets. |
| [Strength-stratified test results](results/helpsteer2_strength_analysis.json) | Held-out accuracy, matched gaps, and prompt-bootstrap intervals by preference strength. The 500-pair comparison includes three seeds. The 2,000- and 4,000-pair comparisons each include seed 0. |

These reports came from the completed Qwen3-4B experiments. The validation
export omits machine-specific run paths. The strength report is the original
aggregate export. The archived files contain summary statistics. To regenerate
checkpoint predictions or bootstrap draws, use the full reproduction workflow.

## Reproduce the full comparison

After installing the environment below, run this from the repository root with
a fresh output directory. The script generates or reuses inputs, trains the
15 trials, scores the validation-selected adapters, and produces the figures
and comparison reports.

```bash
bash scripts/reproduce_results.sh
```

Set environment variables to reuse inputs or match a recorded run without
editing the script. For example, set `SOURCE_JSONL` for an archived annotation
file, `MODEL_REVISION` for an exact Hugging Face commit, or `DATA`, `MODEL`,
and `ROOT` for alternate paths. `MICROBATCH` and `ORDINAL_INITIALIZATION`
default to 1 and `train-frequency` respectively. The script saves its
resolved package versions to `environment.txt`. The manual steps below
let you run or inspect each stage independently.

## 1. Set up the environment

The commands below use Bash on Linux or a SageMaker Studio GPU terminal.
Use Python 3.12 and a CUDA-enabled PyTorch build compatible with your NVIDIA
driver. On a machine without CUDA PyTorch, use the
[PyTorch installation selector](https://pytorch.org/get-started/locally/)
to select the CUDA build of **PyTorch 2.14.1** and install it into the virtual
environment before installing project dependencies. The requirement accepts the
CUDA build suffix (for example `2.14.1+cu126`).

```bash
git clone https://github.com/chengli2003/329h-proj.git
cd 329h-proj
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-experiments.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
```

Use `requirements.txt` for CPU-only preprocessing, `requirements-lora.txt`
for training and checkpoint evaluation, and `requirements-experiments.txt`
for those tasks plus plotting. The bootstrap scripts need only NumPy.
On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` or
invoke `.\.venv\Scripts\python.exe` directly.

## 2. Generate the data and download the backbone

The preprocessor downloads the preference annotations from
[NVIDIA HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2/tree/main/preference).
It retains official validation, excludes ties from the primary comparisons,
and splits the remaining eligible training prompts into train and test using
split seed 329 and a 20% test fraction. Training subsets are nested within each
seed. The same validation and test files are used across all seeds and budgets.

```bash
DATA=data/processed/helpsteer2
MODEL=data/models/Qwen3-4B
ROOT=data/runs/qwen3-4b-objectives

python scripts/preprocess_helpsteer2.py --out-dir "$DATA" \
  --split-seed 329 --test-fraction 0.20 --budgets 500 2000 4000 --seeds 0 1 2
hf download Qwen/Qwen3-4B --local-dir "$MODEL"
```

The trainer loads [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) from local
files. For exact reproduction, use the original processed splits and model
snapshot if available. The historical dataset and backbone revision IDs are
unverified here. For new runs, record the Hugging Face revisions, Git commit,
and installed dependency versions. To generate splits offline, pass
`--input-jsonl path/to/preference.jsonl` instead of downloading the dataset.
The source JSONL needs `split`, `prompt`, `response_1`, `response_2`, and
`preference_strength`.

## 3. Train the comparison

Smoke-test the GPU before running the grid. This processes 32 pairs with the
current trainer and prints timing and peak allocated GPU memory.

```bash
python scripts/train_lora_bt.py --model "$MODEL" --data-dir "$DATA" \
  --output-dir "$ROOT/smoke" --budget 4000 --seed 0 --objective bt \
  --input-format qwen-chat --truncation-policy preserve-response \
  --max-length 2048 --rank 8 --targets broad --microbatch 1 --accumulation 16 \
  --smoke-pairs 32
```

The main comparison uses learning rate `3e-4`, broad rank-8 LoRA, native
Qwen chat formatting, a 2,048-token cap, and an effective batch of 16 pairs.
Weighted BT uses strength exponent 1. Each run selects its checkpoint by
validation pairwise accuracy, with the earliest checkpoint winning exact ties.

| Training pairs | Training seeds | Epochs | Validate every |
|---:|---|---:|---:|
| 500 | 0, 1, 2 | 10 | 16 updates |
| 2,000 | 0 | 4 | 50 updates |
| 4,000 | 0 | 2 | 50 updates |

The loop below reproduces the comparison design. It starts at microbatch 1
for GPU headroom. For exact reruns, use each original trial's recorded
microbatch and ordinal initialization from its metrics or training log.
The current trainer defaults to frequency-based initialization for ordinal
runs. Set `--ordinal-initialization constant` for a trial whose original
settings used constant initialization. The standalone comparison runner has
its own preset grid, so the explicit loop keeps the budgets and seeds visible.

```bash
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
        python scripts/train_lora_bt.py --model "$MODEL" --data-dir "$DATA" \
          --output-dir "$ROOT/budget${budget}_${objective}_lr0.0003_seed${seed}" \
          --budget "$budget" --seed "$seed" --objective "$objective" \
          --learning-rate 3e-4 --epochs "$epochs" --eval-steps "$eval_steps" \
          --input-format qwen-chat --truncation-policy preserve-response \
          --max-length 2048 --rank 8 --targets broad --microbatch 1 \
          --accumulation 16 --validation-only
      done
    done
  done
)
```

To reproduce the separate 4,000-pair learning-rate follow-up, run that budget
with seed 0 and `--learning-rate 1e-4` under a separate output root.

## 4. Score held-out checkpoints and bootstrap the results

Use the `best_adapter/` and `metrics.json` from each training run. The evaluator
uses the saved preprocessing, verifies the test-file hash, and loads the
backbone from the path recorded in the training metrics. Run from the same repo
root or make that path available in your evaluation environment.

```bash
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
```

Each evaluation writes `metrics.json` and `selected_test_predictions.jsonl`.
The symbolic links expose the same predictions in the directory layout used
by the strength analysis.

```bash
python scripts/bootstrap_test_comparison.py --root "$ROOT"
python scripts/analyze_test_by_strength.py --root "$ROOT" \
  --output "$ROOT/strength_analysis.json"
```

Report held-out accuracy and gaps versus BT in percentage points. The paired
bootstrap resamples test prompts jointly across matched checkpoints. At 500
pairs it also shares the prompt draws across seeds when estimating the mean
gap. The interval measures test-prompt uncertainty for the trained checkpoints.
Use the individual seed gaps to show variation across training runs.

## Repository layout

| Path | Purpose |
|---|---|
| `scripts/preprocess_helpsteer2.py`, `reward_data.py`, `reward_inputs.py` | Generate splits and subsets, validate pair data, and format model inputs. |
| `scripts/train_lora_bt.py` | Train a single objective, budget, and seed. |
| `scripts/run_*.py`, `scripts/plot_objective_comparison.py` | Run preset experiments and plot validation curves. |
| `scripts/evaluate_lora_run.py` | Score a saved adapter and export per-pair test predictions. |
| `scripts/bootstrap_test_comparison.py`, `scripts/analyze_test_by_strength.py` | Analyze overall and strength-specific accuracy gaps. |
| `tests/` | Unit tests. Run with `python -m unittest discover -s tests -v`. |
| `data/processed/`, `data/models/`, `data/runs/` | Generated splits, downloaded weights, and experiment outputs. Create these locally. |

## Runtime and computational requirements

- **Training and test inference** use one CUDA GPU. A 24 GB-class GPU, such
  as the A10G in SageMaker `ml.g5.2xlarge`, is a starting point for 4B LoRA.
  Confirm memory with the smoke test before increasing the microbatch.
  [AWS GPU instance specs](https://aws.amazon.com/ec2/instance-types/accelerated-computing/)
- **Reference training times** from the logged 4B seed-0 runs were about
  **2.8 GPU hours per trial** at 500 pairs and **3.4–3.5 hours per trial**
  at 2,000 or 4,000 pairs. At that throughput, the 15-trial grid is roughly
  **46 GPU hours**, plus test inference and setup. Token lengths, hardware,
  and microbatch size affect throughput. The commands above were not timed
  end to end.
- **Storage** needs to cover about 8 GB for the 4B checkpoint, plus the Python
  environment, processed data, and saved adapters and optimizer checkpoints.
- **Preprocessing and bootstrap** can run on CPU. Bootstrap starts from saved
  predictions and does not rerun inference.

## Paper results and figure sources

| Result or figure | Producing script | Output under the run root |
|---|---|---|
| Training and validation learning curves by budget | `plot_objective_comparison.py --root "$ROOT"` | `curves_budget*.pdf`, `curves_budget*.png`, `validation_results.csv` |
| Held-out objective accuracy by budget and seed | `evaluate_lora_run.py` | `test/budget*/seed*/*/metrics.json` |
| Overall gaps and paired confidence intervals | `bootstrap_test_comparison.py --root "$ROOT"` | Console report, saved as `overall_bootstrap.txt` by the reproduction script |
| Strength-stratified accuracy and confidence intervals | `analyze_test_by_strength.py --root "$ROOT" --output "$ROOT/strength_analysis.json"` | `strength_analysis.json` |

Data splitting uses seed 329, training uses the seed in each trial directory,
and both prompt bootstrap scripts use seed 42 by default. Training seeds
Python, NumPy, and PyTorch before model construction. Checkpoint evaluation
uses the saved training seed before loading the model. GPU kernels, hardware,
and CUDA versions can still affect numerical reproducibility.
