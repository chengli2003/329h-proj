# CS 329H — HelpSteer2-Preference preprocessing starter

This repository prepares **NVIDIA HelpSteer2-Preference** for the project
“When Does Preference Strength Improve Sample-Efficient Reward Modeling?”

## Quickstart

Use Python 3.12 for this project's pinned dependencies. The pinned
`datasets==3.6.0` / `dill==0.3.8` combination fails during serialization on
Python 3.14. On this machine, `.venv` uses Python 3.12 whereas `.venv-1` uses
Python 3.14; run `.venv/Scripts/python.exe` explicitly to avoid mixing them.
Install the pinned dependency:

```bash
python -m venv .venv
# Activate it (on Windows: .venv\\Scripts\\activate)
source .venv/bin/activate
pip install -r requirements.txt
python scripts/preprocess_helpsteer2.py
python -m unittest discover -s tests -v
```

This downloads the preference annotations on the first run (requires internet),
and writes files to `data/processed/helpsteer2/`. Running the script again with
the same source version and arguments gives deterministic outputs. For maximum
reproducibility, record the dataset commit/hash in your experiment log (or
provide a downloaded immutable JSONL source using `--input-jsonl`).

### Offline / small-scale smoke test

You can supply your own JSONL file containing the five required source fields:
`split`, `prompt`, `response_1`, `response_2`, `preference_strength`.

```bash
python scripts/preprocess_helpsteer2.py --input-jsonl path/to/preference.jsonl --out-dir data/processed/offline --budgets 5 10 --seeds 0
```

Preprocessing, frozen embedding generation, and a standard linear BT training run are provided.
The included tests use synthetic data and do not download the real dataset.

## Source and label conventions

- Dataset: https://huggingface.co/datasets/nvidia/HelpSteer2
- Load preference annotations with `load_dataset("nvidia/HelpSteer2", data_dir="preference")["train"]`.
  This *physical* train split contains rows with `split="train"` and `split="val"`.
  Preprocessing canonicalizes `val` to `validation` (and also accepts `validation`).
- Strength `-3,-2,-1` prefers `response_1`; `1,2,3` prefers `response_2`.
  Strength zero means a tie, retained in `ties_descriptive.jsonl` only.
- `magnitude = abs(preference_strength)` and `chosen`/`rejected` are provided.
- Prefer using normalized strength weights **inside each training subset**:
  `w_i = m_i**alpha / mean_j(m_j**alpha)` for alpha 0, 0.5, 1, 1.5, or 2.

## Partitioning design

1. Validate source fields and remove malformed comparisons, identical responses,
   exact duplicate pairs, and duplicate pairs with conflicting annotations/split.
   Preserve ties separately, but exclude them from primary BT experiments.
2. Preserve NVIDIA's original `validation` portion for all tuning.
3. Remove original-training examples whose normalized prompt exactly matches
   an official validation prompt to prevent leakage.
4. Group remaining original-training pairs by normalized prompt and use one
   **fixed split seed** (329) to assign 20% of prompt groups to in-domain test.
   The remainder are training. The 20% is by prompt groups, so exact pair ratios
   can differ if prompts contain multiple comparisons.
5. Shuffle training pair IDs separately for seeds 0–4. Within a seed, budgets
   250, 500, 1000, 2000, 4000 are **prefixes of one permutation**, hence nested.
   If fewer eligible pairs exist, a budget is capped and its actual size logged.
6. Keep the partitions fixed across all `alpha` and seed experiments; only the
   sampled *training subset* varies by seed. Never tune on the test partition.

Dedup and prompt leakage checks use whitespace-normalized *exact equality*;
paraphrases or semantically similar prompts are not automatically detected.
The script does not yet implement a cross-dataset audit against RewardBench.

## Output structure

```text
data/processed/helpsteer2/
  train.jsonl
  validation.jsonl
  test.jsonl
  ties_descriptive.jsonl
  manifest.json
  subsets/
    seed_0/
      budget_250.jsonl
      budget_500.jsonl
      ...
    seed_1/
    ...
    seed_4/
```

Every primary row contains `pair_id`, `prompt_id`, `prompt`, `chosen`,
`rejected`, `response_1`, `response_2`, `preference_strength`, `magnitude`,
and `source_split`. The `manifest.json` logs source counts, exclusions,
partition sizes, strength distribution, seeds, and actual budget sizes.

## Next steps

1. Cache frozen embeddings of `(prompt, chosen)` and `(prompt, rejected)` once.
2. Fit standard BT (`alpha=0`) and scaled BT (`alpha=1`) plus the alpha ablations.
3. Tune hyperparameters only on official HelpSteer2 validation.
4. Evaluate once on fixed in-domain test and independently on RewardBench.
5. Audit exact and near-duplicate prompts against RewardBench when obtaining it.

Code authored for this starter, not copied from third-party implementation.

## Native Qwen chat and paired truncation

The new `--input-format qwen-chat` mode uses the **installed tokenizer's native
chat template**, with a user prompt and a completed assistant response,
`add_generation_prompt=False`, and `enable_thinking=False`. Qwen's template may
include its empty thinking block; no reasoning is generated. Candidate text is
preserved rather than parsed as a separate reasoning trace. Trailing template
newlines after the generated assistant EOS are removed so that the sequence
classifier scores the EOS, which is the final non-padding token.

Tokenization is performed on the rendered chat in one pass. Fast-tokenizer
offsets identify prompt and response content. Truncation preserves role/control
tokens, boundary-crossing BPE tokens, and the final assistant EOS. The chosen
and rejected candidate always retain the **same prompt tokens**, using a shared
budget based on both response lengths. Neither labels nor preference strength
influence the budget.

Supported chat policies:

- `preserve-response` (chat default): shorten prompt content first, while
  retaining up to at least 64 prompt-content tokens. Cut a response only when
  it still cannot fit. Prompt content keeps its beginning and end by default.
- `balanced`: allocate roughly half the available content budget to the prompt
  when both sides are long, retaining more prompt context at the cost of more
  response truncation. Unused response space is returned to the prompt.
- `--response-retention head-tail`: when responses must be shortened, keep their
  beginning and ending instead of only the beginning (`head`, the default).

`--min-prompt-tokens`, `--min-response-tokens` (default 32), and
`--prompt-retention head|tail|head-tail` are configurable. These are minima only
when enough content exists. Very small token limits that cannot fit the chat
structure and requested minima raise an error. Removing middle content can lose
important context or join nonadjacent text; token retention does not guarantee
better preference accuracy.

For a fresh validation-only run using the previous winning hyperparameters:

```bash
./.venv/Scripts/python.exe scripts/train_lora_bt.py --input-format qwen-chat --truncation-policy preserve-response --targets broad --rank 8 --learning-rate 3e-4 --max-length 1024 --epochs 2 --validation-only --output-dir data/runs/chat_preserve_response
```

Compare `--truncation-policy balanced` in a **different output directory**, then
optionally compare `--response-retention head-tail` or a 2048-token limit
(`--microbatch 2`). Keep the data, optimizer settings, selection criterion, and
maximum epochs fixed while comparing input policies. Do not select policies by
repeated test evaluation.

The old `plain`/`right` path remains the default, reproduces existing inputs,
and can resume legacy optimizer checkpoints. Chat mode requires fresh training;
resume refuses incompatible formats/policies/template hashes. Training records
the policy, preprocessing version, template hash, and prompt/response token-loss
counts. `evaluate_lora_run.py` automatically restores preprocessing from the
saved training metadata, with a legacy fallback for existing models.

Run the CPU-only audit (training budget 4000, seed 0, and validation; no test):

```bash
./.venv/Scripts/python.exe scripts/audit_reward_inputs.py
```

Results: `data/diagnostics/chat_truncation_audit.json`. The audit includes naïve
right-truncated chat as a **reference only**, not a supported training policy.
At 1024 tokens, the native-chat reference loses 89,359 response-content tokens
and makes 11 training pairs identical. `preserve-response` loses 20,208 response
tokens and makes no pairs identical; it removes more prompt content in exchange.
At 2048 tokens, `preserve-response` retains all response-content tokens in the
audited train/validation inputs. These are retention statistics, not accuracy
results. All chat policies retain the generated response-end EOS.

## Existing plain-format pilot

`scripts/train_lora_bt.py` trains Qwen3-0.6B (the language-model checkpoint)
with a new scalar reward head and LoRA adapters in each `q_proj`/`v_proj`.
This is a separate experiment from the frozen Qwen3-Embedding model. It changes
the checkpoint and token limit as well as making the representation trainable;
an accuracy difference cannot be attributed exclusively to LoRA.

Use Python 3.12, CUDA-enabled PyTorch, and `requirements-lora.txt`. Download
`Qwen/Qwen3-0.6B` into `data/models/Qwen3-0.6B` with Hugging Face
`snapshot_download` before training. The script loads local model files only.

```bash
./.venv/Scripts/python.exe scripts/train_lora_bt.py
```

Use `--budget` and `--seed` to select an existing nested subset. The seed also
controls model initialization and epoch shuffling. The defaults are budget 4000
and seed 0.

```powershell
./.venv/Scripts/python.exe scripts/train_lora_bt.py --budget 1000 --seed 2 --objective weighted-bt --alpha 0.5
./.venv/Scripts/python.exe scripts/train_lora_bt.py --budget 1000 --seed 2 --objective ordinal
```

Standard BT is the default. Weighted BT uses `magnitude**alpha`, normalized to
mean one over the training subset, and defaults to `--alpha 1`. All LoRA
objectives select by validation pairwise accuracy, keeping the earlier
checkpoint on an exact tie.
The ordinal objective fits the six signed non-tie categories with symmetric
cutoffs. It reports ordinal log loss and binary metrics
and saves the threshold gaps in the run report for
`evaluate_lora_run.py`.

Defaults: corrected `data/processed/helpsteer2`, budget 4000, seed 0, alpha 0,
one epoch, rank 8, LoRA alpha 16 (distinct from loss weighting alpha), dropout
0.05, learning rate 1e-4, AdamW weight decay 0.01, gradient norm clipping at 1,
and 1024-token right truncation. A microbatch has 4 comparisons (8 sequences);
gradients accumulate to 16 comparisons per optimizer step. Similar-length
comparisons within each effective batch are grouped to reduce padding.
Gradient checkpointing and SDPA attention reduce memory. BF16 is used when the
GPU supports it; otherwise FP16 with gradient scaling is used.

The learning rate and weight decay are fixed pilot choices. Every 50 optimizer
steps and at the final step, evaluate all official validation pairs; retain the
adapter/head with maximum validation pairwise accuracy. Reload that checkpoint and
evaluate the held-out HelpSteer2 test set once. Test does not select parameters.
No RewardBench evaluation or full alpha/budget grid is performed by this script.

Outputs in `data/runs/lora_bt_budget4000_seed0`:

- `best_adapter/`: PEFT adapter, trained scalar head, and tokenizer.
- `best_trainable.pt`: small tensor-only checkpoint for exact local reload.
- `progress.jsonl`: settings, truncation counts, training progress, validation.
- `metrics.json`: selection, test results, versions, source hashes and settings.
- `test_predictions.jsonl`: per-comparison margins and correctness.

`--smoke-pairs 32 --output-dir data/runs/lora_smoke` runs a training-only timing
check without test evaluation. `--microbatch 1` can reduce GPU memory usage while
keeping `--accumulation 16` effective comparisons. Completed output directories
are protected against accidental reruns; interrupted runs are not automatically
resumed. Use a fresh output directory for an intentional restart.

The completed November 17 pilot selected step 250 by validation NLL (0.58897;
validation accuracy 67.90%). Held-out test accuracy was 64.89% on 1,353 pairs,
with NLL 0.62548. The frozen baseline on identical data scored 57.28% and
0.67474 NLL. This is a single-seed exploratory comparison, and the backbone
checkpoint and token limit differ in addition to the training method.
The run took 61 minutes on an RTX 3050 8GB, with peak PyTorch allocated VRAM
of 2.23 GiB (reserved/driver memory is higher). Right truncation affected 4.98%
of training inputs and 5.47% of test inputs. RewardBench was not evaluated.

## Staged LoRA improvement experiments

```bash
./.venv/Scripts/python.exe scripts/run_lora_improvements.py
```

This sequential search keeps budget 4000, loss alpha 0, and seed 0 fixed, and
uses **validation only**. Each candidate starts from the same base checkpoint
and trains for two epochs, selecting the checkpoint with the highest validation pairwise accuracy over
both epochs. No candidate runs test inference or RewardBench. After all stages,
the validation winner is locked in `selection_locked.json` and evaluated once
on held-out HelpSteer2 test; results are in `selected_test.json`. Test results
cannot change the winner. This is a staged
single-seed development search rather than a full factorial comparison:

1. Current q/v rank-8 adapters, 1024 tokens: learning rates 3e-5, 1e-4, 3e-4.
2. At the selected learning rate, add k/o attention and gate/up/down MLP adapters.
3. At the best settings so far, compare rank 16 (LoRA alpha remains twice rank).
4. At the best settings so far, compare a 2048-token limit with microbatch 2.

All candidates use effective batch 16 comparisons, dropout .05, weight decay
.01, and validation every 50 optimizer steps. Both epochs' best validation accuracies are
reported to show whether the extra epoch helps. This search does not isolate
all hyperparameter interactions or guarantee the best possible configuration.

Results are under `data/runs/lora_improvements_accuracy/`: `protocol.json` records the
prespecified search; `summary.json` records completed candidates and the current
validation winner. Each candidate has console/progress logs, an adapter/head,
metrics, and a `last.pt` optimizer/RNG checkpoint. Relaunch the runner to skip
completed candidates and resume incomplete ones. Resume rejects changed data
or settings. Only load checkpoints created locally by this project. The old test
results have already informed model development, so the overall comparison is
exploratory even though this search itself uses validation exclusively.

Expect several hours on an RTX 3050 8GB. Existing pilot outputs are preserved.

## Frozen standard-BT command

Use Python 3.12 and install `requirements-diagnostics.txt`. From Bash on Windows:

```bash
./.venv/Scripts/python.exe -m pip install -r requirements-diagnostics.txt
./.venv/Scripts/python.exe scripts/train_bt.py
```

The defaults use corrected partitions in `data/processed/helpsteer2_validation_audit`
and the existing Qwen cache at `data/embeddings/qwen3-0.6b`. All three partitions
must have cached embeddings. If necessary, populate missing mappings first:

```bash
./.venv/Scripts/python.exe scripts/cache_embeddings.py --data-dir data/processed/helpsteer2_validation_audit
```

The training script loads exactly `subsets/seed_0/budget_4000.jsonl`; it never
resamples. All comparisons have weight one (alpha=0). The reward is `E(x,y) @ w`
with no intercept, because an intercept cancels in pairwise margins. The objective
is `mean(softplus(-(E_chosen-E_rejected) @ w))) + lambda/2 * ||w||^2`.
Optimization uses deterministic full-batch L-BFGS-B. Seed 0 identifies the fixed
training subset rather than random optimizer initialization.

The predefined L2 grid is `1e-6 1e-5 1e-4 1e-3 1e-2`. Choose the model with
maximum **validation pairwise accuracy**, breaking exact ties toward stronger L2.
The selected model is evaluated once on the fixed test set. Validation examples
are never added to training. Test results do not affect model selection. Treat
subsequent changes informed by test performance as exploratory.

The script checks prompt separation, exact budget membership, and cached text
hashes. Empty validation, stale/missing mappings, or optimizer failure stop the
run. Outputs in `data/runs/bt_budget4000_seed0/` (overwritten on rerun):

- `model.npz`: weight vector and metadata; load with `allow_pickle=False`.
- `metrics.json`: all validation trials, selected L2, test accuracy/NLL and
  strength strata, encoder settings, cache snapshot, and source-file hashes.
- `test_predictions.jsonl`: pair and prompt IDs, reward margins, and correctness.

Exact score ties count as incorrect. `--data-dir`, `--cache-dir`, `--output-dir`,
`--budget`, `--seed`, and `--l2-grid` can override defaults. Preserve the same
validation-selection procedure across the later experiment grid.

## Frozen Qwen3 embeddings (no embedding cache)

Install the optional embedding dependencies in your virtual environment:

```bash
python -m pip install -r requirements-embeddings.txt
python scripts/embed_helpsteer2.py --input-jsonl data/processed/helpsteer2/subsets/seed_0/budget_250.jsonl --output data/embeddings/seed_0_budget_250.npz --batch-size 8
```

The first run downloads `Qwen/Qwen3-Embedding-0.6B` model weights through
Hugging Face's normal model download mechanism. No computed-embedding cache is
implemented: every invocation encodes all input candidates again, including
duplicates, and overwrites the requested output. You can also supply any one
processed train, validation, or test JSONL file.

Each input is formatted as `Prompt:\n{prompt}\n\nResponse:\n{response}` with
no retrieval instruction or preference labels. The encoder is frozen and runs
in evaluation mode. Sentence Transformers uses the model's last-token pooling;
the exported vectors are L2-normalized float32 arrays with 1,024 dimensions.
`--batch-size` counts individual texts, not pairs. Reduce it if GPU memory is
insufficient. `--device cpu` forces CPU execution; otherwise device selection is
automatic. No Flash Attention installation is required.

The default `--max-length 8192` includes both prompt and response. Longer inputs
are truncated on the right, which can remove response content; choose this limit
before experiments and use it consistently (maximum 32768). Use `--revision`
with a model commit hash for reproducibility. Output metadata records the
requested revision, resolved model commit, formatting, and encoding settings.

Use the arrays directly for a separate linear reward head:

```python
import json
import numpy as np

with np.load("data/embeddings/seed_0_budget_250.npz", allow_pickle=False) as data:
    pair_ids = data["pair_ids"]             # input row order
    chosen = data["chosen"]                 # shape [number of pairs, 1024]
    rejected = data["rejected"]
    differences = chosen - rejected         # BT logit = differences @ w
    metadata = json.loads(data["metadata"].item())
```

Strengths stay in the source JSONL and can be matched through `pair_ids`.
Ties or missing/empty candidates raise an error; they are never silently dropped.
For programmatic use, import `QwenEmbedder` and `embed_pairs` from
`scripts/embed_helpsteer2.py`; results are returned in memory, with no file I/O.
The offline embedding tests use a stand-in encoder and do not download weights:

```bash
python -m unittest discover -s tests -v
```

Model usage reference: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B

## Persistent embedding cache

### Pilot before the experiment grid

`python scripts/check_linear_probe.py` (requires `requirements-diagnostics.txt`)
runs an exploratory, training-only linear BT sanity check using cached vectors.
It tests a 32-pair overfit, a prompt-disjoint training holdout, three L2 penalties,
and a randomized-label control. It does not read the fixed test labels or evaluate
RewardBench. Results go to `data/diagnostics/linear_probe.json`.

An audit found that earlier preprocessing excluded official `val` rows, yielding
an empty validation partition. That alias is now supported. Corrected data were
rebuilt separately under `data/processed/helpsteer2_validation_audit`; existing
partitions and embeddings were preserved. Do not run the full grid against the
old empty validation set. Establish corrected partitions, update pair mappings,
and encode missing validation/test inputs first.

Before the full grid, predefine a small pilot (e.g. budget 4000, alpha=0, seed=0;
select regularization using official validation only), then evaluate once on
original RewardBench. Report official section/subset scores, score ties, and
prompt-cluster uncertainty rather than only pooled accuracy. Predefine what
counts as useful signal (for example, overall score above 55% with a lower
95% confidence bound above 50%; this is a practical threshold, not a theorem).
If RewardBench results drive architecture changes, disclose that this is
exploratory benchmark feedback; it no longer meets the plan's strict independent
test-only claim. Use a separate external development benchmark when preserving
that claim is essential. Near-chance external performance alone does not prove
insufficient linear expressiveness: distinguish in-domain underfitting from
domain shift and check labels, truncation, pooling, and scoring first.

After installing `requirements-embeddings.txt`, run:

```bash
python scripts/cache_embeddings.py
```

This reads the **full** processed training partition, official validation, and
fixed test partition. It encodes each unique formatted prompt-response input
once and shares vectors across partitions. Each split keeps its own pair mapping.
Budget subsets and seeds select from the training mapping; they do not need
separate embedding runs. Strengths and labels remain in the processed source
files and never enter the encoder input. Test vectors are not used to fit the
reward head or select hyperparameters.

Default storage (ignored by Git):

```text
data/embeddings/qwen3-0.6b/
  CURRENT                       # points to the published snapshot
  snapshots/<snapshot-id>/
    metadata.json               # pinned model commit and encoding settings
    embeddings.npy              # float32 vector matrix
    index.json                  # input hash -> matrix row
    pairs/
      train.jsonl               # pair_id -> chosen/rejected input hashes
      validation.jsonl
      test.jsonl
```

Every completed split publishes a new immutable snapshot by atomically replacing
`CURRENT`. Older snapshots are retained to keep existing readers safe. A crash
during encoding leaves previously published splits available; rerun to compute
the unfinished split's missing vectors. There is no per-batch checkpoint.
`.writer.lock` prevents simultaneous writers. After a crashed process, remove
that lock only after confirming no cache writer is running.

Reruns hash the current inputs and compute only missing unique vectors. A fully
populated cache does not load the model or require network access when
`--revision` is omitted. The initial run resolves the model revision to a commit;
later runs reuse that commit. `--revision` may explicitly select a commit/tag.
Changing the commit or `--max-length` requires a different `--cache-dir`; the
script rejects incompatible reuse. Input formatting, pooling, normalization,
padding, truncation, and storage dtype are also part of the cache identity.
Exact text is hashed without whitespace normalization.

Options include `--data-dir`, `--cache-dir`, `--splits train validation test`,
`--batch-size`, `--max-length`, `--device`, and `--revision`. Defaults for batching
and truncation match the uncached script. Only this cache command deduplicates
and reuses vectors; `embed_helpsteer2.py` remains an uncached export command.

Load a particular budget in its original subset order:

```python
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
from cache_embeddings import EmbeddingCache
from embed_helpsteer2 import load_rows

cache = EmbeddingCache(Path("data/embeddings/qwen3-0.6b"))
subset = load_rows(Path("data/processed/helpsteer2/subsets/seed_0/budget_250.jsonl"))
batch = cache.get_pairs("train", [row["pair_id"] for row in subset])
differences = batch["chosen"] - batch["rejected"]
validation = cache.get_pairs("validation")
test = cache.get_pairs("test")
```

## LoRA objective comparison

Install `requirements-experiments.txt` into the CUDA-enabled environment. The
validation-only comparison uses Qwen3-0.6B, native chat, response-preserving
2,048-token inputs, broad rank-8 adapters, LoRA alpha 16, dropout 0.05, AdamW
weight decay 0.01, a constant learning rate, and effective batch size 16
(microbatch two comparisons). Its 12 cells cross standard BT, strength-weighted
BT (alpha 1, weights normalized over the training subset), and symmetric
cumulative ordinal logit at fixed learning rate 3e-4, budgets 500/4000, and
seeds 0/1. Subsets are nested within a seed; validation and test partitions stay
fixed. Test inference is disabled throughout this comparison.

```powershell
.\.venv\Scripts\python.exe scripts/run_objective_comparison.py --prepare-only
.\.venv\Scripts\python.exe scripts/launch_objective_comparison.py
```

The Windows launcher runs one hidden, independent coordinator, which trains
cells sequentially and resumes optimizer checkpoints after interruption. Do not
launch another GPU training job concurrently. Relaunch the same launcher to
resume a stopped comparison; completed cells are reused.

User-requested hard epoch ceilings are 10 at 500 pairs (320 updates) and 2 at
4000 pairs (500 updates). Validation runs every 16/50 updates respectively.
Automatic epoch extensions are disabled. Late validation improvement is still
reported as a diagnostic. The active run resumes its optimizer and RNG state;
`--resume --revise-epochs` permits changing only its epoch ceiling and rejects
ceilings below the number of updates already completed.

Checkpoints use maximum validation pairwise accuracy, with the earliest exact
tie. Results are summarized over both seeds separately for each objective and
budget; learning-rate selection is disabled. Pairwise NLL,
each objective's validation loss, and training loss are reported as diagnostics.
Objective loss scales differ between methods and should not be compared directly.

Outputs live under `data/runs/objective_lr_comparison/`: the immutable
`protocol.json`, current `summary.json`, `runner.log`, individual run directories,
live `curves_budget500.png` / `curves_budget4000.png` (also PDF), and
`validation_results.csv`. The final summary recommends a common epoch allowance
per budget from the latest selected epoch across cells, plus two epochs of grace
at 500 pairs or one at 4000, bounded by the observed allowance. This is an
exploratory two-seed comparison, not a guarantee of convergence or test gains.

To regenerate plots while training or after completion:

```powershell
.\.venv\Scripts\python.exe scripts/plot_objective_comparison.py
```

### Ordinal threshold initialization follow-up

`launch_ordinal_frequency.py` runs four new ordinal models (budgets 500/4000,
seeds 0/1) with the same 3e-4 learning rate, 10/2 epoch caps, LoRA setup,
preprocessing, validation cadence and accuracy-based checkpoint selection.
Only threshold initialization changes. Each run computes symmetric logistic
quantiles from its own training-subset strength frequencies; validation labels
are excluded from initialization. Half-count smoothing is applied only if a
strength category is absent. The zero central threshold stays fixed, and the
two positive gaps remain trainable at the original learning rate.

```powershell
.\.venv\Scripts\python.exe scripts/run_ordinal_frequency.py --prepare-only
.\.venv\Scripts\python.exe scripts/launch_ordinal_frequency.py
```

New models, initialization metadata, live curves and comparisons with the
original ordinal models are saved under `data/runs/ordinal_frequency_initialization/`.
The earlier comparison artifacts remain intact. Test inference is disabled.

### Focused lower-learning-rate BT comparison

`launch_low_lr_500.py` starts four fresh 500-pair runs at 1e-4: standard BT and
weighted BT (alpha 1), each with seeds 0 and 1. Other settings match the existing
3e-4 runs, including the hard 10-epoch ceiling, native chat, 2048-token
response-preserving truncation, broad rank-8 LoRA, effective batch 16, and
validation every 16 updates. No model continues from a 3e-4 checkpoint.

```powershell
.\.venv\Scripts\python.exe scripts/run_low_lr_500.py --prepare-only
.\.venv\Scripts\python.exe scripts/launch_low_lr_500.py
```

Outputs under `data/runs/low_lr_500_comparison/` include `summary.json`,
`protocol.json`, `curves.png` / `curves.pdf`, and each run's checkpoints and logs.
Checkpoints use validation accuracy with the earliest exact tie. The summary
compares both learning rates by objective and seed, with NLL diagnostics and
flags for checkpoints selected at the epoch cap. Test inference is disabled.

### Completed-budget, three-seed BT grid and test evaluation

`launch_full_bt_grid.py` runs standard BT versus weighted BT (alpha 1) at a fixed
3e-4 learning rate for budgets 500/1000/2000/4000 and seeds 0/1/2. Ordinal models
are excluded. Hard epoch ceilings are 10/5/3/2; validation runs every 16/32/50/50
updates respectively. The other training settings match the prior chat-format,
2048-token, broad rank-8 LoRA protocol. CUDA calls run synchronously using the
workaround verified during the earlier CUDA failure investigation.

The grid verifies and references the eight compatible completed runs instead of
retraining them. Sixteen missing cells train from scratch. Every cell selects
its checkpoint using validation accuracy, with the earliest exact tie. Once all
training finishes, `locked_checkpoints.json` records hashes for all 24 selected
adapters before any test evaluation starts. Each is then evaluated on the same
fixed held-out test partition, independently of validation selection. Results
include per-pair predictions, scores by preference strength, and means/sample
standard deviations across the three seeds. Test results never alter training
settings, checkpoint selection, or the queue.

```powershell
.\.venv\Scripts\python.exe scripts/run_full_bt_grid.py --prepare-only
.\.venv\Scripts\python.exe scripts/launch_full_bt_grid.py
```

All new artifacts live under `data/runs/full_bt_grid_3e4/`: `protocol.json`,
`summary.json`, validation/training curves, `runs/` for newly trained models,
and `evaluations/` for each checkpoint's test report and predictions. Existing
models and earlier experimental results remain intact. Relaunch the launcher
after interruption to resume saved training checkpoints and skip verified
completed evaluations.
