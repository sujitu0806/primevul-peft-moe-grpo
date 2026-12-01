# PrimeVul PEFT, MoE, and GRPO

This repository contains the verified midpoint baselines and the progressive
single-adapter LoRA pipeline that precedes the planned MoE and adversarial
GRPO experiments.

## Existing baselines

- `primevul_unixcoder_baseline_colab.ipynb`: fine-tuned UniXcoder baseline.
- `primevul_qwen_icl_colab.ipynb`: zero-shot, two-shot, and chain-of-thought
  Qwen2.5-Coder-7B inference baselines.
- `unixcoder/` and `qwen/`: saved aggregate metrics and audit utilities.

The full UniXcoder run is available from the
[midpoint release](https://github.com/sujitu0806/primevul-peft-moe-grpo/releases/tag/primevul-unixcoder-midpoint-full).
Its three ZIP files contain data, checkpoint weights, and row-level results;
cloning this repository does not download them.

## Progressive LoRA pipeline

`primevul_qwen_lora_colab.ipynb` is the A100 entry point. It runs three
progressive passes while keeping an immutable adapter after each gate:

1. **Detection:** classify one function as vulnerable (`YES`) or benign
   (`NO`).
2. **CWE:** for a known-vulnerable function, return exactly one canonical
   `CWE-<number>` label. A fixed detection replay set limits forgetting.
3. **Repair:** given a vulnerable function and optionally its CWE, generate
   the complete developer-style fixed function. Cross-entropy loss applies
   only to repair target tokens.

Free-form rationales are intentionally excluded. Detection and CWE inference
are separate calls: run detection first, then request a CWE only when the
function is predicted vulnerable.

The base Qwen weights remain frozen in every pass. The pipeline updates only
rank-16 LoRA weights in attention and MLP projection layers.

## Data contract

Place the six **original-release** PrimeVul files below one data directory:

```text
primevul_train.jsonl
primevul_valid.jsonl
primevul_test.jsonl
primevul_train_paired.jsonl
primevul_valid_paired.jsonl
primevul_test_paired.jsonl
```

Prepare deterministic task shards with:

```bash
python -m lora.data /path/to/raw /path/to/prepared
```

Preparation verifies release row counts, adjacent vulnerable/fixed pairs,
split ID disjointness, CWE normalization, file hashes, and exact-code
isolation across the union of full and paired splits. Cross-split exact code
duplicates are rejected. Pass 1 uses every vulnerable train function and a
seeded 3:1 benign sample while forcing every train-pair member into the
sample. Validation and test retain their natural class distributions.

The generated `manifest.json` records source hashes, sampling settings, split
counts, pair counts, CWE coverage, and every output shard. Test examples never
enter a training or replay shard.

## Minimal pilot and A100 run

Install the dependencies:

```bash
python -m pip install -r requirements-lora.txt
```

Before 7B training, the notebook runs a deliberately small 1.5B check:

```bash
python -m lora.pilot \
  --paired-train-jsonl prepared/pass1_train_paired.jsonl \
  --output-dir runs/pilot_1_5b
```

The pilot must overfit 32 train pairs, emit parseable `YES`/`NO` responses,
save the adapter, and reload it successfully. It is a wiring check, not a
reported benchmark.

The notebook then runs the 7B train, validation, checkpoint-selection, freeze,
and held-out evaluation commands. Pass 1 freezes the final training adapter by default. Intermediate checkpoint
scoring remains available as an ablation. Pass 2 and Pass 3 have explicit retention gates before their
adapters are copied to immutable `frozen_adapter/` directories. No test shard
is opened until all three passes are frozen.

## Evaluation

Detection uses normalized completion likelihoods:

```text
P(YES) / (P(YES) + P(NO))
```

The full validation split chooses the threshold that keeps FPR at or below
0.5%. That threshold is frozen before test evaluation. Reported outputs
include vulnerable-class F1, precision, recall, VD-S threshold transfer, and
P-C/P-V/P-B/P-R on paired data.

CWE evaluation reports:

- oracle-detection classification on known-vulnerable functions;
- end-to-end macro-F1, where a missed vulnerability is also a missed CWE;
- only classes with at least 20 validation examples in macro-F1;
- parse coverage and a majority-class baseline;
- a validation-frozen class list and majority label reused unchanged on test.

Repair evaluation hides the reference fix, generates a candidate
autoregressively, and reports exact/tokenized match, corpus CodeBLEU, C/C++
syntax validity, and detector flip rate. The default notebook evaluates the predicted-CWE pipeline only: detect, predict
CWE, then repair. Missed detection or a wrong CWE is a hard failure. Detector
flips use the immutable Pass 1 detector and its validation-selected threshold. Similarity and detector
flip are diagnostics; compilation and tests are stronger evidence when
available.

## Reproducibility artifacts

Each run directory contains:

- `run_config.json` with prompt, dataset, environment, and configuration
  fingerprints;
- `trainer_history.json` and `training_summary.json`;
- PEFT checkpoints, `candidate_adapter/`, and the gated `frozen_adapter/`;
- validation/test predictions and aggregate `metrics.json`;
- gate evidence identifying why a pass was frozen.

Generated data, model weights, checkpoints, and run outputs are excluded from
git by `.gitignore`.

## Pass-by-pass comparison

After the notebook freezes all three adapters and writes held-out metrics,
assemble a compact comparison against the UniXcoder and prompted Qwen
baselines:

```bash
python -m lora.compare \
  --runs-dir runs \
  --unixcoder-metrics unixcoder/midpoint_baseline.json \
  --qwen-metrics qwen/metrics.json \
  --output-dir runs/comparison
```

The command writes `comparison.json` and `comparison.csv` under the output
directory. Missing LoRA result files are skipped so partial runs still
produce a baseline-only table.

## Tests

The local tests use synthetic data and do not download models:

```bash
python -m unittest discover -s lora -p 'test_*.py' -v
python -m unittest discover -s unixcoder -p 'test_*.py' -v
```
