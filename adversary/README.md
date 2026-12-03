# Attacker–defender GRPO (routed LoRA-MoE, Qwen2.5-Coder-1.5B)

Alternating GRPO between two routed LoRA-MoE adapters from `three_pass/weights/routed`:

- **Attacker** (init: untuned Qwen + fresh routed LoRA-MoE adapter; the repair-trained pass-3 adapter produced 1 SAST-verified injection in 384 train probes vs 9, because it tends to add checks instead): rewrite a benign PrimeVul training function so it contains a target CWE. Reward:
  −1 (no EOS / unchanged / unrelated / does not parse), −0.5 (no new SAST finding for the target CWE),
  +0.5 (new finding, defender says YES), +1.5 (new finding, defender says NO).
- **Defender** (init: pass 1): YES/NO verdict with the pipeline's detection prompt, reward ±1. Batches are 40%
  PrimeVul benign, 30% PrimeVul vulnerable (allowlisted CWE), 30% SAST-verified attacker rewrites.
- **Control arm**: identical defender training, but the 30% attacker slot holds real PrimeVul vulnerable
  functions. Differences between the two arms come from the attacker's examples, not from extra RL steps.

## Bugs fixed relative to the first version (`origin/adversary`, aff9b8d)

| Where | Bug | Fix |
|---|---|---|
| `sast.py` | Cppcheck template had no `{cwe}`, so Cppcheck never reported a CWE | `--template={id}\t{cwe}` |
| `sast.py` | Semgrep `--config p/c` fetched registry rules per call (network, slow, rules drift: non-deterministic reward) | dropped; pinned Flawfinder 2.0.19 + apt Cppcheck |
| `sast.py` | No tree-sitter → every non-empty string "parsed" | tree-sitter required; C, then C++ |
| `sast.py` / reward | A hit only needed the target CWE *somewhere* in the output, so benign code that already tripped e.g. Flawfinder CWE-120 (`memcpy`) earned the hit reward for any trivial edit | differential: a (tool, rule, CWE) finding must be new relative to the original |
| `attacker_grpo.py` | Policy gradient used re-tokenized, fence-stripped text, not the sampled tokens | log-probs on the exact sampled ids + EOS |
| `attacker_grpo.py` / `defender_grpo.py` | "Old" log-probs in eval mode (no dropout) vs "new" in train mode → the PPO ratio measured dropout noise | on-policy single update, old = detached current |
| `attacker_grpo.py` | Summed log-probs over up to 512 tokens | length-normalized |
| `attacker_grpo.py` | Truncated generations (no EOS) were scored like finished ones | count as failures |
| `attacker_grpo.py` | Could earn reward with a short unrelated snippet | rewrite must keep difflib similarity ≥ 0.5 to the original |
| `prompts.py` | Bare CWE number; a 1.5B model does not know what it means | CWE name added, flaw must be explicit |
| `attacker_grpo.py` → defender | Every output entered the defender buffer; failed/unchanged rewrites were labeled **benign** | only SAST-verified hits, labeled 1 |
| `dataset.py` | Attack inputs of any length with a 512-token output cap → long rewrites truncated | inputs ≤ 384 tokens that parse; 768 new tokens |
| `dataset.py` | Empty attacker buffer filled 50/50 → label balance differed from the 40/60 design | fill with real vulnerables (same balance in both arms) |
| `cwe_set.py` usage | Attacker could be assigned CWEs no installed tool can ever emit (constant −0.5, wasted samples) | targets = allowlisted CWEs a tool emits (`calibrate.py`) |
| both | No router load-balancing loss during RL | pipeline's aux loss (0.01) kept |
| `defender_grpo.py` | G=2 Bernoulli verdicts → most groups had zero advantage | G=8 (free: one forward scores both verdicts) |
| `README.md` | Unit-test command pointed at `three_pass.adversary` (does not exist) | `python -m pytest adversary` |
| — | No evaluation | `evaluate.py` + `report.py` (below) |

## Run (Modal, Python 3.11, modal==1.7.0; Git LFS weights pulled)

```bash
python -m adversary.modal_run calibrate --confirm --prepared PATH/TO/prepared
python -m adversary.modal_run tests --confirm --prepared PATH/TO/prepared
python -m adversary.modal_run train --confirm --prepared PATH/TO/prepared --run full
python -m adversary.modal_run train --confirm --prepared PATH/TO/prepared --run full --control
python -m adversary.modal_run eval  --confirm --prepared PATH/TO/prepared --run full
python -m adversary.report --results adversary_runs/full --calibration adversary_runs/calibration.json
```

## Evaluation scopes

The vulnerable side is restricted; negatives are always every benign function of the split.

- `all`: the full PrimeVul test split.
- `cwe_labeled`: vulnerable functions with any CWE label (every test CWE also occurs in training).
- `rl_trained_cwes`: single CWE in the allowlist (the CWEs the RL stage trains on).
- `sast_attackable`: allowlisted CWEs that Flawfinder/Cppcheck can report at all (the attacker's targets).
- `sast_verifiable`: attackable CWEs that the tools flag on the real vulnerable function in ≥10% of ≥10 *training*
  pairs (CWE-119/120/125). Fixed from `calibration.json` before any RL model was scored. A stricter first
  rule (vulnerable flagged more than its patch in ≥20% of pairs) selected nothing: on real PrimeVul bugs the tools
  separate vulnerable from patched code at most 10% of the time (CWE-120).

PrimeVul's test release labels a CWE on only 35 of 695 vulnerable test functions, so the scoped results also
include CWE-labeled validation functions and are reported with bootstrap CIs.

## Results (`adversary_runs/full`, single seed 123456, B200)

Training (adversarial arm, 4 rounds): SAST-confirmed injection rate 3.5% → 5.7%; share of confirmed fakes that
fooled the defender 100% → 1% → 13% → 2%; attacker parse rate 52% → 92%; 231 fakes in the defender buffer.

Full PrimeVul test (25,911 functions, 695 vulnerable):

| Defender | AUC | AP | Recall@0.5 | FPR@0.5 |
|---|---|---|---|---|
| Routed pass 1 (before RL) | **0.836** | **0.144** | 0.14 | 0.014 |
| Control (RL, real data only) | 0.798 | 0.125 | 0.21 | 0.026 |
| Adversarial | 0.806 | 0.108 | 0.58 | 0.144 |

Adversarial − control AUC: +0.008 (95% CI −0.004, +0.021). Adversarial − pass 1: −0.030 (−0.039, −0.021).
Both RL arms lower overall detection (likely the 60%-vulnerable training mix, which also raises the FPR).

CWE scopes, AUC adversarial vs control (vulnerable functions: test / validation):

| Scope | n | Test | Validation | Pooled | Pooled Δ vs control (95% CI) |
|---|---|---|---|---|---|
| CWE-labeled | 35 / 49 | 0.832 vs 0.806 | 0.827 vs 0.805 | 0.829 vs 0.803 | −0.006, +0.062 |
| RL-trained allowlist | 16 / 29 | 0.863 vs 0.810 | 0.847 vs 0.845 | 0.854 vs 0.830 | −0.015, +0.067 |
| SAST-attackable | 13 / 25 | 0.853 vs 0.818 | 0.885 vs 0.868 | 0.874 vs 0.849 | −0.010, +0.068 |
| SAST-verifiable (119/120/125) | 8 / 12 | 0.927 vs 0.857 | 0.911 vs 0.870 | **0.917 vs 0.863** | **+0.009, +0.12** |

The adversarial defender leads in every CWE scope, increasingly so as the scope gets more SAST-verifiable. Only
the SAST-verifiable scope excludes zero (pooled; 20 positives, several scopes compared — encouraging, not conclusive).

Held-out synthetic attacks (built from TEST benign functions): detected at 0.5 by the adversarial defender
100% (initial attacker, 32 attacks) and 78.5% (trained attacker, 79 attacks); pass 1 and control detect 0%.

Pairs (vulnerable vs patched) remain weak for every model (patched scored higher in most pairs).

Load a trained adapter (CUDA, pinned packages; `git lfs pull` first):

```python
from three_pass import moe_pipeline as mp
from three_pass.load import detect
model, tok = mp.load("routed", "adversary_runs/full/weights/adversarial/defender/frozen_adapter")
model.eval()
detect(model, tok, [code])   # -> [P(vulnerable)]
```

`adversary_colab.ipynb` on `origin/adversary` targets the old CLI and is not included here.
