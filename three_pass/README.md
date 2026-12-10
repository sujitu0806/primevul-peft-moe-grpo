# Three-pass training: plain LoRA (Method 1) vs LoRA-MoE (Method 2)

Qwen2.5-Coder-1.5B-Instruct (revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`) trained through all three
passes with **no gates**, then compared with the untuned model on the PrimeVul test split.

| Pass | Trains on | Steps (batch 16) |
|---|---|---:|
| 1 Detection | 22,296 functions, YES/NO (25% vulnerable) | 1,394 |
| 2 CWE | 2,634 CWE examples + 658 detection replay | 206 |
| 3 Repair | 3,595 repairs used (4,354 candidates, 759 too long) + 544 CWE + 544 detection replay | 293 |

Each pass continues from the previous pass's adapter. One seed (123456), one B200 per model; the whole run took
about 30 B200-minutes of training.

## Results (test split; exploratory, single seed)

| | Untuned Qwen | Method 1: plain LoRA | Method 2: LoRA-MoE |
|---|---:|---:|---:|
| Detection AUC (25,911 functions) | 0.763 | **0.838** | 0.832 |
| Average precision | 0.069 | **0.133** | 0.127 |
| Vulnerable F1 at 0.5 | 0.052 | **0.142** | 0.139 |
| False alarms at 0.5 | 25,151 | 6,413 | 6,589 |
| Pairs with both verdicts right (of 564) | 0 | 0 | **6** |
| CWE accuracy / macro-F1 (34 labeled test functions) | 3% / 0.017 | **12%** / 0.046 | 9% / 0.045 |
| Repairs that parse (564) | 67%* | 66% | 66% |
| Repairs that change the code | 61%* | 39% | 38% |
| Repair CodeBLEU (copying the input scores 0.94) | 0.46* | 0.50 | 0.49 |

\* The untuned model wraps every answer in Markdown fences, so as written 0% parse; the row shows it with fences removed.

- Both adapters beat the untuned model on detection: AUC gain 95% bootstrap CI +0.063 to +0.087 (plain),
  +0.057 to +0.081 (MoE).
- Plain is slightly ahead of MoE on AUC (MoE minus plain: −0.009 to −0.003). The proposal's hypothesis that
  LoRA-MoE beats a parameter-matched LoRA is **not** supported by this run.
- Repair is not learned in a useful way: models usually return the input nearly unchanged, and CodeBLEU stays
  far below simply copying the input. CodeBLEU and parsing measure similarity and syntax, not whether a fix works.
- Pass 1 is best on pairs (14 plain / 18 MoE both-correct). Pass 2's 90%-vulnerable data pushes both models
  toward "vulnerable", and pass 3 does not recover it. See `passes` in `results/comparison.json`.
- MoE routing stays balanced: normalized routing entropy 0.99 after pass 1 and 0.986 after pass 3, with no
  unused experts. Whether experts specialize by CWE is untested.
- For reference, the team's UniXcoder baseline scores AUC 0.824, AP 0.167 and F1 0.228 on the same split.

The test split has been used repeatedly in this project, so treat these as exploratory, not held-out claims.

## What's here

| Path | Contents |
|---|---|
| `weights/{plain,routed}/{pass1,pass2,pass3}/frozen_adapter/` | Adapter configurations, not trained weights. Each original adapter's SHA-256 is in `results/train-*.json`. |
| `results/comparison.json` | All metrics above, per-pass pair outcomes, routing statistics. |
| `results/*-detect_*.json` | Per-function scores (`score` = P(YES) normalized over YES/NO). |
| `results/*-cwe.json`, `results/*-repair.json` | CWE answers and every generated repair. |
| `results/train-*.json` | Steps, minutes, losses, gradient checks, data and adapter hashes. |
| `moe.py`, `moe_fast.py`, `progressive_moe_train.py` | LoRA-MoE layer (8 experts, top-2, balance loss 0.01), save/load. |
| `moe_pipeline.py` | Training (`train_pass`) and evaluation for both families. |
| `modal_run.py` | Launcher that produced these results on Modal B200s. |
| `load.py` | Load any adapter and run detection, CWE or repair. |
| `report.py` | Rebuilds `results/comparison.json` from the saved outputs. |
| `data.py`, `data_manifest.json`, `data_sha256.txt` | Builds the training data; hashes to check your copy. |

The other modules are copies of the `lora/` modules exactly as they ran. They live here, not in `lora/`, so this
folder doesn't change or conflict with the team's `lora/` code. Everything imports from `three_pass.` only.

## Setup

The code, reports, and saved scores are on `main`; no weights or Git LFS download is needed to inspect them. To run inference with a trained adapter, supply a local weights directory with the layout above, or use the outputs of training. The adapter experiment used the following packages (CUDA GPU, bf16):

```bash
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==4.51.3 accelerate==1.6.0 tokenizers==0.21.1 huggingface-hub==0.30.2 safetensors==0.5.3 peft==0.15.2 jinja2==3.1.6
```

## Use a trained model

```python
from three_pass.load import load_trained, detect, classify_cwe, repair

from pathlib import Path
model, tok = load_trained("routed", "pass3", weights=Path("/path/to/local/weights"))
detect(model, tok, [code])                     # [P(vulnerable)]
classify_cwe(model, tok, [code])               # ["CWE-..." or None]
repair(model, tok, [code], cwes=["CWE-787"])   # [fixed function]
```

The plain adapters are standard PEFT folders, so `PeftModel.from_pretrained(base, path)` also works. The
LoRA-MoE adapters need `three_pass.progressive_moe_train.attach_moe` and `load_weights`, which `load_trained`
calls for you. Loading checked on a B200: scores match `results/` exactly.

## Train

1. **Build the data** from the six original PrimeVul JSONL files (`primevul_{train,valid,test}{,_paired}.jsonl`).
   The defaults reproduce the shards used here byte-for-byte; compare with `data_sha256.txt`.

   ```bash
   python -m three_pass.data /path/to/primevul_jsonl /path/to/prepared
   ```

2. **On Modal**, with Python 3.11 and `pip install modal==1.7.0 && modal setup`. Run a short check first, then
   the full run (about 30 min of training plus about 30 min of evaluation, on up to 10 B200s):

   ```bash
   python -m three_pass.modal_run --prepared /path/to/prepared --confirm --pilot
   python -m three_pass.modal_run --prepared /path/to/prepared --confirm --run full
   ```

   Results are copied to `three_pass_runs/<run>/`; adapters stay on the Modal volume (`--volume`, default
   `primevul-three-pass`). Finished stages are cached, so rerunning the same `--run` resumes.

3. **On your own GPU**, call the training function directly:

   ```python
   from pathlib import Path
   from three_pass.moe_pipeline import train_pass
   for stage in ("pass1", "pass2", "pass3"):
       train_pass("routed", stage, Path("/path/to/prepared"), Path("runs/three_pass"))
   ```

   Each pass writes `runs/three_pass/<family>/<stage>/frozen_adapter`, and the next pass starts from the previous
   pass's folder. To start pass 2 or 3 from an existing trained adapter instead, copy your local `weights/<family>/<previous stage>` to
   `runs/three_pass/<family>/<previous stage>` and call `train_pass` for the next stage only. A stage is skipped
   only when its folder already has both `frozen_adapter/` and `train.json`.

**Settings:** LoRA rank 16, α 32, dropout 0.05 on q, k, v, o, gate, up and down (18,464,768 trainable
parameters). LoRA-MoE uses the same parameter budget as 8 experts with top-2 routing and balance-loss weight 0.01.
Both use lr 2e-4, cosine schedule with 3% warmup, AdamW, gradient clipping 1.0, micro-batch 16, max length 2,048,
loss on answer tokens only, seed 123456. Routed always uses gradient checkpointing; plain uses it on pass 3 only
(otherwise it runs out of memory on 178 GB). Checkpointing saves memory and doesn't change the result.

**Tests:** `python -m pytest three_pass/test_moe.py three_pass/test_moe_fast.py` (needs torch).
