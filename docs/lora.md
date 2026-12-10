# Run the original single-adapter notebook

[Back to the project](../README.md) · [Looking for completed experiment results instead?](results.md)

[This notebook](../primevul_qwen_lora_colab.ipynb) trains a rank-16 LoRA adapter on frozen Qwen2.5-Coder-1.5B-Instruct. It is the gated pipeline on `main`, not the separate matched LoRA/MoE experiment. The Python implementation is in [lora/](../lora/).

## Before you start

1. Select an **A100 GPU** in Colab. The notebook explicitly checks the device name; a T4 will not pass setup. Reading the results locally does not require Colab or any GPU.
2. Obtain the [original PrimeVul release](https://github.com/DLVulDet/PrimeVul) and point `DATA_DIR` to a Drive directory containing **one copy each** of the six files below. The checked-in [samples](../samples/manifest.json) are not a substitute.
3. Set `PROJECT_DIR` to a persistent Drive directory for **this** run. Use a new directory for a different configuration. The notebook creates `prepared/` and `runs/` beneath it and installs [its dependencies](../requirements-lora.txt) in the Colab runtime.

| Split | Full functions | Vulnerable/patched pairs |
| --- | --- | --- |
| Train | `primevul_train.jsonl` | `primevul_train_paired.jsonl` |
| Validation | `primevul_valid.jsonl` | `primevul_valid_paired.jsonl` |
| Test | `primevul_test.jsonl` | `primevul_test_paired.jsonl` |

Preparation checks the release counts, pair structure and cross-split overlap and records hashes in `prepared/manifest.json`. To run **only preparation** locally with the notebook’s sampling and replay settings (no model download):

```bash
python3 -m lora.data /path/to/raw /path/to/prepared \
  --seed 123456 --benign-ratio 3 \
  --pass2-replay-fraction 0.35 --pass3-replay-fraction 0.20
```

## What happens when you run the notebook

The **32-training-pair pilot** first checks that the adapter can overfit a tiny sample and reload. It is a wiring check, not a benchmark. The three passes then build on one another:

| Pass | Training task | What to look for |
| --- | --- | --- |
| 1. Detection | Predict `YES` or `NO` for a single function. Training uses all vulnerable train functions and a seeded 3:1 benign sample, including both members of train pairs. | The final training adapter is frozen. Detection is scored by comparing the likelihoods of the two answers. |
| 2. Weakness typing | Name the CWE of a known-vulnerable function; replay detection examples. | Validation checks that typing beats the majority baseline, responses are readable, and paired detection stays within tolerance. |
| 3. Repair | Generate the fixed function from vulnerable code; loss applies to the target answer rather than the prompt. | The notebook gates the adapter before final evaluation. For its predicted-CWE repair evaluation, a missed detection or wrong CWE counts as a failure. |

The notebook evaluates test predictions only after the adapters are frozen. For low-false-alarm detection, the LoRA pipeline selects a threshold on **validation** and carries it to test. This differs from the UniXcoder reproduction’s test-ROC VD-S measurement.

## Where the outputs go

In `PROJECT_DIR/runs/`, inspect `pass1/`, `pass2/`, and `pass3/`. Each pass keeps its training configuration and history, checkpoints, and accepted adapter under `frozen_adapter/`. Final evaluation writes `final_test_detection/metrics.json` for detection, `pass2/final_test_cwe/metrics.json` for typing and `pass3/final_test_repair/predicted_cwe/metrics.json` for repair.

If a gate stops the notebook, start with the failing validation check, not the test set. `training_summary.json` records training completion; it does not mean the adapter passed validation. Passes 2 and 3 write `freeze_evidence.json` when accepted. The notebook’s final repair evaluation uses the pass-1 detector, pass-2 weakness classifier, and pass-3 repair adapter together; its result is not a standalone score for the repair adapter.

To export the results already on disk, run this from the repository root. Replace the two `/path/to/…` arguments; the command does not train or evaluate a model.

```bash
python3 -m lora.compare \
  --runs-dir /path/to/runs \
  --unixcoder-metrics unixcoder/midpoint_baseline.json \
  --qwen-metrics qwen/metrics.json \
  --output-dir /path/to/comparison
```

The exporter writes `comparison.csv` and `comparison.json` (schema 2). Read `test_f1_pct` alongside `f1_scope` and `f1_functions`; `pairs_total` is the denominator for `p_c_count`. The column `vd_s_cutoff_source` distinguishes test-ROC and validation-selected cutoffs. An absent pass is omitted; an unmeasured metric is blank in CSV and `null` in JSON. Partial results do **not** certify a completed run. Choose a new output directory to keep a previous export.

## Local checks

Run from the repository root. The comparison and UniXcoder audit tests only need Python; neither command trains or downloads a model.

```bash
python3 -m unittest lora.test_compare -v
python3 -m unittest discover -s unixcoder -p 'test_*.py' -v
```

With PyTorch available, run the full synthetic LoRA suite:

```bash
python3 -m unittest discover -s lora -p 'test_*.py' -v
```
