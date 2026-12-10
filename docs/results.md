# Reading the results

[Back to the project](../README.md) · [Experiment guide](approaches/README.md) · [Single-adapter notebook guide](lora.md)

## Find the original numbers

| Experiment | Source | What to look at |
| --- | --- | --- |
| UniXcoder reproduction | [Midpoint metrics](../unixcoder/midpoint_baseline.json) · [prediction audit](../unixcoder/prediction_audit.json) · [validation history](../unixcoder/validation_history.csv) | `observed_metrics_pct` is our run; `paper_reference` is the published result. The audit gives paired outcomes and score ordering. No model weights are needed to inspect these results. |
| Prompted Qwen2.5-Coder-7B-Instruct | [CSV summary](../qwen/summary.csv) · [counts and parsing details](../qwen/metrics.json) | Zero-shot, two-shot, and chain-of-thought on the **paired** test only. These files are for **7B**, not the 1.5B model. |
| Prompted Qwen2.5-Coder-1.5B-Instruct | [Aggregate metrics](../qwen/1p5b/metrics.json) · [verification record](../qwen/1p5b/verification.json) | Same paired split and prompting conditions as 7B. These are copies from the completed run archive, not a rerun or the untuned scoring baseline. |
| Untuned Qwen 1.5B vs. plain LoRA vs. routed LoRA-MoE | [Report](https://github.com/sujitu0806/primevul-peft-moe-grpo/blob/03fd5a7f05d6162e721f7f2ae25cba5d451b81fd/three_pass/README.md) · [comparison JSON](https://github.com/sujitu0806/primevul-peft-moe-grpo/blob/03fd5a7f05d6162e721f7f2ae25cba5d451b81fd/three_pass/results/comparison.json) · [per-pass artifacts](https://github.com/sujitu0806/primevul-peft-moe-grpo/tree/03fd5a7f05d6162e721f7f2ae25cba5d451b81fd/three_pass/results) | On `moe-lora-three-pass`: `models` contains the full-test comparison; `passes` has the per-pass results; `routing` describes expert usage. The untuned row is a scoring baseline, not a chain-of-thought prompting run. |
| RL detector evaluation | [Comparison JSON](https://github.com/sujitu0806/primevul-peft-moe-grpo/blob/7fb22abae850850ba4cf300e1845d784d2958794/adversary_runs/full/comparison.json) | On `adversary-rl`: compare `routed-pass1` and `adversarial` **within the same scope**. Use `test.all` for full-test detection and `paired_test.all` for paired detection. Subsets such as `rl_trained_cwes` answer a different question. |

Links to other branches are pinned to the commits containing the reported results. The three-pass report is a single-seed experiment and notes repeated use of the test set; treat it as exploratory. See [follow-ups and controls](approaches/follow-ups.md) for additional results, including the separate validation-only studies.

## What the matched adapter run found

These are the `models` rows of the [three-pass comparison](https://github.com/sujitu0806/primevul-peft-moe-grpo/blob/03fd5a7f05d6162e721f7f2ae25cba5d451b81fd/three_pass/results/comparison.json), rounded for display. The first three metrics use all 25,911 test functions; the last requires two correct verdicts on the same pair.

| Model | ROC AUC | Average precision | F1 at 0.50 | Both verdicts correct |
| --- | ---: | ---: | ---: | ---: |
| Untuned Qwen 1.5B | 0.763 | 0.069 | 5.24% | 0/564 |
| Plain LoRA, pass 3 | 0.838 | 0.133 | 14.22% | 0/564 |
| Routed LoRA-MoE, pass 3 | 0.832 | 0.127 | 13.88% | 6/564 |

Both adapters ranked vulnerable functions better than the untuned model. Neither reliably distinguished a vulnerable function from its own patch at the fixed cutoff.

## Why two results can look different

- **Full test vs. pairs.** The full test has 25,911 functions, only 695 of them vulnerable. The paired test has 564 vulnerable functions, each matched to its developer-patched version. A pair counts as correct (P-C) only if the vulnerable version is flagged **and** its patch is not. A model can rank the vulnerable version higher but still give both the same verdict.
- **Generated verdicts vs. scores.** Prompted Qwen’s function F1 excludes unparsed responses. For example, chain-of-thought produced 672 readable verdicts out of 1,128 functions; it got both verdicts right on 7 of 564 pairs. Its 15.5% F1 is **not** a full-test F1. The paired count still uses all 564 pairs.
- **Ranking vs. a fixed cutoff.** ROC AUC measures whether vulnerable functions tend to rank above benign ones. Average precision measures how well vulnerable functions concentrate near the top. F1 at 0.50 evaluates the actual binary decisions at that cutoff. Report the cutoff and whether the stored number is a fraction or a percentage.
- **Weakness type vs. detection.** CWE is the weakness category. The three-pass report has only 34 labeled test functions for this task; always give the count as well as the accuracy. Read the pass label on the underlying CWE result rather than assuming every metric belongs to the final detector.
- **Repair quality vs. proof of a fix.** Changing the input, passing a syntax check, and matching the reference patch are different outcomes. Copying the input can score highly on CodeBLEU if the developer changed only a few lines. None of these checks alone establishes that the bug was fixed.

When citing a result, include the **model, checkpoint/pass, split, cutoff (if applicable), denominator, and source file**. A missing measurement is not a zero.
