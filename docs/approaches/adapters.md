# Methods 1 and 2: plain LoRA vs. routed LoRA experts

[Experiment guide](README.md) · [Full-test detection table](../results.md) · [Original gated notebook](../lora.md)

**Question.** If the base model, training examples, and trainable parameter budget stay the same, does letting different tokens use different adapters help? The matched experiment froze Qwen2.5-Coder-1.5B-Instruct and trained each adapter family through three passes. It used one seed and ran all three passes without a validation gate. The original gated notebook is a different experiment.

## Method 1: plain LoRA

Instead of updating the base model’s large weight matrices, LoRA learns a small correction to each selected matrix. In this run, every token used the same rank-16 correction at a given attention or feed-forward projection. There were **18,464,768 trainable parameters** across the model. This is standard LoRA; QLoRA and DoRA were not arms of this comparison. See the [plain adapter configuration](https://github.com/sujitu0806/primevul-peft-moe-grpo/blob/03fd5a7f05d6162e721f7f2ae25cba5d451b81fd/three_pass/weights/plain/pass3/frozen_adapter/adapter_config.json).

## Method 2: routed LoRA experts

At each adapted projection, a learned router chooses **two of eight** experts for each token and combines their outputs by weight. Each expert is rank 1 or 2, depending on the projection. All eight experts **and the routers together** match Method 1’s 18,464,768 trainable parameters; 4,071,424 of those belong to the routers. Each expert is not the size of the plain adapter, and matching total parameters does not imply matching runtime. A balancing loss discourages the router from selecting the same experts repeatedly. See the [routed adapter configuration](https://github.com/sujitu0806/primevul-peft-moe-grpo/blob/03fd5a7f05d6162e721f7f2ae25cba5d451b81fd/three_pass/weights/routed/pass3/frozen_adapter/adapter_config.json).

On the pass-3 routing probe (256 functions), no expert went unused at any of the 196 measured projections. The busiest expert **within any one projection** received 37.2% of that projection’s selections; that is not a model-wide share of tokens. This measures utilization, not whether an expert learned a particular CWE. [Per-projection routing counts expressed as shares](https://github.com/sujitu0806/primevul-peft-moe-grpo/blob/03fd5a7f05d6162e721f7f2ae25cba5d451b81fd/three_pass/results/routed-pass3-routing.json).

## What each pass trained and what happened

Each family continued from its own previous checkpoint. A pair counts below only if the detector flags the vulnerable function **and** clears its patch at 0.50.

| Pass | Examples actually used by each family | Updates | Plain: both correct | Routed: both correct |
| --- | --- | ---: | ---: | ---: |
| 1. Detect | 22,296 functions labeled vulnerable or benign | 1,394 | 14/564 | 18/564 |
| 2. Name the CWE | 2,634 typing examples + 658 detection examples for replay | 206 | 2/564 | 1/564 |
| 3. Generate the repair | 3,595 repair examples + 544 typing + 544 detection; 759 additional repair targets were too long and skipped | 293 | 0/564 | 6/564 |

Both final adapters improved on the untuned model’s full-test ranking, but paired detection was strongest after pass 1. After pass 2, plain LoRA called **both** members vulnerable on 436 pairs; routed LoRA did so on 449. That explains the drop in correct decisions at this cutoff. It does not, by itself, prove the model forgot how to rank vulnerable code.

| Checkpoint | CWE correct (34 labeled test functions) | Repair changed input | Syntax valid | CodeBLEU |
| --- | ---: | ---: | ---: | ---: |
| Untuned Qwen 1.5B | 1/34 | 61.2% | 66.8% | 0.459 |
| Plain LoRA, pass 3 | 4/34 | 39.4% | 66.1% | 0.495 |
| Routed LoRA-MoE, pass 3 | 3/34 | 37.9% | 66.3% | 0.493 |

The repair columns use all 564 test inputs with Markdown fences removed before scoring. Copying the input scored 0.939 CodeBLEU. Neither the slight similarity advantage of plain LoRA nor a syntax-valid output establishes that a patch fixed a vulnerability. These rows come from the **matched branch**, not from a different checkpoint with the same method name. See the [comparison JSON](https://github.com/sujitu0806/primevul-peft-moe-grpo/blob/03fd5a7f05d6162e721f7f2ae25cba5d451b81fd/three_pass/results/comparison.json) and the [training receipts and per-pass evaluations](https://github.com/sujitu0806/primevul-peft-moe-grpo/tree/03fd5a7f05d6162e721f7f2ae25cba5d451b81fd/three_pass/results).
