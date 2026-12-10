# Experiment guide

[Project home](../../README.md) · [Results and metric definitions](../results.md)

The project asks whether a code model can flag a vulnerable function **and clear the developer’s patched version**. Detecting individual functions, naming a weakness (CWE), and writing a repair are separate tasks. The experiments below do not all attempt all three.

| Approach | What changed? | The comparison that answers the question |
| --- | --- | --- |
| [UniXcoder reproduction](baselines.md#unixcoder) | Fine-tuned an encoder to classify functions; no patch generator. | Our full-test and paired results vs. the published PrimeVul baseline. |
| [Prompted Qwen, 1.5B and 7B](baselines.md#prompted-qwen) | No training. Varied model size and prompt: zero-shot, two-shot, or chain-of-thought. | Compare prompts and sizes on the same 564 pairs, keeping unreadable answers in the pair denominator. |
| [Untuned Qwen and copy-input controls](baselines.md#untuned-qwen-and-copy-input) | Scored the frozen 1.5B model without an adapter; separately returned the input unchanged for repair. | Compare each adapter with the same base detector, and each generated repair with the identity baseline. |
| [Method 1: plain LoRA](adapters.md#method-1-plain-lora) | Trained one adapter across detection, CWE typing, and repair. | Does supervised adaptation improve on the untuned 1.5B model, and does detection survive later passes? |
| [Method 2: routed LoRA experts](adapters.md#method-2-routed-lora-experts) | Replaced the plain adapter with eight smaller experts and a router, keeping the total trainable parameter count fixed. | Compare with Method 1 on the same tasks, examples, passes, and test split. |
| [Method 3: adversarial RL](rl-evaluation.md) | Continued training a binary defender initialized from Method 2’s **pass 1** detector. | Compare the defender before and after RL on the same real functions and patch pairs. This is not a repair evaluation. |

Start with the baselines, then read Methods 1 and 2 side by side. The best whole-test ranking and the most correctly separated pairs need not come from the same checkpoint. The [follow-up studies](follow-ups.md) tested some explanations, including forgetting, class balance, and pair supervision. Their validation-only numbers are kept separate from the main test results.
