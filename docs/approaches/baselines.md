# Baselines: what can the models do without our adapters?

[Experiment guide](README.md) · [Matched adapter results](../results.md)

## UniXcoder

This is a **fine-tuned** reference detector, not a zero-shot baseline. The team started from pretrained UniXcoder, trained a binary classifier for 10 epochs, and selected step 13,000 by validation F1. Each function gets a vulnerability score; a score of at least 0.50 counts as vulnerable for F1 and paired decisions. The run did not generate CWEs or patches.

On 25,911 test functions it reached **22.84% vulnerable-class F1** (the published reference is 21.43%). On the 564 patch pairs, it got both versions right on **8**. The contrast matters: identifying some vulnerable functions across projects is not the same as recognizing the small edit that fixed one function. See the [run settings, observed metrics, and paper reference](../../unixcoder/midpoint_baseline.json) and the [paired prediction audit](../../unixcoder/prediction_audit.json).

## Prompted Qwen

We asked both Qwen2.5-Coder-Instruct sizes to classify **one function at a time**. Zero-shot gives instructions only; two-shot adds two fixed labeled examples; chain-of-thought asks for reasoning and a final verdict. Neither model was trained. The metric parser reads each generated answer, and the pair is correct only if **both** verdicts are readable and correct.

| Prompt | Both correct, 1.5B | Both correct, 7B | Pairs with an unreadable verdict, 1.5B / 7B |
| --- | ---: | ---: | ---: |
| Zero-shot | 0/564 | 5/564 | 0 / 0 |
| Two-shot | 15/564 | 23/564 | 0 / 0 |
| Chain-of-thought | 58/564 | 7/564 | 282 / 271 |

The protocols used the same paired-data digest and greedy decoding. The archived 1.5B evaluation used the historical 7B scorer. **58 versus 7** is the recorded result under that parser, not proof the smaller model generally understands vulnerabilities better. Only 736 of 1,128 reasoning responses at 1.5B and 672 at 7B produced readable verdicts. Also, one fixed two-shot demonstration overlaps a test function; the 1.5B run did not get that pair correct.

Sources: [1.5B prompting notebook](../../primevul_qwen_icl_1p5b_colab.ipynb), [1.5B metrics](../../qwen/1p5b/metrics.json), [1.5B verification record](../../qwen/1p5b/verification.json), [7B prompting notebook](../../primevul_qwen_icl_colab.ipynb), [7B metrics](../../qwen/metrics.json). These runs measured paired detection only.

## Untuned Qwen and copy-input

The **untuned 1.5B scoring baseline** uses the relative likelihoods of `YES` and `NO`, not a parser applied to generated text. It is the control for the two fine-tuned adapters. At 0.50 it called both versions vulnerable on every test pair: **0/564** fully correct, despite full-test ROC AUC of **0.763**. A model can give examples different scores while placing all of them on the same side of a cutoff.

The **copy-input repair baseline** returns the vulnerable function verbatim. It changes nothing and fixes nothing, yet scores **0.939 CodeBLEU** against the developer patches. That is why we report changes and syntax alongside similarity and do not equate any of them with a verified fix. Both controls are in the [matched comparison artifact](https://github.com/sujitu0806/primevul-peft-moe-grpo/blob/03fd5a7f05d6162e721f7f2ae25cba5d451b81fd/three_pass/results/comparison.json).
