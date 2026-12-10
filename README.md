# Vulnerability detection and repair on PrimeVul

Can a small code model tell a vulnerable function from its patched version? We compare UniXcoder and prompted Qwen baselines with three approaches: a single LoRA adapter, a mixture of LoRA experts, and adversarial attacker–defender reinforcement learning (RL). The adapter experiments also test weakness typing and repair; the RL experiment evaluates the detector.

**New to the project?** Start with the [experiment guide](docs/approaches/README.md) for what each method tested, what changed, and what we learned. For the numbers and their source files, use the [results guide](docs/results.md). Neither requires a GPU, model weights, or the dataset.

## What we tested

PrimeVul gives us two ways to judge a detector. The full test asks it to score **25,911 functions** (695 vulnerable). The paired test asks a harder question: on **564 vulnerable/patched pairs**, can it flag the vulnerable version *and* clear the developer's fix? Both decisions must be right at the same cutoff.

| Method | What changed | What happened |
| --- | --- | --- |
| [1. Plain LoRA](three_pass/README.md) | Trained one adapter on frozen Qwen 1.5B in three passes: detection, weakness typing, then repair. | Full-test ROC AUC rose from 0.763 untuned to 0.838 after pass 3. Pairs correct at 0.50 fell from 14 after pass 1 to 0 after pass 3. |
| [2. Routed LoRA experts](docs/approaches/adapters.md) | Used the same training examples and parameter budget, but selected two of eight experts per token. | Final AUC was 0.832. The model separated 18 pairs after detection training and 6 after the final pass. |
| [3. Attacker–defender RL](adversary/README.md) | Continued from Method 2's **pass-1** detector. The scored defender used a group-relative policy-gradient update, not the earlier clipped GRPO prototype. | Recall rose from 14.1% to 57.6% at 0.50, but false positives rose from 1.4% to 14.4% of benign functions. Pairs correct fell from 18 to 2. |

The [UniXcoder baseline](unixcoder/midpoint_baseline.json) reached 22.84% full-test F1 and separated 8 pairs. The [prompted baselines](docs/approaches/baselines.md) were evaluated on pairs only. For repair, copying the vulnerable input scored 0.939 CodeBLEU: similarity to a developer's patch is not proof that a model fixed the bug.

## Where to start

| I want to… | Start here |
| --- | --- |
| Compare the baselines | Run the one-line preview below, or read the [baseline protocols and 1.5B/7B prompting comparison](docs/approaches/baselines.md). |
| Compare plain LoRA with routed LoRA experts | Open the [three-pass experiment report](three_pass/README.md), [source](three_pass/), or [saved comparison](three_pass/results/comparison.json). |
| Understand the RL strategy | Read [Method 3: attacker–defender RL](docs/approaches/rl-evaluation.md) for the update used in the scored run, how it differs from the earlier GRPO prototype, and the comparison with the pass-1 detector. |
| Reproduce a baseline | Open the [UniXcoder notebook](primevul_unixcoder_baseline_colab.ipynb) or the prompted Qwen notebook for [1.5B](primevul_qwen_icl_1p5b_colab.ipynb) or [7B](primevul_qwen_icl_colab.ipynb). |
| Run the original single-adapter notebook | Read the [LoRA setup and run guide](docs/lora.md) before opening the [Colab notebook](primevul_qwen_lora_colab.ipynb). |
| See what an example looks like | The [sample manifest](samples/manifest.json) identifies the source and label of each small validation example. These are illustrations, not an evaluation set. |

## See results without training

From the repository root, with Python 3.10 or newer:

```bash
python3 -m lora.compare --show-baselines
```

This reads the bundled JSON files and prints seven rows: UniXcoder and three prompting strategies each for Qwen 1.5B and 7B. It creates no result files. Look at **both verdicts correct** to compare them on the same 564 pairs. Their F1 scores answer different questions: UniXcoder uses the full test set; prompted Qwen uses only the paired functions with a readable verdict.

## Which version am I looking at?

The [original single-adapter notebook](primevul_qwen_lora_colab.ipynb) uses the **gated** pipeline in [lora/](lora/). The matched comparison uses the **ungated** pipeline in [three_pass/](three_pass/): later passes were evaluated even when detection got worse. Both are now on `main`; the original notebook does **not** reproduce the matched comparison.

The [RL defender](adversary/), [held-out scores](adversary_runs/full/), and [reported comparison](adversary_runs/full/comparison.json) are also on `main`. The automated attacker and self-play launcher were not imported. The original experiment branches are preserved; `main` does not distribute trained weights or require Git LFS to inspect the results.
