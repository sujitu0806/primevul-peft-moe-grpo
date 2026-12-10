# Vulnerability detection and repair on PrimeVul

Can a small code model tell a vulnerable function from its patched version? We compare UniXcoder and prompted Qwen baselines with three approaches: a single LoRA adapter, a mixture of LoRA experts, and adversarial attacker–defender reinforcement learning (RL). The adapter experiments also test weakness typing and repair; the RL experiment evaluates the detector.

**New to the project?** Start with the [experiment guide](docs/approaches/README.md) for what each method tested, what changed, and what we learned. For the numbers and their source files, use the [results guide](docs/results.md). Neither requires a GPU, model weights, or the dataset.

## Where to start

| I want to… | Start here |
| --- | --- |
| Compare the baselines | Run the one-line preview below, or read the [baseline protocols and 1.5B/7B prompting comparison](docs/approaches/baselines.md). |
| Compare plain LoRA with routed LoRA experts | Open the [three-pass experiment report](https://github.com/sujitu0806/primevul-peft-moe-grpo/blob/03fd5a7f05d6162e721f7f2ae25cba5d451b81fd/three_pass/README.md). It compares both adapters with the same untuned Qwen 1.5B. |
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

`main` contains the baseline notebooks, their small result files, and the original **gated** single-adapter pipeline in [lora/](lora/). The team’s later comparison of plain and routed adapters used a separate **ungated** three-pass run: later passes were evaluated even when detection got worse. Running the notebook on `main` does **not** reproduce that branch’s comparison table. The [results guide](docs/results.md) identifies the exact snapshots and explains which numbers can be compared.
