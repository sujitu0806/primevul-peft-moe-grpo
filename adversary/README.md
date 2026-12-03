# Attacker-defender GRPO

Alternating LoRA-MoE GRPO on Qwen2.5-Coder-1.5B.

- **Attacker:** benign function + random allowlisted CWE → rewrite function only (`max_new_tokens=512`)
- **Defender:** YES/NO only
- **Rewards:** deterministic SAST + defender judgments (no reward model)
- **Mix (defender):** 40% PrimeVul benign / 30% allowlisted PrimeVul vuln / 30% attacker fakes

```bash
python -m adversary \
  --prepared-dir /path/to/prepared \
  --output-dir runs/adversary \
  --attacker-init three_pass/weights/routed/pass3/frozen_adapter \
  --defender-init three_pass/weights/routed/pass1/frozen_adapter \
  --benign-limit 1000 --group-size 2 --alternations 4 --steps-per-phase 50
```

Unit tests (no GPU):

```bash
python -m unittest three_pass.adversary.test_rewards three_pass.adversary.test_cwe_set -v
```

Colab entry: `three_pass/adversary_colab.ipynb`

Note: routed MoE weight blobs are Git LFS. Install `git-lfs` and `git lfs pull` before training.
