# Method 3: the RL defender

Did adversarial training improve detection on real PrimeVul functions and their developer patches? At the 0.50 cutoff, the defender caught more vulnerable functions but correctly separated fewer vulnerable/patched pairs: **2 of 564**, down from **18** for its routed pass-1 starting point.

- [Defender update](defender_grpo.py) and [verdict reward](rewards.py): the detector implementation used in the scored experiment, with its original module name. The update is group-relative policy gradient, not clipped GRPO.
- [Results](../adversary_runs/full/comparison.json) and [saved scores](../adversary_runs/full/): inspect the experiment without a GPU. The test and validation shards contain labels and scores; `test.all` and `paired_test.all` in the comparison use different denominators.
- [Method and interpretation](../docs/approaches/rl-evaluation.md): starting checkpoint, evaluation populations, and trade-offs.

The [prototype defender](prototype_defender.py) is from `adversary` at `aff9b8d` and uses the earlier clipped loss; it did **not** produce the reported comparison. The scored version is from `adversary-rl` at `7fb22ab`. This directory contains the defender, not the automated attacker, its synthetic-code buffer, or a self-play launcher.

To check the published full-test AUC, average precision, recall, false-positive rate and paired counts against the saved scores, run `python3 -m unittest adversary.test_results` from the repository root. This uses only the Python standard library.
