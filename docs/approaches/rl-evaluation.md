# Method 3: did adversarial RL improve the detector?

[Experiment guide](README.md) · [Method 2 and the starting checkpoint](adapters.md) · [Evaluation artifact](https://github.com/sujitu0806/primevul-peft-moe-grpo/blob/7fb22abae850850ba4cf300e1845d784d2958794/adversary_runs/full/comparison.json)

**What was tested.** We alternated between two roles: an attacker proposed code variants, and a defender classified functions as vulnerable or benign. The defender trained on labeled PrimeVul functions and scanner-flagged variants. Those flags are provisional labels, not proof of a vulnerability. We judged the defender on real held-out functions and developer patches, not on the scanner’s verdicts.

**Which RL algorithm?** The scored run used a **group-relative, REINFORCE-style policy gradient**, not the earlier clipped GRPO objective. For each input, the update compares sampled outputs with the others in the same group. An above-average reward increases the probability of that output; a below-average reward decreases it. The loss uses the sampled output’s log probability directly, with no old/new probability ratio or reference-policy KL penalty. Some filenames and commit messages retain the GRPO name. The [defender loss in the scored revision](https://github.com/sujitu0806/primevul-peft-moe-grpo/blob/7fb22abae850850ba4cf300e1845d784d2958794/adversary/defender_grpo.py#L47-L63) and the [earlier prototype’s loss](https://github.com/sujitu0806/primevul-peft-moe-grpo/blob/aff9b8d34326a2263f1d530deedda1f471d26da9/adversary/defender_grpo.py#L70-L77) show the difference.

**Why start at pass 1?** The defender continued from the routed adapter trained for detection. Its task was still a binary verdict, not CWE prediction or repair generation. The clean before/after comparison is therefore **routed pass 1 vs. the final adversarial defender**, not pass 3 vs. the defender. The run did not measure defender-generated patches; repair results belong to the [adapter experiment](adapters.md).

| Detector | Full-test ROC AUC | Average precision | Recall at 0.50 | False-positive rate at 0.50 | Both verdicts correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Routed pass 1, before RL | 0.836 | 0.144 | 14.1% | 1.4% | 18/564 |
| Adversarial defender, after RL | 0.806 | 0.108 | 57.6% | 14.4% | 2/564 |

**What changed.** The final defender flagged more real vulnerabilities, but its false-positive rate also rose roughly tenfold. It got both verdicts right on 2 pairs instead of 18 at the fixed cutoff. On a different paired measure, it ranked the vulnerable member above its own patch more often (34.9% vs. 30.9%). That improvement in ordering did not translate into more correct verdicts, and both ranking metrics on the full test declined.

**Which population?** In the linked artifact, `test.all` contains 695 vulnerable and 25,216 benign functions; `paired_test.all` contains 564 patch pairs. Restricting vulnerable cases to the trained CWE types leaves only **16 positives** in the function evaluation and **12 pairs** in the paired evaluation. On those 12 pairs, neither detector got both verdicts right. This is a separate, small-sample result, not an alternative denominator for the 18 and 2 above. The scanner-selected subset is smaller still and should not be called independently verified ground truth.
