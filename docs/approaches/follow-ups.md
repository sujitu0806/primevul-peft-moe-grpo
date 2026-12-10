# Follow-ups and controls: keep the split with the result

[Experiment guide](README.md) · [Aggregate evidence and original artifact hashes](evidence/follow-ups.json)

These runs answered narrower questions. They are not extra checkpoints of the main three-pass experiment. The linked evidence file contains selected aggregate fields and the SHA-256 of each original archive file; it does not contain weights or predictions. Results below use a 0.50 cutoff unless otherwise noted.

## Historical test-set experiments

The retrospective detection-only runs scored **12.99% F1 and 14/564 pairs** for the plain final checkpoint and **10.92% and 3/564** for the historical T4 routed checkpoint at step 1,000. Re-evaluating the T4 run’s own final checkpoint (step 1,393) gave **14.57% and 2/564**: its F1 rose, but it separated one fewer pair. These are separate runs, not the parameter-matched three-pass experiment.

A separate full-distribution experiment trained plain and routed adapters on all **184,427** training functions for 11,527 updates each. It also evaluated independent- and joint-reward variants. All four scored **0.00% F1 at 0.50**, even though the plain and routed detectors had test AUCs of 0.809 and 0.854. These are different data and checkpoints from the three-pass comparison; a useful ranking did not guarantee useful decisions at this cutoff.

The fixed-data studies asked whether training on real before/after pairs, rather than ordinary independent functions alone, could teach a detector to notice a patch. A ranking term explicitly favors the vulnerable version scoring higher; that does not guarantee the two scores land on opposite sides of 0.50. The pair-reward arms below used fixed labeled examples, **not** the adversarial experiment from [Method 3](rl-evaluation.md).

| Training approach | Full-test vulnerable F1 | Both correct on paired test |
| --- | ---: | ---: |
| Continued supervised training on pairs | 8.32% | 86/564 |
| Same supervised task plus a pair-ranking term | 5.33% | 61/564 |
| Fixed pairs, independent verdict reward | 0.00% | 0/564 |
| Fixed pairs, joint pair reward | 0.28% | 1/564 |
| Mixed pairs and ordinary functions, supervised | 19.89% | 21/564 |
| Mixed data, supervised plus ranking | 20.58% | 22/564 |
| Mixed data, joint reward | 14.85% | 5/564 |

The pair-only supervised run got the most pairs right in this table, but had much lower full-test F1 than the mixed supervised run. These were exploratory comparisons on a previously examined test split. The mixed and pair-only recipes did not have identical update budgets: the differences do not isolate the effect of mixing alone. Source records: `historical_detectors_and_fixed_pair_controls` and `mixed_fixed_data` in the [evidence file](evidence/follow-ups.json).

## Validation-only studies — not final test results

| Question | What was tried | What the saved validation evidence supports |
| --- | --- | --- |
| Would the gated pipeline allow both families to continue? | Train plain and routed detection adapters, then assess the next stage against its acceptance criteria. | The detection stages recorded 14/562 and 18/562 pairs correct, respectively. Both runs stopped at the weakness-classification gate. There is no completed repair/test result for that gated comparison. |
| Could replay protect detection during CWE training? | Mix ordinary detection examples back into weakness typing. | The replay follow-up recorded 9/562 pairs correct. It used a different scorer from the original pipeline, so this is diagnostic evidence, not a formal gate pass. |
| Would interleaving all three tasks work better? | From each family’s pass-1 checkpoint, run 500 updates: 250 detection, 125 typing, 125 repair. | Plain fell from 13 to 0 correct pairs out of 562; routed fell from 14 to 8. Neither candidate met its preset retention rule; both families kept pass 1. This was a separate run from the gated comparison above. |
| Could separate checkpoints handle separate tasks? | Use pass 1 for detection, pass 2 for typing and pass 3 for repair, without more training. | Each family admitted 1/45 labeled pairs to repair (1/562 overall) and had zero end-to-end exact matches among the 45. That does not mean every hypothetical generated fix was individually tested and rejected. |
| Could smaller defender-only changes help? | Compare short fixed-label training runs, frozen-feature classifier heads, and scanner labels vs. dataset labels. | On the 32-pair feasibility set, neither supervised nor RL training separated a pair. On a separate 125-pair check, the starting detector got 2 right and both rechecked detector variants got 1. The adjusted supervised head got 3/125 vs. 2/125 for the pair head; the weak-label comparison got 1/125 using dataset training labels vs. 0/125 using scanner labels. These are small diagnostics, not evidence of a general improvement. |

For the interleaved study, 562 is the **validation** pair count, 49 functions carry a weakness label for typing, and 45 **pairs** have the label needed to judge the repair gate. The main adapter test used 564 pairs and 34 labeled functions instead. Always keep the checkpoint, split, and denominator together.

Two additional checks had negative or inconclusive results. Extending the small defender run from 12 to 36 updates left it at **0/32** correct pairs. The fixed-data hard-example vs. random-example pilot trained both arms, but **0 of 562** validation pairs met its scanner/CWE eligibility rule. Its result is *not evaluable*, not “zero detection accuracy.”
