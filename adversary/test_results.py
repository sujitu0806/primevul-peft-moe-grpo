"""Audit recorded real-test detector metrics without a GPU, dataset, or weights."""
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path
import unittest

from .rewards import defender_reward


RESULTS = Path(__file__).resolve().parents[1] / "adversary_runs" / "full"


def read(name):
    return json.loads((RESULTS / name).read_text())


class DefenderResultsTests(unittest.TestCase):
    def test_verdict_reward(self):
        for truth in (True, False):
            for guess in (True, False):
                self.assertEqual(defender_reward(prediction_vulnerable=guess, label_vulnerable=truth),
                                 1 if truth == guess else -1)

    def test_full_and_paired_scores_match_report(self):
        report = read("comparison.json")
        split = report["test"]["all"]
        reference_ids = None
        for model in ("routed-pass1", "control", "adversarial"):
            with self.subTest(model=model):
                rows = [r for i in range(4) for r in read(f"eval-{model}-test_{i}.json")]
                ids = [(r["idx"], r["label"]) for r in rows]
                self.assertEqual(len(set(i for i, _ in ids)), len(rows))
                if reference_ids is None:
                    reference_ids = ids
                self.assertEqual(ids, reference_ids)
                self.assertTrue(all(0 <= r["score"] <= 1 for r in rows))
                pos, neg = split["positives"], split["negatives"]
                self.assertEqual(Counter(r["label"] for r in rows), {1: pos, 0: neg})
                counts = Counter(r["label"] for r in rows if r["score"] >= 0.5)
                expected = split["models"][model]
                self.assertAlmostEqual(counts[1] / pos, expected["recall_at_0_5"])
                self.assertAlmostEqual(counts[0] / neg, expected["fpr_at_0_5"])

                # AUC gives half credit to ties. The archived RL report's AP
                # averages precision at positives in stable descending order.
                negatives_below = wins = positives_seen = precision_sum = 0
                for _, group in groupby(sorted(rows, key=lambda r: r["score"]), key=lambda r: r["score"]):
                    by_label = Counter(r["label"] for r in group)
                    wins += by_label[1] * (negatives_below + 0.5 * by_label[0])
                    negatives_below += by_label[0]
                for rank, r in enumerate(sorted(rows, key=lambda r: -r["score"]), 1):
                    if r["label"] == 1:
                        positives_seen += 1
                        precision_sum += positives_seen / rank
                self.assertAlmostEqual(wins / (pos * neg), expected["auc"])
                self.assertAlmostEqual(precision_sum / pos, expected["ap"])

                pairs = defaultdict(dict)
                for r in read(f"eval-{model}-test_paired.json"):
                    pair = pairs[r["pair_id"]]
                    self.assertNotIn(r["label"], pair)
                    pair[r["label"]] = r["score"]
                expected_pairs = report["paired_test"]["all"][model]
                self.assertEqual(len(pairs), expected_pairs["pairs"])
                self.assertTrue(all(set(p) == {0, 1} for p in pairs.values()))
                self.assertEqual(sum(p[0] < 0.5 <= p[1] for p in pairs.values()),
                                 expected_pairs["pair_correct_at_0_5"])
