import unittest

from lora.metrics import (
    binary_metrics,
    cwe_metrics,
    normalized_yes_probability,
    paired_metrics,
    repair_similarity,
    select_fpr_threshold,
)


class MetricTests(unittest.TestCase):
    def test_normalized_label_probability_is_stable(self):
        self.assertAlmostEqual(normalized_yes_probability(-1000.0, -1000.0), 0.5)
        self.assertGreater(normalized_yes_probability(-1.0, -2.0), 0.5)

    def test_binary_and_validation_selected_threshold(self):
        labels = [1, 1] + [0] * 200
        scores = [0.9, 0.7, 0.8] + [0.1] * 199
        metrics = binary_metrics(labels, scores)
        self.assertEqual(metrics["counts"], {"tp": 2, "fp": 1, "tn": 199, "fn": 0})
        selected = select_fpr_threshold(labels, scores, max_fpr=0.005)
        self.assertEqual(selected["threshold"], 0.7)
        self.assertEqual(selected["counts"], {"tp": 2, "fp": 1, "tn": 199, "fn": 0})

    def test_pair_outcomes_and_rank(self):
        rows = [
            {"pair_id": "a", "label": 1, "score": 0.9},
            {"pair_id": "a", "label": 0, "score": 0.2},
            {"pair_id": "b", "label": 1, "score": 0.8},
            {"pair_id": "b", "label": 0, "score": 0.7},
            {"pair_id": "c", "label": 1, "score": 0.2},
            {"pair_id": "c", "label": 0, "score": 0.1},
            {"pair_id": "d", "label": 1, "score": 0.2},
            {"pair_id": "d", "label": 0, "score": 0.8},
        ]
        result = paired_metrics(rows)
        self.assertEqual(result["counts"], {"P-C": 1, "P-V": 1, "P-B": 1, "P-R": 1})
        self.assertEqual(result["same_verdict"], 2)
        self.assertEqual(result["rank_accuracy_ties_half_credit"], 0.75)

    def test_cwe_metrics_count_unparsed_as_misses(self):
        targets = ["CWE-79", "CWE-79", "CWE-89", "CWE-89"]
        predictions = ["CWE-79", None, "CWE-89", "CWE-79"]
        result = cwe_metrics(targets, predictions, min_support=2)
        self.assertEqual(result["eligible_classes"], ["CWE-79", "CWE-89"])
        self.assertEqual(result["coverage"], 0.75)
        self.assertAlmostEqual(result["macro_f1"], (0.5 + 2 / 3) / 2)

    def test_cwe_eligible_classes_can_be_frozen_from_validation(self):
        result = cwe_metrics(
            ["CWE-79", "CWE-89"],
            ["CWE-79", "CWE-89"],
            min_support=20,
            eligible_classes=["CWE-79", "CWE-89"],
        )
        self.assertEqual(result["eligible_classes"], ["CWE-79", "CWE-89"])
        self.assertEqual(result["macro_f1"], 1.0)

    def test_repair_similarity_ignores_whitespace_for_tokens(self):
        reference = "int f(void) { return 0; }"
        candidate = "int f(void){return 0;}"
        result = repair_similarity(reference, candidate)
        self.assertFalse(result["exact_match"])
        self.assertTrue(result["tokenized_exact_match"])


if __name__ == "__main__":
    unittest.main()
