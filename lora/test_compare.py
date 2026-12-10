import csv
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lora.compare import build_comparison, main


ROOT = Path(__file__).resolve().parents[1]
UNIXCODER = ROOT / "unixcoder/midpoint_baseline.json"
QWEN = ROOT / "qwen/metrics.json"


def save_metrics(root, relative_dir, payload):
    path = root / relative_dir / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def detection_fixture():
    counts = {"tp": 0, "fp": 0, "tn": 5, "fn": 1}
    return {
        "test_at_validation_threshold": {"counts": counts},
        "test_at_0_5": {"f1": 0.0, "counts": counts},
        "test_paired_at_0_5": {"pairs": 1, "percent": {"P-C": 0.0}, "counts": {"P-C": 0}},
    }


class CompareTests(unittest.TestCase):
    def test_prompting_aggregates_match_the_archived_comparison_protocol(self):
        small = json.loads((ROOT / "qwen/1p5b/metrics.json").read_text())
        receipt = json.loads((ROOT / "qwen/1p5b/verification.json").read_text())
        large = json.loads(QWEN.read_text())
        self.assertIs(receipt["verified"], True)
        self.assertEqual(small["reference_scorer_sha256"], receipt["scorer_cell_sha256"])
        self.assertEqual(hashlib.sha256(QWEN.read_bytes()).hexdigest(), receipt["historical_metrics_sha256"])
        self.assertEqual(small["fingerprint"], receipt["fingerprint"])
        self.assertEqual(small["model_revision"], receipt["revision"])
        for record in (small, large):
            self.assertEqual(record["dataset_sha256"], receipt["dataset_sha256"])
            self.assertEqual((record["pairs"], record["functions"]), (564, 1128))
            self.assertEqual(set(record["conditions"]), {"zero_shot", "two_shot", "cot"})
            for condition in record["conditions"].values():
                self.assertTrue(condition["complete"])
                self.assertEqual(sum(condition["counts"].values()), record["pairs"])
                f = condition["function_level"]
                self.assertEqual(f["parsed"] + f["unparsed"], record["functions"])

    def test_baseline_only_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            comparison = build_comparison(
                runs_dir=root / "runs",
                unixcoder_metrics=UNIXCODER,
                qwen_metrics=QWEN,
            )
            rows = comparison["rows"]
            self.assertEqual(len(rows), 4)
            self.assertEqual((rows[0]["f1_scope"], rows[0]["f1_functions"]), ("full test", 25911))
            self.assertEqual(rows[0]["vd_s_cutoff_source"], "test ROC")
            cot = next(row for row in rows if row["model"].endswith(" cot"))
            self.assertEqual((cot["p_c_count"], cot["pairs_total"]), (7, 564))
            self.assertEqual((cot["f1_functions"], cot["test_f1_pct"]), (672, 15.5))
            self.assertEqual(cot["f1_scope"], "paired test, parsed verdicts")

    def test_preview_works_from_an_empty_directory_and_writes_no_results(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", "-m", "lora.compare", "--show-baselines"],
                cwd=directory, env={**os.environ, "PYTHONPATH": str(ROOT)},
                text=True, capture_output=True, check=True,
            )
            self.assertIn("Both verdicts correct", result.stdout)
            self.assertIn("25,911", result.stdout)
            lines = [line for line in result.stdout.splitlines() if "/564" in line]
            self.assertEqual(len(lines), 7)
            cot_lines = [line.split() for line in lines if "chain-of-thought" in line]
            self.assertEqual([(parts[0], parts[3], parts[-1]) for parts in cot_lines], [
                ("Qwen2.5-Coder-1.5B", "736", "58/564"),
                ("Qwen2.5-Coder-7B", "672", "7/564"),
            ])
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_each_pass_only_uses_its_own_cwe_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for n in (2, 3):
                save_metrics(root, f"pass{n}/final_test_detection", detection_fixture())
            save_metrics(root, "pass2/final_test_cwe", {"end_to_end": {"macro_f1": 0.25}})
            save_metrics(root, "pass3/final_test_repair/predicted_cwe", {"corpus_codebleu": 0.4})
            pass2, pass3 = build_comparison(runs_dir=root)["rows"]
            self.assertEqual(pass2["cwe_macro_f1"], 0.25)
            self.assertIsNone(pass3["cwe_macro_f1"])
            self.assertEqual(pass3["repair_codebleu"], 0.4)
            self.assertIsNone(pass2["repair_codebleu"])
            self.assertEqual((pass3["p_c_count"], pass3["pairs_total"]), (0, 1))
            self.assertEqual((pass3["f1_functions"], pass3["vd_s_cutoff_source"]), (6, "validation"))
            save_metrics(root, "pass3/final_test_cwe", {"end_to_end": {"macro_f1": 0.0}})
            self.assertEqual(build_comparison(runs_dir=root)["rows"][1]["cwe_macro_f1"], 0.0)

    def test_exports_csv_and_json_with_scope_and_missing_values(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            out = root / "comparison"
            main(["--runs-dir", str(root), "--qwen-metrics", str(QWEN), "--output-dir", str(out)])
            report = json.loads((out / "comparison.json").read_text())
            with (out / "comparison.csv").open(newline="") as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertEqual(report["schema_version"], 2)
            self.assertEqual(len(csv_rows), len(report["rows"]))
            self.assertEqual(csv_rows[0]["f1_scope"], report["rows"][0]["f1_scope"])
            self.assertEqual(csv_rows[0]["repair_codebleu"], "")
            self.assertIsNone(report["rows"][0]["repair_codebleu"])

    def test_repair_only_result_is_not_dropped_or_treated_as_a_detector(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_metrics(root, "pass3/final_test_repair/predicted_cwe", {"corpus_codebleu": 0.0})
            row, = build_comparison(runs_dir=root)["rows"]
            self.assertEqual((row["model"], row["repair_codebleu"]), ("LoRA Pass 3", 0.0))
            self.assertIsNone(row["test_f1_pct"])
            self.assertIsNone(row["pairs_total"])

    def test_rejects_invalid_cli_inputs_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = str(root / "unexpected")
            invalid = [
                ["--show-baselines", "--output-dir", out],
                ["--runs-dir", str(root)],
                ["--runs-dir", str(root), "--output-dir", out],
                ["--runs-dir", str(root / "missing"), "--output-dir", out],
                ["--runs-dir", str(root), "--qwen-metrics", str(root / "missing.json"), "--output-dir", out],
            ]
            for args in invalid:
                with self.subTest(args=args), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    main(args)
            self.assertFalse(Path(out).exists())


if __name__ == "__main__":
    unittest.main()
