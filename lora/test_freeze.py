import json
from pathlib import Path
import tempfile
import unittest

from lora.freeze import freeze_pass2, freeze_pass3


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def detection_metrics(p_c):
    return {"validation_paired_at_0_5": {"percent": {"P-C": p_c}}}


class FreezeGateTests(unittest.TestCase):
    def test_pass2_gate_copies_only_passing_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / "candidate"
            adapter.mkdir()
            write(adapter / "adapter_config.json", {})
            pass1 = write(root / "pass1.json", detection_metrics(5.0))
            pass2 = write(root / "pass2.json", detection_metrics(4.5))
            cwe = write(root / "cwe.json", {
                "oracle_detection": {"coverage": 0.99, "macro_f1": 0.4},
                "majority_baseline": {"macro_f1": 0.1},
            })
            destination = root / "frozen"
            result = freeze_pass2(adapter, destination, pass1, pass2, cwe)
            self.assertTrue(result["checks"]["detection_retained"])
            self.assertTrue((destination / "adapter_config.json").is_file())
            with self.assertRaises(FileExistsError):
                freeze_pass2(adapter, destination, pass1, pass2, cwe)

    def test_pass2_gate_rejects_detection_regression(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / "candidate"
            adapter.mkdir()
            write(adapter / "adapter_config.json", {})
            pass1 = write(root / "pass1.json", detection_metrics(5.0))
            pass2 = write(root / "pass2.json", detection_metrics(3.0))
            cwe = write(root / "cwe.json", {
                "oracle_detection": {"coverage": 1.0, "macro_f1": 0.4},
                "majority_baseline": {"macro_f1": 0.1},
            })
            with self.assertRaisesRegex(RuntimeError, "gate failed"):
                freeze_pass2(adapter, root / "frozen", pass1, pass2, cwe)

    def test_pass2_gate_explains_undefined_macro_f1(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / "candidate"
            adapter.mkdir()
            write(adapter / "adapter_config.json", {})
            pass1 = write(root / "pass1.json", detection_metrics(1.6))
            pass2 = write(root / "pass2.json", detection_metrics(0.36))
            cwe = write(root / "cwe.json", {
                "oracle_detection": {
                    "coverage": 1.0,
                    "macro_f1": None,
                    "eligible_classes": [],
                },
                "majority_baseline": {"macro_f1": None},
            })
            with self.assertRaisesRegex(RuntimeError, "min_support"):
                freeze_pass2(adapter, root / "frozen", pass1, pass2, cwe)

    def test_pass3_requires_repair_rows_and_detection_retention(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / "candidate"
            adapter.mkdir()
            write(adapter / "adapter_config.json", {})
            pass2 = write(root / "pass2.json", detection_metrics(5.0))
            pass3 = write(root / "pass3.json", detection_metrics(4.5))
            repair = write(root / "repair.json", {
                "rows": 10,
                "pipeline_ready_rate": 0.8,
                "generation_coverage": 0.8,
                "generated": 8,
                "syntax_valid": 1.0,
                "changed_from_input_rate": 0.8,
                "corpus_codebleu": 0.7,
                "identity_baseline_codebleu": 0.4,
            })
            result = freeze_pass3(adapter, root / "frozen", pass2, pass3, repair)
            self.assertTrue(all(result["checks"].values()))


if __name__ == "__main__":
    unittest.main()
