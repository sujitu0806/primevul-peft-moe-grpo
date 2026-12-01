import json
import tempfile
import unittest
from pathlib import Path

from lora.compare import build_comparison


class CompareTests(unittest.TestCase):
    def test_baseline_only_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            comparison = build_comparison(
                runs_dir=root / "runs",
                unixcoder_metrics=Path("unixcoder/midpoint_baseline.json"),
                qwen_metrics=Path("qwen/metrics.json"),
            )
            self.assertGreaterEqual(len(comparison["rows"]), 4)
            self.assertEqual(comparison["rows"][0]["model"], "UniXcoder-base fine-tune")


if __name__ == "__main__":
    unittest.main()
