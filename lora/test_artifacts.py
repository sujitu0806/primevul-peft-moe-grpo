import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from lora.artifacts import write_csv, write_json, write_jsonl


class ArtifactWriteTests(unittest.TestCase):
    def test_jsonl_write_survives_drive_fsync_and_rename(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pilot_32_pairs.jsonl"
            rows = [{"idx": 1, "label": 1}, {"idx": 2, "label": 0}]

            def reject_drive(fileno):
                raise OSError(95, "Operation not supported")

            with mock.patch("lora.artifacts.os.fsync", reject_drive), mock.patch(
                "lora.artifacts.os.replace", side_effect=OSError(95, "Operation not supported")
            ):
                count = write_jsonl(path, rows)

            self.assertEqual(count, 2)
            self.assertEqual(
                [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()],
                rows,
            )
            self.assertFalse(any(name.startswith("tmp") for name in os.listdir(directory)))

    def test_json_and_csv_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "metrics.json", {"passed": True, "pairs": 32})
            write_csv(
                root / "rows.csv",
                [{"idx": 1, "label": 0}],
                ("idx", "label"),
            )
            self.assertEqual(
                json.loads((root / "metrics.json").read_text(encoding="utf-8"))["pairs"],
                32,
            )
            self.assertIn("idx,label", (root / "rows.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
