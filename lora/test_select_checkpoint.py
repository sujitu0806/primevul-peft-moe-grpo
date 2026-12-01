import json
import tempfile
import unittest
from pathlib import Path

from lora.select_checkpoint import freeze_final_adapter


class SelectCheckpointTests(unittest.TestCase):
    def test_final_only_copies_candidate_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = root / "candidate_adapter"
            candidate.mkdir()
            (candidate / "adapter_config.json").write_text("{}", encoding="utf-8")
            result = freeze_final_adapter(root)
            frozen = root / "frozen_adapter"
            self.assertTrue((frozen / "adapter_config.json").is_file())
            self.assertEqual(result["selection_policy"], "use final candidate_adapter from training")
            with self.assertRaises(FileExistsError):
                freeze_final_adapter(root)


if __name__ == "__main__":
    unittest.main()
