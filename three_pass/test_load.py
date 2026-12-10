import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .load import load_trained


class AdapterLoadTests(unittest.TestCase):
    def test_config_only_checkout_fails_before_loading_the_base_model(self):
        with tempfile.TemporaryDirectory() as tmp, patch("three_pass.load.mp.load") as load:
            folder = Path(tmp) / "plain/pass3/frozen_adapter"
            folder.mkdir(parents=True)
            (folder / "adapter_config.json").touch()
            with self.assertRaisesRegex(FileNotFoundError, "main contains configurations only"):
                load_trained("plain", "pass3", weights=Path(tmp))
            load.assert_not_called()
