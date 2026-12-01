import ast
import json
from pathlib import Path
import unittest


class ColabNotebookTests(unittest.TestCase):
    def test_progressive_notebook_code_cells_parse(self):
        notebook_path = Path(__file__).resolve().parents[1] / "primevul_qwen_lora_colab.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(notebook["cells"]), 14)
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                try:
                    ast.parse(source)
                except SyntaxError as exc:
                    self.fail(f"Notebook cell {index} has invalid Python: {exc}")

    def test_notebook_never_selects_on_test(self):
        notebook_path = Path(__file__).resolve().parents[1] / "primevul_qwen_lora_colab.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        select_cells = [
            "".join(cell["source"])
            for cell in notebook["cells"]
            if "lora.select_checkpoint" in "".join(cell["source"])
        ]
        self.assertEqual(len(select_cells), 1)
        selection_block = select_cells[0].split("PASS1_ADAPTER", 1)[0]
        self.assertNotIn("--test", selection_block)

    def test_test_shards_are_opened_only_after_all_passes_freeze(self):
        notebook_path = Path(__file__).resolve().parents[1] / "primevul_qwen_lora_colab.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        code_cells = [
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        ]
        freeze_cells = [
            index
            for index, source in enumerate(code_cells)
            if 'lora.freeze", "pass3' in source
        ]
        test_cells = [
            index
            for index, source in enumerate(code_cells)
            if "pass1_test.jsonl" in source
            or "pass2_test.jsonl" in source
            or "pass3_test.jsonl" in source
        ]
        self.assertEqual(len(freeze_cells), 1)
        self.assertEqual(test_cells, freeze_cells)
        self.assertTrue(
            any("lora.compare" in source for source in code_cells[freeze_cells[0] + 1 :])
        )


if __name__ == "__main__":
    unittest.main()
