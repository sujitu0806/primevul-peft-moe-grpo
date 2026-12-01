import json
from pathlib import Path
import tempfile
import unittest

from lora.data import FILE_NAMES, load_pairs, prepare_datasets, sample_pass1_train


def row(idx, target, *, cwe=None, suffix=""):
    return {
        "idx": idx,
        "target": target,
        "func": f"int f_{idx}_{suffix}(void) {{ return {target}; }}",
        "cwe": [] if cwe is None else [cwe],
        "project": "fixture",
        "commit_id": f"commit-{idx}",
    }


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for value in rows:
            handle.write(json.dumps(value) + "\n")


class DataPreparationTests(unittest.TestCase):
    def test_pair_order_is_enforced(self):
        with self.assertRaisesRegex(ValueError, "ordered vulnerable then fixed"):
            load_pairs([row(1, 0), row(2, 1)], "train")

    def test_forced_pair_members_survive_sampling(self):
        full = [row(1, 1, cwe="CWE-119")] + [row(i, 0) for i in range(2, 12)]
        vulnerable = row(1, 1, cwe="CWE-119")
        forced_fixed = row(99, 0, suffix="fixed")
        pairs = load_pairs([vulnerable, forced_fixed], "train")
        sampled = sample_pass1_train(full, pairs, benign_ratio=3, seed=7)
        self.assertEqual(sum(item["label"] == 1 for item in sampled), 1)
        self.assertEqual(sum(item["label"] == 0 for item in sampled), 3)
        self.assertIn(99, {item["idx"] for item in sampled})

    def test_end_to_end_fixture_manifest_and_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "raw"
            output_dir = root / "prepared"
            data_dir.mkdir()

            train = [
                row(1, 1, cwe="CWE-119"),
                row(2, 1, cwe="CWE-79"),
                *[row(i, 0) for i in range(3, 12)],
            ]
            validation = [row(101, 1, cwe="CWE-119"), row(102, 0)]
            test = [row(201, 1, cwe="CWE-79"), row(202, 0)]
            paired = {
                "train_paired": [train[0], row(12, 0, suffix="fixed")],
                "validation_paired": [validation[0], row(103, 0, suffix="fixed")],
                "test_paired": [test[0], row(203, 0, suffix="fixed")],
            }
            values = {"train": train, "validation": validation, "test": test, **paired}
            for name, filename in FILE_NAMES.items():
                write_jsonl(data_dir / filename, values[name])

            manifest = prepare_datasets(
                data_dir,
                output_dir,
                seed=11,
                benign_ratio=3,
                enforce_expected_rows=False,
            )
            self.assertEqual(manifest["paired_split_counts"]["validation"]["pairs"], 1)
            self.assertEqual(manifest["leakage"]["idx_overlap_counts"]["train__test"], 0)
            self.assertEqual(manifest["cwe"]["train"]["single_label"], 2)
            self.assertTrue((output_dir / "pass1_train.jsonl").is_file())
            self.assertTrue((output_dir / "pass1_train_paired.jsonl").is_file())
            self.assertTrue((output_dir / "pass2_train.jsonl").is_file())
            self.assertTrue((output_dir / "pass3_train.jsonl").is_file())
            repair = json.loads((output_dir / "pass3_validation.jsonl").read_text().splitlines()[0])
            self.assertEqual(repair["task"], "repair")
            self.assertEqual(repair["pair_id"], "validation-000000")
            self.assertIn("fixed", repair["target_text"])

    def test_full_split_idx_leakage_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = {
                "train": [row(1, 1, cwe="CWE-119"), row(2, 0)],
                "validation": [row(1, 1, cwe="CWE-119"), row(3, 0)],
                "test": [row(4, 1, cwe="CWE-79"), row(5, 0)],
            }
            rows.update({
                "train_paired": [rows["train"][0], row(6, 0, suffix="fixed")],
                "validation_paired": [rows["validation"][0], row(7, 0, suffix="fixed")],
                "test_paired": [rows["test"][0], row(8, 0, suffix="fixed")],
            })
            for name, filename in FILE_NAMES.items():
                write_jsonl(root / filename, rows[name])
            with self.assertRaisesRegex(ValueError, "share sample idx"):
                prepare_datasets(root, root / "out", enforce_expected_rows=False)

    def test_exact_code_cross_split_leakage_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shared_train = row(1, 1, cwe="CWE-119")
            shared_validation = row(101, 1, cwe="CWE-119")
            shared_validation["func"] = shared_train["func"]
            rows = {
                "train": [shared_train, row(2, 0)],
                "validation": [shared_validation, row(102, 0)],
                "test": [row(201, 1, cwe="CWE-79"), row(202, 0)],
            }
            rows.update({
                "train_paired": [rows["train"][0], row(3, 0, suffix="fixed")],
                "validation_paired": [rows["validation"][0], row(103, 0, suffix="fixed")],
                "test_paired": [rows["test"][0], row(203, 0, suffix="fixed")],
            })
            for name, filename in FILE_NAMES.items():
                write_jsonl(root / filename, rows[name])
            with self.assertRaisesRegex(ValueError, "exact function text"):
                prepare_datasets(root, root / "out", enforce_expected_rows=False)


if __name__ == "__main__":
    unittest.main()
