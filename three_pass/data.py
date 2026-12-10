"""Prepare deterministic PrimeVul datasets for progressive LoRA training.

The original PrimeVul JSONL files are intentionally kept outside git. This
module validates those files and writes compact, task-specific JSONL shards
plus a manifest that records every sampling and leakage decision.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable, Sequence

from .contracts import (
    CWE_TASK,
    DETECTION_TASK,
    REPAIR_TASK,
    detection_target,
    normalize_cwes,
    single_cwe,
)


EXPECTED_ROWS = {
    "train": 184_427,
    "validation": 25_430,
    "test": 25_911,
    "train_paired": 8_708,
    "validation_paired": 1_124,
    "test_paired": 1_128,
}

FILE_NAMES = {
    "train": "primevul_train.jsonl",
    "validation": "primevul_valid.jsonl",
    "test": "primevul_test.jsonl",
    "train_paired": "primevul_train_paired.jsonl",
    "validation_paired": "primevul_valid_paired.jsonl",
    "test_paired": "primevul_test_paired.jsonl",
}

RETAINED_METADATA = (
    "project",
    "commit_id",
    "project_url",
    "commit_url",
    "commit_message",
    "func_hash",
    "file_name",
    "file_hash",
    "cve",
    "cve_desc",
    "nvd_url",
)


@dataclass(frozen=True)
class Pair:
    pair_id: str
    vulnerable: dict[str, Any]
    fixed: dict[str, Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_sha256(func: str) -> str:
    return hashlib.sha256(func.encode("utf-8")).hexdigest()


def locate_files(data_dir: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for key, name in FILE_NAMES.items():
        matches = list(data_dir.rglob(name))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected exactly one {name} below {data_dir}; found {len(matches)}"
            )
        result[key] = matches[0]
    return result


def _validate_raw_row(row: Any, *, source: Path, line_number: int) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ValueError(f"{source}:{line_number}: expected a JSON object")
    missing = {"idx", "target", "func"} - row.keys()
    if missing:
        raise ValueError(f"{source}:{line_number}: missing required fields {sorted(missing)}")
    if row["target"] not in (0, 1):
        raise ValueError(f"{source}:{line_number}: target must be 0 or 1")
    if not isinstance(row["func"], str) or not row["func"].strip():
        raise ValueError(f"{source}:{line_number}: func must be a non-empty string")
    return row


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            rows.append(_validate_raw_row(value, source=path, line_number=line_number))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def load_pairs(rows: Sequence[dict[str, Any]], split: str) -> list[Pair]:
    if len(rows) % 2:
        raise ValueError(f"{split} paired split has an odd number of rows")
    pairs: list[Pair] = []
    for pair_number in range(0, len(rows), 2):
        vulnerable, fixed = rows[pair_number : pair_number + 2]
        if vulnerable["target"] != 1 or fixed["target"] != 0:
            raise ValueError(
                f"{split} pair {pair_number // 2} must be ordered vulnerable then fixed"
            )
        pairs.append(Pair(f"{split}-{pair_number // 2:06d}", vulnerable, fixed))
    return pairs


def _row_key(row: dict[str, Any]) -> tuple[str, int, str]:
    return str(row["idx"]), int(row["target"]), code_sha256(row["func"])


def _metadata(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row.get(key) for key in RETAINED_METADATA if key in row}


def _base_example(
    row: dict[str, Any],
    *,
    split: str,
    task: str,
    target_text: str,
    pair_id: str | None = None,
) -> dict[str, Any]:
    return {
        "example_id": f"{task}:{split}:{row['idx']}:{code_sha256(row['func'])[:12]}",
        "task": task,
        "split": split,
        "idx": row["idx"],
        "pair_id": pair_id,
        "func": row["func"],
        "label": int(row["target"]),
        "target_text": target_text,
        "cwes": normalize_cwes(row.get("cwe")),
        "metadata": _metadata(row),
    }


def detection_example(
    row: dict[str, Any], *, split: str, pair_id: str | None = None
) -> dict[str, Any]:
    return _base_example(
        row,
        split=split,
        task=DETECTION_TASK,
        target_text=detection_target(int(row["target"])),
        pair_id=pair_id,
    )


def cwe_example(row: dict[str, Any], *, split: str) -> dict[str, Any] | None:
    cwe = single_cwe(row.get("cwe"))
    if row["target"] != 1 or cwe is None:
        return None
    return _base_example(row, split=split, task=CWE_TASK, target_text=cwe)


def repair_example(pair: Pair, *, split: str) -> dict[str, Any]:
    cwe = single_cwe(pair.vulnerable.get("cwe"))
    example = _base_example(
        pair.vulnerable,
        split=split,
        task=REPAIR_TASK,
        target_text=pair.fixed["func"],
        pair_id=pair.pair_id,
    )
    example["cwe"] = cwe
    example["fixed_idx"] = pair.fixed["idx"]
    example["fixed_code_sha256"] = code_sha256(pair.fixed["func"])
    return example


def _deduplicate(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = code_sha256(row["func"])
        existing = unique.get(key)
        if existing is not None and existing["target"] != row["target"]:
            raise ValueError("Identical function text has contradictory vulnerability labels")
        unique.setdefault(key, row)
    return list(unique.values())


def sample_pass1_train(
    full_train: Sequence[dict[str, Any]],
    train_pairs: Sequence[Pair],
    *,
    benign_ratio: int,
    seed: int,
) -> list[dict[str, Any]]:
    if benign_ratio < 1:
        raise ValueError("benign_ratio must be at least 1")

    forced = [member for pair in train_pairs for member in (pair.vulnerable, pair.fixed)]
    vulnerable = _deduplicate(
        [row for row in full_train if row["target"] == 1]
        + [row for row in forced if row["target"] == 1]
    )
    forced_benign = _deduplicate(row for row in forced if row["target"] == 0)
    target_benign_count = benign_ratio * len(vulnerable)
    if len(forced_benign) > target_benign_count:
        target_benign_count = len(forced_benign)

    selected_code = {code_sha256(row["func"]) for row in forced_benign}
    benign_pool = [
        row
        for row in _deduplicate(row for row in full_train if row["target"] == 0)
        if code_sha256(row["func"]) not in selected_code
    ]
    needed = target_benign_count - len(forced_benign)
    if needed > len(benign_pool):
        raise ValueError(
            f"Need {needed} sampled benign rows but only {len(benign_pool)} are available"
        )
    rng = random.Random(seed)
    sampled_benign = rng.sample(benign_pool, needed)
    selected_rows = _deduplicate(vulnerable + forced_benign + sampled_benign)
    selected = [
        detection_example(row, split="train")
        for row in selected_rows
    ]
    rng.shuffle(selected)
    return selected


def _balanced_replay(
    examples: Sequence[dict[str, Any]], count: int, *, seed: int
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    positives = [row for row in examples if row["task"] == DETECTION_TASK and row["label"] == 1]
    negatives = [row for row in examples if row["task"] == DETECTION_TASK and row["label"] == 0]
    rng = random.Random(seed)
    positive_count = min(len(positives), (count + 1) // 2)
    negative_count = min(len(negatives), count - positive_count)
    if positive_count + negative_count < count:
        remaining_positive = len(positives) - positive_count
        add_positive = min(remaining_positive, count - positive_count - negative_count)
        positive_count += add_positive
        negative_count = min(len(negatives), count - positive_count)
    result = rng.sample(positives, positive_count) + rng.sample(negatives, negative_count)
    rng.shuffle(result)
    return result


def _task_mix(
    primary: Sequence[dict[str, Any]],
    replay_sources: Sequence[dict[str, Any]],
    *,
    replay_fraction: float,
    seed: int,
) -> list[dict[str, Any]]:
    if not 0 <= replay_fraction < 1:
        raise ValueError("replay_fraction must be in [0, 1)")
    replay_count = round(len(primary) * replay_fraction / max(1 - replay_fraction, 1e-12))
    replay = _balanced_replay(replay_sources, replay_count, seed=seed)
    result = [*primary, *replay]
    random.Random(seed).shuffle(result)
    return result


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def _cwe_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    vulnerable = [row for row in rows if row["target"] == 1]
    normalized = [normalize_cwes(row.get("cwe")) for row in vulnerable]
    distribution = Counter(label for labels in normalized for label in labels)
    return {
        "vulnerable_rows": len(vulnerable),
        "missing": sum(not labels for labels in normalized),
        "single_label": sum(len(labels) == 1 for labels in normalized),
        "multi_label": sum(len(labels) > 1 for labels in normalized),
        "distribution": dict(sorted(distribution.items())),
    }


def _split_leakage(logical_splits: dict[str, Sequence[dict[str, Any]]]) -> dict[str, Any]:
    idx_sets = {
        split: {str(row["idx"]) for row in rows}
        for split, rows in logical_splits.items()
    }
    idx_overlaps = {}
    duplicate_code = {}
    splits = list(logical_splits)
    code_sets = {
        split: {code_sha256(row["func"]) for row in rows}
        for split, rows in logical_splits.items()
    }
    for left_index, left in enumerate(splits):
        for right in splits[left_index + 1 :]:
            key = f"{left}__{right}"
            overlap = idx_sets[left] & idx_sets[right]
            idx_overlaps[key] = len(overlap)
            duplicate_code[key] = len(code_sets[left] & code_sets[right])
    if any(idx_overlaps.values()):
        raise ValueError(f"Logical splits share sample idx values: {idx_overlaps}")
    if any(duplicate_code.values()):
        raise ValueError(f"Logical splits share exact function text: {duplicate_code}")
    return {
        "idx_overlap_counts": idx_overlaps,
        "exact_code_overlap_counts": duplicate_code,
    }


def prepare_datasets(
    data_dir: Path,
    output_dir: Path,
    *,
    seed: int = 123456,
    benign_ratio: int = 3,
    pass2_replay_fraction: float = 0.20,
    pass3_replay_fraction: float = 0.20,
    repair_cwe_dropout_fraction: float = 0.20,
    enforce_expected_rows: bool = True,
    detection_only: bool = False,
) -> dict[str, Any]:
    """Validate raw data and write the requested training/evaluation shards."""
    paths = locate_files(data_dir)
    raw = {name: read_jsonl(path) for name, path in paths.items()}
    if enforce_expected_rows:
        mismatches = {
            name: {"expected": EXPECTED_ROWS[name], "actual": len(rows)}
            for name, rows in raw.items()
            if len(rows) != EXPECTED_ROWS[name]
        }
        if mismatches:
            raise ValueError(f"PrimeVul original-release row counts do not match: {mismatches}")

    full = {split: raw[split] for split in ("train", "validation", "test")}
    pairs = {
        split: load_pairs(raw[f"{split}_paired"], split)
        for split in ("train", "validation", "test")
    }
    logical_splits = {
        split: [
            *full[split],
            *[
                member
                for pair in pairs[split]
                for member in (pair.vulnerable, pair.fixed)
            ],
        ]
        for split in ("train", "validation", "test")
    }
    leakage = _split_leakage(logical_splits)

    output_dir.mkdir(parents=True, exist_ok=True)
    pass1_train = sample_pass1_train(
        full["train"], pairs["train"], benign_ratio=benign_ratio, seed=seed
    )
    shards: dict[str, list[dict[str, Any]]] = {
        "pass1_train": pass1_train,
        "pass1_train_paired": [
            detection_example(member, split="train", pair_id=pair.pair_id)
            for pair in pairs["train"]
            for member in (pair.vulnerable, pair.fixed)
        ],
    }
    for split in ("validation", "test"):
        shards[f"pass1_{split}"] = [
            detection_example(row, split=split) for row in full[split]
        ]
        shards[f"pass1_{split}_paired"] = [
            detection_example(member, split=split, pair_id=pair.pair_id)
            for pair in pairs[split]
            for member in (pair.vulnerable, pair.fixed)
        ]

    sampling = {"pass1_benign_to_vulnerable_ratio": benign_ratio}
    if not detection_only:
        sampling.update({
            "pass2_replay_fraction": pass2_replay_fraction,
            "pass3_replay_fraction": pass3_replay_fraction,
            "repair_cwe_dropout_fraction": repair_cwe_dropout_fraction,
        })
        cwe_rows = {
            split: [
                example
                for row in full[split]
                if (example := cwe_example(row, split=split)) is not None
            ]
            for split in ("train", "validation", "test")
        }
        review_count = min(32, len(cwe_rows["train"]))
        cwe_review = random.Random(seed + 3).sample(cwe_rows["train"], review_count)
        shards["pass2_train"] = _task_mix(
            cwe_rows["train"],
            pass1_train,
            replay_fraction=pass2_replay_fraction,
            seed=seed + 1,
        )
        shards["pass2_validation"] = cwe_rows["validation"]
        shards["pass2_test"] = cwe_rows["test"]
        shards["pass2_review_32"] = cwe_review

        repairs = {
            split: [repair_example(pair, split=split) for pair in split_pairs]
            for split, split_pairs in pairs.items()
        }
        if not 0 <= repair_cwe_dropout_fraction <= 1:
            raise ValueError("repair_cwe_dropout_fraction must be in [0, 1]")
        repair_train = [dict(row) for row in repairs["train"]]
        cwe_dropout_count = round(len(repair_train) * repair_cwe_dropout_fraction)
        for index in random.Random(seed + 4).sample(range(len(repair_train)), cwe_dropout_count):
            repair_train[index]["cwe"] = None
        pass3_replay_count = round(
            len(repair_train) * pass3_replay_fraction
            / max(1 - pass3_replay_fraction, 1e-12)
        )
        detection_replay = _balanced_replay(
            pass1_train, pass3_replay_count // 2, seed=seed + 2
        )
        cwe_replay_count = min(
            len(cwe_rows["train"]), pass3_replay_count - len(detection_replay)
        )
        cwe_replay = random.Random(seed + 2).sample(cwe_rows["train"], cwe_replay_count)
        pass3_train = [*repair_train, *detection_replay, *cwe_replay]
        random.Random(seed + 2).shuffle(pass3_train)
        shards["pass3_train"] = pass3_train
        shards["pass3_validation"] = repairs["validation"]
        shards["pass3_test"] = repairs["test"]

    shard_counts = {
        name: _write_jsonl(output_dir / f"{name}.jsonl", rows)
        for name, rows in shards.items()
    }
    manifest = {
        "schema_version": 1,
        "dataset": "PrimeVul original release",
        "seed": seed,
        "sampling": sampling,
        "sources": {
            name: {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "rows": len(raw[name]),
            }
            for name, path in paths.items()
        },
        "full_split_counts": {
            split: {
                "rows": len(rows),
                "vulnerable": sum(row["target"] == 1 for row in rows),
                "benign": sum(row["target"] == 0 for row in rows),
            }
            for split, rows in full.items()
        },
        "paired_split_counts": {
            split: {"pairs": len(split_pairs), "rows": 2 * len(split_pairs)}
            for split, split_pairs in pairs.items()
        },
        "cwe": {split: _cwe_summary(rows) for split, rows in full.items()},
        "leakage": leakage,
        "prepared_shards": shard_counts,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory containing all six PrimeVul JSONL files")
    parser.add_argument("output_dir", type=Path, help="Destination for prepared JSONL shards")
    parser.add_argument("--seed", type=int, default=123456)
    parser.add_argument("--benign-ratio", type=int, default=3)
    parser.add_argument("--pass2-replay-fraction", type=float, default=0.20)
    parser.add_argument("--pass3-replay-fraction", type=float, default=0.20)
    parser.add_argument("--repair-cwe-dropout-fraction", type=float, default=0.20)
    parser.add_argument(
        "--detection-only",
        action="store_true",
        help="Write only detection shards; still audit the original data splits",
    )
    parser.add_argument(
        "--skip-expected-counts",
        action="store_true",
        help="Allow non-release-sized data; intended only for development fixtures",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    manifest = prepare_datasets(
        args.data_dir,
        args.output_dir,
        seed=args.seed,
        benign_ratio=args.benign_ratio,
        pass2_replay_fraction=args.pass2_replay_fraction,
        pass3_replay_fraction=args.pass3_replay_fraction,
        repair_cwe_dropout_fraction=args.repair_cwe_dropout_fraction,
        enforce_expected_rows=not args.skip_expected_counts,
        detection_only=args.detection_only,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
