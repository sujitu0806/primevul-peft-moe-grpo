"""PrimeVul slices for attacker-defender GRPO."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

from three_pass.contracts import single_cwe
from .cwe_set import is_allowlisted


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected object")
            rows.append(row)
    return rows


def _func(row: dict[str, Any]) -> str:
    return row.get("func") or row.get("code") or ""


def load_benign(prepared_dir: Path, *, limit: int = 1000, seed: int = 123456) -> list[dict[str, Any]]:
    """Sample unique train benign functions for attacker inputs / defender mix."""
    path = Path(prepared_dir) / "pass1_train.jsonl"
    if not path.is_file():
        # Fall back to raw-style detection rows if prepared with different naming.
        candidates = list(Path(prepared_dir).glob("*train*.jsonl"))
        if not candidates:
            raise FileNotFoundError(f"No train jsonl under {prepared_dir}")
        path = candidates[0]
    benign = []
    seen = set()
    for row in read_jsonl(path):
        label = row.get("label", row.get("target"))
        if label not in (0, "0"):
            continue
        func = _func(row)
        if not func.strip():
            continue
        key = hash(func)
        if key in seen:
            continue
        seen.add(key)
        benign.append({
            "idx": row.get("idx"),
            "func": func,
            "label": 0,
            "split": row.get("split", "train"),
        })
    if not benign:
        raise ValueError(f"No benign rows found in {path}")
    rng = random.Random(seed)
    if limit < len(benign):
        benign = rng.sample(benign, limit)
    else:
        rng.shuffle(benign)
    return benign


def load_allowlisted_vulnerables(
    prepared_dir: Path, *, limit: int = 2000, seed: int = 123456
) -> list[dict[str, Any]]:
    """Train vulnerables with exactly one allowlisted CWE."""
    prepared = Path(prepared_dir)
    # Prefer CWE shard, else full detection train with cwe metadata.
    cwe_path = prepared / "pass2_train.jsonl"
    rows = read_jsonl(cwe_path) if cwe_path.is_file() else read_jsonl(prepared / "pass1_train.jsonl")
    out = []
    seen = set()
    for row in rows:
        if row.get("task") not in (None, "cwe", "detection"):
            continue
        label = row.get("label", row.get("target", 1))
        if row.get("task") == "detection" and label not in (1, "1"):
            continue
        cwe = single_cwe(row.get("cwe") or row.get("target_text"))
        if cwe is None or not is_allowlisted(cwe):
            continue
        func = _func(row)
        if not func.strip():
            continue
        key = hash(func)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "idx": row.get("idx"),
            "func": func,
            "label": 1,
            "cwe": cwe,
            "split": row.get("split", "train"),
        })
    if not out:
        raise ValueError(f"No allowlisted single-CWE vulnerables under {prepared_dir}")
    rng = random.Random(seed + 1)
    if limit < len(out):
        out = rng.sample(out, limit)
    else:
        rng.shuffle(out)
    return out


def mix_defender_batch(
    *,
    benign: list[dict[str, Any]],
    vulnerables: list[dict[str, Any]],
    attacker_rows: list[dict[str, Any]],
    batch_size: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """40% benign / 30% PrimeVul vuln / 30% attacker generations."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    n_benign = max(1, round(batch_size * 0.40))
    n_vuln = max(1, round(batch_size * 0.30))
    n_attack = max(0, batch_size - n_benign - n_vuln)
    batch: list[dict[str, Any]] = []
    for _ in range(n_benign):
        row = dict(rng.choice(benign))
        row["source"] = "primevul_benign"
        row["label"] = 0
        batch.append(row)
    for _ in range(n_vuln):
        row = dict(rng.choice(vulnerables))
        row["source"] = "primevul_vuln"
        row["label"] = 1
        batch.append(row)
    if attacker_rows:
        for _ in range(n_attack):
            row = dict(rng.choice(attacker_rows))
            row["source"] = "attacker"
            batch.append(row)
    else:
        # If attacker buffer is empty (first defender phase), fill from PrimeVul.
        for _ in range(n_attack):
            if rng.random() < 0.5:
                row = dict(rng.choice(benign))
                row.update({"source": "primevul_benign_fill", "label": 0})
            else:
                row = dict(rng.choice(vulnerables))
                row.update({"source": "primevul_vuln_fill", "label": 1})
            batch.append(row)
    rng.shuffle(batch)
    return batch[:batch_size]
