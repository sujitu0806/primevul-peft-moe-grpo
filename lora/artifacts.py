"""Reproducible artifact writers used by training and evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Sequence


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_fingerprint(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256_text(canonical)


def _commit_text(path: Path, write, *, newline: str | None = None) -> None:
    """Write text atomically, and fall back when the filesystem rejects fsync or rename.

    Colab's Google Drive mount returns ENOTSUP for fsync and some renames. The
    pilot's first action is one of these writes, so a Drive-backed run dies
    before training starts.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline=newline,
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            write(handle)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(temporary_path, path)
    except OSError:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        with path.open("w", encoding="utf-8", newline=newline) as handle:
            write(handle)
            handle.flush()


def write_json(path: Path, value: Any) -> None:
    """Atomically write stable, strict JSON."""
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _commit_text(path, lambda handle: handle.write(payload))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    materialized = list(rows)
    count = 0

    def write(handle) -> None:
        nonlocal count
        count = 0
        for row in materialized:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1

    _commit_text(path, write)
    return count


def write_csv(
    path: Path,
    rows: Iterable[dict[str, Any]],
    fieldnames: Sequence[str],
) -> int:
    materialized = list(rows)
    count = 0

    def write(handle) -> None:
        nonlocal count
        count = 0
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in materialized:
            unexpected = set(row) - set(fieldnames)
            if unexpected:
                raise ValueError(f"CSV row contains unexpected fields: {sorted(unexpected)}")
            writer.writerow(row)
            count += 1

    _commit_text(path, write, newline="")
    return count
