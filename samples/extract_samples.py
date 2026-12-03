"""Pull a few short PrimeVul functions for a write-up.

The original release ships two views of each split. ``primevul_valid.jsonl``
is the full validation set. ``primevul_valid_paired.jsonl`` keeps only
vulnerable/fixed pairs. These samples come from validation, not the held-out
test split.

The four single functions are rows that do not appear in the paired file.
The pair is one adjacent vulnerable-then-fixed record from that file.
"""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "primevul_original"
OUT_DIR = Path(__file__).resolve().parent

MIRROR = "https://raw.githubusercontent.com/timothee-chauvin/PrimeVul-assets-on-github/main"
SOURCE_FILES = {
    "primevul_valid_0.jsonl": f"{MIRROR}/primevul_valid_0.jsonl",
    "primevul_valid_1.jsonl": f"{MIRROR}/primevul_valid_1.jsonl",
    "primevul_valid_paired.jsonl": f"{MIRROR}/primevul_valid_paired_0.jsonl",
}

# Short validation functions that are not in the paired file.
UNFILTERED = (
    {
        "idx": 197460,
        "target": 1,
        "project": "tensorflow",
        "filename": "01_tensorflow_tflite_int_array_create.c",
    },
    {
        "idx": 224792,
        "target": 0,
        "project": "linux",
        "filename": "02_linux_pipe_destruct.c",
    },
    {
        "idx": 214338,
        "target": 1,
        "project": "redis",
        "filename": "03_redis_zmalloc_size.c",
    },
    {
        "idx": 224924,
        "target": 0,
        "project": "contiki-ng",
        "filename": "04_contiki_snmp_ber_decode_type.c",
    },
)

# Vulnerable row, then its fixed neighbor, from primevul_valid_paired.jsonl.
PAIR = (
    {"idx": 217239, "target": 1, "project": "serenity", "filename": "vulnerable.c"},
    {"idx": 519174, "target": 0, "project": "serenity", "filename": "benign.c"},
)


def download_sources() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCE_FILES.items():
        path = DATA_DIR / name
        if path.exists() and path.stat().st_size > 0:
            continue
        print(f"downloading {name}")
        urllib.request.urlretrieve(url, path)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def label_name(target: int) -> str:
    return "vulnerable" if target == 1 else "benign"


def cwe_text(value) -> str | None:
    if value in (None, "", "None", "none", []):
        return None
    if isinstance(value, list):
        parts = [str(item) for item in value if item not in (None, "", "None", "none")]
        return ", ".join(parts) or None
    return str(value)


def caption(row: dict) -> str:
    bits = [label_name(int(row["target"]))]
    if int(row["target"]) == 1:
        cwe = cwe_text(row.get("cwe"))
        if cwe:
            bits.append(cwe)
    bits.append(str(row.get("project")))
    bits.append(f"idx {row['idx']}")
    return " · ".join(bits)


def public_record(row: dict) -> dict:
    return {
        "idx": row["idx"],
        "target": int(row["target"]),
        "label": label_name(int(row["target"])),
        "project": row.get("project"),
        "commit_id": row.get("commit_id"),
        "cwe": row.get("cwe"),
        "hash": row.get("hash"),
        "lines": len(row["func"].splitlines()),
    }


def _index_rows(rows: list[dict], *, unique: bool) -> dict[int, dict]:
    """Index by idx. The paired file repeats one benign function across pairs."""
    by_idx: dict[int, dict] = {}
    duplicated: set[int] = set()
    for row in rows:
        idx = int(row["idx"])
        if idx in by_idx:
            duplicated.add(idx)
        by_idx[idx] = row
    if unique and duplicated:
        raise SystemExit(f"duplicate idx values: {sorted(duplicated)[:5]}")
    for idx in duplicated:
        del by_idx[idx]
    return by_idx


def take(rows_by_idx: dict[int, dict], spec: dict) -> dict:
    row = rows_by_idx.get(spec["idx"])
    if row is None:
        raise SystemExit(f"idx {spec['idx']} was not in the loaded split")
    if int(row["target"]) != spec["target"] or row.get("project") != spec["project"]:
        raise SystemExit(
            f"idx {spec['idx']} did not match {spec['project']} target {spec['target']}"
        )
    return row


def write_function(path: Path, func: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = func if func.endswith("\n") else func + "\n"
    path.write_text(text, encoding="utf-8")


def write_stack(path: Path, rows: list[dict]) -> None:
    blocks = []
    for row in rows:
        body = row["func"] if row["func"].endswith("\n") else row["func"] + "\n"
        blocks.append(f"{caption(row)}\n\n{body}")
    path.write_text("\n".join(blocks), encoding="utf-8")


def main() -> None:
    download_sources()
    valid_rows = read_jsonl(DATA_DIR / "primevul_valid_0.jsonl")
    valid_rows.extend(read_jsonl(DATA_DIR / "primevul_valid_1.jsonl"))
    paired_rows = read_jsonl(DATA_DIR / "primevul_valid_paired.jsonl")
    if len(valid_rows) != 25_430:
        raise SystemExit(f"expected 25430 validation rows, found {len(valid_rows)}")
    if len(paired_rows) != 1_124:
        raise SystemExit(f"expected 1124 paired validation rows, found {len(paired_rows)}")

    valid_by_idx = _index_rows(valid_rows, unique=True)
    paired_by_idx = _index_rows(paired_rows, unique=False)

    unfiltered_dir = OUT_DIR / "unfiltered"
    pair_dir = OUT_DIR / "pair"
    unfiltered_rows = []
    for spec in UNFILTERED:
        row = take(valid_by_idx, spec)
        if spec["idx"] in paired_by_idx:
            raise SystemExit(f"idx {spec['idx']} is in the paired split")
        write_function(unfiltered_dir / spec["filename"], row["func"])
        unfiltered_rows.append(row)
    write_stack(unfiltered_dir / "stack.txt", unfiltered_rows)

    pair_rows = []
    for spec in PAIR:
        row = take(paired_by_idx, spec)
        same = valid_by_idx.get(spec["idx"])
        if same is None or same["func"] != row["func"] or int(same["target"]) != int(row["target"]):
            raise SystemExit(f"paired idx {spec['idx']} does not match the full validation row")
        write_function(pair_dir / spec["filename"], row["func"])
        pair_rows.append(row)
    if pair_rows[0]["commit_id"] != pair_rows[1]["commit_id"]:
        raise SystemExit("paired examples do not share a commit")
    write_stack(pair_dir / "stack.txt", pair_rows)

    manifest = {
        "dataset": "PrimeVul original release",
        "split": "validation",
        "source_mirror": MIRROR,
        "unfiltered_file": "primevul_valid.jsonl",
        "paired_file": "primevul_valid_paired.jsonl",
        "unfiltered": [
            {**public_record(row), "file": f"unfiltered/{spec['filename']}"}
            for row, spec in zip(unfiltered_rows, UNFILTERED)
        ],
        "pair": [
            {**public_record(row), "file": f"pair/{spec['filename']}"}
            for row, spec in zip(pair_rows, PAIR)
        ],
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(unfiltered_rows)} unfiltered functions and 1 pair under {OUT_DIR}")


if __name__ == "__main__":
    main()
