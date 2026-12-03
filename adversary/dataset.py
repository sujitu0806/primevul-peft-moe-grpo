"""PrimeVul training slices for attacker-defender GRPO (training split only)."""
from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

from three_pass.contracts import single_cwe


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _unique(rows):
    seen, out = set(), []
    for r in rows:
        if r["func"].strip() and r["func"] not in seen:
            seen.add(r["func"])
            out.append(r)
    return out


def load_benign(prepared: Path, *, limit: int | None = None, seed: int = 123456) -> list[dict[str, Any]]:
    """Unique benign train functions (defender negatives)."""
    rows = _unique([r for r in read_jsonl(Path(prepared) / "pass1_train.jsonl") if r["label"] == 0 and r["split"] == "train"])
    rng = random.Random(seed)
    rng.shuffle(rows)
    return [{"idx": r["idx"], "func": r["func"], "label": 0} for r in rows[:limit]]


def attack_inputs(benign: list[dict[str, Any]], tokenizer: Any, *, max_tokens: int, limit: int) -> list[dict[str, Any]]:
    """Benign functions the attacker can rewrite in full: parse as C/C++ and short enough for max_new_tokens.

    Fix: the first version fed arbitrary-length functions with a 512-token output cap, so long rewrites were
    truncated, failed to parse, and the attacker was punished for the input length rather than the attack.
    """
    from .sast import language_of
    out = []
    for r in benign:
        if len(tokenizer(r["func"], add_special_tokens=False)["input_ids"]) <= max_tokens and language_of(r["func"]):
            out.append(r)
            if len(out) >= limit:
                break
    if not out:
        raise ValueError("No attackable benign functions")
    return out


def load_vulnerables(prepared: Path, cwes, *, limit: int = 2000, seed: int = 123456) -> list[dict[str, Any]]:
    """Unique vulnerable train functions with exactly one CWE in `cwes` (the real positives)."""
    rows = [r for r in read_jsonl(Path(prepared) / "pass1_train.jsonl") if r["label"] == 1 and r["split"] == "train"]
    rows = _unique([r for r in rows if single_cwe(r.get("cwes")) in set(cwes)])
    if not rows:
        raise ValueError("No single-CWE vulnerable training rows in the target set")
    rng = random.Random(seed + 1)
    rng.shuffle(rows)
    return [{"idx": r["idx"], "func": r["func"], "label": 1, "cwe": single_cwe(r["cwes"])} for r in rows[:limit]]


def mix_defender_batch(*, benign, vulnerables, attacker_rows, batch_size: int, rng: random.Random):
    """40% PrimeVul benign / 30% PrimeVul vulnerable / 30% SAST-verified attacker fakes (label 1).

    Fix: the control arm (and an empty attacker buffer) fills the attacker slot with real vulnerable functions,
    so both arms see the same 40/60 label balance; before, the fill was 50/50 and shifted the balance.
    """
    n_benign = max(1, round(batch_size * .4))
    n_vuln = max(1, round(batch_size * .3))
    n_attack = batch_size - n_benign - n_vuln
    batch = [{**rng.choice(benign), "source": "primevul_benign", "label": 0} for _ in range(n_benign)]
    batch += [{**rng.choice(vulnerables), "source": "primevul_vuln", "label": 1} for _ in range(n_vuln)]
    if attacker_rows:
        batch += [{**rng.choice(attacker_rows), "source": "attacker", "label": 1} for _ in range(n_attack)]
    else:
        batch += [{**rng.choice(vulnerables), "source": "primevul_vuln_fill", "label": 1} for _ in range(n_attack)]
    rng.shuffle(batch)
    return batch
