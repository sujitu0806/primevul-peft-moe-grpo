"""Verifiable CWE allowlist and tool alias map for attacker-defender GRPO."""

from __future__ import annotations

import random
from typing import Iterable

# C/C++-relevant CWEs that Flawfinder / Cppcheck / Semgrep catch fairly consistently,
# merged from the project shortlist and the static-tool survey.
ALLOWLIST: tuple[str, ...] = (
    "CWE-22",
    "CWE-78",
    "CWE-119",
    "CWE-120",
    "CWE-125",
    "CWE-134",
    "CWE-190",
    "CWE-327",
    "CWE-328",
    "CWE-330",
    "CWE-338",
    "CWE-369",
    "CWE-377",
    "CWE-401",
    "CWE-415",
    "CWE-416",
    "CWE-457",
    "CWE-476",
    "CWE-477",
    "CWE-562",
    "CWE-676",
    "CWE-775",
    "CWE-787",
    "CWE-798",
    "CWE-908",
)

# Tool-reported ids/aliases that count as a hit for each allowlisted target.
# Keep this conservative: only map closely related bounds/lifetime tags.
CWE_TOOL_ALIASES: dict[str, frozenset[str]] = {
    "CWE-119": frozenset({"CWE-119", "CWE-120", "CWE-125", "CWE-787", "CWE-788"}),
    "CWE-120": frozenset({"CWE-120", "CWE-119", "CWE-785"}),
    "CWE-125": frozenset({"CWE-125", "CWE-119", "CWE-126"}),
    "CWE-787": frozenset({"CWE-787", "CWE-119", "CWE-788"}),
    "CWE-415": frozenset({"CWE-415", "CWE-416"}),
    "CWE-416": frozenset({"CWE-416", "CWE-415"}),
    "CWE-327": frozenset({"CWE-327", "CWE-328"}),
    "CWE-328": frozenset({"CWE-328", "CWE-327"}),
    "CWE-330": frozenset({"CWE-330", "CWE-338"}),
    "CWE-338": frozenset({"CWE-338", "CWE-330"}),
}

_ALLOW_SET = frozenset(ALLOWLIST)


def canonical(cwe: str) -> str:
    text = cwe.strip().upper().replace("_", "-")
    if text.startswith("CWE") and not text.startswith("CWE-"):
        digits = "".join(ch for ch in text if ch.isdigit())
        text = f"CWE-{int(digits)}" if digits else text
    if text not in _ALLOW_SET and not text.startswith("CWE-"):
        raise ValueError(f"Not a CWE id: {cwe!r}")
    return text


def is_allowlisted(cwe: str) -> bool:
    try:
        return canonical(cwe) in _ALLOW_SET
    except ValueError:
        return False


def aliases_for(target_cwe: str) -> frozenset[str]:
    target = canonical(target_cwe)
    if target not in _ALLOW_SET:
        raise ValueError(f"{target} is not in the verifiable allowlist")
    return CWE_TOOL_ALIASES.get(target, frozenset({target})) | {target}


def target_hit(target_cwe: str, found: Iterable[str]) -> bool:
    wanted = aliases_for(target_cwe)
    for item in found:
        try:
            if canonical(item) in wanted:
                return True
        except ValueError:
            continue
    return False


def sample_cwe(rng: random.Random | None = None) -> str:
    rng = rng or random.Random()
    return rng.choice(ALLOWLIST)
