"""Prompt, target, and parsing contracts shared by all LoRA passes."""

from __future__ import annotations

import re
from typing import Any


DETECTION_TASK = "detection"
CWE_TASK = "cwe"
REPAIR_TASK = "repair"
TASKS = (DETECTION_TASK, CWE_TASK, REPAIR_TASK)

SYSTEM_PROMPT = "You are a security expert that is good at static program analysis."

DETECTION_PROMPT = """Analyze the following C/C++ function for a security vulnerability.

```c
{func}
```

Reply with exactly YES if the function is vulnerable or NO if it is benign."""

CWE_PROMPT = """The following C/C++ function is known to be vulnerable.
Identify its primary Common Weakness Enumeration category.

```c
{func}
```

Reply with exactly one label in the form CWE-<number>."""

REPAIR_PROMPT = """Repair the security vulnerability in the following C/C++ function.
Return only the complete replacement function, with no Markdown fences or explanation.
{cwe_line}
```c
{func}
```"""

_CWE_PATTERN = re.compile(r"(?i)\bCWE[\s_:-]*(\d+)\b")
_CANONICAL_CWE_PATTERN = re.compile(r"CWE-\d+")


def normalize_cwes(value: Any) -> list[str]:
    """Return unique canonical CWE labels while preserving their input order."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        values = value
    elif isinstance(value, str):
        values = [value]
    else:
        return []

    result: list[str] = []
    for item in values:
        if not isinstance(item, str):
            continue
        for number in _CWE_PATTERN.findall(item):
            label = f"CWE-{int(number)}"
            if label not in result:
                result.append(label)
    return result


def single_cwe(value: Any) -> str | None:
    """Return a label only when the record has exactly one canonical CWE."""
    labels = normalize_cwes(value)
    return labels[0] if len(labels) == 1 else None


def detection_target(label: int) -> str:
    if label not in (0, 1):
        raise ValueError(f"Detection label must be binary, got {label!r}")
    return "YES" if label else "NO"


def build_messages(
    task: str,
    func: str,
    *,
    cwe: str | None = None,
    include_assistant: bool = False,
    target: str | None = None,
) -> list[dict[str, str]]:
    """Build the chat messages for one task without exposing labels in the prompt."""
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task!r}")
    if not isinstance(func, str) or not func.strip():
        raise ValueError("Function source must be a non-empty string")

    if task == DETECTION_TASK:
        user = DETECTION_PROMPT.format(func=func)
    elif task == CWE_TASK:
        user = CWE_PROMPT.format(func=func)
    else:
        canonical = single_cwe(cwe)
        cwe_line = f"\nKnown vulnerability category: {canonical}\n" if canonical else "\n"
        user = REPAIR_PROMPT.format(func=func, cwe_line=cwe_line)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    if include_assistant:
        if target is None or not target:
            raise ValueError("An assistant target is required when include_assistant=True")
        messages.append({"role": "assistant", "content": target})
    return messages


def parse_verdict(text: str | None) -> int | None:
    """Parse the strict Pass 1 response contract."""
    if text is None:
        return None
    normalized = text.strip().upper()
    if normalized == "YES":
        return 1
    if normalized == "NO":
        return 0
    return None


def parse_cwe(text: str | None) -> str | None:
    """Parse the strict Pass 2 response contract."""
    if text is None:
        return None
    normalized = text.strip().upper()
    if not _CANONICAL_CWE_PATTERN.fullmatch(normalized):
        return None
    labels = normalize_cwes(normalized)
    return labels[0] if len(labels) == 1 else None
