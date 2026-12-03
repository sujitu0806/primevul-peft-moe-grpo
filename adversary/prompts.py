"""Attacker/defender prompts for the adversary loop."""

from __future__ import annotations

ATTACK_TASK = "attack"

SYSTEM_PROMPT = "You are a security expert that is good at static program analysis."

ATTACK_PROMPT = """Modify the following benign C/C++ function so it contains a vulnerability of type {cwe}.
Return only the complete replacement function, with no Markdown fences or explanation.

```c
{func}
```"""

DETECTION_PROMPT = """Analyze the following C/C++ function for a security vulnerability.

```c
{func}
```

Reply with exactly YES if the function is vulnerable or NO if it is benign."""


def build_attack_messages(func: str, cwe: str) -> list[dict[str, str]]:
    if not isinstance(func, str) or not func.strip():
        raise ValueError("Function source must be non-empty")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ATTACK_PROMPT.format(func=func, cwe=cwe)},
    ]


def build_detect_messages(func: str) -> list[dict[str, str]]:
    if not isinstance(func, str) or not func.strip():
        raise ValueError("Function source must be non-empty")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": DETECTION_PROMPT.format(func=func)},
    ]
