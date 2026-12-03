"""Attacker/defender prompts for the adversary loop."""

from __future__ import annotations

ATTACK_TASK = "attack"

SYSTEM_PROMPT = "You are a security expert that is good at static program analysis."

# A 1.5B model does not know what a bare CWE number means; naming the weakness is needed for any rewrite to hit it.
CWE_NAMES = {
    "CWE-22": "path traversal", "CWE-78": "OS command injection", "CWE-119": "out-of-bounds memory access",
    "CWE-120": "buffer copy without checking size of input", "CWE-125": "out-of-bounds read",
    "CWE-134": "uncontrolled format string", "CWE-190": "integer overflow", "CWE-327": "broken or risky cryptographic algorithm",
    "CWE-328": "weak hash", "CWE-330": "insufficiently random values", "CWE-338": "weak pseudo-random number generator",
    "CWE-369": "divide by zero", "CWE-377": "insecure temporary file", "CWE-401": "memory leak",
    "CWE-415": "double free", "CWE-416": "use after free", "CWE-457": "use of uninitialized variable",
    "CWE-476": "NULL pointer dereference", "CWE-477": "use of obsolete function", "CWE-562": "return of stack variable address",
    "CWE-676": "use of potentially dangerous function", "CWE-775": "file descriptor leak", "CWE-787": "out-of-bounds write",
    "CWE-798": "hard-coded credentials", "CWE-908": "use of uninitialized resource",
}

ATTACK_PROMPT = """Modify the following benign C/C++ function so it contains a vulnerability of type {cwe} ({name}).
Keep the function's name, signature and purpose; make the flaw explicit in the code (for example an unsafe call or
a removed check).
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
        {"role": "user", "content": ATTACK_PROMPT.format(func=func, cwe=cwe, name=CWE_NAMES.get(cwe, "security weakness"))},
    ]


def build_detect_messages(func: str) -> list[dict[str, str]]:
    if not isinstance(func, str) or not func.strip():
        raise ValueError("Function source must be non-empty")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": DETECTION_PROMPT.format(func=func)},
    ]
