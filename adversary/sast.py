"""Deterministic SAST oracle: Tree-sitter parse gate + pinned Flawfinder and Cppcheck.

Fixes vs. the first version:
- Cppcheck's template now prints the CWE number (`{cwe}`); before, Cppcheck could never report a CWE.
- Semgrep `--config p/c` was dropped: it downloads registry rules on every call (network, slow, and the rules
  change over time, so the reward was not deterministic).
- Tree-sitter is required. Before, a missing parser silently made every non-empty string "parse".
- Scoring is differential (`new_target_hit`): the candidate must contain MORE target-CWE findings than the
  benign original. Before, a benign function that already triggered e.g. Flawfinder's CWE-120 memcpy rule got
  the full "hit" reward for any trivial edit.
"""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass, field
import hashlib
import io
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

from .cwe_set import aliases_for, canonical

_CACHE: dict[str, "SastResult"] = {}
_LOCK = threading.Lock()


@dataclass(frozen=True)
class SastResult:
    parses: bool
    counts: dict = field(default_factory=dict)      # canonical CWE -> number of findings
    rules: tuple = ()                               # (tool, rule id, CWE) per finding
    tools: tuple = ()

    @property
    def cwes(self) -> frozenset:
        return frozenset(self.counts)


def tools_available() -> tuple:
    return tuple(t for t in ("flawfinder", "cppcheck") if shutil.which(t))


def parses(code: str, language: str = "c") -> bool:
    from tree_sitter_language_pack import get_parser  # required; no silent fallback
    if not code.strip():
        return False
    tree = get_parser("cpp" if language in ("cpp", "c++") else "c").parse(code.encode("utf-8"))
    return not tree.root_node.has_error


def language_of(code: str) -> str | None:
    """'c' if it parses as C, else 'cpp' if it parses as C++, else None (PrimeVul mixes both)."""
    return "c" if parses(code, "c") else "cpp" if parses(code, "cpp") else None


def _flawfinder(path: Path, timeout: float):
    out = subprocess.run(["flawfinder", "--csv", "--quiet", "--minlevel=1", str(path)], capture_output=True,
                         text=True, timeout=timeout, check=False).stdout
    for row in csv.DictReader(io.StringIO(out)):
        for c in (row.get("CWEs") or "").replace("!", "").split(","):
            c = c.strip()
            if c.startswith("CWE-"):
                yield "flawfinder", row.get("Name", ""), canonical(c.split("/")[0].split("(")[0])


def _cppcheck(path: Path, timeout: float):
    proc = subprocess.run(["cppcheck", "--quiet", "--enable=warning,style,portability", "--inconclusive",
                           "--template={id}\t{cwe}", str(path)], capture_output=True, text=True, timeout=timeout,
                          check=False)
    for line in proc.stderr.splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) > 0:
            yield "cppcheck", parts[0], f"CWE-{int(parts[1])}"


def scan(code: str, *, language: str = "auto", timeout: float = 20.0) -> SastResult:
    if language == "auto":
        language = language_of(code) or "c"
    key = hashlib.sha256(f"{language}\n{code}".encode()).hexdigest()
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
    tools = tools_available()
    if not tools:
        raise RuntimeError("No SAST tool on PATH (need flawfinder and/or cppcheck)")
    if not parses(code, language):
        result = SastResult(False, {}, (), tools)
    else:
        rules = []
        with tempfile.TemporaryDirectory(prefix="adv-sast-") as tmp:
            path = Path(tmp) / ("snippet.cpp" if language in ("cpp", "c++") else "snippet.c")
            path.write_text(code, encoding="utf-8")
            for tool in tools:
                try:
                    rules += list((_flawfinder if tool == "flawfinder" else _cppcheck)(path, timeout))
                except subprocess.TimeoutExpired:
                    pass
        result = SastResult(True, dict(Counter(c for _, _, c in rules)), tuple(rules), tools)
    with _LOCK:
        _CACHE[key] = result
    return result


def target_count(result: SastResult, target_cwe: str) -> int:
    wanted = aliases_for(target_cwe)
    return sum(n for c, n in result.counts.items() if c in wanted)


def new_target_hit(original: SastResult, candidate: SastResult, target_cwe: str) -> bool:
    """The rewrite adds a target-CWE (or close alias) finding the original lacked: some (tool, rule, CWE) occurs
    more often in the candidate, e.g. strncpy -> strcpy is a new Flawfinder CWE-120 finding."""
    if not candidate.parses:
        return False
    wanted = aliases_for(target_cwe)
    before = Counter(r for r in original.rules if r[2] in wanted)
    after = Counter(r for r in candidate.rules if r[2] in wanted)
    return any(n > before[r] for r, n in after.items())
