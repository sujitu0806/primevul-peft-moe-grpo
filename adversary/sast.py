"""SAST oracles: Tree-sitter parse gate + Flawfinder / Cppcheck / Semgrep."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Iterable

from .cwe_set import canonical, target_hit

_CWE_RE = re.compile(r"(?i)\bCWE[\s_:-]*(\d+)\b")
_CACHE: dict[str, "SastResult"] = {}


@dataclass(frozen=True)
class SastResult:
    parses: bool
    cwes: frozenset[str] = field(default_factory=frozenset)
    raw: dict[str, str] = field(default_factory=dict)
    tools_available: tuple[str, ...] = ()


def _code_key(code: str, language: str) -> str:
    return hashlib.sha256(f"{language}\n{code}".encode()).hexdigest()


def parses_with_treesitter(code: str, language: str = "c") -> bool:
    """Return True when Tree-sitter can parse without error nodes."""
    try:
        from tree_sitter_language_pack import get_parser
    except ImportError:
        # Fallback: accept non-empty code if the optional parser is missing.
        return bool(code.strip())
    lang = "c" if language.lower() in {"c", "h"} else "cpp"
    try:
        tree = get_parser(lang).parse(code.encode("utf-8"))
    except Exception:
        return False
    return not tree.root_node.has_error


def _extract_cwes(text: str) -> set[str]:
    return {f"CWE-{int(num)}" for num in _CWE_RE.findall(text)}


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _which(name: str) -> str | None:
    from shutil import which
    return which(name)


def scan_file(path: Path, *, language: str = "c", timeout: float = 10.0) -> SastResult:
    code = path.read_text(encoding="utf-8", errors="replace")
    key = _code_key(code, language)
    if key in _CACHE:
        return _CACHE[key]

    parses = parses_with_treesitter(code, language=language)
    found: set[str] = set()
    raw: dict[str, str] = {}
    available: list[str] = []

    if not parses:
        result = SastResult(False, frozenset(), {"treesitter": "parse_error"}, tuple(available))
        _CACHE[key] = result
        return result

    tools = []
    if _which("flawfinder"):
        tools.append(("flawfinder", ["flawfinder", "--quiet", "--dataonly", str(path)]))
    if _which("cppcheck"):
        tools.append(("cppcheck", ["cppcheck", "--enable=warning,style,performance,portability",
                                   "--template={id}:{message}", str(path)]))
    if _which("semgrep"):
        # Use p/c and p/default if present; still works with --config auto offline failures.
        tools.append(("semgrep", ["semgrep", "--quiet", "--json", "--config", "p/c", str(path)]))

    for name, cmd in tools:
        available.append(name)
        try:
            proc = _run(cmd, timeout=timeout)
            text = (proc.stdout or "") + "\n" + (proc.stderr or "")
            raw[name] = text[-8000:]
            found |= _extract_cwes(text)
            if name == "semgrep" and proc.stdout:
                # Also pull CWE metadata fields if JSON is present.
                import json
                try:
                    payload = json.loads(proc.stdout)
                except json.JSONDecodeError:
                    payload = None
                if isinstance(payload, dict):
                    for item in payload.get("results", []):
                        extra = item.get("extra", {})
                        meta = extra.get("metadata", {}) if isinstance(extra, dict) else {}
                        for key_name in ("cwe", "cwe_id", "CWE"):
                            value = meta.get(key_name)
                            if isinstance(value, str):
                                found |= _extract_cwes(value)
                            elif isinstance(value, list):
                                for entry in value:
                                    found |= _extract_cwes(str(entry))
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
            raw[name] = f"error: {exc}"

    # Normalize to allowlisted canonical forms when possible.
    normalized = set()
    for item in found:
        try:
            normalized.add(canonical(item))
        except ValueError:
            continue
    result = SastResult(True, frozenset(normalized), raw, tuple(available))
    _CACHE[key] = result
    return result


def scan_code(code: str, *, language: str = "c", timeout: float = 10.0) -> SastResult:
    suffix = ".c" if language.lower() in {"c", "h"} else ".cpp"
    with tempfile.TemporaryDirectory(prefix="adv-sast-") as tmp:
        path = Path(tmp) / f"snippet{suffix}"
        path.write_text(code, encoding="utf-8")
        return scan_file(path, language=language, timeout=timeout)


def hits_target(code: str, target_cwe: str, *, language: str = "c") -> tuple[bool, SastResult]:
    result = scan_code(code, language=language)
    return target_hit(target_cwe, result.cwes), result
