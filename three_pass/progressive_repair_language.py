"""Predeclared C/C++ grammar policy for evaluating existing paired developer fixes.

Do not guess a language from model output, parse success, CWE, project name, or
similarity to the reference. When file evidence is missing the two scenarios
measure sensitivity to a uniform C versus C++ assignment; they are not ground
truth or mathematical bounds for every possible mixture of languages.
"""
from collections import Counter
from math import isfinite
from pathlib import PurePosixPath


POLICY = "file-extension-or-two-grammar-sensitivity-v1"
SCENARIOS = {"unknown_as_c": "c", "unknown_as_cpp": "cpp"}
LANGUAGES = ("c", "cpp", "unknown")


def source_language(row):
    filename = (row.get("metadata") or {}).get("file_name")
    if not isinstance(filename, str):
        return "unknown"
    ext = PurePosixPath(filename.strip()).suffix
    if ext == ".c":
        return "c"
    if ext == ".C" or ext.lower() in {".cpp", ".cxx", ".cc", ".c++", ".hpp", ".hh", ".hxx", ".h++"}:
        return "cpp"
    # In particular, .h is shared by C and C++.
    return "unknown"


def syntax_results(candidate, language, syntax_fn):
    if language not in LANGUAGES:
        raise ValueError("Unexpected source language")
    grammars = ("c", "cpp") if language == "unknown" else (language,)
    results = {g: syntax_fn(candidate, g) for g in grammars} if candidate else {}
    if any(type(v) is not bool for v in results.values()):
        raise ValueError("Required grammar did not produce a syntax result")
    return results


def _counts(rows):
    count = Counter(row["language"] for row in rows)
    if set(count) - set(LANGUAGES):
        raise ValueError("Unexpected source language")
    return {lang: count[lang] for lang in LANGUAGES}


def summarize(predictions, cutoff, corpus_fn):
    """Use precisely the same generated rows for the candidate and copy-input baseline."""
    rows = [r for r in predictions if r["generated"]]
    refs, cand, inputs = ([r[k] for r in rows] for k in ("reference", "candidate", "vulnerable_input"))
    n = len(rows)
    counts, generated_counts = _counts(predictions), _counts(rows)
    scenarios = {}
    for key, default in SCENARIOS.items():
        if scenarios and generated_counts["unknown"] == 0:
            # Identical assignment; no need for two extra expensive corpus passes.
            scenarios[key] = scenarios["unknown_as_c"].copy()
            continue
        assigned = [r["language"] if r["language"] != "unknown" else default for r in rows]
        valid_rows = [r for r, lang in zip(rows, assigned) if r["syntax_by_grammar"][lang]]
        k = len(valid_rows)
        flips = sum(r["detector_score"] < cutoff for r in valid_rows)
        score, identity = (corpus_fn(refs, x, assigned) if n else None for x in (cand, inputs))
        if n and not all(isinstance(v, (float, int)) and isfinite(v) and 0 <= v <= 1 for v in (score, identity)):
            raise ValueError("Invalid or missing required CodeBLEU score")
        scenarios[key] = {
            "generated": n, "grammar_counts": {lang: assigned.count(lang) for lang in ("c", "cpp")},
            "syntax_valid_count": k, "syntax_denominator": n, "syntax_valid": k / n if n else None,
            "codebleu_denominator": n, "corpus_codebleu": score, "identity_baseline_codebleu": identity,
            "detector_flip_count": flips, "detector_flip_denominator": k,
            "detector_flip_rate": flips / k if k else None,
        }
    # Legacy fields only have a uniquely supported language assignment when all
    # generated rows are labeled. Unknowns retain scenario results, never fake C++.
    base = scenarios["unknown_as_c"]
    return {"language_policy": POLICY, "language_counts_all": counts,
            "language_counts_generated": generated_counts, "language_scenarios": scenarios,
            **{k: (None if generated_counts["unknown"] else base[k]) for k in
               ("syntax_valid", "corpus_codebleu", "identity_baseline_codebleu",
                "detector_flip_denominator", "detector_flip_rate")}}


def gate_checks(report):
    """Fail closed on old/malformed reports; compare scores *within* each scenario."""
    if report.get("language_policy") != POLICY or set(report.get("language_scenarios", {})) != set(SCENARIOS):
        raise ValueError("Missing predeclared repair-language sensitivity report; rescore validation")
    n, counts = report["generated"], report["language_counts_generated"]
    if (set(counts) != set(LANGUAGES) or any(type(x) is not int or x < 0 for x in counts.values())
            or sum(counts.values()) != n):
        raise ValueError("Invalid generated-language counts")
    syntax_ok = score_ok = True
    for name, unknown_grammar in SCENARIOS.items():
        s = report["language_scenarios"][name]
        expected = {g: counts[g] + (counts["unknown"] if g == unknown_grammar else 0)
                    for g in ("c", "cpp")}
        numerator = s["syntax_valid_count"]
        if (s["grammar_counts"] != expected or s["generated"] != n or s["syntax_denominator"] != n
                or s["codebleu_denominator"] != n or type(numerator) is not int
                or not 0 <= numerator <= n or s["syntax_valid"] != (numerator/n if n else None)):
            raise ValueError("Repair-language scenario populations do not match the generated rows")
        candidate, identity = s["corpus_codebleu"], s["identity_baseline_codebleu"]
        if n and not all(isinstance(v, (float, int)) and isfinite(v) and 0 <= v <= 1 for v in (candidate, identity)):
            raise ValueError("Repair-language scenario has invalid CodeBLEU")
        syntax_ok = syntax_ok and n > 0 and 10 * numerator >= 9 * n
        score_ok = score_ok and n > 0 and candidate > identity
    return {"syntax_validity": syntax_ok, "beats_identity_codebleu": score_ok}
