"""Check whether the stated validation gates are mathematically reachable.

Reads validation labels only, never model outputs or test rows. Bind the
chosen policy before the pilot; changing it later requires a new run directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .artifacts import sha256_file, write_json
from .contracts import parse_cwe
from .progressive_repair_language import LANGUAGES, POLICY as REPAIR_LANGUAGE_POLICY, source_language

POLICIES = {
    "group-original": (20, "all_validation_pairs"),
    "labeled-validation": (1, "known_singleton_cwe_pairs"),
}


def validation_design(prepared: Path, policy: str) -> dict:
    min_support, denominator = POLICIES[policy]
    cwe_shard, repair_shard = (prepared / name for name in
                                ("pass2_validation.jsonl", "pass3_validation.jsonl"))
    support, repair_languages = Counter(), Counter()
    total = known = 0
    for path, task in ((cwe_shard, "cwe"), (repair_shard, "repair")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["split"] != "validation" or row["task"] != task:
                    raise ValueError(f"Not a {task} validation example in {path.name}")
                if task == "cwe":
                    target = row["target_text"]
                    if not target or parse_cwe(target) != target:
                        raise ValueError("CWE evaluation requires a canonical target.")
                    support[target] += 1
                else:
                    total += 1
                    repair_languages[source_language(row)] += 1
                    target = row["cwe"]
                    if target is not None:
                        if not target or parse_cwe(target) != target:
                            raise ValueError("Expected a canonical repair CWE or null.")
                        known += 1
    eligible = sorted(k for k, n in support.items() if n >= min_support)
    reasons = []
    if not eligible:
        reasons.append(f"No validation CWE has {min_support} examples (largest class: {max(support.values(), default=0)}).")
    if len(support) == 1:
        reasons.append("Only one observed CWE; its majority baseline cannot be beaten.")
    den = total if denominator == "all_validation_pairs" else known
    if den == 0 or 2 * known < den:
        reasons.append(f"At most {known}/{den} pairs can meet the 50% predicted-CWE readiness gate.")
    return {"schema": 2, "policy": policy, "cwe_min_support": min_support,
            "repair_language_policy": REPAIR_LANGUAGE_POLICY,
            "validation_repair_language_counts": {k: repair_languages[k] for k in LANGUAGES},
            "repair_gate_denominator": denominator, "required_ready_fraction": 0.5,
            "validation_cwe_rows": sum(support.values()), "validation_cwe_support": dict(sorted(support.items())),
            "eligible_cwes": eligible, "validation_repair_pairs": total, "validation_labeled_repair_pairs": known,
            "validation_hashes": {p.name: sha256_file(p) for p in (cwe_shard, repair_shard)},
            "structurally_feasible": not reasons, "reasons": reasons}


def bind_validation_policy(prepared: Path, runs: Path, policy: str) -> dict:
    result = validation_design(prepared, policy)
    if not result["structurally_feasible"]:
        raise ValueError("Cannot start the benchmark: " + " ".join(result["reasons"]))
    receipt = runs / "gate_policy.json"
    if receipt.exists():
        if json.loads(receipt.read_text()) != result:
            raise ValueError("Validation data or gate policy changed. Use a fresh run directory.")
    else:
        if any((runs / name).exists() for name in ("pilot_1_5b", "pass1", "pass2", "pass3")):
            raise ValueError("Cannot retroactively assign a gate policy after a run has begun.")
        write_json(receipt, result)
    return result


def readiness(predictions: list[dict]) -> dict:
    """Report both denominators; a *prediction* is never evidence of a gold CWE."""
    count = len(predictions)
    labeled = sum(row["gold_cwe"] is not None for row in predictions)
    if any(row["pipeline_ready"] and row["gold_cwe"] is None for row in predictions):
        raise ValueError("Cannot verify a predicted-CWE repair without a reference CWE.")
    ready = sum(bool(row["pipeline_ready"]) for row in predictions)
    return {"gold_cwe_labeled_pairs": labeled,
            "gold_cwe_coverage": labeled / count if count else None,
            "pipeline_ready_rate_on_labeled_pairs": ready / labeled if labeled else None}


def verify_cwe_population(runs: Path, metrics: dict) -> None:
    """Do not freeze on a subset, a different macro-F1 vocabulary, or a stale report."""
    plan = json.loads((runs / "gate_policy.json").read_text())
    eligible = plan["eligible_cwes"]
    expected = {k: plan["validation_cwe_support"][k] for k in eligible}
    for view in ("oracle_detection", "end_to_end", "majority_baseline"):
        result = metrics[view]
        if (metrics["policy_source"] != "validation"
                or result["rows"] != plan["validation_cwe_rows"]
                or result["min_support"] != plan["cwe_min_support"]
                or result["eligible_classes"] != eligible
                or {k: v["support"] for k, v in result["per_class"].items()} != expected):
            raise ValueError(f"{view} did not score the predeclared validation CWE population.")


def gate_rate(runs: Path, metrics: dict):
    record = json.loads((runs / "gate_policy.json").read_text())
    policy = record["policy"]
    if not record["structurally_feasible"] or record["repair_gate_denominator"] != POLICIES[policy][1]:
        raise ValueError("Invalid predeclared repair gate.")
    total, known, ready = metrics["rows"], metrics["gold_cwe_labeled_pairs"], metrics["pipeline_ready"]
    if (metrics["condition"] != "predicted_cwe" or total != record["validation_repair_pairs"]
            or known != record["validation_labeled_repair_pairs"] or not 0 <= ready <= known <= total
            or not total or not known):
        raise ValueError("Repair validation does not match the population bound before training.")
    return ready / (total if policy == "group-original" else known)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--policy", choices=tuple(POLICIES), default="labeled-validation")
    args = parser.parse_args()
    design = validation_design(args.prepared, args.policy)
    print(json.dumps(design, indent=2))
    raise SystemExit(0 if design["structurally_feasible"] else 2)
