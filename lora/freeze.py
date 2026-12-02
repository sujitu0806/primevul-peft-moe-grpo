"""Freeze an evaluated progressive adapter with explicit gate evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any, Sequence

from .artifacts import write_json


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def freeze_pass2(
    adapter: Path,
    destination: Path,
    pass1_detection_metrics: Path,
    pass2_detection_metrics: Path,
    cwe_metrics_path: Path,
    *,
    p_c_tolerance_points: float = 1.0,
    minimum_parse_coverage: float = 0.95,
) -> dict[str, Any]:
    pass1 = _load(pass1_detection_metrics)
    pass2 = _load(pass2_detection_metrics)
    cwe = _load(cwe_metrics_path)
    pass1_pc = pass1["validation_paired_at_0_5"]["percent"]["P-C"]
    pass2_pc = pass2["validation_paired_at_0_5"]["percent"]["P-C"]
    oracle = cwe["oracle_detection"]
    majority = cwe["majority_baseline"]
    checks = {
        "detection_retained": pass2_pc >= pass1_pc - p_c_tolerance_points,
        "cwe_parse_coverage": oracle["coverage"] >= minimum_parse_coverage,
        "cwe_macro_f1_available": oracle["macro_f1"] is not None,
        "cwe_beats_majority": (
            oracle["macro_f1"] is not None
            and majority["macro_f1"] is not None
            and oracle["macro_f1"] > majority["macro_f1"]
        ),
    }
    if not all(checks.values()):
        detail = ""
        if oracle.get("macro_f1") is None:
            detail = (
                " CWE macro-F1 is undefined because no validation class met "
                f"min_support (eligible={oracle.get('eligible_classes')})."
            )
        raise RuntimeError(f"Pass 2 gate failed: {checks}.{detail}")
    _copy_adapter(adapter, destination)
    result = {
        "pass": "pass2",
        "checks": checks,
        "pass1_validation_p_c_pct": pass1_pc,
        "pass2_validation_p_c_pct": pass2_pc,
        "source_adapter": str(adapter.resolve()),
        "frozen_adapter": str(destination.resolve()),
    }
    write_json(destination.parent / "freeze_evidence.json", result)
    return result


def freeze_pass3(
    adapter: Path,
    destination: Path,
    pass2_detection_metrics: Path,
    pass3_detection_metrics: Path,
    repair_metrics_path: Path,
    *,
    p_c_tolerance_points: float = 1.0,
) -> dict[str, Any]:
    pass2 = _load(pass2_detection_metrics)
    pass3 = _load(pass3_detection_metrics)
    repair = _load(repair_metrics_path)
    pass2_pc = pass2["validation_paired_at_0_5"]["percent"]["P-C"]
    pass3_pc = pass3["validation_paired_at_0_5"]["percent"]["P-C"]
    pipeline_ready = repair.get("pipeline_ready_rate", repair.get("generation_coverage", 0.0))
    checks = {
        "detection_retained": pass3_pc >= pass2_pc - p_c_tolerance_points,
        "repair_rows_evaluated": repair["rows"] > 0,
        # predicted_cwe only generates after detect+correct CWE; require a usable share.
        "pipeline_ready": pipeline_ready >= 0.50,
        "generated_repairs": repair.get("generated", 0) > 0,
        "syntax_validity": (
            repair["syntax_valid"] is not None and repair["syntax_valid"] >= 0.90
        ),
        "changes_input": repair["changed_from_input_rate"] >= 0.50,
        "beats_identity_codebleu": (
            repair["corpus_codebleu"] is not None
            and repair["identity_baseline_codebleu"] is not None
            and repair["corpus_codebleu"] > repair["identity_baseline_codebleu"]
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Pass 3 gate failed: {checks}")
    _copy_adapter(adapter, destination)
    result = {
        "pass": "pass3",
        "checks": checks,
        "pass2_validation_p_c_pct": pass2_pc,
        "pass3_validation_p_c_pct": pass3_pc,
        "source_adapter": str(adapter.resolve()),
        "frozen_adapter": str(destination.resolve()),
    }
    write_json(destination.parent / "freeze_evidence.json", result)
    return result


def _copy_adapter(source: Path, destination: Path) -> None:
    if not (source / "adapter_config.json").is_file():
        raise FileNotFoundError(f"{source} is not a saved PEFT adapter")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite immutable adapter: {destination}")
    temporary = destination.with_name(f".{destination.name}.tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    shutil.copytree(source, temporary)
    temporary.replace(destination)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="pass_id", required=True)
    pass2 = subparsers.add_parser("pass2")
    pass2.add_argument("--adapter", type=Path, required=True)
    pass2.add_argument("--destination", type=Path, required=True)
    pass2.add_argument("--pass1-detection-metrics", type=Path, required=True)
    pass2.add_argument("--pass2-detection-metrics", type=Path, required=True)
    pass2.add_argument("--cwe-metrics", type=Path, required=True)

    pass3 = subparsers.add_parser("pass3")
    pass3.add_argument("--adapter", type=Path, required=True)
    pass3.add_argument("--destination", type=Path, required=True)
    pass3.add_argument("--pass2-detection-metrics", type=Path, required=True)
    pass3.add_argument("--pass3-detection-metrics", type=Path, required=True)
    pass3.add_argument("--repair-metrics", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.pass_id == "pass2":
        result = freeze_pass2(
            args.adapter,
            args.destination,
            args.pass1_detection_metrics,
            args.pass2_detection_metrics,
            args.cwe_metrics,
        )
    else:
        result = freeze_pass3(
            args.adapter,
            args.destination,
            args.pass2_detection_metrics,
            args.pass3_detection_metrics,
            args.repair_metrics,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
