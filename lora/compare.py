"""Assemble a pass-by-pass comparison from frozen LoRA and baseline artifacts.

VD-S is reported as the vulnerable false-negative rate (%) at the
validation-selected FPR<=0.5% operating point.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .artifacts import write_csv, write_json


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _optional(path: Path) -> dict[str, Any] | None:
    return _load(path) if path.is_file() else None


def build_comparison(
    *,
    runs_dir: Path,
    unixcoder_metrics: Path | None = None,
    qwen_metrics: Path | None = None,
) -> dict[str, Any]:
    pass1 = _optional(runs_dir / "pass1" / "final_test_detection" / "metrics.json")
    pass2_detection = _optional(runs_dir / "pass2" / "final_test_detection" / "metrics.json")
    pass2_cwe = _optional(runs_dir / "pass2" / "final_test_cwe" / "metrics.json")
    pass3_detection = _optional(runs_dir / "pass3" / "final_test_detection" / "metrics.json")
    repair = {
        condition: _optional(
            runs_dir / "pass3" / "final_test_repair" / condition / "metrics.json"
        )
        for condition in ("predicted_cwe",)
    }
    unixcoder = _optional(unixcoder_metrics) if unixcoder_metrics else None
    qwen = _optional(qwen_metrics) if qwen_metrics else None

    rows = []
    if unixcoder is not None:
        rows.append({
            "model": "UniXcoder-base fine-tune",
            "test_f1_pct": unixcoder["observed_metrics_pct"]["full_test"]["f1"],
            "vd_s_pct": unixcoder["observed_metrics_pct"]["full_test"]["VD-S"],
            "p_c_pct": unixcoder["observed_metrics_pct"]["paired_test"]["P-C"],
            "p_c_count": unixcoder["derived_counts"]["paired_test"]["P-C"],
            "cwe_macro_f1": None,
            "repair_codebleu": None,
        })
    if qwen is not None:
        for condition, payload in qwen["conditions"].items():
            rows.append({
                "model": f"Qwen2.5-Coder-7B {condition}",
                "test_f1_pct": payload["function_level"]["f1_pct"],
                "vd_s_pct": None,
                "p_c_pct": payload["percent_of_564_pairs"]["P-C"],
                "p_c_count": payload["counts"]["P-C"],
                "cwe_macro_f1": None,
                "repair_codebleu": None,
            })
    for name, detection, cwe_macro, repair_codebleu in (
        ("LoRA Pass 1", pass1, None, None),
        (
            "LoRA Pass 2",
            pass2_detection,
            None if pass2_cwe is None else pass2_cwe["end_to_end"]["macro_f1"],
            None,
        ),
        (
            "LoRA Pass 3",
            pass3_detection,
            None if pass2_cwe is None else pass2_cwe["end_to_end"]["macro_f1"],
            None if repair["predicted_cwe"] is None else repair["predicted_cwe"]["corpus_codebleu"],
        ),
    ):
        if detection is None:
            continue
        counts = detection["test_at_validation_threshold"]["counts"]
        positives = counts["tp"] + counts["fn"]
        rows.append({
            "model": name,
            "test_f1_pct": 100.0 * detection["test_at_0_5"]["f1"],
            "vd_s_pct": 100.0 * counts["fn"] / positives if positives else None,
            "p_c_pct": detection["test_paired_at_0_5"]["percent"]["P-C"],
            "p_c_count": detection["test_paired_at_0_5"]["counts"]["P-C"],
            "cwe_macro_f1": cwe_macro,
            "repair_codebleu": repair_codebleu,
        })

    return {
        "schema_version": 1,
        "rows": rows,
        "sources": {
            "unixcoder": str(unixcoder_metrics) if unixcoder_metrics else None,
            "qwen": str(qwen_metrics) if qwen_metrics else None,
            "runs_dir": str(runs_dir.resolve()),
        },
        "pass2_cwe": pass2_cwe,
        "pass3_repair": repair,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--unixcoder-metrics", type=Path)
    parser.add_argument("--qwen-metrics", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = build_comparison(
        runs_dir=args.runs_dir,
        unixcoder_metrics=args.unixcoder_metrics,
        qwen_metrics=args.qwen_metrics,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "comparison.json", comparison)
    write_csv(
        args.output_dir / "comparison.csv",
        comparison["rows"],
        (
            "model",
            "test_f1_pct",
            "vd_s_pct",
            "p_c_pct",
            "p_c_count",
            "cwe_macro_f1",
            "repair_codebleu",
        ),
    )
    print(json.dumps(comparison, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
