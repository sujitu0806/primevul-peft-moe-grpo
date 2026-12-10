"""Assemble a pass-by-pass comparison from frozen LoRA and baseline artifacts.

Use --show-baselines for a read-only preview. Use --runs-dir and --output-dir
to export a report for local LoRA runs. Each row names its F1 population and
VD-S threshold source; the experiments do not all use the same protocol.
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


def _detection_columns(detection: dict[str, Any] | None) -> dict[str, Any]:
    if detection is None:
        return dict.fromkeys((
            "f1_scope", "f1_functions", "test_f1_pct", "vd_s_pct",
            "vd_s_cutoff_source", "pairs_total", "p_c_pct", "p_c_count",
        ))
    fixed = detection["test_at_0_5"]
    counts = detection["test_at_validation_threshold"]["counts"]
    positives = counts["tp"] + counts["fn"]
    paired = detection["test_paired_at_0_5"]
    return {
        "f1_scope": "full test",
        "f1_functions": sum(fixed["counts"].values()),
        "test_f1_pct": 100.0 * fixed["f1"],
        "vd_s_pct": 100.0 * counts["fn"] / positives if positives else None,
        "vd_s_cutoff_source": "validation",
        "pairs_total": paired["pairs"],
        "p_c_pct": paired["percent"]["P-C"],
        "p_c_count": paired["counts"]["P-C"],
    }


def _baseline_rows(
    unixcoder_metrics: Path | None, qwen_metrics: Path | None,
) -> list[dict[str, Any]]:
    rows = []
    if unixcoder_metrics is not None:
        unixcoder = _load(unixcoder_metrics)
        rows.append({
            "model": "UniXcoder-base fine-tune",
            "f1_scope": "full test",
            "f1_functions": unixcoder["split_counts"]["test"]["rows"],
            "test_f1_pct": unixcoder["observed_metrics_pct"]["full_test"]["f1"],
            "vd_s_pct": unixcoder["observed_metrics_pct"]["full_test"]["VD-S"],
            "vd_s_cutoff_source": "test ROC",
            "pairs_total": unixcoder["evaluation"]["paired_test_pairs"],
            "p_c_pct": unixcoder["observed_metrics_pct"]["paired_test"]["P-C"],
            "p_c_count": unixcoder["derived_counts"]["paired_test"]["P-C"],
            "cwe_macro_f1": None,
            "repair_codebleu": None,
        })
    if qwen_metrics is not None:
        qwen = _load(qwen_metrics)
        # Keep the existing short row labels used in CSV consumers.
        model_name = qwen["model"].split("/")[-1].removesuffix("-Instruct")
        for condition, payload in qwen["conditions"].items():
            rows.append({
                "model": f"{model_name} {condition}",
                "f1_scope": "paired test, parsed verdicts",
                "f1_functions": payload["function_level"]["parsed"],
                "test_f1_pct": payload["function_level"]["f1_pct"],
                "vd_s_pct": None,
                "vd_s_cutoff_source": None,
                "pairs_total": qwen["pairs"],
                "p_c_pct": payload["percent_of_564_pairs"]["P-C"],
                "p_c_count": payload["counts"]["P-C"],
                "cwe_macro_f1": None,
                "repair_codebleu": None,
            })
    return rows


def build_comparison(
    *,
    runs_dir: Path,
    unixcoder_metrics: Path | None = None,
    qwen_metrics: Path | None = None,
) -> dict[str, Any]:
    rows = _baseline_rows(unixcoder_metrics, qwen_metrics)
    cwe = {
        n: _optional(runs_dir / f"pass{n}" / "final_test_cwe" / "metrics.json")
        for n in (2, 3)
    }
    repair = _optional(runs_dir / "pass3" / "final_test_repair" / "predicted_cwe" / "metrics.json")
    for n in (1, 2, 3):
        detection = _optional(runs_dir / f"pass{n}" / "final_test_detection" / "metrics.json")
        cwe_result = cwe.get(n)
        repair_result = repair if n == 3 else None
        if detection is None and cwe_result is None and repair_result is None:
            continue
        rows.append({
            "model": f"LoRA Pass {n}",
            **_detection_columns(detection),
            "cwe_macro_f1": None if cwe_result is None else cwe_result["end_to_end"]["macro_f1"],
            "repair_codebleu": None if repair_result is None else repair_result["corpus_codebleu"],
        })

    return {
        "schema_version": 2,
        "rows": rows,
        "sources": {
            "unixcoder": str(unixcoder_metrics) if unixcoder_metrics else None,
            "qwen": str(qwen_metrics) if qwen_metrics else None,
            "runs_dir": str(runs_dir.resolve()),
        },
        "pass2_cwe": cwe[2],
        "pass3_cwe": cwe[3],
        "pass3_repair": {"predicted_cwe": repair},
    }


def _show_baselines() -> None:
    root = Path(__file__).resolve().parents[1]
    rows = _baseline_rows(root / "unixcoder/midpoint_baseline.json", root / "qwen/1p5b/metrics.json")
    rows.extend(_baseline_rows(None, root / "qwen/metrics.json"))
    strategy_names = {"zero_shot": "zero-shot", "two_shot": "two-shot", "cot": "chain-of-thought"}
    print(f"{'Model':<38}  {'F1':>6}  {'Functions':>9}  {'F1 population':<28}  Both verdicts correct")
    for row in rows:
        prefix, _, suffix = row["model"].rpartition(" ")
        label = f"{prefix} {strategy_names[suffix]}" if suffix in strategy_names else row["model"]
        print(f"{label:<38}  {row['test_f1_pct']:>5.2f}%  {row['f1_functions']:>9,}  "
              f"{row['f1_scope']:<28}  {row['p_c_count']}/{row['pairs_total']}")
    print("\nPair counts use all test pairs, including those without two readable verdicts.")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--show-baselines", action="store_true", help="Print the bundled results without writing files")
    mode.add_argument("--runs-dir", type=Path, help="Directory containing pass1/, pass2/, and/or pass3/")
    parser.add_argument("--unixcoder-metrics", type=Path)
    parser.add_argument("--qwen-metrics", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Where to write comparison.json and comparison.csv")
    args = parser.parse_args(argv)
    if args.show_baselines:
        if args.output_dir or args.unixcoder_metrics or args.qwen_metrics:
            parser.error("--show-baselines uses only the bundled files and takes no export options")
        _show_baselines()
        return
    if args.output_dir is None:
        parser.error("--output-dir is required when exporting from --runs-dir")
    if not args.runs_dir.is_dir():
        parser.error(f"run directory does not exist: {args.runs_dir}")
    for source in (args.unixcoder_metrics, args.qwen_metrics):
        if source is not None and not source.is_file():
            parser.error(f"metrics file does not exist: {source}")
    comparison = build_comparison(
        runs_dir=args.runs_dir,
        unixcoder_metrics=args.unixcoder_metrics,
        qwen_metrics=args.qwen_metrics,
    )
    if not comparison["rows"]:
        parser.error("no result files found; check --runs-dir or use --show-baselines")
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
            "f1_scope",
            "f1_functions",
            "pairs_total",
            "vd_s_cutoff_source",
        ),
    )
    print(json.dumps(comparison, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
