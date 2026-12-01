"""Freeze a Pass 1 LoRA adapter without using test data.

Default behavior copies the final ``candidate_adapter`` from training. Optional
multi-checkpoint scoring remains available for ablations.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
from typing import Any, Sequence

from .artifacts import write_json
from .evaluate import load_model, score_detection_rows
from .metrics import binary_metrics, paired_metrics
from .train import read_examples


def _freeze_adapter(source: Path, run_dir: Path) -> Path:
    if not (source / "adapter_config.json").is_file():
        raise FileNotFoundError(f"{source} is not a saved PEFT adapter")
    frozen = run_dir / "frozen_adapter"
    if frozen.exists():
        raise FileExistsError(f"Refusing to overwrite immutable adapter: {frozen}")
    temporary = run_dir / ".frozen_adapter.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    shutil.copytree(source, temporary)
    temporary.replace(frozen)
    return frozen


def freeze_final_adapter(run_dir: Path) -> dict[str, Any]:
    """Copy the last-step candidate adapter to an immutable frozen path."""
    candidate = run_dir / "candidate_adapter"
    frozen = _freeze_adapter(candidate, run_dir)
    result = {
        "selection_policy": "use final candidate_adapter from training",
        "selected": {"adapter": str(candidate.resolve())},
        "frozen_adapter": str(frozen.resolve()),
    }
    write_json(run_dir / "checkpoint_selection.json", result)
    return result


def candidate_adapters(run_dir: Path, *, max_checkpoints: int | None = 3) -> list[Path]:
    """Return adapters to score for optional multi-checkpoint selection."""
    checkpoints = sorted(
        (
            path
            for path in (run_dir / "checkpoints").glob("checkpoint-*")
            if (path / "adapter_config.json").is_file()
        ),
        key=lambda path: int(path.name.rsplit("-", 1)[-1]),
    )
    if max_checkpoints is not None:
        if max_checkpoints < 1:
            raise ValueError("max_checkpoints must be >= 1 when provided")
        checkpoints = checkpoints[-max_checkpoints:]
    candidate = run_dir / "candidate_adapter"
    if candidate.is_dir() and candidate not in checkpoints:
        checkpoints.append(candidate)
    if not checkpoints:
        raise FileNotFoundError(f"No PEFT adapter checkpoints found under {run_dir}")
    return checkpoints


def select_checkpoint(
    model_name: str,
    run_dir: Path,
    validation_path: Path,
    validation_paired_path: Path,
    *,
    max_checkpoints: int | None = 3,
) -> dict[str, Any]:
    import torch

    paired_rows = read_examples(validation_paired_path)
    adapters = candidate_adapters(run_dir, max_checkpoints=max_checkpoints)
    candidates = []
    for adapter in adapters:
        model, tokenizer = load_model(model_name, adapter)
        validation_paired = score_detection_rows(model, tokenizer, paired_rows)
        paired_report = paired_metrics(validation_paired)
        candidates.append({
            "adapter": str(adapter.resolve()),
            "validation_paired_at_0_5": paired_report,
        })
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    best_p_c = max(
        row["validation_paired_at_0_5"]["counts"]["P-C"] for row in candidates
    )
    validation_rows = read_examples(validation_path)
    for candidate in candidates:
        if candidate["validation_paired_at_0_5"]["counts"]["P-C"] != best_p_c:
            candidate["selection_key"] = [
                candidate["validation_paired_at_0_5"]["counts"]["P-C"],
                None,
            ]
            continue
        model, tokenizer = load_model(model_name, Path(candidate["adapter"]))
        validation = score_detection_rows(model, tokenizer, validation_rows)
        labels = [row["label"] for row in validation]
        scores = [row["score"] for row in validation]
        full = binary_metrics(labels, scores)
        candidate["validation_at_0_5"] = full
        candidate["selection_key"] = [best_p_c, full["f1"]]
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    best = max(candidates, key=lambda row: tuple(row["selection_key"]))
    frozen = _freeze_adapter(Path(best["adapter"]), run_dir)
    result = {
        "selection_policy": (
            "maximize validation P-C among the newest "
            f"{max_checkpoints if max_checkpoints is not None else 'all'} "
            "step checkpoints plus candidate_adapter; tie-break with full-validation F1"
        ),
        "max_checkpoints": max_checkpoints,
        "candidates": candidates,
        "selected": best,
        "frozen_adapter": str(frozen.resolve()),
    }
    write_json(run_dir / "checkpoint_selection.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--final-only",
        action="store_true",
        default=True,
        help="Freeze the final candidate_adapter without scoring intermediate checkpoints",
    )
    parser.add_argument(
        "--score-checkpoints",
        action="store_true",
        help="Ablation: score newest checkpoints on validation P-C instead of using final-only",
    )
    parser.add_argument("--model-name")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--validation-paired", type=Path)
    parser.add_argument(
        "--max-checkpoints",
        type=int,
        default=3,
        help="When --score-checkpoints is set, score only the newest N step checkpoints "
        "plus candidate_adapter; use 0 to score every saved checkpoint",
    )
    args = parser.parse_args(argv)
    use_final_only = not args.score_checkpoints
    if use_final_only:
        result = freeze_final_adapter(args.run_dir)
    else:
        missing = [
            name for name, value in (
                ("--model-name", args.model_name),
                ("--validation", args.validation),
                ("--validation-paired", args.validation_paired),
            )
            if value is None
        ]
        if missing:
            raise SystemExit(
                "Scoring checkpoints requires " + ", ".join(missing)
            )
        max_checkpoints = None if args.max_checkpoints == 0 else args.max_checkpoints
        result = select_checkpoint(
            args.model_name,
            args.run_dir,
            args.validation,
            args.validation_paired,
            max_checkpoints=max_checkpoints,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
