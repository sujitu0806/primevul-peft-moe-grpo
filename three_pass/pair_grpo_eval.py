"""Held-out PrimeVul binary detection scoring for a matched three-way comparison."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Callable

from .artifacts import config_fingerprint, sha256_file, write_json
from .contracts import DETECTION_TASK, detection_target
from .evaluate import _detection_report
from .metrics import normalized_yes_probability, paired_metrics
from .pair_grpo_data import encode_function, function_batch
from .train import read_examples


SPLITS = {name: f"pass1_{name}.jsonl" for name in (
    "validation", "validation_paired", "test", "test_paired",
)}
PROTOCOL = "conditional_yes_no_completion_fp32_v1"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _load_split(path: Path, split: str, count: int) -> list[dict[str, Any]]:
    rows = read_examples(path)
    if len(rows) != count:
        raise ValueError(f"{split}: expected {count} rows from prepared manifest, got {len(rows)}.")
    source_split = split.removesuffix("_paired")
    paired = split.endswith("_paired")
    pair_labels: dict[str, list[int]] = defaultdict(list)
    seen: set[tuple[str | None, str]] = set()
    for row in rows:
        label, pair_id, example_id = row.get("label"), row.get("pair_id"), row.get("example_id")
        if (row.get("task") != DETECTION_TASK or row.get("split") != source_split
                or "idx" not in row or not isinstance(example_id, str) or not example_id
                or type(label) is not int or label not in (0, 1)
                or row.get("target_text") != detection_target(label)):
            raise ValueError(f"{split}: invalid detection row or mislabeled split.")
        if (paired and (not isinstance(pair_id, str) or not pair_id)) or (not paired and pair_id is not None):
            raise ValueError(f"{split}: unexpected pairing or missing pair ID.")
        if (pair_id, example_id) in seen:
            raise ValueError(f"{split}: duplicate example within the same pair or unpaired split.")
        seen.add((pair_id, example_id))
        if paired:
            pair_labels[pair_id].append(label)
    if any(sorted(labels) != [0, 1] for labels in pair_labels.values()):
        raise ValueError(f"{split}: each pair must contain exactly one row per label.")
    return rows


def _check_predictions(rows: list[dict[str, Any]], predictions: Any) -> None:
    if not isinstance(predictions, list) or len(predictions) != len(rows):
        raise ValueError("Scored chunk has the wrong number of rows.")
    for src, pred in zip(rows, predictions):
        if (not isinstance(pred, dict)
                or any(pred.get(field) != src.get(field) for field in ("idx", "example_id", "pair_id", "label"))
                or type(pred.get("label")) is not int):
            raise ValueError("Scored row does not match the frozen example identity and label.")
        score = pred.get("score")
        if (type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1
                or type(pred.get("truncated")) is not bool):
            raise ValueError("Invalid probability or truncation flag in scored chunk.")


def _saved_scores(path: Path, key: dict[str, Any], rows: list[dict[str, Any]],
                  produce: Callable[[], list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], bool]:
    """Resume immutable validated units. The caller owns a single writer for the run."""
    if path.exists():
        record = _read_json(path)
        results = record.get("value")
        if record.get("key") != key or record.get("sha256") != config_fingerprint({"value": results}):
            raise ValueError(f"Cached predictions have a different identity or checksum: {path}")
        _check_predictions(rows, results)
        return results, True
    results = produce()
    _check_predictions(rows, results)
    write_json(path, {"key": key, "value": results, "sha256": config_fingerprint({"value": results})})
    return results, False


def _score_rows(model: Any, tokenizer: Any, rows: list[dict[str, Any]], *, max_length: int,
                batch_size: int, score_verdicts: Callable[..., Any]) -> list[dict[str, Any]]:
    import torch

    predictions = []
    device = next(model.parameters()).device
    if tokenizer.pad_token_id is None:
        raise ValueError("The policy tokenizer must have a pad token ID.")
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            section = rows[start:start + batch_size]
            encoded = [encode_function(tokenizer, row, max_length=max_length) for row in section]
            batch = function_batch(encoded, tokenizer.pad_token_id, device)
            log_probs = score_verdicts(model, batch).detach().to(device="cpu", dtype=torch.float64)
            if log_probs.shape != (len(section), 2) or not bool(torch.isfinite(log_probs).all()):
                raise ValueError("Expected finite [batch, 2] NO/YES verdict log probabilities.")
            for row, item, (no, yes) in zip(section, encoded, log_probs.tolist(), strict=True):
                predictions.append({
                    **{field: row.get(field) for field in ("idx", "example_id", "pair_id", "label")},
                    "score": normalized_yes_probability(yes, no), "truncated": item.truncated,
                })
    return predictions


def _report(predicted: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    report = _detection_report(**predicted)
    operating = report["test_at_validation_threshold"]
    counts = operating["counts"]
    operating["realized_fpr"] = counts["fp"] / max(1, counts["fp"] + counts["tn"])
    operating["fnr"] = counts["fn"] / max(1, counts["fn"] + counts["tp"])
    report["test_paired_at_validation_threshold"] = paired_metrics(predicted["test_paired"], operating["threshold"])
    report["rows"] = {name: len(rows) for name, rows in predicted.items()}
    report["truncated"] = {name: sum(row["truncated"] for row in rows) for name, rows in predicted.items()}
    return report


def run_evaluation(args: Any, *, run_identity: dict[str, Any], load_adapter: Callable[..., Any],
                   score_verdicts: Callable[..., Any], commit: Callable[[], None] | None = None) -> dict[str, Any]:
    """Score baseline and trained arms on complete held-out data; never called by pilot."""
    if getattr(args, "stage", "evaluate") not in ("eval", "evaluate"):
        raise ValueError("Held-out test scoring is only available in the evaluation stage.")
    root, prepared = Path(args.run_dir), Path(args.prepared_dir)
    max_length = args.max_length
    batch_size, chunk_size = getattr(args, "eval_batch_size", 8), getattr(args, "eval_chunk_size", 256)
    if min(batch_size, chunk_size) < 1 or chunk_size % batch_size:
        raise ValueError("Evaluation chunk size must be a positive multiple of batch size.")
    adapters = {"baseline": Path(args.sft_adapter), **{
        arm: root / arm / "adapter" for arm in ("independent", "paired")
    }}
    # Score the optional supervised ranking control only if the verified run
    # declares it, so unrelated or half-written folders cannot enter a report.
    if "ranking" in run_identity.get("arms", ()):
        adapters["ranking"] = root / "ranking" / "adapter"
    paths = {name: prepared / filename for name, filename in SPLITS.items()}
    manifest = _read_json(prepared / "manifest.json")
    expected_counts = {name: manifest["prepared_shards"][path.stem] for name, path in paths.items()}
    identity = {
        "schema": 1, "protocol": PROTOCOL, "run_identity": config_fingerprint(run_identity),
        "eval_source": sha256_file(Path(__file__)), "max_length": max_length,
        "batch_size": batch_size, "chunk_size": chunk_size, "rows": expected_counts,
        "data": {name: sha256_file(path) for name, path in paths.items()},
        "adapters": {arm: {name: sha256_file(path / name) for name in ADAPTER_FILES}
                     for arm, path in adapters.items()},
    }
    fingerprint = config_fingerprint(identity)
    output = root / "evaluation"
    manifest_path, final_path = output / "manifest.json", output / "metrics.json"
    complete_path = output / "complete.json"
    if manifest_path.exists():
        if _read_json(manifest_path) != identity:
            raise ValueError("Evaluation settings, adapters, source, or splits changed. Saved evaluation was not changed.")
    else:
        write_json(manifest_path, identity)
        if commit:
            commit()
    if complete_path.exists():
        marker = _read_json(complete_path)
        if marker != {"evaluation": fingerprint, "metrics_sha256": sha256_file(final_path)}:
            raise ValueError("The completion marker does not match saved metrics.")
        return _read_json(final_path)

    split_rows = {name: _load_split(path, name, expected_counts[name]) for name, path in paths.items()}
    metrics: dict[str, Any] = {"schema": 1, "evaluation": fingerprint, "protocol": PROTOCOL, "results": {}}
    new_since_commit = 0
    for arm, adapter in adapters.items():
        model = tokenizer = None
        predicted: dict[str, list[dict[str, Any]]] = {}
        for split, members in split_rows.items():
            predicted[split] = []
            reused_rows = 0
            for start in range(0, len(members), chunk_size):
                end = min(start + chunk_size, len(members))
                rows = members[start:end]

                def score_chunk() -> list[dict[str, Any]]:
                    nonlocal model, tokenizer
                    if model is None:
                        model, tokenizer = load_adapter(adapter)
                        model.eval()
                    return _score_rows(model, tokenizer, rows, max_length=max_length, batch_size=batch_size,
                                       score_verdicts=score_verdicts)

                records, reused = _saved_scores(
                    output / "progress" / arm / split / f"{start:09d}-{end:09d}.json",
                    {"evaluation": fingerprint, "arm": arm, "split": split, "start": start, "end": end},
                    rows, score_chunk,
                )
                predicted[split].extend(records)
                if reused:
                    reused_rows += len(records)
                else:
                    print(f"Method 3 {arm} {split}: scored {end:,}/{len(members):,}", flush=True)
                    new_since_commit += 1
                    if commit and new_since_commit == 4:
                        commit()
                        new_since_commit = 0
            if reused_rows:
                print(f"Method 3 {arm} {split}: reused {reused_rows:,} rows", flush=True)
        del model, tokenizer
        metrics["results"][arm] = _report(predicted)
        if commit and new_since_commit:
            commit()
            new_since_commit = 0

    if final_path.exists() and _read_json(final_path) != metrics:
        raise ValueError("Existing final metrics differ from verified scores; not overwriting them.")
    if not final_path.exists():
        write_json(final_path, metrics)
    write_json(complete_path, {"evaluation": fingerprint, "metrics_sha256": sha256_file(final_path)})
    if commit:
        commit()
    print(f"Method 3 held-out evaluation complete: {final_path}", flush=True)
    return metrics
