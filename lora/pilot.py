"""Run the minimal 32-pair Qwen2.5-Coder-1.5B LoRA overfit check."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Any, Sequence

from .artifacts import write_json, write_jsonl
from .contracts import DETECTION_TASK, parse_verdict
from .evaluate import generate_response, load_model, score_detection_rows
from .metrics import paired_metrics
from .train import TrainConfig, encode_supervised_example, read_examples, train


PILOT_MAX_LENGTH = 1024
PROBE_STEPS = 40


def select_pairs(
    rows: Sequence[dict[str, Any]],
    *,
    pairs: int,
    seed: int,
    max_characters: int = 4000,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("pair_id") is None:
            raise ValueError("Pilot source rows must have pair_id")
        grouped[str(row["pair_id"])].append(row)
    valid = [
        values
        for values in grouped.values()
        if len(values) == 2 and {row["label"] for row in values} == {0, 1}
    ]
    # Keep the vulnerable edit inside the window. Prefix truncation can make a
    # pair identical and give those two rows opposite YES/NO targets.
    fitting = [
        values
        for values in valid
        if all(len(str(row.get("func", ""))) <= max_characters for row in values)
    ]
    if len(fitting) < pairs:
        raise ValueError(
            f"Requested {pairs} pairs of at most {max_characters} characters, "
            f"but only {len(fitting)} are available"
        )
    selected = random.Random(seed).sample(fitting, pairs)
    return [row for pair in selected for row in pair]


def select_trainable_pairs(
    rows: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    pairs: int,
    seed: int,
    max_length: int,
) -> list[dict[str, Any]]:
    """Keep the shortest pairs whose vulnerable edit is fully inside the window."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("pair_id") is None:
            raise ValueError("Pilot source rows must have pair_id")
        grouped[str(row["pair_id"])].append(row)
    fitting = []
    for pair_id, members in grouped.items():
        if len(members) != 2 or {int(row["label"]) for row in members} != {0, 1}:
            continue
        if members[0].get("func") == members[1].get("func"):
            continue
        # A function this long cannot fit. Tokenizing it only trips the
        # tokenizer's model-length warning.
        if any(len(str(row.get("func", ""))) > max_length * 4 for row in members):
            continue
        try:
            encoded = [
                encode_supervised_example(tokenizer, row, max_length=max_length)
                for row in members
            ]
        except ValueError:
            continue
        if any(item["truncated"] for item in encoded):
            continue
        fitting.append((max(item["length"] for item in encoded), pair_id, members))
    if len(fitting) < pairs:
        raise ValueError(
            f"Need {pairs} pairs that fit in {max_length} tokens without truncation; "
            f"found {len(fitting)}"
        )
    fitting.sort(key=lambda item: (item[0], item[1]))
    chosen = [members for _, _, members in fitting[:pairs]]
    random.Random(seed).shuffle(chosen)
    return [row for pair in chosen for row in pair]


def supervised_answer(tokenizer: Any, example: dict[str, Any], max_length: int) -> str:
    encoded = encode_supervised_example(tokenizer, example, max_length=max_length)
    token_ids = [token for token in encoded["labels"] if token != -100]
    return tokenizer.decode(
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def _mean_score(scored: Sequence[dict[str, Any]], label: int) -> float:
    values = [row["score"] for row in scored if int(row["label"]) == label]
    if not values:
        raise ValueError(f"No scored rows with label {label}")
    return sum(values) / len(values)


def _train_rows(
    rows: Sequence[dict[str, Any]],
    output_dir: Path,
    *,
    model_name: str,
    seed: int,
    max_steps: int,
    gradient_accumulation_steps: int,
    callbacks: Sequence[Any] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = output_dir / "train.jsonl"
    write_jsonl(rows_path, rows)
    return train(TrainConfig(
        pass_id="pilot",
        model_name=model_name,
        train_jsonl=str(rows_path),
        validation_jsonl=str(rows_path),
        output_dir=str(output_dir),
        seed=seed,
        max_length=PILOT_MAX_LENGTH,
        max_steps=max_steps,
        learning_rate=2e-4,
        lora_dropout=0.0,
        lr_scheduler_type="constant",
        warmup_ratio=0.0,
        gradient_checkpointing=False,
        load_best_model_at_end=False,
        train_batch_size=1,
        eval_batch_size=1,
        gradient_accumulation_steps=gradient_accumulation_steps,
        eval_steps=min(20, max(1, max_steps // 2)),
        save_steps=max_steps,
        logging_steps=max(1, min(10, max_steps // 5)),
    ), callbacks=callbacks)


def _memorization_report(
    model_name: str,
    adapter_dir: Path,
    rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    model, tokenizer = load_model(model_name, adapter_dir)
    scored = score_detection_rows(
        model, tokenizer, rows, max_total_tokens=PILOT_MAX_LENGTH
    )
    pair_report = paired_metrics(scored)
    generation = []
    for row in rows:
        response, truncated = generate_response(
            model,
            tokenizer,
            DETECTION_TASK,
            row["func"],
            max_input_tokens=PILOT_MAX_LENGTH,
            max_new_tokens=4,
        )
        generation.append({
            "idx": row["idx"],
            "pair_id": row["pair_id"],
            "label": row["label"],
            "response": response,
            "parsed": parse_verdict(response),
            "truncated": truncated,
        })
    correct = sum(row["parsed"] == int(row["label"]) for row in generation)
    mismatches = [
        f"label={row['label']} response={row['response']!r}"
        for row in generation
        if row["parsed"] != int(row["label"])
    ][:4]
    counts = pair_report["counts"]
    pairs = len({row["pair_id"] for row in rows})
    return {
        "pairs": pairs,
        "pair_metrics": pair_report,
        "generation": generation,
        "generation_label_accuracy": correct / len(generation),
        "passed": counts["P-C"] == pairs and correct == len(generation),
        "summary": (
            f"P-C={counts['P-C']}, P-V={counts['P-V']}, "
            f"P-B={counts['P-B']}, P-R={counts['P-R']}; "
            f"generated labels {correct}/{len(generation)}; "
            f"mean score vulnerable={_mean_score(scored, 1):.3f}, "
            f"benign={_mean_score(scored, 0):.3f}; "
            f"mismatches={mismatches!r}"
        ),
    }


def _stall_callback() -> Any:
    from transformers import TrainerCallback

    class StopIfLossStalls(TrainerCallback):
        def __init__(self) -> None:
            self.losses: list[float] = []

        def on_evaluate(self, args: Any, state: Any, control: Any, metrics: dict[str, Any] | None = None, **kwargs: Any) -> Any:
            loss = None if metrics is None else metrics.get("eval_loss")
            if loss is None:
                return control
            self.losses.append(float(loss))
            if len(self.losses) >= 3 and min(self.losses) > 0.25 and self.losses[-1] > min(self.losses) - 0.03:
                print(
                    f"Stopping early: eval loss stalled at {self.losses[-1]:.3f}. "
                    "The YES/NO token is not moving."
                )
                control.should_training_stop = True
            return control

    return StopIfLossStalls()


def _release_gpu() -> None:
    import gc
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_pilot(
    paired_train_jsonl: Path,
    output_dir: Path,
    *,
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    pairs: int = 32,
    seed: int = 123456,
    max_steps: int = 80,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    subset = select_trainable_pairs(
        read_examples(paired_train_jsonl),
        tokenizer,
        pairs=pairs,
        seed=seed,
        max_length=PILOT_MAX_LENGTH,
    )
    for row in subset:
        answer = supervised_answer(tokenizer, row, PILOT_MAX_LENGTH)
        if not answer.startswith(row["target_text"]):
            raise RuntimeError(
                f"Supervised target for label {row['target_text']} decoded as {answer!r}"
            )
    print(json.dumps({
        "pairs": pairs,
        "max_length": PILOT_MAX_LENGTH,
        "answer_yes": supervised_answer(
            tokenizer, next(row for row in subset if row["target_text"] == "YES"), PILOT_MAX_LENGTH
        ),
        "answer_no": supervised_answer(
            tokenizer, next(row for row in subset if row["target_text"] == "NO"), PILOT_MAX_LENGTH
        ),
    }, indent=2))

    probe_rows = subset[:2]
    print("Memorizing 1 pair before the 32-pair run.")
    probe_summary = _train_rows(
        probe_rows,
        output_dir / "probe",
        model_name=model_name,
        seed=seed,
        max_steps=PROBE_STEPS,
        gradient_accumulation_steps=1,
    )
    _release_gpu()
    probe_report = _memorization_report(
        model_name, Path(probe_summary["adapter_dir"]), probe_rows
    )
    print("1-pair probe:", probe_report["summary"])
    if not probe_report["passed"]:
        raise RuntimeError(
            "1-pair probe failed, so the 32-pair run was not started. "
            + probe_report["summary"]
        )
    _release_gpu()

    summary = _train_rows(
        subset,
        output_dir,
        model_name=model_name,
        seed=seed,
        max_steps=max_steps,
        gradient_accumulation_steps=4,
        callbacks=[_stall_callback()],
    )
    _release_gpu()
    report = _memorization_report(model_name, Path(summary["adapter_dir"]), subset)
    parsed = sum(row["parsed"] is not None for row in report["generation"])
    result = {
        "purpose": "pipeline wiring and overfit check; not a benchmark",
        "pairs": pairs,
        "pair_metrics": report["pair_metrics"],
        "generation_parse_rate": parsed / len(report["generation"]),
        "generation_label_accuracy": report["generation_label_accuracy"],
        "checkpoint_reload_verified": True,
        "probe": {"passed": True, "summary": probe_report["summary"]},
        "passed": report["passed"],
        "training": summary,
    }
    write_json(output_dir / "pilot_metrics.json", result)
    write_jsonl(output_dir / "pilot_generations.jsonl", report["generation"])
    if not result["passed"]:
        raise RuntimeError("Pilot did not overfit all " f"{pairs} pairs: {report['summary']}")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-train-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=123456)
    parser.add_argument("--max-steps", type=int, default=80)
    args = parser.parse_args(argv)
    print(json.dumps(run_pilot(
        args.paired_train_jsonl,
        args.output_dir,
        model_name=args.model_name,
        pairs=args.pairs,
        seed=args.seed,
        max_steps=args.max_steps,
    ), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
