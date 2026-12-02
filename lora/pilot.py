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
from .train import TrainConfig, read_examples, train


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


def run_pilot(
    paired_train_jsonl: Path,
    output_dir: Path,
    *,
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    pairs: int = 32,
    seed: int = 123456,
    max_steps: int = 80,
) -> dict[str, Any]:
    subset = select_pairs(read_examples(paired_train_jsonl), pairs=pairs, seed=seed)
    subset_path = output_dir / "pilot_32_pairs.jsonl"
    write_jsonl(subset_path, subset)
    summary = train(TrainConfig(
        pass_id="pilot",
        model_name=model_name,
        train_jsonl=str(subset_path),
        validation_jsonl=str(subset_path),
        output_dir=str(output_dir),
        seed=seed,
        max_length=4096,
        max_steps=max_steps,
        lora_dropout=0.0,
        lr_scheduler_type="constant",
        warmup_ratio=0.0,
        load_best_model_at_end=False,
        train_batch_size=1,
        eval_batch_size=1,
        # One example per step was overwriting the previous example's YES/NO.
        gradient_accumulation_steps=8,
        eval_steps=20,
        save_steps=20,
        logging_steps=10,
    ))

    model, tokenizer = load_model(model_name, Path(summary["adapter_dir"]))
    scored = score_detection_rows(model, tokenizer, subset, max_total_tokens=4096)
    pair_report = paired_metrics(scored)
    generation = []
    for row in subset:
        response, truncated = generate_response(
            model,
            tokenizer,
            DETECTION_TASK,
            row["func"],
            max_input_tokens=4096,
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
    parsed = sum(row["parsed"] is not None for row in generation)
    correct = sum(row["parsed"] == int(row["label"]) for row in generation)
    counts = pair_report["counts"]
    result = {
        "purpose": "pipeline wiring and overfit check; not a benchmark",
        "pairs": pairs,
        "pair_metrics": pair_report,
        "generation_parse_rate": parsed / len(generation),
        "generation_label_accuracy": correct / len(generation),
        "checkpoint_reload_verified": True,
        "passed": counts["P-C"] == pairs and correct == len(generation),
        "training": summary,
    }
    write_json(output_dir / "pilot_metrics.json", result)
    write_jsonl(output_dir / "pilot_generations.jsonl", generation)
    if not result["passed"]:
        raise RuntimeError(
            "Pilot did not overfit all "
            f"{pairs} pairs: P-C={counts['P-C']}, P-V={counts['P-V']}, "
            f"P-B={counts['P-B']}, P-R={counts['P-R']}; "
            f"generated labels {correct}/{len(generation)}."
        )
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
