"""Evaluate progressive LoRA checkpoints without using test data for selection."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Sequence

from .artifacts import write_csv, write_json, write_jsonl
from .contracts import CWE_TASK, DETECTION_TASK, REPAIR_TASK, build_messages, parse_cwe
from .metrics import (
    binary_metrics,
    cwe_metrics,
    normalized_yes_probability,
    paired_metrics,
    repair_similarity,
    select_fpr_threshold,
)
from .train import read_examples, render_prompt


def load_model(model_name: str, adapter: Path) -> tuple[Any, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer_source = adapter if (adapter / "tokenizer_config.json").is_file() else model_name
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
    model.eval()
    return model, tokenizer


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])


def _render_full_ids(
    tokenizer: Any,
    task: str,
    func: str,
    completion: str,
    *,
    cwe: str | None = None,
) -> tuple[list[int], int]:
    prompt = render_prompt(tokenizer, {"task": task, "func": func, "cwe": cwe})
    prompt_ids = _token_ids(tokenizer, prompt)
    messages = build_messages(
        task,
        func,
        cwe=cwe,
        include_assistant=True,
        target=completion,
    )
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    full_ids = _token_ids(tokenizer, full_text)
    prefix = 0
    for prompt_token, full_token in zip(prompt_ids, full_ids):
        if prompt_token != full_token:
            break
        prefix += 1
    if prefix < len(prompt_ids) - 1 or prefix >= len(full_ids):
        raise ValueError("Chat template does not expose a stable assistant completion boundary")
    # Retain the first EOS in the assistant suffix, but not chat template
    # separators after it (Qwen appends a newline). Ignore EOS in the prompt.
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is not None:
        try:
            full_ids = full_ids[:full_ids.index(eos_token_id, prefix) + 1]
        except ValueError:
            # A tokenizer's rendered assistant message need not contain EOS.
            pass
    return full_ids, prefix


def _fit_function_for_completions(
    tokenizer: Any,
    task: str,
    func: str,
    completions: Sequence[str],
    *,
    cwe: str | None,
    max_total_tokens: int,
) -> tuple[str, bool]:
    def fits(candidate: str) -> bool:
        return all(
            len(_render_full_ids(tokenizer, task, candidate, completion, cwe=cwe)[0])
            <= max_total_tokens
            for completion in completions
        )

    if fits(func):
        return func, False
    function_ids = _token_ids(tokenizer, func)
    low, high = 1, len(function_ids)
    best: str | None = None
    while low <= high:
        keep = (low + high) // 2
        candidate = tokenizer.decode(
            function_ids[:keep],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if fits(candidate):
            best = candidate
            low = keep + 1
        else:
            high = keep - 1
    if best is None:
        raise ValueError(f"{task} completion cannot fit in {max_total_tokens} tokens")
    return best, True


def completion_log_probabilities(
    model: Any,
    tokenizer: Any,
    items: Sequence[tuple[str, str, str, str | None]],
) -> list[float]:
    """Score assistant messages through their first EOS, if present, in FP32."""
    import torch

    prepared = [
        _render_full_ids(tokenizer, task, func, completion, cwe=cwe)
        for task, func, completion, cwe in items
    ]
    maximum = max(len(full_ids) for full_ids, _ in prepared)
    input_ids = torch.full(
        (len(prepared), maximum),
        tokenizer.pad_token_id,
        dtype=torch.long,
        device=model.device,
    )
    attention_mask = torch.zeros_like(input_ids)
    for row, (full_ids, _) in enumerate(prepared):
        input_ids[row, :len(full_ids)] = torch.tensor(full_ids, device=model.device)
        attention_mask[row, :len(full_ids)] = 1
    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    scores = []
    for row, (full_ids, completion_start) in enumerate(prepared):
        positions = torch.arange(
            completion_start - 1,
            len(full_ids) - 1,
            device=model.device,
        )
        targets = input_ids[row, completion_start:len(full_ids)]
        # Upcast only scored positions to avoid a full-sequence FP32 logits copy.
        # BF16 subtraction and accumulation can otherwise manufacture score ties.
        selected = logits[row, positions].float()
        token_log_probs = selected.gather(1, targets[:, None]).squeeze(1) - torch.logsumexp(
            selected, dim=1
        )
        scores.append(float(token_log_probs.sum().item()))
    return scores


def score_detection(
    model: Any,
    tokenizer: Any,
    func: str,
    *,
    max_total_tokens: int = 2048,
) -> float:
    used_func, _ = _fit_function_for_completions(
        tokenizer,
        DETECTION_TASK,
        func,
        ("YES", "NO"),
        cwe=None,
        max_total_tokens=max_total_tokens,
    )
    yes, no = completion_log_probabilities(model, tokenizer, [
        (DETECTION_TASK, used_func, "YES", None),
        (DETECTION_TASK, used_func, "NO", None),
    ])
    return normalized_yes_probability(yes, no)


def score_detection_rows(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    *,
    max_total_tokens: int = 2048,
    batch_size: int = 4,
) -> list[dict[str, Any]]:
    predictions = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        fitted = [
            _fit_function_for_completions(
                tokenizer,
                DETECTION_TASK,
                row["func"],
                ("YES", "NO"),
                cwe=None,
                max_total_tokens=max_total_tokens,
            )
            for row in batch
        ]
        yes = completion_log_probabilities(model, tokenizer, [
            (DETECTION_TASK, func, "YES", None) for func, _ in fitted
        ])
        no = completion_log_probabilities(model, tokenizer, [
            (DETECTION_TASK, func, "NO", None) for func, _ in fitted
        ])
        for row, (_, truncated), yes_logp, no_logp in zip(batch, fitted, yes, no):
            predictions.append({
                "example_id": row.get("example_id"),
                "idx": row["idx"],
                "pair_id": row.get("pair_id"),
                "label": int(row["label"]),
                "score": normalized_yes_probability(yes_logp, no_logp),
                "truncated": truncated,
            })
    return predictions


def _detection_report(
    validation: Sequence[dict[str, Any]],
    validation_paired: Sequence[dict[str, Any]],
    test: Sequence[dict[str, Any]] | None = None,
    test_paired: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    validation_labels = [row["label"] for row in validation]
    validation_scores = [row["score"] for row in validation]
    operating_point = select_fpr_threshold(validation_labels, validation_scores)
    frozen_threshold = operating_point["threshold"]
    if frozen_threshold is None:
        frozen_threshold = 1.0 + 1e-12
    report: dict[str, Any] = {
        "threshold_source": "validation",
        "validation_at_0_5": binary_metrics(validation_labels, validation_scores),
        "validation_low_fpr_operating_point": operating_point,
        "validation_paired_at_0_5": paired_metrics(validation_paired),
    }
    if test is not None and test_paired is not None:
        test_labels = [row["label"] for row in test]
        test_scores = [row["score"] for row in test]
        report["test_at_0_5"] = binary_metrics(test_labels, test_scores)
        report["test_at_validation_threshold"] = binary_metrics(
            test_labels, test_scores, frozen_threshold
        )
        report["test_paired_at_0_5"] = paired_metrics(test_paired)
    return report


def evaluate_detection(
    model: Any,
    tokenizer: Any,
    *,
    validation_path: Path,
    validation_paired_path: Path,
    output_dir: Path,
    test_path: Path | None = None,
    test_paired_path: Path | None = None,
    max_input_tokens: int = 2048,
    batch_size: int = 4,
) -> dict[str, Any]:
    if (test_path is None) != (test_paired_path is None):
        raise ValueError("--test and --test-paired must be supplied together")
    validation = score_detection_rows(
        model,
        tokenizer,
        read_examples(validation_path),
        max_total_tokens=max_input_tokens,
        batch_size=batch_size,
    )
    validation_paired = score_detection_rows(
        model,
        tokenizer,
        read_examples(validation_paired_path),
        max_total_tokens=max_input_tokens,
        batch_size=batch_size,
    )
    test = (
        score_detection_rows(
            model,
            tokenizer,
            read_examples(test_path),
            max_total_tokens=max_input_tokens,
            batch_size=batch_size,
        )
        if test_path
        else None
    )
    test_paired = (
        score_detection_rows(
            model,
            tokenizer,
            read_examples(test_paired_path),
            max_total_tokens=max_input_tokens,
            batch_size=batch_size,
        )
        if test_paired_path
        else None
    )
    report = _detection_report(validation, validation_paired, test, test_paired)
    report["completion_scoring"] = "assistant_to_first_eos_if_present_fp32"
    report["max_input_tokens"] = max_input_tokens
    report["truncated"] = {
        "validation": sum(row["truncated"] for row in validation),
        "validation_paired": sum(row["truncated"] for row in validation_paired),
        "test": sum(row["truncated"] for row in test) if test else None,
        "test_paired": sum(row["truncated"] for row in test_paired) if test_paired else None,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "metrics.json", report)
    write_jsonl(output_dir / "validation_predictions.jsonl", validation)
    write_jsonl(output_dir / "validation_paired_predictions.jsonl", validation_paired)
    if test is not None and test_paired is not None:
        frozen_threshold = report["validation_low_fpr_operating_point"]["threshold"]
        if frozen_threshold is None:
            frozen_threshold = 1.0 + 1e-12
        write_jsonl(output_dir / "test_predictions.jsonl", test)
        write_jsonl(output_dir / "test_paired_predictions.jsonl", test_paired)
        write_csv(
            output_dir / "test_predictions.csv",
            (
                {
                    "idx": row["idx"],
                    "target": row["label"],
                    "prediction": int(row["score"] >= 0.5),
                    "vulnerability_score": row["score"],
                }
                for row in test
            ),
            ("idx", "target", "prediction", "vulnerability_score"),
        )
        write_csv(
            output_dir / "paired_test_predictions.csv",
            (
                {
                    "idx": row["idx"],
                    "target": row["label"],
                    "prediction": int(row["score"] >= 0.5),
                    "vulnerability_score": row["score"],
                    "pair_number": int(str(row["pair_id"]).rsplit("-", 1)[-1]),
                }
                for row in test_paired
            ),
            ("idx", "target", "prediction", "vulnerability_score", "pair_number"),
        )
        write_csv(
            output_dir / "test_predictions_validation_threshold.csv",
            (
                {
                    "idx": row["idx"],
                    "target": row["label"],
                    "prediction": int(row["score"] >= frozen_threshold),
                    "vulnerability_score": row["score"],
                }
                for row in test
            ),
            ("idx", "target", "prediction", "vulnerability_score"),
        )
        write_csv(
            output_dir / "paired_test_predictions_validation_threshold.csv",
            (
                {
                    "idx": row["idx"],
                    "target": row["label"],
                    "prediction": int(row["score"] >= frozen_threshold),
                    "vulnerability_score": row["score"],
                    "pair_number": int(str(row["pair_id"]).rsplit("-", 1)[-1]),
                }
                for row in test_paired
            ),
            ("idx", "target", "prediction", "vulnerability_score", "pair_number"),
        )
    return report


def _encode_prompt(
    tokenizer: Any,
    task: str,
    func: str,
    *,
    cwe: str | None,
    max_input_tokens: int,
) -> tuple[list[int], bool]:
    example = {"task": task, "func": func, "cwe": cwe}
    prompt = render_prompt(tokenizer, example)
    ids = _token_ids(tokenizer, prompt)
    if len(ids) <= max_input_tokens:
        return ids, False
    function_ids = _token_ids(tokenizer, func)
    low, high = 1, len(function_ids)
    best: list[int] | None = None
    while low <= high:
        keep = (low + high) // 2
        shortened = tokenizer.decode(
            function_ids[:keep],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        candidate = _token_ids(tokenizer, render_prompt(tokenizer, example, shortened))
        if len(candidate) <= max_input_tokens:
            best = candidate
            low = keep + 1
        else:
            high = keep - 1
    if best is None:
        raise ValueError(f"{task} prompt cannot fit in {max_input_tokens} tokens")
    return best, True


def generate_response(
    model: Any,
    tokenizer: Any,
    task: str,
    func: str,
    *,
    cwe: str | None = None,
    max_input_tokens: int = 8192,
    max_new_tokens: int,
) -> tuple[str, bool]:
    import torch

    prompt_ids, truncated = _encode_prompt(
        tokenizer,
        task,
        func,
        cwe=cwe,
        max_input_tokens=max_input_tokens,
    )
    inputs = torch.tensor([prompt_ids], device=model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(output[0, len(prompt_ids):], skip_special_tokens=True).strip()
    return response, truncated


def evaluate_cwe(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    *,
    detection_threshold: float,
    min_support: int = 20,
    policy: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    predictions = []
    for row in rows:
        detection_score = score_detection(model, tokenizer, row["func"])
        response, truncated = generate_response(
            model,
            tokenizer,
            CWE_TASK,
            row["func"],
            max_new_tokens=8,
        )
        oracle_prediction = parse_cwe(response)
        end_to_end_prediction = (
            oracle_prediction if detection_score >= detection_threshold else None
        )
        predictions.append({
            "idx": row["idx"],
            "target": row["target_text"],
            "response": response,
            "oracle_prediction": oracle_prediction,
            "end_to_end_prediction": end_to_end_prediction,
            "detection_score": detection_score,
            "truncated": truncated,
        })
    targets = [row["target"] for row in predictions]
    if policy is None:
        support = Counter(targets)
        policy = {
            "source": "validation",
            "min_support": min_support,
            "eligible_classes": sorted(
                label for label, count in support.items() if count >= min_support
            ),
            "majority_label": support.most_common(1)[0][0] if support else None,
            "support": dict(sorted(support.items())),
        }
    eligible = policy["eligible_classes"]
    majority = policy["majority_label"]
    majority_metrics = cwe_metrics(
        targets,
        [majority] * len(targets),
        min_support=min_support,
        eligible_classes=eligible,
    )
    return {
        "oracle_detection": cwe_metrics(
            targets,
            [row["oracle_prediction"] for row in predictions],
            min_support=min_support,
            eligible_classes=eligible,
        ),
        "end_to_end": cwe_metrics(
            targets,
            [row["end_to_end_prediction"] for row in predictions],
            min_support=min_support,
            eligible_classes=eligible,
        ),
        "majority_baseline": majority_metrics,
        "detection_threshold": detection_threshold,
        "policy_source": policy["source"],
    }, predictions, policy


def _source_language(row: dict[str, Any]) -> str:
    filename = str(row.get("metadata", {}).get("file_name") or "").lower()
    return "c" if filename.endswith(".c") else "cpp"


def _syntax_valid(source: str, language: str) -> bool | None:
    try:
        from tree_sitter_language_pack import get_parser
    except ImportError:
        return None
    tree = get_parser(language).parse(source.encode("utf-8"))
    return not tree.root_node.has_error


def _corpus_codebleu(
    references: Sequence[str],
    candidates: Sequence[str],
    languages: Sequence[str],
) -> float | None:
    try:
        from codebleu import calc_codebleu
    except ImportError:
        return None
    weighted = 0.0
    total = 0
    for language in sorted(set(languages)):
        indices = [index for index, value in enumerate(languages) if value == language]
        result = calc_codebleu(
            [references[index] for index in indices],
            [candidates[index] for index in indices],
            lang=language,
        )
        weighted += float(result["codebleu"]) * len(indices)
        total += len(indices)
    return weighted / total if total else None


def _activate_adapter(model: Any, adapter_name: str) -> None:
    if getattr(model, "active_adapter", None) != adapter_name:
        model.set_adapter(adapter_name)


def evaluate_repairs(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    *,
    condition: str,
    max_new_tokens: int = 2048,
    detection_threshold: float = 0.5,
    repair_adapter_name: str = "default",
    detector_adapter_name: str = "default",
    cwe_adapter_name: str = "default",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate repair generation under one condition.

    ``predicted_cwe`` is the primary pipeline: detect, predict CWE, then repair.
    A row is a hard failure (no generation) when detection misses or the predicted
    CWE does not match the gold label. Diagnostic conditions ``no_cwe``,
    ``oracle_cwe``, and ``end_to_end`` remain available but are not used by the
    default notebook flow.
    """
    if condition not in {"oracle_cwe", "predicted_cwe", "end_to_end", "no_cwe"}:
        raise ValueError("Unknown repair condition")
    predictions = []
    for row in rows:
        predicted_cwe = None
        gold_cwe = row.get("cwe")
        _activate_adapter(model, detector_adapter_name)
        original_detection_score = score_detection(model, tokenizer, row["func"])
        detected = original_detection_score >= detection_threshold
        if condition in {"predicted_cwe", "end_to_end"} and detected:
            _activate_adapter(model, cwe_adapter_name)
            response, _ = generate_response(
                model, tokenizer, CWE_TASK, row["func"], max_new_tokens=8
            )
            predicted_cwe = parse_cwe(response)
        cwe_correct = (
            predicted_cwe is not None
            and gold_cwe is not None
            and predicted_cwe == gold_cwe
        )
        if condition == "predicted_cwe":
            should_generate = detected and cwe_correct
        elif condition == "end_to_end":
            should_generate = detected
        else:
            should_generate = True
        repair_cwe = (
            gold_cwe
            if condition == "oracle_cwe"
            else predicted_cwe if condition in {"predicted_cwe", "end_to_end"} else None
        )
        if should_generate:
            _activate_adapter(model, repair_adapter_name)
            candidate, truncated = generate_response(
                model,
                tokenizer,
                REPAIR_TASK,
                row["func"],
                cwe=repair_cwe,
                max_new_tokens=max_new_tokens,
            )
        else:
            candidate, truncated = "", False
        similarity = repair_similarity(row["target_text"], candidate)
        language = _source_language(row)
        syntax_valid = _syntax_valid(candidate, language) if candidate else None
        if candidate:
            _activate_adapter(model, detector_adapter_name)
            detector_score = score_detection(model, tokenizer, candidate)
        else:
            detector_score = None
        predictions.append({
            "idx": row["idx"],
            "pair_id": row.get("pair_id"),
            "condition": condition,
            "cwe": repair_cwe,
            "gold_cwe": gold_cwe,
            "predicted_cwe": predicted_cwe,
            "detected": detected,
            "cwe_correct": cwe_correct,
            "pipeline_ready": bool(should_generate),
            "candidate": candidate,
            "reference": row["target_text"],
            "vulnerable_input": row["func"],
            "truncated": truncated,
            "generated": bool(candidate),
            "language": language,
            "syntax_valid": syntax_valid,
            "original_detection_score": original_detection_score,
            "detector_score": detector_score,
            **similarity,
        })
    count = len(predictions)
    generated_rows = [row for row in predictions if row["generated"]]
    available_syntax = [
        row["syntax_valid"] for row in generated_rows if row["syntax_valid"] is not None
    ]
    if generated_rows:
        references = [row["reference"] for row in generated_rows]
        candidates = [row["candidate"] for row in generated_rows]
        vulnerable_inputs = [row["vulnerable_input"] for row in generated_rows]
        languages = [row["language"] for row in generated_rows]
        codebleu = _corpus_codebleu(references, candidates, languages)
        identity_codebleu = _corpus_codebleu(references, vulnerable_inputs, languages)
    else:
        codebleu = None
        identity_codebleu = None
    flip_rows = [
        row
        for row in generated_rows
        if row["syntax_valid"] is not False
    ]
    metrics = {
        "condition": condition,
        "rows": count,
        "detection_threshold": detection_threshold,
        "detected": sum(row["detected"] for row in predictions),
        "detected_rate": (
            sum(row["detected"] for row in predictions) / count if count else 0.0
        ),
        "cwe_correct": sum(row["cwe_correct"] for row in predictions),
        "cwe_correct_rate": (
            sum(row["cwe_correct"] for row in predictions) / count if count else 0.0
        ),
        "pipeline_ready": sum(row["pipeline_ready"] for row in predictions),
        "pipeline_ready_rate": (
            sum(row["pipeline_ready"] for row in predictions) / count if count else 0.0
        ),
        "generated": len(generated_rows),
        "generation_coverage": len(generated_rows) / count if count else 0.0,
        "cwe_available": sum(row["cwe"] is not None for row in predictions),
        "exact_match": sum(row["exact_match"] for row in predictions) / count if count else 0.0,
        "tokenized_exact_match": (
            sum(row["tokenized_exact_match"] for row in predictions) / count if count else 0.0
        ),
        "changed_from_input_rate": (
            sum(
                row["candidate"].strip() != row["vulnerable_input"].strip()
                for row in generated_rows
            )
            / len(generated_rows)
            if generated_rows
            else 0.0
        ),
        "syntax_valid": (
            sum(available_syntax) / len(available_syntax) if available_syntax else None
        ),
        "corpus_codebleu": codebleu,
        "identity_baseline_codebleu": identity_codebleu,
        "detector_flip_rate": (
            sum(row["detector_score"] < detection_threshold for row in flip_rows)
            / len(flip_rows)
            if flip_rows
            else 0.0
        ),
        "detector_flip_denominator": len(flip_rows),
    }
    return metrics, predictions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument(
        "--detector-adapter",
        type=Path,
        help="Frozen independent detector used for repair gating and flip diagnostics",
    )
    parser.add_argument(
        "--cwe-adapter",
        type=Path,
        help="Frozen Pass 2 adapter used for predicted-CWE repair conditions",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    detection = subparsers.add_parser("detection")
    detection.add_argument("--validation", type=Path, required=True)
    detection.add_argument("--validation-paired", type=Path, required=True)
    detection.add_argument("--test", type=Path)
    detection.add_argument("--test-paired", type=Path)
    detection.add_argument("--max-input-tokens", type=int, default=2048)
    detection.add_argument("--batch-size", type=int, default=4)
    detection.add_argument("--output-dir", type=Path, required=True)

    cwe = subparsers.add_parser("cwe")
    cwe.add_argument("--examples", type=Path, required=True)
    cwe.add_argument("--detection-threshold", type=float, required=True)
    cwe.add_argument("--min-support", type=int, default=20)
    cwe.add_argument(
        "--policy",
        type=Path,
        help="Validation-derived CWE policy JSON; required for held-out test evaluation",
    )
    cwe.add_argument("--output-dir", type=Path, required=True)

    repair = subparsers.add_parser("repair")
    repair.add_argument("--examples", type=Path, required=True)
    repair.add_argument(
        "--condition",
        choices=("oracle_cwe", "predicted_cwe", "end_to_end", "no_cwe"),
        required=True,
    )
    repair.add_argument("--detection-threshold", type=float, default=0.5)
    repair.add_argument("--max-new-tokens", type=int, default=2048)
    repair.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    model, tokenizer = load_model(args.model_name, args.adapter)
    repair_adapter_name = str(getattr(model, "active_adapter", "default"))
    detector_adapter_name = repair_adapter_name
    cwe_adapter_name = repair_adapter_name
    if args.detector_adapter:
        model.load_adapter(str(args.detector_adapter), adapter_name="frozen_detector")
        detector_adapter_name = "frozen_detector"
    if args.cwe_adapter:
        model.load_adapter(str(args.cwe_adapter), adapter_name="frozen_cwe")
        cwe_adapter_name = "frozen_cwe"
    if args.command == "detection":
        result = evaluate_detection(
            model,
            tokenizer,
            validation_path=args.validation,
            validation_paired_path=args.validation_paired,
            test_path=args.test,
            test_paired_path=args.test_paired,
            max_input_tokens=args.max_input_tokens,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
        )
    elif args.command == "cwe":
        policy = (
            json.loads(args.policy.read_text(encoding="utf-8"))
            if args.policy
            else None
        )
        result, predictions, policy = evaluate_cwe(
            model,
            tokenizer,
            read_examples(args.examples),
            detection_threshold=args.detection_threshold,
            min_support=args.min_support,
            policy=policy,
        )
        write_json(args.output_dir / "metrics.json", result)
        write_json(args.output_dir / "policy.json", policy)
        write_jsonl(args.output_dir / "predictions.jsonl", predictions)
    else:
        result, predictions = evaluate_repairs(
            model,
            tokenizer,
            read_examples(args.examples),
            condition=args.condition,
            max_new_tokens=args.max_new_tokens,
            detection_threshold=args.detection_threshold,
            repair_adapter_name=repair_adapter_name,
            detector_adapter_name=detector_adapter_name,
            cwe_adapter_name=cwe_adapter_name,
        )
        write_json(args.output_dir / "metrics.json", result)
        write_jsonl(args.output_dir / "predictions.jsonl", predictions)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
