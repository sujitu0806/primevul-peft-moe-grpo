"""Read fixed PrimeVul pairs and encode their two closed-set verdict options."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import TYPE_CHECKING, Any, Sequence

from .contracts import DETECTION_TASK, detection_target
from .data import Pair
from .evaluate import _fit_function_for_completions, _render_full_ids

if TYPE_CHECKING:
    import torch


# Action index follows the corresponding detection label, not presentation order.
VERDICTS = ("NO", "YES")


def load_pairs(
    path: Path, *, limit: int | None = None, seed: int = 123456, split: str = "train",
) -> list[Pair]:
    """Read a prepared paired detection shard; keep vulnerable then benign.

    Defaulting to the training split prevents accidental use of labeled held-out
    rows by a caller preparing a training batch. Explicit split names are useful
    for independent evaluation. Splits are verified from the rows, not filenames.
    A limit is sampled reproducibly only after validating every pair in the shard.
    """
    path = Path(path)
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unknown paired split {split!r}")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Pair limit must be a positive integer")
    grouped: dict[str, dict[int, dict[str, Any]]] = {}
    with path.open(encoding="utf-8") as source:
        for lineno, line in enumerate(source, 1):
            if not line.strip():
                continue
            location = f"{path}:{lineno}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            if row.get("task") != DETECTION_TASK or row.get("split") != split:
                raise ValueError(f"{location}: expected a detection row from split {split!r}")
            pair_id, label, func = row.get("pair_id"), row.get("label"), row.get("func")
            if not isinstance(pair_id, str) or not pair_id.strip():
                raise ValueError(f"{location}: expected a nonempty pair_id")
            if type(label) is not int or label not in (0, 1):
                raise ValueError(f"{location}: expected integer detection label 0 or 1")
            if not isinstance(func, str) or not func.strip() or row.get("idx") is None:
                raise ValueError(f"{location}: expected nonempty function source and idx")
            if row.get("target_text") != detection_target(label):
                raise ValueError(f"{location}: target_text is inconsistent with the detection label")
            members = grouped.setdefault(pair_id, {})
            if label in members:
                raise ValueError(f"{location}: pair {pair_id!r} repeats detection label {label}")
            members[label] = row
    if not grouped:
        raise ValueError(f"{path}: no detection pairs from split {split!r}")
    for pair_id, members in grouped.items():
        if set(members) != {0, 1}:
            raise ValueError(f"{path}: pair {pair_id!r} must contain one vulnerable and one benign row")
    chosen = sorted(grouped)
    if limit is not None and limit > len(chosen):
        raise ValueError(f"Requested {limit} pairs but split {split!r} only has {len(chosen)}")
    if limit is not None and limit < len(chosen):
        chosen = sorted(random.Random(seed).sample(chosen, limit))
    return [Pair(pair_id, grouped[pair_id][1], grouped[pair_id][0]) for pair_id in chosen]


@dataclass(frozen=True)
class EncodedCompletion:
    input_ids: tuple[int, ...]
    completion_start: int


@dataclass(frozen=True)
class EncodedFunction:
    options: tuple[EncodedCompletion, EncodedCompletion]
    label: int
    truncated: bool
    idx: Any
    pair_id: str | None
    example_id: str | None


@dataclass(frozen=True)
class EncodedPair:
    pair_id: str
    options: tuple[tuple[EncodedCompletion, EncodedCompletion], tuple[EncodedCompletion, EncodedCompletion]]
    labels: tuple[int, int]
    truncated: tuple[bool, bool]


def encode_function(tokenizer: Any, row: dict[str, Any], *, max_length: int) -> EncodedFunction:
    """Encode one labeled detection row without exposing metadata to the model."""
    if type(max_length) is not int or max_length < 2:
        raise ValueError("max_length must be an integer greater than one")
    label = row.get("label")
    if type(label) is not int or label not in (0, 1) or row.get("idx") is None:
        raise ValueError("Expected a detection row with a binary label and idx")
    if "task" in row and row["task"] != DETECTION_TASK:
        raise ValueError("Cannot encode a non-detection task for verdict scoring")
    func, short = _fit_function_for_completions(
        tokenizer, DETECTION_TASK, row.get("func"), VERDICTS,
        cwe=None, max_total_tokens=max_length,
    )
    options = []
    for verdict in VERDICTS:
        tokens, start = _render_full_ids(tokenizer, DETECTION_TASK, func, verdict, cwe=None)
        if not 0 < start < len(tokens) <= max_length:
            raise ValueError(f"Invalid completion boundary for function {row['idx']!r}")
        options.append(EncodedCompletion(tuple(tokens), start))
    if options[0].input_ids == options[1].input_ids:
        raise ValueError("Tokenizer did not distinguish NO from YES")
    return EncodedFunction((options[0], options[1]), label, short, row["idx"],
                           row.get("pair_id"), row.get("example_id"))


def encode_pairs(tokenizer: Any, pairs: Sequence[Pair], *, max_length: int) -> list[EncodedPair]:
    """Encode candidates once, honoring the evaluator's prompt, truncation and EOS."""
    if type(max_length) is not int or max_length < 2:
        raise ValueError("max_length must be an integer greater than one")
    encoded = []
    for pair in pairs:
        if (pair.vulnerable.get("label"), pair.fixed.get("label")) != (1, 0):
            raise ValueError(f"Pair {pair.pair_id!r} must be ordered vulnerable then benign")
        vulnerable = encode_function(tokenizer, pair.vulnerable, max_length=max_length)
        fixed = encode_function(tokenizer, pair.fixed, max_length=max_length)
        encoded.append(EncodedPair(pair.pair_id, (vulnerable.options, fixed.options), (1, 0),
                                   (vulnerable.truncated, fixed.truncated)))
    return encoded


@dataclass(frozen=True)
class PairBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    completion_mask: torch.Tensor
    labels: torch.Tensor
    score_rows: torch.Tensor
    score_cols: torch.Tensor
    score_targets: torch.Tensor


def pair_batch(encoded_pairs: Sequence[EncodedPair], pad_token_id: int, device: Any) -> PairBatch:
    """Right pad [pair, member, verdict] in lexicographic order to [B*4, L].

    `completion_mask` marks actual target positions in input coordinates.
    `score_cols` instead refers to the preceding causal prediction positions.
    Summing selected token log-probabilities by `score_rows` and reshaping to
    [B, 2, 2] gives the sequence log-probabilities in (NO, YES) order.
    """
    if not encoded_pairs:
        raise ValueError("A batch needs at least one encoded pair")
    flat = [option for pair in encoded_pairs for member in pair.options for option in member]
    return _batch(flat, [pair.labels for pair in encoded_pairs], pad_token_id, device)


def function_batch(encoded_functions: Sequence[EncodedFunction], pad_token_id: int, device: Any) -> PairBatch:
    """Use the same coordinates as `pair_batch`, with [B*2, L] and [B] labels."""
    if not encoded_functions:
        raise ValueError("A batch needs at least one encoded function")
    flat = [option for function in encoded_functions for option in function.options]
    return _batch(flat, [function.label for function in encoded_functions], pad_token_id, device)


def _batch(
    flat: Sequence[EncodedCompletion], labels: Sequence[Any], pad_token_id: int, device: Any,
) -> PairBatch:
    import torch

    if type(pad_token_id) is not int or pad_token_id < 0:
        raise ValueError("pad_token_id must be a nonnegative integer")
    maximum = max(len(option.input_ids) for option in flat)
    input_rows, attention, completion = [], [], []
    score_rows, score_cols, score_targets = [], [], []
    for row, option in enumerate(flat):
        length, start = len(option.input_ids), option.completion_start
        padding = maximum - length
        input_rows.append(option.input_ids + (pad_token_id,) * padding)
        attention.append([1] * length + [0] * padding)
        completion.append([False] * start + [True] * (length - start) + [False] * padding)
        score_rows.extend([row] * (length - start))
        score_cols.extend(range(start - 1, length - 1))
        score_targets.extend(option.input_ids[start:])
    return PairBatch(
        input_ids=torch.tensor(input_rows, dtype=torch.long, device=device),
        attention_mask=torch.tensor(attention, dtype=torch.long, device=device),
        completion_mask=torch.tensor(completion, dtype=torch.bool, device=device),
        labels=torch.tensor(labels, dtype=torch.long, device=device),
        score_rows=torch.tensor(score_rows, dtype=torch.long, device=device),
        score_cols=torch.tensor(score_cols, dtype=torch.long, device=device),
        score_targets=torch.tensor(score_targets, dtype=torch.long, device=device),
    )
