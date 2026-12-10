"""Dependency-light metrics for detection, paired evaluation, CWE, and repair."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from typing import Any, Iterable, Sequence


PAIR_OUTCOMES = ("P-C", "P-V", "P-B", "P-R")
_CODE_TOKEN = re.compile(
    r"[A-Za-z_]\w*|0[xX][0-9A-Fa-f]+|\d+(?:\.\d+)?|==|!=|<=|>=|->|&&|\|\||"
    r"<<|>>|\+\+|--|[-+*/%&|^~!=<>?:;,.()[\]{}]"
)


def normalized_yes_probability(logp_yes: float, logp_no: float) -> float:
    """Return P(YES)/(P(YES)+P(NO)) from completion log probabilities."""
    if not math.isfinite(logp_yes) or not math.isfinite(logp_no):
        raise ValueError("Label log probabilities must be finite")
    maximum = max(logp_yes, logp_no)
    yes = math.exp(logp_yes - maximum)
    no = math.exp(logp_no - maximum)
    return yes / (yes + no)


def confusion_counts(
    labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5
) -> dict[str, int]:
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    result = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for label, score in zip(labels, scores):
        if label not in (0, 1) or not math.isfinite(score):
            raise ValueError("Expected binary labels and finite scores")
        prediction = int(score >= threshold)
        result[("tp" if label else "fp") if prediction else ("fn" if label else "tn")] += 1
    return result


def binary_metrics(
    labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5
) -> dict[str, Any]:
    counts = confusion_counts(labels, scores, threshold)
    tp, fp, tn, fn = (counts[key] for key in ("tp", "fp", "tn", "fn"))
    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "counts": counts,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predicted_vulnerable": tp + fp,
    }


def select_fpr_threshold(
    labels: Sequence[int], scores: Sequence[float], max_fpr: float = 0.005
) -> dict[str, Any]:
    """Pick the lowest grouped score threshold whose realized FPR stays under the cap."""
    if not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr must be in [0, 1]")
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must be non-empty and aligned")
    negatives = sum(label == 0 for label in labels)
    positives = sum(label == 1 for label in labels)
    if not negatives or not positives:
        raise ValueError("Threshold selection requires both classes")

    grouped: dict[float, list[int]] = defaultdict(list)
    for label, score in zip(labels, scores):
        if label not in (0, 1) or not 0 <= score <= 1 or not math.isfinite(score):
            raise ValueError("Expected binary labels and finite scores in [0, 1]")
        grouped[score].append(label)

    fp = tp = 0
    threshold = math.inf
    accepted_fp = accepted_tp = 0
    for score in sorted(grouped, reverse=True):
        group = grouped[score]
        next_tp = tp + sum(group)
        next_fp = fp + len(group) - sum(group)
        if next_fp / negatives > max_fpr:
            break
        tp, fp = next_tp, next_fp
        accepted_tp, accepted_fp = tp, fp
        threshold = score
    return {
        "threshold": None if math.isinf(threshold) else threshold,
        "realized_fpr": accepted_fp / negatives,
        "fnr": (positives - accepted_tp) / positives,
        "counts": {
            "tp": accepted_tp,
            "fp": accepted_fp,
            "tn": negatives - accepted_fp,
            "fn": positives - accepted_tp,
        },
    }


def paired_metrics(
    rows: Iterable[dict[str, Any]], threshold: float = 0.5
) -> dict[str, Any]:
    pairs: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        pair_id = row.get("pair_id")
        label = row.get("label")
        score = row.get("score")
        if pair_id is None or label not in (0, 1) or not isinstance(score, (int, float)):
            raise ValueError("Each paired row needs pair_id, binary label, and numeric score")
        pairs[str(pair_id)].append((int(label), float(score)))
    if not pairs:
        raise ValueError("No paired rows were supplied")

    counts = Counter({name: 0 for name in PAIR_OUTCOMES})
    ranks = Counter({"higher": 0, "tie": 0, "lower": 0})
    outcome_lookup = {
        (1, 0): "P-C",
        (1, 1): "P-V",
        (0, 0): "P-B",
        (0, 1): "P-R",
    }
    for pair_id, values in pairs.items():
        if len(values) != 2 or {label for label, _ in values} != {0, 1}:
            raise ValueError(f"Pair {pair_id} must contain one row per label")
        by_label = dict(values)
        vulnerable, benign = by_label[1], by_label[0]
        counts[outcome_lookup[(int(vulnerable >= threshold), int(benign >= threshold))]] += 1
        ranks["higher" if vulnerable > benign else "tie" if vulnerable == benign else "lower"] += 1
    pair_count = len(pairs)
    return {
        "pairs": pair_count,
        "threshold": threshold,
        "counts": dict(counts),
        "percent": {name: 100.0 * counts[name] / pair_count for name in PAIR_OUTCOMES},
        "same_verdict": counts["P-V"] + counts["P-B"],
        "rank": dict(ranks),
        "rank_accuracy_ties_half_credit": (
            ranks["higher"] + 0.5 * ranks["tie"]
        ) / pair_count,
    }


def _class_f1(targets: Sequence[str], predictions: Sequence[str | None], label: str) -> float:
    tp = sum(target == label and prediction == label for target, prediction in zip(targets, predictions))
    fp = sum(target != label and prediction == label for target, prediction in zip(targets, predictions))
    fn = sum(target == label and prediction != label for target, prediction in zip(targets, predictions))
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


def cwe_metrics(
    targets: Sequence[str],
    predictions: Sequence[str | None],
    *,
    min_support: int = 20,
    eligible_classes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute macro-F1 over supported target classes; None predictions are misses."""
    if len(targets) != len(predictions):
        raise ValueError("targets and predictions must have the same length")
    support = Counter(targets)
    eligible = (
        sorted(set(eligible_classes))
        if eligible_classes is not None
        else sorted(label for label, count in support.items() if count >= min_support)
    )
    per_class = {
        label: {"support": support[label], "f1": _class_f1(targets, predictions, label)}
        for label in eligible
    }
    parsed = sum(prediction is not None for prediction in predictions)
    correct = sum(target == prediction for target, prediction in zip(targets, predictions))
    return {
        "rows": len(targets),
        "parsed": parsed,
        "coverage": parsed / len(targets) if targets else 0.0,
        "accuracy": correct / len(targets) if targets else 0.0,
        "min_support": min_support,
        "eligible_classes": eligible,
        "macro_f1": (
            sum(values["f1"] for values in per_class.values()) / len(per_class)
            if per_class
            else None
        ),
        "per_class": per_class,
    }


def code_tokens(source: str) -> list[str]:
    return _CODE_TOKEN.findall(source)


def repair_similarity(reference: str, candidate: str) -> dict[str, Any]:
    reference_tokens = code_tokens(reference)
    candidate_tokens = code_tokens(candidate)
    return {
        "exact_match": candidate == reference,
        "normalized_exact_match": candidate.strip() == reference.strip(),
        "tokenized_exact_match": candidate_tokens == reference_tokens,
        "reference_tokens": len(reference_tokens),
        "candidate_tokens": len(candidate_tokens),
    }
