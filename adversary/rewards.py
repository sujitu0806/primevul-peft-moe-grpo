"""Deterministic scalar rewards for attacker and defender."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AttackerOutcome:
    parses: bool
    changed: bool
    cwe_hit: bool
    defender_says_vulnerable: bool | None


def attacker_reward(outcome: AttackerOutcome) -> float:
    """Rule rewards from the locked plan.

    -1.0 unparseable / empty / unchanged
    -0.5 parses but tools miss target CWE
    +0.5 tools hit and defender catches (YES)
    +1.5 tools hit and defender misses (NO)
    """
    if not outcome.parses or not outcome.changed:
        return -1.0
    if not outcome.cwe_hit:
        return -0.5
    if outcome.defender_says_vulnerable is None:
        raise ValueError("defender_says_vulnerable is required when cwe_hit is True")
    return 0.5 if outcome.defender_says_vulnerable else 1.5


def defender_reward(*, prediction_vulnerable: bool, label_vulnerable: bool) -> float:
    """+1 correct YES/NO, -1 wrong."""
    return 1.0 if bool(prediction_vulnerable) == bool(label_vulnerable) else -1.0
