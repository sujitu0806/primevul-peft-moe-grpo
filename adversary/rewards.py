"""Binary verdict reward used by the scored defender."""


def defender_reward(*, prediction_vulnerable: bool, label_vulnerable: bool) -> float:
    """+1 correct YES/NO, -1 wrong."""
    return 1.0 if bool(prediction_vulnerable) == bool(label_vulnerable) else -1.0
