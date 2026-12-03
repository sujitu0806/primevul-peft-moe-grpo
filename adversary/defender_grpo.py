"""Defender YES/NO GRPO on PrimeVul + attacker-labeled mix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from three_pass.pair_grpo_data import encode_function, function_batch
from three_pass.pair_grpo_objective import clipped_grpo_loss, group_advantages
from three_pass.pair_grpo_run import score_verdicts
from .rewards import defender_reward


@dataclass
class DefenderStepStats:
    mean_reward: float
    accuracy: float
    loss: float


def defender_step(
    model: Any,
    tokenizer: Any,
    batch: Sequence[dict[str, Any]],
    *,
    optimizer: Any,
    group_size: int = 2,
    clip_eps: float = 0.2,
    max_length: int = 2048,
) -> DefenderStepStats:
    """Sample G YES/NO verdicts per function and apply GRPO."""
    if group_size < 2:
        raise ValueError("Defender GRPO requires group_size >= 2")
    device = next(model.parameters()).device
    encoded = [
        encode_function(
            tokenizer,
            {
                "func": row["func"],
                "label": int(row["label"]),
                "idx": row.get("idx", i),
                "task": "detection",
                "target_text": "YES" if int(row["label"]) else "NO",
            },
            max_length=max_length,
        )
        for i, row in enumerate(batch)
    ]
    labels = torch.tensor([int(row["label"]) for row in batch], dtype=torch.long, device=device)
    fb = function_batch(encoded, tokenizer.pad_token_id, device)

    was_training = model.training
    model.eval()
    with torch.no_grad():
        logp = score_verdicts(model, fb)  # [B,2] = (NO, YES)
        uniforms = torch.rand((len(batch), group_size), device=device)
        actions = (uniforms < logp[:, None, 1].exp()).long()
        rewards = torch.zeros(len(batch), group_size, device=device)
        for i in range(len(batch)):
            for j in range(group_size):
                rewards[i, j] = defender_reward(
                    prediction_vulnerable=bool(actions[i, j].item()),
                    label_vulnerable=bool(labels[i].item()),
                )
        expanded = logp[:, None, :].expand(-1, group_size, -1)
        old_logps = expanded.gather(-1, actions.unsqueeze(-1)).squeeze(-1).detach()

    advantages = group_advantages(rewards)
    model.train(True)
    optimizer.zero_grad(set_to_none=True)
    logp_new = score_verdicts(model, fb)
    expanded_new = logp_new[:, None, :].expand(-1, group_size, -1)
    new_logps = expanded_new.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    loss = clipped_grpo_loss(new_logps, old_logps, advantages, clip_eps=clip_eps)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    optimizer.step()
    model.train(was_training)

    acc = float((actions == labels[:, None]).float().mean().cpu())
    return DefenderStepStats(
        mean_reward=float(rewards.mean().cpu()),
        accuracy=acc,
        loss=float(loss.detach().cpu()),
    )
