"""Reward and GRPO loss for paired YES/NO decisions on fixed labeled examples."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def group_rewards(actions: Tensor, labels: Tensor, joint_bonus: float = 0.0) -> Tensor:
    """Score each sampled pair of binary verdicts; 1 means YES, 0 means NO.

    ``actions`` has shape [batch, group, 2], and ``labels`` has shape [batch, 2].
    Both conditions give 1/2 per correct verdict. Only the joint condition
    gives an additional bonus for getting both verdicts right.
    """
    if actions.ndim != 3 or actions.shape[0] == 0 or actions.shape[1] < 2 or actions.shape[2] != 2:
        raise ValueError("actions must have shape [batch >= 1, group >= 2, 2].")
    if labels.shape != (actions.shape[0], 2):
        raise ValueError("labels must have shape [batch, 2] matching actions.")
    if actions.dtype != torch.long or labels.dtype != torch.long or actions.device != labels.device:
        raise ValueError("actions and labels must be long tensors on the same device.")
    if not math.isfinite(joint_bonus) or joint_bonus < 0:
        raise ValueError("joint_bonus must be finite and nonnegative.")
    # On accelerators, ingested labels and the binary sampler establish this
    # invariant upstream. Avoid synchronizing the device on every update.
    if actions.device.type == "cpu" and (bool(((actions != 0) & (actions != 1)).any())
                                          or bool(((labels != 0) & (labels != 1)).any())):
        raise ValueError("actions and labels must contain only the binary verdict IDs 0 and 1.")
    correct = actions == labels[:, None, :]
    rewards = correct.to(dtype=torch.float32).mean(dim=-1)
    if joint_bonus:
        rewards = rewards + joint_bonus * correct.all(dim=-1).to(dtype=rewards.dtype)
    return rewards


def _check_group_tensor(name: str, values: Tensor) -> None:
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] < 2 or not values.is_floating_point():
        raise ValueError(f"{name} must be a floating tensor of shape [batch >= 1, group >= 2].")


def _working_dtype(*tensors: Tensor) -> torch.dtype:
    return torch.float64 if any(t.dtype == torch.float64 for t in tensors) else torch.float32


def group_advantages(rewards: Tensor, eps: float = 1e-4) -> Tensor:
    """Compute detached reward z-scores independently within each rollout group.

    Use population standard deviation and a stabilizer. A constant-reward
    group maps to zero advantages, including when a policy already gets all
    sampled verdicts right.
    """
    _check_group_tensor("rewards", rewards)
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive.")
    values = rewards.detach().to(dtype=_working_dtype(rewards))
    # Center relative to the first rollout before the reduction; identical
    # float values then give exactly zero, regardless of the group size.
    shifted = values - values[:, :1]
    centered = shifted - shifted.mean(dim=-1, keepdim=True)
    sigma = shifted.std(dim=-1, correction=0, keepdim=True)
    return centered / (sigma + eps)


def clipped_grpo_loss(
    log_probs: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    clip_eps: float = 0.2,
    ref_log_probs: Tensor | None = None,
    beta: float = 0.0,
) -> Tensor:
    """Minimize the negative clipped surrogate plus optional sampled reference KL.

    Each [batch, group] element is one paired action: the log probability is
    the sum of the two sampled verdict log probabilities, not their mean.
    Gradients flow only through current-policy ``log_probs``. If requested,
    the KL term is the sampled k3 estimate (exactly zero when the reference
    and current log probabilities match).
    """
    _check_group_tensor("log_probs", log_probs)
    if not math.isfinite(clip_eps) or not 0 < clip_eps < 1:
        raise ValueError("clip_eps must be finite and strictly between 0 and 1.")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative.")
    if beta and ref_log_probs is None:
        raise ValueError("ref_log_probs is required when beta is nonzero.")

    others = [("old_log_probs", old_log_probs), ("advantages", advantages)]
    if ref_log_probs is not None:
        others.append(("ref_log_probs", ref_log_probs))
    for name, values in others:
        if values.shape != log_probs.shape or values.device != log_probs.device or not values.is_floating_point():
            raise ValueError(f"{name} must match log_probs shape and device and have floating dtype.")

    dtype = _working_dtype(log_probs, *(values for _, values in others))
    current = log_probs.to(dtype=dtype)
    adv = advantages.detach().to(dtype=dtype)
    log_ratio = current - old_log_probs.detach().to(dtype=dtype)
    # Algebraically equivalent to min(r*A, clamp(r, 1-eps, 1+eps)*A).
    # Clip in log space before exponentiation wherever clipping is active.
    effective = torch.where(adv > 0, log_ratio.clamp(max=math.log1p(clip_eps)),
                            log_ratio.clamp(min=math.log1p(-clip_eps)))
    effective = torch.where(adv == 0, 0.0, effective)
    loss = -(effective.exp() * adv)
    if beta:
        assert ref_log_probs is not None
        log_ref_ratio = ref_log_probs.detach().to(dtype=dtype) - current
        loss = loss + beta * (log_ref_ratio.expm1() - log_ref_ratio)
    return loss.mean()
