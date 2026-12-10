"""GPU-resident top-k LoRA-MoE with the original adapter checkpoint layout."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .moe import LoRAMoELayer, RoutingRecord, _ACTIVE_ROUTING, _projections
from .train import DEFAULT_TARGET_MODULES


class FastLoRAMoELayer(LoRAMoELayer):
    """Use two compact low-rank GEMMs instead of expert-specific Python loops.

    Top-k gates still determine which experts contribute. Work is dense only
    in the small expert-by-rank latent: no token counts come back to the host,
    and no token-by-expert-by-output activation is materialized.
    """

    def forward(self, hidden: Tensor) -> Tensor:
        base_output = self.base(hidden)
        tokens = hidden.reshape(-1, self.in_features)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            logits = F.linear(tokens.float(), self.router.weight.float())
            top_logits, expert_ids = logits.topk(self.top_k, dim=-1)
            weights = F.softmax(top_logits, dim=-1)

        active = _ACTIVE_ROUTING.get()
        if active is not None:
            active.append(RoutingRecord(self.name, logits, expert_ids))

        inputs = self.dropout(tokens)
        compact_size = self.num_experts * self.rank
        a = self.expert_a.to(inputs.dtype).reshape(compact_size, self.in_features)
        latents = F.linear(inputs, a).reshape(-1, self.num_experts, self.rank)
        selected = expert_ids.unsqueeze(-1).expand(-1, -1, self.rank)
        chosen = latents.gather(1, selected) * weights.to(latents.dtype).unsqueeze(-1)
        # Gathering the chosen latents before weighting keeps an inactive
        # expert's overflowing FP16 activation from contaminating via 0*inf.
        gated = latents.new_zeros(latents.shape).scatter(1, selected, chosen).reshape(-1, compact_size)
        b = self.expert_b.to(inputs.dtype).transpose(0, 1).reshape(self.out_features, compact_size)
        delta = F.linear(gated, b) * self.scale
        return base_output + delta.reshape_as(base_output).to(base_output.dtype)


def inject_fast_moe(
    model: nn.Module,
    *,
    rank: int | Mapping[str, int] = 2,
    num_experts: int = 8,
    top_k: int = 2,
    alpha: float | None = None,
    dropout: float = 0.05,
    target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
) -> dict[str, Any]:
    """Freeze the base and install the fast experts with original state keys."""
    targets = _projections(model, target_modules)
    if isinstance(rank, Mapping):
        if set(rank) != set(targets):
            raise ValueError("Saved rank-map module names do not match this base model")
        ranks = dict(rank)
    else:
        ranks = dict.fromkeys(targets, rank)
    if any(type(value) is not int or value < 1 for value in ranks.values()):
        raise ValueError("Every target rank must be a positive integer")
    if not 1 <= top_k <= num_experts:
        raise ValueError("Require 1 <= top_k <= num_experts")
    if not math.isfinite(dropout) or not 0 <= dropout <= 1:
        raise ValueError("dropout must be in [0, 1]")
    if alpha is not None and (not math.isfinite(alpha) or alpha <= 0):
        raise ValueError("alpha must be positive and finite")

    model.requires_grad_(False)
    for name, module in targets.items():
        parent, _, attr = name.rpartition(".")
        owner = model.get_submodule(parent) if parent else model
        replacement = FastLoRAMoELayer(
            module, name=name, rank=ranks[name], num_experts=num_experts, top_k=top_k,
            alpha=alpha, dropout=dropout,
        )
        replacement.train(module.training)
        setattr(owner, attr, replacement)

    router_parameters = num_experts * sum(module.in_features for module in targets.values())
    total = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return {
        "ranks": dict(sorted(ranks.items())),
        "num_experts": num_experts,
        "top_k": top_k,
        "alpha": alpha,
        "dropout": dropout,
        "moe_trainable": total,
        "router_parameters": router_parameters,
        "expert_parameters": total - router_parameters,
        "total_parameters": sum(param.numel() for param in model.parameters()),
        "target_modules": list(target_modules),
        "num_projections": len(targets),
    }
