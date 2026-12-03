"""Sparse, token-routed LoRA residuals for frozen linear projections."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import reduce
import hashlib
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .train import DEFAULT_TARGET_MODULES


@dataclass(frozen=True)
class RoutingRecord:
    name: str
    logits: Tensor
    expert_ids: Tensor


_ACTIVE_ROUTING: ContextVar[list[RoutingRecord] | None] = ContextVar(
    "moe_active_routing", default=None
)


@contextmanager
def collect_routing() -> Iterator[list[RoutingRecord]]:
    """Collect just this forward's router outputs, never batch state on modules."""
    records: list[RoutingRecord] = []
    token = _ACTIVE_ROUTING.set(records)
    try:
        yield records
    finally:
        _ACTIVE_ROUTING.reset(token)


class LoRAMoELayer(nn.Module):
    """Apply exactly k low-rank expert residuals to each input token."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        name: str = "projection",
        rank: int = 2,
        num_experts: int = 8,
        top_k: int = 2,
        alpha: float | None = None,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank < 1 or not 1 <= top_k <= num_experts:
            raise ValueError("Require positive rank and 1 <= top_k <= num_experts")
        if alpha is not None and (not math.isfinite(alpha) or alpha <= 0):
            raise ValueError("alpha must be positive and finite")
        if type(base) is not nn.Linear or not base.weight.is_floating_point():
            raise TypeError("LoRA-MoE requires standard unquantized torch.nn.Linear")
        self.base = base
        self.base.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.name = name
        self.rank = rank
        self.num_experts = num_experts
        self.top_k = top_k
        self.scale = float(alpha if alpha is not None else 2 * rank) / rank
        self.dropout = nn.Dropout(dropout)

        # Keep adapter/optimizer weights in FP32, including in a BF16 base.
        factory = {"device": base.weight.device, "dtype": torch.float32}
        self.router = nn.Linear(self.in_features, num_experts, bias=False, **factory)
        self.expert_a = nn.Parameter(torch.empty(num_experts, rank, self.in_features, **factory))
        self.expert_b = nn.Parameter(torch.zeros(num_experts, self.out_features, rank, **factory))
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.expert_a, -bound, bound)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)

    def forward(self, hidden: Tensor) -> Tensor:
        base_output = self.base(hidden)
        tokens = hidden.reshape(-1, self.in_features)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            logits = F.linear(tokens.float(), self.router.weight.float())
            top_logits, expert_ids = logits.topk(self.top_k, dim=-1)
            weights = F.softmax(top_logits, dim=-1)

        # Only the list append differs when a non-reentrant checkpoint recomputes
        # a forward in backward. The tensor operation graph is the same.
        active = _ACTIVE_ROUTING.get()
        if active is not None:
            active.append(RoutingRecord(self.name, logits, expert_ids))

        inputs = self.dropout(tokens)
        flat_experts = expert_ids.reshape(-1)
        # A single grouped dispatch per layer avoids per-expert GPU sync from
        # torch.where/nonzero. All output indices for any one expert are unique.
        order = torch.argsort(flat_experts, stable=True)
        counts = (flat_experts.unsqueeze(-1) == torch.arange(
            self.num_experts, device=flat_experts.device
        )).sum(dim=0).tolist()
        routing_weights = weights.reshape(-1)
        a = self.expert_a.to(inputs.dtype)
        b = self.expert_b.to(inputs.dtype)
        delta = base_output.new_zeros((tokens.shape[0], self.out_features))
        offset = 0
        for expert, count in enumerate(counts):
            if not count:
                continue
            slots = order[offset:offset + count]
            token_indices = torch.div(slots, self.top_k, rounding_mode="floor")
            code = F.linear(inputs.index_select(0, token_indices), a[expert])
            update = F.linear(code, b[expert])
            gain = routing_weights.index_select(0, slots).to(update.dtype).unsqueeze(-1)
            delta.index_add_(0, token_indices, (update * gain * self.scale).to(delta.dtype))
            offset += count
        return base_output + delta.reshape_as(base_output)


def _mask_for(record: RoutingRecord, attention_mask: Tensor | None) -> Tensor | None:
    if attention_mask is None:
        return None
    mask = attention_mask.reshape(-1).to(device=record.logits.device, dtype=torch.bool)
    if mask.numel() != record.logits.shape[0]:
        raise ValueError(f"attention mask does not match router token count for {record.name}")
    return mask


def routing_aux_loss(records: Sequence[RoutingRecord], attention_mask: Tensor | None = None) -> Tensor:
    """Mean E*sum(dispatch_fraction*mean_full_softmax) across projections."""
    if not records:
        raise ValueError("No routing records were collected")
    layer_losses = []
    for record in records:
        probs = F.softmax(record.logits, dim=-1)
        n_experts = probs.shape[-1]
        one_hot = F.one_hot(record.expert_ids, n_experts).sum(dim=1).to(probs.dtype)
        mask = _mask_for(record, attention_mask)
        if mask is None:
            valid_tokens = max(1, probs.shape[0])
        else:
            keep = mask.unsqueeze(-1)
            probs = probs * keep
            one_hot = one_hot * keep
            valid_tokens = mask.sum().clamp_min(1)
        mean_prob = probs.sum(dim=0) / valid_tokens
        fraction = one_hot.sum(dim=0) / (valid_tokens * record.expert_ids.shape[-1])
        layer_losses.append(n_experts * (fraction * mean_prob).sum())
    return torch.stack(layer_losses).mean()


def routing_counts(
    records: Sequence[RoutingRecord], attention_mask: Tensor | None = None
) -> dict[str, Tensor]:
    """Dispatch counts, shape [expert], excluding masked positions."""
    totals: dict[str, Tensor] = {}
    for record in records:
        n_experts = record.logits.shape[-1]
        counts = F.one_hot(record.expert_ids, n_experts).sum(dim=1)
        mask = _mask_for(record, attention_mask)
        if mask is not None:
            counts = counts * mask.unsqueeze(-1)
        counts = counts.sum(dim=0)
        if record.name in totals:
            totals[record.name] = totals[record.name] + counts
        else:
            totals[record.name] = counts
    return totals


def _projections(model: nn.Module, target_modules: Sequence[str]) -> dict[str, nn.Linear]:
    if not target_modules:
        raise ValueError("At least one target module is required")
    targets = set(target_modules)
    found: dict[str, nn.Linear] = {}
    for name, child in model.named_modules():
        if name.rsplit(".", 1)[-1] in targets:
            if type(child) is not nn.Linear or not child.weight.is_floating_point():
                raise TypeError(f"Target {name!r} is not a stock unquantized torch.nn.Linear")
            found[name] = child
    missing = targets - {name.rsplit(".", 1)[-1] for name in found}
    if missing:
        raise ValueError(f"No suitable projections for: {sorted(missing)}")
    return found


def plan_rank_match(
    model: nn.Module,
    *,
    reference_rank: int = 16,
    num_experts: int = 8,
    target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
) -> dict[str, Any]:
    """Match full trainable parameter budget (experts plus routers), not active count.

    Start all projections at the largest common rank below the target, then
    solve a small subset-sum problem for which projections get one more rank.
    If even rank one is above budget, report that fact instead of hiding it.
    """
    if reference_rank < 1 or num_experts < 1:
        raise ValueError("reference_rank and num_experts must be positive")
    targets = _projections(model, target_modules)
    width = {name: module.in_features + module.out_features for name, module in targets.items()}
    names = sorted(width, key=lambda name: hashlib.sha256(name.encode()).digest())
    unit = num_experts * sum(width.values())
    budget = reference_rank * sum(width.values())
    router_parameters = num_experts * sum(module.in_features for module in targets.values())
    base_rank = max(1, (budget - router_parameters) // unit)
    ranks = {name: base_rank for name in names}
    extra_budget = budget - router_parameters - base_rank * unit
    if extra_budget > 0:
        increment = {name: num_experts * width[name] for name in names}
        divisor = reduce(math.gcd, increment.values())
        sizes = [increment[name] // divisor for name in names]
        if sum(sizes) <= 250_000:
            reachable = [1]
            for size in sizes:
                reachable.append(reachable[-1] | (reachable[-1] << size))
            floor = extra_budget // divisor
            lower = (reachable[-1] & ((1 << (floor + 1)) - 1)).bit_length() - 1
            step = (reachable[-1] >> (floor + 1))
            upper = floor + 1 + (step & -step).bit_length() - 1 if step else lower
            remaining = min((lower, upper), key=lambda n: abs(n * divisor - extra_budget))
            for i in range(len(names) - 1, -1, -1):
                if not (reachable[i] & (1 << remaining)):
                    ranks[names[i]] += 1
                    remaining -= sizes[i]
        else:
            # Unusual custom widths with relatively prime sizes: bound memory.
            residual = extra_budget
            for name in sorted(names, key=lambda key: -increment[key]):
                size = increment[name]
                if abs(residual - size) < abs(residual):
                    ranks[name] += 1
                    residual -= size
    expert_parameters = num_experts * sum(ranks[name] * width[name] for name in ranks)
    total = expert_parameters + router_parameters
    return {
        "ranks": dict(sorted(ranks.items())),
        "reference_rank": reference_rank,
        "reference_trainable": budget,
        "moe_trainable": total,
        "router_parameters": router_parameters,
        "expert_parameters": expert_parameters,
        "relative_difference": (total - budget) / budget,
    }


def inject_moe(
    model: nn.Module,
    *,
    rank: int | Mapping[str, int] = 2,
    num_experts: int = 8,
    top_k: int = 2,
    alpha: float | None = None,
    dropout: float = 0.05,
    target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
) -> dict[str, Any]:
    """Freeze the base and install independent sparse LoRA residuals in place."""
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
        replacement = LoRAMoELayer(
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


def _adapter_parameters(model: nn.Module) -> dict[str, Tensor]:
    params = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRAMoELayer):
            prefix = f"{name}." if name else ""
            params[prefix + "expert_a"] = module.expert_a
            params[prefix + "expert_b"] = module.expert_b
            params[prefix + "router.weight"] = module.router.weight
    if not params:
        raise ValueError("No LoRA-MoE adapter parameters found")
    return params


def adapter_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Portable state with no frozen base weights."""
    return {name: value.detach().to(device="cpu", copy=True).contiguous()
            for name, value in _adapter_parameters(model).items()}


@torch.no_grad()
def load_adapter_state_dict(model: nn.Module, state: Mapping[str, Tensor]) -> None:
    """Strictly restore an adapter only after validating the entire state."""
    params = _adapter_parameters(model)
    if set(params) != set(state):
        raise ValueError(f"Adapter keys do not match: missing={sorted(set(params) - set(state))}; "
                         f"unexpected={sorted(set(state) - set(params))}")
    for name, value in state.items():
        if not isinstance(value, Tensor) or not value.is_floating_point() or value.shape != params[name].shape:
            raise ValueError(f"Invalid adapter tensor for {name}")
    for name, value in state.items():
        params[name].copy_(value)
