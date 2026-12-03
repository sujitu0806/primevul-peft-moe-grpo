"""Load / save routed MoE attacker and defender adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_routed(adapter: Path | None, *, trainable: bool) -> tuple[Any, Any]:
    """Load Qwen 1.5B + LoRA-MoE, optionally from a frozen_adapter directory."""
    from three_pass.moe_pipeline import load
    model, tok = load("routed", adapter=adapter, trainable=trainable)
    # Adversary saves need a stage tag for progressive_moe_train.save_weights.
    if not hasattr(model, "_progressive_moe_stage"):
        model._progressive_moe_stage = "pass3"
    if not hasattr(model, "_progressive_moe_parent"):
        model._progressive_moe_parent = None
    return model, tok


def save_routed(model: Any, path: Path, step: int) -> None:
    from three_pass.progressive_moe_train import save_weights
    path = Path(path)
    if path.exists():
        # Allow resume-friendly unique directories from train_loop; refuse silent overwrite of files.
        raise FileExistsError(f"Refusing to overwrite existing adapter path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not hasattr(model, "_progressive_moe_stage"):
        model._progressive_moe_stage = "pass3"
    if not hasattr(model, "_progressive_moe_parent"):
        model._progressive_moe_parent = None
    save_weights(model, path, step)


def set_trainable(model: Any, flag: bool) -> None:
    for name, parameter in model.named_parameters():
        if any(key in name for key in ("router", "expert_a", "expert_b", "lora_")):
            parameter.requires_grad = flag
    model.train(flag)
