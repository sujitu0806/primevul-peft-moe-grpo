"""Adapter-only backend for the team's progressive supervised benchmark.

Inject only into a dedicated process running the pinned progressive notebook.
Data, pilot, masking, schedule, freeze gates and test policy stay upstream.
"""

from contextlib import contextmanager
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer

from .artifacts import sha256_file, write_json
from .moe import (_adapter_parameters, adapter_state_dict, collect_routing, load_adapter_state_dict,
                  plan_rank_match, routing_aux_loss)
from .moe_fast import inject_fast_moe
from .progressive_contract import BASE, MODEL_SHA, adapter_hashes, read
from .train import DEFAULT_TARGET_MODULES


FAMILY = "progressive_top2_of8_lora_moe_v1"
WEIGHTS, CONFIG = "adapter_model.safetensors", "adapter_config.json"
STAGES = {"pilot", "pass1", "pass2", "pass3"}
AUX = .01


def _parameter_counts(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad), sum(p.numel() for p in model.parameters())


def attach_moe(base, dropout=0.05):
    """Freeze an unquantized Qwen base and attach FP32 experts+routers in-place."""
    if dropout not in (0.0, 0.05):
        raise ValueError("Expected the 0-dropout overfit pilot or 0.05-dropout main training.")
    plan = plan_rank_match(base, reference_rank=16, num_experts=8)
    info = inject_fast_moe(base, rank=plan["ranks"], num_experts=8, top_k=2, alpha=None, dropout=dropout)
    if abs(plan["relative_difference"]) > .01 or info["moe_trainable"] != plan["moe_trainable"]:
        raise ValueError("Router plus expert parameters must be within 1% of the rank-16 plain LoRA budget.")
    if {k for k, p in base.named_parameters() if p.requires_grad} != set(_adapter_parameters(base)):
        raise ValueError("Non-adapter trainable parameters detected.")
    base._progressive_moe_spec = {
        "adapter_type": FAMILY, "base_model_name_or_path": BASE, "revision": MODEL_SHA,
        "num_experts": 8, "top_k": 2, "reference_rank": 16, "alpha_over_rank": 2.,
        "dropout": float(dropout), "aux_coefficient": AUX, "rank_map": info["ranks"],
        "target_modules": list(DEFAULT_TARGET_MODULES), "reference_trainable": plan["reference_trainable"],
        "moe_trainable": info["moe_trainable"], "router_parameters": info["router_parameters"],
    }
    base.get_nb_trainable_parameters = MethodType(_parameter_counts, base)
    return dict(base._progressive_moe_spec)


def read_weights(model, path, expected_pass=None):
    """Validate metadata, hash and FP32 tensor shapes without touching model parameters."""
    path = Path(path)
    hashes = adapter_hashes(path)
    spec, meta = model._progressive_moe_spec, read(path / CONFIG)
    if any(meta.get(k) != value for k, value in spec.items()):
        raise ValueError("Adapter architecture, routing, dropout, or model revision does not match.")
    if (meta.get("weights_sha256") != hashes[WEIGHTS] or meta.get("pass_id") not in STAGES
            or (expected_pass is not None and meta["pass_id"] != expected_pass)
            or type(meta.get("source_global_step")) is not int or meta["source_global_step"] < 1):
        raise ValueError("Wrong source pass, weight digest, or checkpoint step.")
    state = load_file(str(path / WEIGHTS), device="cpu")
    params = _adapter_parameters(model)
    if (set(params) != set(state) or any(state[n].shape != p.shape or state[n].dtype != torch.float32
            or not torch.isfinite(state[n]).all().item() for n, p in params.items())):
        raise ValueError("Wrong or nonfinite adapter tensor; no parameters were changed.")
    return meta, state


def load_weights(model, path, expected_pass=None):
    meta, state = read_weights(model, path, expected_pass)
    load_adapter_state_dict(model, state)
    return meta


def _configure_stage(model, stage, adapter_in):
    if stage not in STAGES or bool(adapter_in) != (stage in {"pass2", "pass3"}):
        raise ValueError("Pilot/Pass 1 start fresh; Passes 2/3 require the previous frozen adapter.")
    model._progressive_moe_parent = None
    if adapter_in is not None:
        previous = {"pass2": "pass1", "pass3": "pass2"}[stage]
        path = Path(adapter_in)
        # Progressive contract verifies the signed-off gate before this loader.
        # Re-check parent stage and hashes independently when restoring tensors.
        if path.name != "frozen_adapter" or path.parent.name != previous:
            raise ValueError(f"{stage} must continue from the frozen {previous} adapter.")
        expected = adapter_hashes(path)
        load_weights(model, path, previous)
        if expected != adapter_hashes(path):
            raise ValueError("Parent changed during adapter loading.")
        model._progressive_moe_parent = expected
    model._progressive_moe_stage = stage


def _load_model_and_tokenizer(config):
    if (config.model_name, config.rank, config.lora_alpha) != (BASE,16,32):
        raise ValueError("This backend is for the team's pinned 1.5B / rank-16 comparison.")
    tok = AutoTokenizer.from_pretrained(BASE, revision=MODEL_SHA, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=MODEL_SHA,
        torch_dtype=torch.bfloat16 if config.bf16 else torch.float32, attn_implementation="sdpa")
    if getattr(base.config, "_commit_hash", None) != MODEL_SHA:
        raise ValueError("The resolved base model does not match its pinned revision.")
    if (config.pass_id == "pilot" and config.lora_dropout != 0.0) or (
            config.pass_id != "pilot" and config.lora_dropout != 0.05):
        raise ValueError("Dropout does not match the team pilot/main-pass settings.")
    base.config.use_cache = False
    attach_moe(base, dropout=config.lora_dropout)
    _configure_stage(base, config.pass_id, config.adapter_in)
    return base, tok


def save_weights(model, path, step):
    path = Path(path)
    if type(step) is not int or step < 1:
        raise ValueError("Cannot export without a recorded optimizer step.")
    if (path / CONFIG).exists() or (path / WEIGHTS).exists():
        raise FileExistsError(f"Refusing to overwrite a previous MoE artifact: {path}")
    path.mkdir(parents=True, exist_ok=True)
    state = adapter_state_dict(model)
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all().item() for v in state.values()):
        raise ValueError("Refusing to publish nonfinite or non-FP32 adapter weights.")
    save_file(state, str(path / WEIGHTS))
    write_json(path / CONFIG, {**model._progressive_moe_spec, "pass_id": model._progressive_moe_stage,
             "source_global_step": step, "parent_adapter_sha256": model._progressive_moe_parent,
             "weights_sha256": sha256_file(path / WEIGHTS)})


class ProgressiveMoETrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Trainer re-enables this at train start. The reentrant variant detaches
        # the original forward's routing records, losing the auxiliary gradient.
        if self.args.gradient_checkpointing:
            self.args.gradient_checkpointing_kwargs = {"use_reentrant": False}
        self._group_len = 1
        self._restored_best_step = None

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batches, n = super().get_batch_samples(epoch_iterator, num_batches, device)
        self._group_len = max(1, len(batches))
        return batches, n

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not model.training:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        with collect_routing() as routing:
            # Preserve stock assistant-token cross entropy including its exact
            # token-count normalization for variable-length repair completions.
            task, outputs = super().compute_loss(model, inputs, True, num_items_in_batch)
        aux = routing_aux_loss(routing, inputs["attention_mask"])
        if torch.is_grad_enabled() and not aux.requires_grad:
            raise RuntimeError("Router balancing gradient was detached.")
        # The 4.51 Trainer does not divide token-normalized objectives a second
        # time. Average this per-microbatch auxiliary across the effective batch.
        divisor = self._group_len if self.model_accepts_loss_kwargs else 1
        loss = task + AUX * aux / divisor
        return (loss, outputs) if return_outputs else loss

    def _save(self, output_dir=None, state_dict=None):
        # Trainer still saves the optimizer/scheduler/RNG to its step checkpoints.
        save_weights(self.model, Path(output_dir or self.args.output_dir),
                     self._restored_best_step or self.state.global_step)

    def _restore(self, path, model):
        meta, state = read_weights(model, path, model._progressive_moe_stage)
        if meta.get("parent_adapter_sha256") != model._progressive_moe_parent:
            raise ValueError("Checkpoint belongs to a different parent.")
        load_adapter_state_dict(model, state)
        return meta["source_global_step"]

    def _load_best_model(self):
        self._restored_best_step = self._restore(self.state.best_model_checkpoint, self.model)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        self._restore(resume_from_checkpoint, self.model if model is None else model)


@contextmanager
def training_backend():
    """Run canonical train/pilot in a fresh subprocess with only its backend changed."""
    from . import train
    # Import in the same order as canonical train(). PEFT can initialize HF's
    # lazy top-level module; patch the final module, not a stale early proxy.
    import peft  # noqa: F401
    import transformers
    if transformers.__version__ != "4.51.3" or not hasattr(train.TrainConfig, "load_best_model_at_end"):
        raise RuntimeError("Use the pinned progressive notebook bundle, not a historical working-tree train.py.")
    with patch.object(train, "_load_model_and_tokenizer", _load_model_and_tokenizer), \
         patch.object(transformers, "Trainer", ProgressiveMoETrainer):
        yield
