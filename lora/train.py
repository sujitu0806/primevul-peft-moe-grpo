"""Train one progressive PrimeVul LoRA pass with assistant-only token loss."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import shutil
from typing import Any, Sequence

from .artifacts import config_fingerprint, sha256_file, sha256_text, write_json
from .contracts import REPAIR_TASK, TASKS, build_messages


DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def read_examples(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = {"task", "func", "target_text"} - row.keys()
            if missing:
                raise ValueError(f"{path}:{line_number}: missing {sorted(missing)}")
            if row["task"] not in TASKS:
                raise ValueError(f"{path}:{line_number}: unknown task {row['task']!r}")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} has no examples")
    return rows


def _ids(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False, truncation=False)
    return list(encoded["input_ids"])


def render_prompt(tokenizer: Any, example: dict[str, Any], func: str | None = None) -> str:
    messages = build_messages(
        example["task"],
        func if func is not None else example["func"],
        cwe=example.get("cwe"),
    )
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode_supervised_example(
    tokenizer: Any,
    example: dict[str, Any],
    *,
    max_length: int,
) -> dict[str, Any]:
    """Encode a chat example while masking every prompt token from loss."""
    target = example["target_text"]
    eos = tokenizer.eos_token or ""
    target_ids = _ids(tokenizer, target + eos)
    if not target_ids:
        raise ValueError("The assistant target tokenized to an empty sequence")
    if len(target_ids) >= max_length:
        raise ValueError(
            f"{len(target_ids)} target tokens cannot fit max_length={max_length} with a prompt"
        )

    prompt = render_prompt(tokenizer, example)
    prompt_ids = _ids(tokenizer, prompt)
    truncated = False
    if len(prompt_ids) + len(target_ids) > max_length:
        truncated = True
        function_ids = _ids(tokenizer, example["func"])
        low, high = 1, len(function_ids)
        best_prompt_ids: list[int] | None = None
        while low <= high:
            keep = (low + high) // 2
            shortened = tokenizer.decode(
                function_ids[:keep],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            candidate = _ids(tokenizer, render_prompt(tokenizer, example, shortened))
            if len(candidate) + len(target_ids) <= max_length:
                best_prompt_ids = candidate
                low = keep + 1
            else:
                high = keep - 1
        if best_prompt_ids is None:
            raise ValueError(
                f"Prompt and {len(target_ids)} target tokens cannot fit max_length={max_length}"
            )
        prompt_ids = best_prompt_ids

    input_ids = prompt_ids + target_ids
    if len(input_ids) > max_length:
        raise AssertionError("Encoded example exceeded max_length after truncation")
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + target_ids,
        "length": len(input_ids),
        "prompt_tokens": len(prompt_ids),
        "target_tokens": len(target_ids),
        "truncated": truncated,
    }


class SupervisedDataset:
    """Small torch-compatible dataset that tokenizes once during construction."""

    def __init__(self, examples: Sequence[dict[str, Any]], tokenizer: Any, max_length: int):
        self.features = []
        self.skipped = []
        for example in examples:
            try:
                self.features.append(
                    encode_supervised_example(tokenizer, example, max_length=max_length)
                )
            except ValueError as exc:
                if example["task"] != REPAIR_TASK or "cannot fit" not in str(exc):
                    raise
                self.skipped.append({
                    "example_id": example.get("example_id"),
                    "reason": str(exc),
                })
        if not self.features:
            raise ValueError("Every training example was skipped during tokenization")

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return {
            key: self.features[index][key]
            for key in ("input_ids", "attention_mask", "labels")
        }

    def tokenization_summary(self) -> dict[str, Any]:
        return {
            "examples": len(self.features),
            "skipped_oversize_repairs": len(self.skipped),
            "truncated": sum(feature["truncated"] for feature in self.features),
            "max_length": max(feature["length"] for feature in self.features),
            "max_prompt_tokens": max(feature["prompt_tokens"] for feature in self.features),
            "max_target_tokens": max(feature["target_tokens"] for feature in self.features),
        }


class AssistantOnlyCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: Sequence[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_length = max(len(feature["input_ids"]) for feature in features)
        result = {"input_ids": [], "attention_mask": [], "labels": []}
        for feature in features:
            padding = max_length - len(feature["input_ids"])
            result["input_ids"].append(feature["input_ids"] + [self.pad_token_id] * padding)
            result["attention_mask"].append(feature["attention_mask"] + [0] * padding)
            result["labels"].append(feature["labels"] + [-100] * padding)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in result.items()}


@dataclass(frozen=True)
class TrainConfig:
    pass_id: str
    model_name: str
    train_jsonl: str
    validation_jsonl: str
    output_dir: str
    adapter_in: str | None = None
    seed: int = 123456
    max_length: int = 8192
    rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    epochs: float = 1.0
    max_steps: int = -1
    train_batch_size: int = 1
    eval_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    eval_steps: int = 100
    save_steps: int = 100
    logging_steps: int = 10
    warmup_ratio: float = 0.03
    bf16: bool = True
    gradient_checkpointing: bool = True
    save_total_limit: int | None = None
    load_best_model_at_end: bool = True


def on_colab_drive(path: Path) -> bool:
    resolved = path if path.is_absolute() else path.absolute()
    return resolved == Path("/content/drive") or Path("/content/drive") in resolved.parents


def checkpoint_directory(output_dir: Path) -> Path:
    """Keep Trainer's many checkpoint files off the Drive mount.

    Drive accepts ordinary adapter writes and rejects the rename/fsync pattern
    Trainer uses for step checkpoints. Local scratch avoids that failure.
    """
    if on_colab_drive(output_dir):
        return Path("/content/primevul_lora_checkpoints") / output_dir.name
    return output_dir / "checkpoints"


def ensure_trainable_checkpointing(model: Any) -> None:
    """Keep LoRA parameters in the autograd graph when activations are recomputed.

    transformers before 5.0 does not do this for a PeftModel, so the first
    backward fails with "element 0 of tensors does not require grad".
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "config"):
        base.config.use_cache = False
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    elif hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def _load_model_and_tokenizer(config: TrainConfig) -> tuple[Any, Any]:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=torch.bfloat16 if config.bf16 else torch.float32,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    if config.adapter_in:
        model = PeftModel.from_pretrained(model, config.adapter_in, is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=config.rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(DEFAULT_TARGET_MODULES),
        )
        model = get_peft_model(model, lora_config)
    if config.gradient_checkpointing:
        ensure_trainable_checkpointing(model)
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
    return model, tokenizer


def train(config: TrainConfig, callbacks: Sequence[Any] | None = None) -> dict[str, Any]:
    import peft
    import torch
    import transformers
    from transformers import Trainer, TrainingArguments, set_seed

    if config.pass_id not in {"pilot", "pass1", "pass2", "pass3"}:
        raise ValueError("pass_id must be pilot, pass1, pass2, or pass3")
    if config.pass_id in {"pass2", "pass3"} and not config.adapter_in:
        raise ValueError(f"{config.pass_id} must continue from --adapter-in")
    if config.bf16 and not torch.cuda.is_available():
        raise RuntimeError("BF16 LoRA training requires a CUDA GPU")

    set_seed(config.seed)
    random.seed(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = _load_model_and_tokenizer(config)
    train_rows = read_examples(Path(config.train_jsonl))
    validation_rows = read_examples(Path(config.validation_jsonl))
    train_dataset = SupervisedDataset(train_rows, tokenizer, config.max_length)
    validation_dataset = SupervisedDataset(validation_rows, tokenizer, config.max_length)

    raw_config = asdict(config)
    raw_config["train_jsonl_sha256"] = sha256_file(Path(config.train_jsonl))
    raw_config["validation_jsonl_sha256"] = sha256_file(Path(config.validation_jsonl))
    raw_config["fingerprint"] = config_fingerprint(raw_config)
    raw_config["prompt_contract_sha256"] = sha256_text(
        json.dumps(
            [build_messages(task, "FUNCTION") for task in TASKS],
            sort_keys=True,
        )
    )
    raw_config["torch_version"] = torch.__version__
    raw_config["transformers_version"] = transformers.__version__
    raw_config["peft_version"] = peft.__version__
    raw_config["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    raw_config["model_revision"] = getattr(model.config, "_commit_hash", None)
    raw_config["chat_template_sha256"] = sha256_text(tokenizer.chat_template or "")
    raw_config["adapter_input_config_sha256"] = (
        sha256_file(Path(config.adapter_in) / "adapter_config.json")
        if config.adapter_in
        else None
    )
    raw_config["train_tokenization"] = train_dataset.tokenization_summary()
    raw_config["validation_tokenization"] = validation_dataset.tokenization_summary()
    write_json(output_dir / "run_config.json", raw_config)
    if train_dataset.skipped or validation_dataset.skipped:
        write_json(output_dir / "skipped_oversize_repairs.json", {
            "train": train_dataset.skipped,
            "validation": validation_dataset.skipped,
        })

    checkpoints = checkpoint_directory(output_dir)
    if on_colab_drive(output_dir) and checkpoints.exists():
        shutil.rmtree(checkpoints)
    checkpoints.mkdir(parents=True, exist_ok=True)
    arguments = TrainingArguments(
        output_dir=str(checkpoints),
        seed=config.seed,
        data_seed=config.seed,
        num_train_epochs=config.epochs,
        max_steps=config.max_steps,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler_type,
        optim="adamw_torch",
        bf16=config.bf16,
        tf32=True,
        gradient_checkpointing=config.gradient_checkpointing,
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=config.eval_steps,
        save_steps=config.save_steps,
        logging_steps=config.logging_steps,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model="eval_loss" if config.load_best_model_at_end else None,
        greater_is_better=False,
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=AssistantOnlyCollator(tokenizer.pad_token_id),
        callbacks=list(callbacks or []),
    )
    if config.gradient_checkpointing:
        ensure_trainable_checkpointing(model)
    result = trainer.train()
    if checkpoints.resolve() != (output_dir / "checkpoints").resolve():
        saved_checkpoints = output_dir / "checkpoints"
        try:
            if saved_checkpoints.exists():
                shutil.rmtree(saved_checkpoints)
            shutil.copytree(checkpoints, saved_checkpoints)
        except OSError as exc:
            print(f"Warning: could not copy checkpoints to {saved_checkpoints}: {exc}")
    adapter_dir = output_dir / "candidate_adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(adapter_dir)
    trainable, total = model.get_nb_trainable_parameters()
    summary = {
        "pass_id": config.pass_id,
        "train_examples": len(train_dataset),
        "validation_examples": len(validation_dataset),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_fraction": trainable / total,
        "train_metrics": result.metrics,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "adapter_dir": str(adapter_dir.resolve()),
    }
    write_json(output_dir / "training_summary.json", summary)
    write_json(output_dir / "trainer_history.json", trainer.state.log_history)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pass-id", required=True, choices=("pilot", "pass1", "pass2", "pass3"))
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adapter-in", type=Path)
    parser.add_argument("--seed", type=int, default=123456)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=0,
        help="Number of checkpoints to retain; 0 retains all for P-C selection",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = TrainConfig(
        pass_id=args.pass_id,
        model_name=args.model_name,
        train_jsonl=str(args.train_jsonl),
        validation_jsonl=str(args.validation_jsonl),
        output_dir=str(args.output_dir),
        adapter_in=str(args.adapter_in) if args.adapter_in else None,
        seed=args.seed,
        max_length=args.max_length,
        rank=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        max_steps=args.max_steps,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        save_total_limit=args.save_total_limit or None,
    )
    print(json.dumps(train(config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
