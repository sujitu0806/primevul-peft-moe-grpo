"""PrimeVul Method 3: matched binary-verdict GRPO on fixed labeled pairs.

The policy can output only YES or NO. No source code is generated or executed.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Sequence

from .artifacts import config_fingerprint, sha256_file, write_json
from .data import FILE_NAMES, prepare_datasets
from .pair_grpo_data import EncodedPair, _batch, encode_function, encode_pairs, load_pairs, pair_batch

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
ARMS = {"independent": 0.0, "paired": 0.5}
SPLITS = ("train", "train_paired", "validation", "validation_paired", "test", "test_paired")
RAW = {
    "train": ("1qRO_Qdy7KXcZbJJAu5J3VZWkRVvT4Kbu", 343487568),
    "train_paired": ("1CYE_AZdZTIHPepOIxmPNZtMPdwB6cEt1", 52076348),
    "validation": ("1CMQ185Ww_bsBWGbJe4sZW0vzceWnmNE7", 52185805),
    "validation_paired": ("1UBoDzBD9tXAieRlXYjjB-2HpPf9I83mg", 5867872),
    "test": ("1fVybeCHhFfBMOHQ5rGSA-mzu9Egri38H", 54720055),
    "test_paired": ("1rNDKb65Yn1rCBURzHeBcH4jVVdQ1oD4r", 7172787),
}
RAW_SHA256 = {
    "train": "9fea452f1b7c7ffafb28d6131789f722ad820c1032d3bcd90b7fc17da3d9b117",
    "train_paired": "22d2f27ffda164d7de81f870f6a4907c66df2338f6a9fd01ee2300d7fb34f965",
    "validation": "56b91474fb7d75b313013766e0f5d1d8150c98e70961cf2b26df93875e87fb27",
    "validation_paired": "33b18631d7b5c075ee143527176fddf2180648901ed40952553d99f744c6c74f",
    "test": "7f0db8408bdd614f7eb8b4df145d7bc7dbfda0243f7a29c7caa6f89b9a756245",
    "test_paired": "54a16a5ab663d11d1ffa5f48a98b0f996e82ee85f48a2b999334f6c1a7d96e41",
}
WEIGHTS = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
SCHEDULE = "constant learning rate; two optimizer updates per rollout group"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def publish(path: Path, builder, commit=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".staging-") as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        builder(stage)
        if path.exists():
            raise FileExistsError(f"Refusing to replace an existing artifact: {path}")
        stage.rename(path)
    if commit:
        commit()


def prepare(args, commit=None) -> None:
    if args.prepared_dir.exists():
        data_hashes(args)
        print("Prepared input already exists and passed validation.", flush=True)
        return
    def write(raw: Path):
        for name, (_, size) in RAW.items():
            path = raw / FILE_NAMES[name]
            if not path.is_file() or path.stat().st_size != size or sha256_file(path) != RAW_SHA256[name]:
                raise ValueError(f"Wrong or missing original release file: {path.name}")
        publish(args.prepared_dir, lambda out: prepare_datasets(
            raw, out, seed=args.seed, detection_only=True), commit)
    if args.raw_dir:
        write(args.raw_dir)
    else:
        from concurrent.futures import ThreadPoolExecutor
        import gdown
        with tempfile.TemporaryDirectory(prefix="primevul-original-") as tmp:
            raw = Path(tmp)
            def download(name):
                gdown.download(id=RAW[name][0], output=str(raw / FILE_NAMES[name]), quiet=True)
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(download, RAW))
            write(raw)
    print(f"Prepared and validated six PrimeVul detection shards at {args.prepared_dir}", flush=True)


def data_hashes(args) -> dict[str, str]:
    manifest = read(args.prepared_dir / "manifest.json")
    if (manifest.get("dataset") != "PrimeVul original release" or manifest.get("seed") != args.seed
            or manifest.get("sampling", {}).get("pass1_benign_to_vulnerable_ratio") != 3):
        raise ValueError("Expected the original PrimeVul release with this seed and 3:1 sampling.")
    if any(manifest.get("sources", {}).get(n, {}).get("sha256") != digest for n, digest in RAW_SHA256.items()):
        raise ValueError("Prepared input did not come from the six pinned original release files.")
    expected = {"train": 22296, "train_paired": 8708, "validation": 25430, "validation_paired": 1124,
                "test": 25911, "test_paired": 1128}
    if any(manifest.get("prepared_shards", {}).get(f"pass1_{n}") != size for n, size in expected.items()):
        raise ValueError("Prepared manifest does not contain the original release split counts.")
    return {n: sha256_file(args.prepared_dir / f"pass1_{n}.jsonl") for n in SPLITS}


def adapter_hashes(path: Path, *, model: str | None = None) -> dict[str, str]:
    config = read(path / ADAPTER_CONFIG)
    if config.get("peft_type") != "LORA" or (model and config.get("base_model_name_or_path") != model):
        raise ValueError("Starting adapter must be a compatible Qwen 1.5B LoRA checkpoint.")
    return {f: sha256_file(path / f) for f in (ADAPTER_CONFIG, WEIGHTS)}


def _torch():
    import torch
    return torch


def load_policy(path: Path | None, *, trainable: bool = False):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Method 3 requires a CUDA GPU with native BF16 (Hopper or Blackwell recommended).")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True, token=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    base = Qwen2ForCausalLM.from_pretrained(MODEL, revision=REVISION, token=False,
        torch_dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True,
        use_safetensors=True, attn_implementation="sdpa")
    base.config.use_cache = False
    if path is None:
        base = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM", base_model_name_or_path=MODEL, revision=REVISION))
    else:
        base = PeftModel.from_pretrained(base, path, is_trainable=trainable, autocast_adapter_dtype=True)
    # Eval mode disables dropout but does not disable gradients; ratios refer to the same policy.
    base.eval()
    return base, tokenizer


def score_sequences(model, batch):
    """Compute exact continuation log-probabilities without [B,L,V] logits."""
    torch = _torch()
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                        use_cache=False, return_dict=True).last_hidden_state
    logits = base.get_output_embeddings()(hidden[batch.score_rows, batch.score_cols]).float()
    log_tokens = logits.gather(1, batch.score_targets[:, None]).squeeze(1) - logits.logsumexp(dim=-1)
    return torch.zeros(batch.input_ids.shape[0], device=log_tokens.device, dtype=log_tokens.dtype).index_add(
        0, batch.score_rows, log_tokens)


def score_verdicts(model, batch):
    """Return log probabilities [functions,2] normalized over NO and YES."""
    return score_sequences(model, batch).reshape(-1, 2).log_softmax(dim=-1)


def draw_actions(logp, uniforms):
    """Pair members are separately prompted; only their joint reward couples them."""
    return (uniforms < logp[:, None, :, 1].exp()).long()


def pair_logps(logp, actions):
    return logp[:, None, :, :].expand(-1, actions.shape[1], -1, -1).gather(
        -1, actions[..., None]).squeeze(-1).sum(-1)


def _code_hashes() -> dict:
    filenames = ("pair_grpo_run.py", "pair_grpo_data.py", "pair_grpo_objective.py", "pair_grpo_eval.py",
                 "artifacts.py", "contracts.py", "data.py", "evaluate.py", "metrics.py")
    return {n: sha256_file(Path(__file__).with_name(n)) for n in filenames}


def _versions() -> dict:
    return {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft", "accelerate")}


def _identity(args, kind: str, n_rows: int) -> dict:
    torch = _torch()
    base = {"schema": 1, "model": MODEL, "revision": REVISION, "mode": kind,
        "seed": args.seed, "compute_dtype": "bfloat16", "gpu": torch.cuda.get_device_name(),
        "max_length": args.max_length, "batch_pairs": args.batch_pairs, "checkpoint_every": args.checkpoint_every,
        "requested_steps": args.steps, "steps": args.steps or math.ceil(n_rows / args.batch_pairs),
        "row_or_pair_count": n_rows, "shards": data_hashes(args), "sources": _code_hashes(), "versions": _versions()}
    if kind != "bootstrap":
        base.update({"start": adapter_hashes(args.sft_adapter, model=MODEL), "group_size": args.group_size,
                     "training_pair_limit": args.train_pairs, "arms": ARMS, "schedule": SCHEDULE,
                     "policy_updates_per_round": 2, "learning_rate": 2e-5, "clip_eps": 0.2,
                     "std_stabilizer": 1e-4, "reference_kl_beta": 0.0})
    return base


def _require_identity(path: Path, ident: dict, commit=None) -> None:
    if path.exists():
        if read(path) != ident:
            raise ValueError(f"Run identity differs for {path.parent}; use a new run ID.")
    else:
        write_json(path, ident)
        if commit:
            commit()


def _latest(path: Path, ident: dict):
    root = path / "checkpoints"
    candidates = sorted(root.glob("round-*"), reverse=True)
    if not candidates:
        return None, {"round": 0, "stats": [0, 0, 0, 0]}
    for candidate in candidates:
        try:
            meta = read(candidate / "complete.json")
            if meta["identity"] != config_fingerprint(ident):
                raise ValueError(f"Checkpoint has a different run identity: {candidate}")
            if (candidate.name.startswith(f"round-{meta['round']:07d}-") and 0 < meta["round"] <= ident["steps"]
                and set(meta["files"]) == {ADAPTER_CONFIG, WEIGHTS, "optimizer.pt"}
                and all(sha256_file(candidate / n) == digest for n, digest in meta["files"].items())):
                return candidate, meta
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            continue
    raise ValueError(f"No complete verified checkpoint under {root}; refusing to restart in place.")


def _save(path, ident, model, optimizer, step, stats, commit):
    torch = _torch()
    def build(out):
        model.save_pretrained(out, safe_serialization=True, save_embedding_layers=False)
        torch.save(optimizer.state_dict(), out / "optimizer.pt")
        hashes = {n: sha256_file(out / n) for n in (ADAPTER_CONFIG, WEIGHTS, "optimizer.pt")}
        write_json(out / "complete.json", {"identity": config_fingerprint(ident), "round": step,
                                              "files": hashes, "stats": stats})
    dest = path / "checkpoints" / f"round-{step:07d}-{time.time_ns()}"
    publish(dest, build, commit)


def _finalize(path, ident, model, stats, commit=None):
    def build(out):
        model.save_pretrained(out, safe_serialization=True, save_embedding_layers=False)
        write_json(out / "method3.json", {"identity": config_fingerprint(ident), "revision": REVISION,
                   "rounds": ident["steps"], "adapter": adapter_hashes(out, model=MODEL), "stats": stats})
    publish(path, build, commit)


def _verified_adapter(path, identity):
    meta = read(path / "method3.json")
    if (meta["identity"] != config_fingerprint(identity) or meta["revision"] != REVISION
            or meta["adapter"] != adapter_hashes(path, model=MODEL)):
        raise ValueError(f"Final adapter failed integrity or identity validation: {path}")
    return meta


def _batches(n, batch_size, seed, length):
    """Shuffle all indices, then bucket only within windows to limit padding."""
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    width = 16 * batch_size
    for offset in range(0, n, width):
        bucket = sorted(order[offset:offset + width], key=length)
        chunks = [bucket[j:j+batch_size] for j in range(0, len(bucket), batch_size)]
        rng.shuffle(chunks)
        yield from chunks


def _rows_for_bootstrap(args):
    from .contracts import DETECTION_TASK
    from .train import read_examples
    rows = read_examples(args.prepared_dir / "pass1_train.jsonl")
    if len(rows) != 22296 or any(r.get("split") != "train" or r.get("task") != DETECTION_TASK for r in rows):
        raise ValueError("Shared SFT may only read the original prepared training split.")
    return rows


def _update(model, optimizer, loss):
    torch = _torch()
    if not bool(torch.isfinite(loss.detach())):
        raise FloatingPointError("Nonfinite loss; previous complete checkpoints are intact.")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0,
                                         error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return norm.detach()


def _probe_context(model, tokenizer, pairs, args, device) -> None:
    torch = _torch()
    longest_source = sorted(pairs, key=lambda p: max(len(p.vulnerable["func"]), len(p.fixed["func"])))[-8:]
    encoded = encode_pairs(tokenizer, longest_source, max_length=args.max_length)
    longest_options = max((member for pair in encoded for member in pair.options),
                          key=lambda member: max(len(option.input_ids) for option in member))
    longest = EncodedPair("memory-probe", (longest_options, longest_options), (1, 0), (False, False))
    torch.cuda.reset_peak_memory_stats(device)
    batch = pair_batch([longest] * args.batch_pairs, tokenizer.pad_token_id, device)
    loss = -score_verdicts(model, batch)[:, 1].mean()
    if not bool(torch.isfinite(loss.detach())):
        raise FloatingPointError("GPU memory/precision probe produced nonfinite scores.")
    loss.backward()  # no optimizer update and no saved weight change
    model.zero_grad(set_to_none=True)
    print(f"GPU probe: {batch.input_ids.shape[0]} sequences of length {batch.input_ids.shape[1]}, "
          f"peak {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB; no update", flush=True)


def _fit(args, work, ident, final, examples, bonus, kind, commit=None, encoded_cache=None):
    import torch
    from .pair_grpo_objective import clipped_grpo_loss, group_advantages, group_rewards

    _require_identity(work / "identity.json", ident, commit)
    if final.exists():
        return _verified_adapter(final, ident)["stats"]
    checkpoint, state = _latest(work, ident)
    torch.manual_seed(args.seed)
    step0 = state["round"]
    stats = list(state["stats"])
    model, tokenizer = load_policy(checkpoint or (None if kind == "bootstrap" else args.sft_adapter), trainable=True)
    device = next(model.parameters()).device
    if kind != "bootstrap" and device.type == "cuda":
        # Non-reentrant activation checkpointing trades recomputation for bounded memory on long pairs.
        # Transformers activates it only in train mode. Keep stochastic dropout disabled in both arms.
        model.train()
        base = model.get_base_model()
        if getattr(base.config, "attention_dropout", 0.0):
            raise ValueError("This matched experiment requires the pinned checkpoint's zero attention dropout.")
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.eval()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=2e-4 if kind == "bootstrap" else ident["learning_rate"],
                                  weight_decay=0.0, fused=True)
    if checkpoint:
        optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True))
    if kind == "pilot" and work.name == "independent" and step0 == 0 and device.type == "cuda":
        _probe_context(model, tokenizer, examples, args, device)
    started, begin_round = time.monotonic(), step0
    max_steps = ident["steps"]
    if step0 < max_steps:
        length = (lambda i: len(examples[i]["func"])) if kind == "bootstrap" else (
            lambda i: max(len(examples[i].vulnerable["func"]), len(examples[i].fixed["func"])))
        ordered = []
        epoch = 0
        while len(ordered) < max_steps:
            ordered.extend(_batches(len(examples), args.batch_pairs, args.seed + epoch, length))
            epoch += 1
        print(f"{kind}/{work.name}: {step0}/{max_steps} rounds on {torch.cuda.get_device_name()} (BF16)", flush=True)
        for i in range(step0, max_steps):
            selected = [examples[j] for j in ordered[i]]
            if kind == "bootstrap":
                rows = [encode_function(tokenizer, r, max_length=args.max_length) for r in selected]
                batch = _batch([r.options[r.label] for r in rows], [r.label for r in rows], tokenizer.pad_token_id, device)
                loss = -score_sequences(model, batch).mean()
                norm = _update(model, optimizer, loss)
            else:
                indices = tuple(ordered[i])
                rows = encoded_cache.get(indices) if encoded_cache is not None else None
                if rows is None:
                    rows = encode_pairs(tokenizer, selected, max_length=args.max_length)
                    if encoded_cache is not None:
                        encoded_cache[indices] = rows
                batch = pair_batch(rows, tokenizer.pad_token_id, device)
                logp = score_verdicts(model, batch).view(-1, 2, 2)
                rng = torch.Generator(device=device).manual_seed(args.seed + 1000003 + i)
                uniforms = torch.rand((len(selected), args.group_size, 2), generator=rng, device=device)
                actions = draw_actions(logp.detach(), uniforms)
                old = pair_logps(logp.detach(), actions)
                advantage = group_advantages(group_rewards(actions, batch.labels, bonus))
                n_right = (actions == batch.labels[:, None, :]).sum(-1)
                span = n_right.amax(1) != n_right.amin(1)
                all_three = ((n_right == 0).any(1) & (n_right == 1).any(1) & (n_right == 2).any(1))
                measured = torch.stack((span.sum(), all_three.sum())).tolist()
                stats[0] += len(selected)
                stats[1] += measured[0]
                stats[2] += measured[1]
                loss = clipped_grpo_loss(pair_logps(logp, actions), old, advantage, ident["clip_eps"])
                norm = _update(model, optimizer, loss)
                logp = score_verdicts(model, batch).view(-1, 2, 2)
                loss = clipped_grpo_loss(pair_logps(logp, actions), old, advantage, ident["clip_eps"])
                norm2 = _update(model, optimizer, loss)
                stats[3] += int(bool((norm > 0) | (norm2 > 0)))
            step = i + 1
            if step == 1 or step % 10 == 0 or step == max_steps:
                pace = (time.monotonic() - started) / (step - begin_round)
                print(f"{kind}/{work.name} round {step}/{max_steps}: loss={loss.item():.6f} ~{pace:.2f}s/round", flush=True)
            if step == 1 or step % args.checkpoint_every == 0 or step == max_steps:
                _save(work, ident, model, optimizer, step, stats, commit)
    _finalize(final, ident, model, stats, commit)
    return stats


def bootstrap(args, commit=None):
    rows = _rows_for_bootstrap(args)
    ident = _identity(args, "bootstrap", len(rows))
    _fit(args, args.run_dir / "bootstrap", ident, args.sft_adapter, rows, None, "bootstrap", commit)
    print("Shared supervised LoRA checkpoint verified.", flush=True)


def train(args, commit=None):
    torch = _torch()
    phase = args.stage
    pairs = load_pairs(args.prepared_dir / "pass1_train_paired.jsonl", limit=args.train_pairs, seed=args.seed)
    ident = _identity(args, phase, len(pairs))
    _require_identity(args.run_dir / "identity.json", ident, commit)
    stats = {}
    started = time.monotonic()
    encoded_cache = {}
    for arm, bonus in ARMS.items():
        dest = args.run_dir / arm
        stats[arm] = _fit(args, dest, {**ident, "arm": arm}, dest / "adapter", pairs, bonus, phase, commit,
                          encoded_cache)
        torch.cuda.empty_cache()
    passed = all(s[0] > 0 and s[1] >= math.ceil(0.05 * s[0]) and s[2] >= math.ceil(0.01 * s[0])
                 and s[3] > 0 for s in stats.values())
    write_json(args.run_dir / "training.json", {"passed": passed, "identity": config_fingerprint(ident),
               "seconds_this_invocation": time.monotonic()-started, "stats_fields": ["groups", "nonconstant_groups",
               "groups_with_all_three_outcomes", "rounds_with_nonzero_gradient"], "stats": stats})
    if commit:
        commit()
    if not passed:
        raise RuntimeError("No measurable GRPO reward signal or gradient; do not promote this run to a results comparison.")


def verify_run(args):
    ident = read(args.run_dir / "identity.json")
    if (ident["mode"] != "train" or ident["shards"] != data_hashes(args) or ident["sources"] != _code_hashes()
            or ident["versions"] != _versions() or ident["start"] != adapter_hashes(args.sft_adapter, model=MODEL)
            or ident["max_length"] != args.max_length or ident["seed"] != args.seed
            or ident["gpu"] != _torch().cuda.get_device_name()):
        raise ValueError("Final test requires the complete matching full run and original inputs/environment.")
    m = read(args.run_dir / "training.json")
    if not m.get("passed") or m.get("identity") != config_fingerprint(ident):
        raise ValueError("Both training conditions must finish and pass the signal gate first.")
    for arm in ARMS:
        _verified_adapter(args.run_dir / arm / "adapter", {**ident, "arm": arm})
    return ident


def main(argv: Sequence[str] | None = None, *, commit=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "bootstrap", "pilot", "train", "evaluate"))
    for name in ("prepared-dir", "sft-adapter", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--steps", type=int, default=0, help="Rollout rounds per arm (0 = one pass); two updates per GRPO round.")
    parser.add_argument("--train-pairs", type=int)
    parser.add_argument("--batch-pairs", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--eval-chunk-size", type=int, default=256)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123456)
    args = parser.parse_args(argv)
    if (args.steps < 0 or args.group_size < 3 or args.batch_pairs < 1 or not 64 <= args.max_length <= 2048
            or min(args.eval_batch_size, args.eval_chunk_size, args.checkpoint_every) < 1):
        parser.error("Invalid bounded workload settings.")
    if args.stage == "prepare":
        return prepare(args, commit)
    if args.stage == "bootstrap":
        return bootstrap(args, commit)
    if args.stage == "evaluate":
        from .pair_grpo_eval import run_evaluation
        return run_evaluation(args, run_identity=verify_run(args), load_adapter=load_policy,
                              score_verdicts=score_verdicts, commit=commit)
    return train(args, commit)


if __name__ == "__main__":
    main()
