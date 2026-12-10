"""Ungated plain LoRA (Method 1) and routed LoRA-MoE (Method 2) through Passes 1-3, then one end-of-pipeline check.

Exploratory: the project's gates are not applied between passes. Each pass uses the original
prepared data and the matched recipe (lr 2e-4, cosine, 3% warmup, one epoch, effective batch 16,
routing balance loss 0.01), executed as real micro-batches of 16 with gradient checkpointing.
Evaluation compares any adapter with the untuned pretrained Qwen using the same prompts.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
import time

from . import pair_grpo_run as grpo
from .artifacts import sha256_file, write_json
from .pair_grpo_data import EncodedCompletion, _batch

SEED, MAX_LEN, BATCH, LR, WARMUP = 123456, 2048, 16, 2e-4, 0.03
PASSES = {"pass1": "pass1_train.jsonl", "pass2": "pass2_train.jsonl", "pass3": "pass3_train.jsonl"}
PREVIOUS = {"pass2": "pass1", "pass3": "pass2"}


def load(kind: str, adapter: Path | None = None, *, stage: str | None = None, adapter_in: Path | None = None,
         trainable: bool = False):
    """kind 'base' = pretrained Qwen, no adapter; 'routed' = Qwen + LoRA-MoE; 'plain' = Qwen + rank-16 LoRA."""
    import torch
    from transformers import AutoTokenizer, Qwen2ForCausalLM
    tok = AutoTokenizer.from_pretrained(grpo.MODEL, revision=grpo.REVISION, use_fast=True, token=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = Qwen2ForCausalLM.from_pretrained(grpo.MODEL, revision=grpo.REVISION, token=False, torch_dtype=torch.bfloat16,
                                             device_map={"": 0}, low_cpu_mem_usage=True, use_safetensors=True,
                                             attn_implementation="sdpa")
    if kind == "routed":
        from .progressive_moe_train import _configure_stage, attach_moe, load_weights
        attach_moe(model, dropout=0.05)
        if stage is not None:
            _configure_stage(model, stage, adapter_in)
        if adapter is not None:
            load_weights(model, adapter)
    elif kind == "plain":
        from peft import LoraConfig, PeftModel, get_peft_model
        from .train import DEFAULT_TARGET_MODULES
        source = adapter or adapter_in
        if source is not None:
            model = PeftModel.from_pretrained(model, source, is_trainable=trainable)
        else:
            model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, bias="none", task_type="CAUSAL_LM",
                                                     target_modules=list(DEFAULT_TARGET_MODULES), revision=grpo.REVISION))
        if model.get_nb_trainable_parameters()[0] not in (0, 18464768):
            raise ValueError("Unexpected plain LoRA parameter count.")
    elif kind != "base":
        raise ValueError(kind)
    model.train(trainable)
    return model, tok


def train_pass(family: str, stage: str, prepared: Path, root: Path, *, steps: int | None = None, commit=None) -> dict:
    import torch
    from transformers import get_cosine_schedule_with_warmup
    from .moe import collect_routing, routing_aux_loss
    from .progressive_moe_train import AUX, save_weights
    from .train import encode_supervised_example, read_examples

    root = root / family
    out = root / stage
    final = out / "frozen_adapter"
    if (out / "train.json").is_file() and final.is_dir():
        return json.loads((out / "train.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    parent = root / PREVIOUS[stage] / "frozen_adapter" if stage in PREVIOUS else None
    model, tok = load(family, stage=stage if family == "routed" else None, adapter_in=parent, trainable=True)
    routed = family == "routed"
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    if routed or stage == "pass3":  # routed exceeds 178 GiB without it; plain did too on pass-3 repairs (OOM)
        core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    core.config.use_cache = False
    device = next(p for p in model.parameters() if p.requires_grad).device
    enc, skipped, tasks = [], 0, {}
    for r in read_examples(prepared / PASSES[stage]):
        try:
            e = encode_supervised_example(tok, r, max_length=MAX_LEN)
        except ValueError:  # target alone cannot fit (long repairs), as the original pipeline skips them
            skipped += 1
            continue
        enc.append(EncodedCompletion(tuple(e["input_ids"]), e["prompt_tokens"]))
        tasks[r["task"]] = tasks.get(r["task"], 0) + 1
    order = list(grpo._batches(len(enc), BATCH, SEED, lambda i: len(enc[i].input_ids)))
    total = len(order)
    if steps:
        order = sorted(order, key=lambda b: -max(len(enc[j].input_ids) for j in b))[:steps]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0, fused=True)
    sched = get_cosine_schedule_with_warmup(opt, math.ceil(WARMUP * total), total)
    started, losses, grad_check = time.monotonic(), [], None
    for i, b in enumerate(order):
        batch = _batch([enc[j] for j in b], [0] * len(b), tok.pad_token_id, device)
        fwd = dataclasses.replace(batch, attention_mask=None)  # right padding: causal mask suffices
        n_tokens = sum(len(enc[j].input_ids) - enc[j].completion_start for j in b)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if routed:
                with collect_routing() as routing:
                    task = -grpo.score_sequences(model, fwd).sum() / n_tokens
                aux = routing_aux_loss(routing, batch.attention_mask)
                loss = task + AUX * aux
            else:
                loss = task = -grpo.score_sequences(model, fwd).sum() / n_tokens
                aux = torch.zeros(())
        if not torch.isfinite(loss.detach()):
            raise FloatingPointError(f"Nonfinite loss at step {i + 1}.")
        loss.backward()
        if i in (0, 2) or (i == len(order) - 1 and i < 2):
            # Sanity: B factors and routers get gradient on step 1. A factors get exactly zero until B
            # leaves zero; warmup makes step 1's lr 0, so A is checked on step 3.
            named = dict(model.named_parameters())
            kinds = (("router", "expert_b") if i == 0 else ("expert_a",)) if routed else \
                    (("lora_B",) if i == 0 else ("lora_A",))
            got = {kind: sum(float(p.grad.abs().sum()) for n, p in named.items()
                             if p.requires_grad and p.grad is not None and kind in n) for kind in kinds}
            grad_check = {**(grad_check or {}), **{f"{k}@step{i + 1}": v for k, v in got.items()}}
            if not all(v > 0 for v in got.values()):
                raise RuntimeError(f"Adapter parameters without gradient at step {i + 1}: {got}")
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step = i + 1
        if step == 1 or step % 25 == 0 or step == len(order):
            pace = (time.monotonic() - started) / step
            losses.append([step, float(task.item()), float(aux.item())])
            print(f"{stage} {step}/{len(order)} loss {task.item():.4f} aux {aux.item():.4f} {pace:.3f}s/step "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.0f}GiB", flush=True)
    if routed:
        save_weights(model, final, len(order))
    else:
        model.save_pretrained(final, safe_serialization=True, save_embedding_layers=False)
    info = {"family": family, "stage": stage, "examples": len(enc), "tasks": tasks, "skipped_target_too_long": skipped,
            "steps_run": len(order), "planned_steps": total, "seconds": time.monotonic() - started,
            "losses": losses, "first_step_gradients": grad_check, "parent": str(parent) if parent else None,
            "data_sha256": sha256_file(prepared / PASSES[stage]),
            "adapter_sha256": sha256_file(final / "adapter_model.safetensors"), "source_sha256": sha256_file(Path(__file__))}
    write_json(out / "train.json", info)
    if commit:
        commit()
    return info


def _rows(prepared: Path, name: str):
    from .train import read_examples
    return read_examples(prepared / f"{name}.jsonl")


def detection(model, tok, prepared: Path, split: str, lo: int, hi: int) -> list[dict]:
    """P(YES) normalized over YES/NO with the unchanged Method 3 verdict scorer."""
    from .pair_grpo_eval import SPLITS, _load_split, _score_rows
    expected = json.loads((prepared / "manifest.json").read_text())["prepared_shards"]
    rows = _load_split(prepared / SPLITS[split], split, expected[Path(SPLITS[split]).stem])[lo:hi]
    out = []
    for i in range(0, len(rows), 512):
        out += _score_rows(model, tok, rows[i:i + 512], max_length=MAX_LEN, batch_size=32, score_verdicts=grpo.score_verdicts)
        print(f"detect {split} {lo + len(out)}/{hi}", flush=True)
    return out


def generate(model, tok, task: str, funcs, cwes, *, max_new_tokens: int, batch: int = 48) -> list[tuple[str, bool]]:
    """Greedy, left-padded batched generation with the evaluation prompt (lora.evaluate._encode_prompt)."""
    import torch
    from .evaluate import _encode_prompt
    prompts = [_encode_prompt(tok, task, f, cwe=c, max_input_tokens=MAX_LEN) for f, c in zip(funcs, cwes)]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i][0]))
    result = [None] * len(prompts)
    model.config.use_cache = True
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        width = max(len(prompts[i][0]) for i in idx)
        ids = torch.tensor([[tok.pad_token_id] * (width - len(prompts[i][0])) + prompts[i][0] for i in idx], device="cuda")
        mask = torch.tensor([[0] * (width - len(prompts[i][0])) + [1] * len(prompts[i][0]) for i in idx], device="cuda")
        with torch.inference_mode():
            gen = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True)
        for k, i in enumerate(idx):
            result[i] = (tok.decode(gen[k, width:], skip_special_tokens=True).strip(), prompts[i][1])
        print(f"generate {task} {min(s + batch, len(order))}/{len(order)}", flush=True)
    return result


def cwe_task(model, tok, prepared: Path, limit: int | None = None) -> dict:
    """Oracle-detection CWE on the labeled validation (49) and test (34) functions; policy from validation."""
    from .contracts import CWE_TASK, parse_cwe
    from .metrics import cwe_metrics
    out = {}
    policy = None
    for name in ("pass2_validation", "pass2_test"):
        rows = _rows(prepared, name)[:limit]
        answers = generate(model, tok, CWE_TASK, [r["func"] for r in rows], [None] * len(rows), max_new_tokens=8)
        preds = [parse_cwe(a) for a, _ in answers]
        targets = [r["target_text"] for r in rows]
        if policy is None:
            from collections import Counter
            support = Counter(targets)
            policy = {"eligible": sorted(support), "majority": support.most_common(1)[0][0]}
        out[name] = {"oracle_detection": cwe_metrics(targets, preds, min_support=1, eligible_classes=policy["eligible"]),
                     "majority_baseline": cwe_metrics(targets, [policy["majority"]] * len(targets), min_support=1,
                                                      eligible_classes=policy["eligible"]),
                     "responses": [{"idx": r["idx"], "target": t, "response": a, "prediction": p}
                                   for r, t, (a, _), p in zip(rows, targets, answers, preds)]}
    return out


def repair_task(model, tok, prepared: Path, split: str = "pass3_test", limit: int | None = None) -> dict:
    """Repairs for every labeled pair's vulnerable function (oracle CWE where labeled), plus the pipeline view:
    detected at 0.50 and predicted CWE correct, as lora.evaluate.evaluate_repairs defines it."""
    from .contracts import CWE_TASK, REPAIR_TASK, parse_cwe
    from .evaluate import _corpus_codebleu, _source_language, _syntax_valid
    from .pair_grpo_data import encode_function
    rows = _rows(prepared, split)[:limit]
    funcs = [r["func"] for r in rows]
    gold = [r.get("cwe") for r in rows]
    det = []
    for i in range(0, len(rows), 64):
        chunk = [{"idx": r["idx"], "label": 1, "func": r["func"]} for r in rows[i:i + 64]]
        det += _detect_scores(model, tok, chunk)
    cwe_pred = [parse_cwe(a) for a, _ in generate(model, tok, CWE_TASK, funcs, [None] * len(rows), max_new_tokens=8)]
    repairs = generate(model, tok, REPAIR_TASK, funcs, gold, max_new_tokens=MAX_LEN, batch=32)
    cand = [a for a, _ in repairs]
    flip = []
    for i in range(0, len(rows), 64):
        chunk = [{"idx": r["idx"], "label": 1, "func": c or " "} for r, c in zip(rows[i:i + 64], cand[i:i + 64])]
        flip += _detect_scores(model, tok, chunk)
    langs = [_source_language(r) for r in rows]
    syntax = [_syntax_valid(c, l) if c else None for c, l in zip(cand, langs)]
    detected = [s >= 0.5 for s in det]
    cwe_ok = [p is not None and g is not None and p == g for p, g in zip(cwe_pred, gold)]
    ready = [d and c for d, c in zip(detected, cwe_ok)]

    def summary(sel):
        n = len(sel)
        if not n:
            return {"rows": 0}
        refs = [rows[i]["target_text"] for i in sel]
        cs = [cand[i] for i in sel]
        ls = [langs[i] for i in sel]
        syn = [syntax[i] for i in sel if syntax[i] is not None]
        gen = [i for i in sel if cand[i]]
        return {"rows": n, "generated": len(gen),
                "syntax_valid": sum(syn) / len(syn) if syn else None,
                "changed_from_input_rate": sum(cand[i].strip() != funcs[i].strip() for i in gen) / len(gen) if gen else None,
                "corpus_codebleu": _corpus_codebleu(refs, cs, ls),
                "identity_baseline_codebleu": _corpus_codebleu(refs, [funcs[i] for i in sel], ls),
                "detector_flip_rate": sum(flip[i] < 0.5 for i in gen if syntax[i] is not False) /
                                      max(1, sum(1 for i in gen if syntax[i] is not False))}
    labeled = [i for i, g in enumerate(gold) if g]
    return {"split": split, "rows": len(rows), "labeled_cwe": len(labeled),
            "detected": sum(detected), "cwe_correct": sum(cwe_ok), "pipeline_ready": sum(ready),
            "pipeline_ready_rate_labeled": sum(ready) / len(labeled) if labeled else None,
            "all_rows": summary(list(range(len(rows)))), "labeled_rows": summary(labeled),
            "pipeline_ready_rows": summary([i for i, r in enumerate(ready) if r]),
            "predictions": [{"idx": r["idx"], "pair_id": r.get("pair_id"), "gold_cwe": g, "predicted_cwe": p,
                             "detection_score": d, "candidate": c, "truncated_prompt": t, "syntax_valid": s,
                             "candidate_detection_score": f}
                            for r, g, p, d, (c, t), s, f in zip(rows, gold, cwe_pred, det, repairs, syntax, flip)]}


def _detect_scores(model, tok, rows) -> list[float]:
    from .pair_grpo_eval import _score_rows
    return [r["score"] for r in _score_rows(model, tok, rows, max_length=MAX_LEN, batch_size=32,
                                            score_verdicts=grpo.score_verdicts)]


def routing_usage(model, tok, prepared: Path, n: int = 256) -> dict:
    """Share of top-2 dispatches per expert, per projection, on validation paired functions."""
    import torch
    from .moe import collect_routing, routing_counts
    from .pair_grpo_data import encode_function
    rows = _rows(prepared, "pass1_validation_paired")[:n]
    totals = {}
    for i in range(0, len(rows), 16):
        enc = [encode_function(tok, r, max_length=MAX_LEN).options[1] for r in rows[i:i + 16]]
        batch = _batch(enc, [0] * len(enc), tok.pad_token_id, "cuda")
        with torch.inference_mode(), collect_routing() as rec:
            grpo.score_sequences(model, batch)
        for name, c in routing_counts(rec, batch.attention_mask).items():
            totals[name] = totals.get(name, 0) + c.double().cpu()
    shares = {k: (v / v.sum()).tolist() for k, v in totals.items()}
    flat = [s for v in shares.values() for s in v]
    ent = [float(-(torch.tensor(v) * torch.tensor(v).clamp_min(1e-12).log()).sum() / math.log(len(v))) for v in shares.values()]
    return {"projections": len(shares), "functions": len(rows), "min_share": min(flat), "max_share": max(flat),
            "uniform_share": 1 / 8, "mean_normalized_entropy": sum(ent) / len(ent), "min_normalized_entropy": min(ent),
            "dead_expert_slots": sum(s == 0 for s in flat), "shares": shares}
