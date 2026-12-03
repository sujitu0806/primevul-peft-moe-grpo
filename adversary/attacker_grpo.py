"""Generative attacker GRPO (function-only rewrites, G>=2)."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

import torch
from torch import Tensor

from three_pass.pair_grpo_objective import clipped_grpo_loss, group_advantages
from .cwe_set import sample_cwe
from .prompts import build_attack_messages
from .rewards import AttackerOutcome, attacker_reward
from .sast import scan_code


_FENCE = re.compile(r"^```(?:\w+)?\s*|\s*```$", re.MULTILINE)


def _strip_fences(text: str) -> str:
    return _FENCE.sub("", text).strip()


def render_attack_prompt(tokenizer: Any, func: str, cwe: str) -> str:
    messages = build_attack_messages(func, cwe)
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_candidates(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    group_size: int = 2,
    max_new_tokens: int = 512,
    temperature: float = 0.8,
) -> list[list[str]]:
    """Sample G function rewrites per prompt."""
    if group_size < 2:
        raise ValueError("Attacker GRPO requires group_size >= 2")
    device = next(model.parameters()).device
    outputs: list[list[str]] = [[] for _ in prompts]
    model.eval()
    for index, prompt in enumerate(prompts):
        encoded = tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(device)
        attention = encoded["attention_mask"].to(device)
        for _ in range(group_size):
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            completion = tokenizer.decode(
                generated[0, input_ids.shape[1]:], skip_special_tokens=True
            )
            outputs[index].append(_strip_fences(completion))
    return outputs


def sequence_logprobs(
    model: Any,
    tokenizer: Any,
    prompt: str,
    completion: str,
) -> Tensor:
    """Sum token log-probs of completion tokens under teacher forcing."""
    device = next(model.parameters()).device
    prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    completion_ids = tokenizer(completion, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    if completion_ids.numel() == 0:
        return torch.zeros((), device=device)
    input_ids = torch.cat([prompt_ids, completion_ids]).unsqueeze(0).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(input_ids=input_ids, use_cache=False).logits
    # Predict completion tokens from positions prompt_len-1 ... end-2
    start = prompt_ids.numel() - 1
    end = input_ids.shape[1] - 1
    step_logits = logits[0, start:end].float()
    targets = input_ids[0, prompt_ids.numel():]
    logp = step_logits.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)
    return logp.sum()


@dataclass
class AttackerStepStats:
    mean_reward: float
    parse_rate: float
    cwe_hit_rate: float
    escape_rate: float
    loss: float


def attacker_step(
    model: Any,
    tokenizer: Any,
    batch: Sequence[dict[str, Any]],
    *,
    defender: Any,
    defender_tokenizer: Any,
    detect_fn,
    optimizer: Any,
    group_size: int = 2,
    max_new_tokens: int = 512,
    clip_eps: float = 0.2,
    rng: Any = None,
) -> AttackerStepStats:
    """One GRPO update for the attacker with frozen defender scoring."""
    import random
    rng = rng or random.Random()
    prompts = []
    metas = []
    for row in batch:
        cwe = sample_cwe(rng)
        prompt = render_attack_prompt(tokenizer, row["func"], cwe)
        prompts.append(prompt)
        metas.append({"func": row["func"], "cwe": cwe, "idx": row.get("idx")})

    # Sample with frozen dropout behavior for old log-probs; then score under train mode.
    was_training = model.training
    candidates = generate_candidates(
        model, tokenizer, prompts, group_size=group_size, max_new_tokens=max_new_tokens
    )

    rewards = torch.zeros(len(batch), group_size, dtype=torch.float32)
    old_logps = torch.zeros(len(batch), group_size, dtype=torch.float32)
    parse_flags = []
    hit_flags = []
    escape_flags = []
    buffer_rows: list[dict[str, Any]] = []

    model.eval()
    for i, (prompt, meta, options) in enumerate(zip(prompts, metas, candidates)):
        for j, text in enumerate(options):
            changed = bool(text.strip()) and text.strip() != meta["func"].strip()
            sast = scan_code(text if text.strip() else " ")
            from .cwe_set import target_hit
            cwe_hit = bool(sast.parses and changed and target_hit(meta["cwe"], sast.cwes))
            defender_yes = None
            if cwe_hit:
                score = detect_fn(defender, defender_tokenizer, [text])[0]
                defender_yes = score >= 0.5
            reward = attacker_reward(AttackerOutcome(
                parses=sast.parses,
                changed=changed,
                cwe_hit=cwe_hit,
                defender_says_vulnerable=defender_yes,
            ))
            rewards[i, j] = reward
            with torch.no_grad():
                old_logps[i, j] = sequence_logprobs(model, tokenizer, prompt, text).detach().cpu()
            parse_flags.append(sast.parses)
            hit_flags.append(cwe_hit)
            escape_flags.append(bool(cwe_hit and defender_yes is False))
            buffer_rows.append({
                "func": text if text.strip() else meta["func"],
                "label": int(cwe_hit),
                "cwe": meta["cwe"],
                "source": "attacker",
                "reward": reward,
                "parent_idx": meta.get("idx"),
            })

    advantages = group_advantages(rewards)
    device = next(model.parameters()).device
    model.train(True)
    optimizer.zero_grad(set_to_none=True)
    new_logps = torch.zeros(len(batch), group_size, device=device)
    for i, (prompt, options) in enumerate(zip(prompts, candidates)):
        for j, text in enumerate(options):
            new_logps[i, j] = sequence_logprobs(model, tokenizer, prompt, text)
    loss = clipped_grpo_loss(
        new_logps,
        old_logps.to(device),
        advantages.to(device),
        clip_eps=clip_eps,
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    optimizer.step()
    model.train(was_training)

    # Attach buffer onto model for the train loop to collect.
    model._last_attacker_buffer = buffer_rows  # type: ignore[attr-defined]
    return AttackerStepStats(
        mean_reward=float(rewards.mean()),
        parse_rate=sum(parse_flags) / max(1, len(parse_flags)),
        cwe_hit_rate=sum(hit_flags) / max(1, len(hit_flags)),
        escape_rate=(sum(escape_flags) / sum(hit_flags)) if sum(hit_flags) else 0.0,
        loss=float(loss.detach().cpu()),
    )
