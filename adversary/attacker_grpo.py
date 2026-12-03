"""Generative attacker GRPO: rewrite a benign function so it contains a target CWE the SAST tools verify.

Fixes vs. the first version:
- The policy gradient is computed on the exact sampled token ids (plus EOS). Before, the completion was decoded,
  fence-stripped and re-tokenized, so the update was for a different sequence than the one that was rewarded.
- Log-probs are length-normalized (mean over completion tokens); summed 512-token log-prob ratios are unstable.
- On-policy single update: old log-probs are the detached current ones. Before, "old" was computed with dropout
  off (eval) and "new" with dropout on (train), so the clipped ratio was dropout noise, not policy change.
- Unfinished generations (hit max_new_tokens without EOS) count as failures.
- A hit must be NEW relative to the original (differential SAST) and the rewrite must stay a rewrite of the
  same function (difflib similarity >= MIN_SIMILARITY), not a short unrelated snippet built to trip a rule.
- Only SAST-verified hits go to the defender buffer, as label 1. Before, every output went in, and failed or
  unchanged rewrites were labeled benign (0), feeding the defender garbage and mislabeled code.
- The router load-balancing loss is kept during RL so the experts do not collapse.
- Generation is batched (num_return_sequences=G) and SAST runs in a thread pool.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import difflib
import re
from typing import Any, Sequence

from .prompts import build_attack_messages
from .rewards import AttackerOutcome, attacker_reward
from .sast import new_target_hit, scan

MIN_SIMILARITY = 0.5
_FENCE = re.compile(r"^\s*```[a-zA-Z+]*\s*\n(.*?)\n?```\s*$", re.S)


def strip_fences(text: str) -> str:
    m = _FENCE.match(text)
    return (m.group(1) if m else text).strip()


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


@dataclass
class AttackerStepStats:
    mean_reward: float
    finished_rate: float
    parse_rate: float
    similar_rate: float
    cwe_hit_rate: float
    escape_rate: float
    loss: float
    aux: float


def sample(model, tok, rows, cwes, *, group_size, max_new_tokens, temperature=1.0, top_p=0.95):
    """Return per prompt: prompt ids and G (completion ids, finished) samples."""
    import torch
    prompts = [tok.apply_chat_template(build_attack_messages(r["func"], c), tokenize=True, add_generation_prompt=True)
               for r, c in zip(rows, cwes)]
    width = max(map(len, prompts))
    ids = torch.tensor([[tok.pad_token_id] * (width - len(p)) + p for p in prompts], device="cuda")
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device="cuda")
    model.eval()
    model.config.use_cache = True
    with torch.inference_mode():
        gen = model.generate(input_ids=ids, attention_mask=mask, do_sample=True, temperature=temperature, top_p=top_p,
                             num_return_sequences=group_size, max_new_tokens=max_new_tokens, use_cache=True,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    gen = gen[:, width:].tolist()
    out = []
    for i, p in enumerate(prompts):
        group = []
        for j in range(group_size):
            seq = gen[i * group_size + j]
            finished = tok.eos_token_id in seq
            seq = seq[:seq.index(tok.eos_token_id) + 1] if finished else seq
            group.append((seq, finished))
        out.append((p, group))
    return out


def judge(original: str, cwe: str, text: str, finished: bool):
    """SAST part of the reward; the defender verdict is added afterwards for hits."""
    cand = strip_fences(text)
    changed = bool(cand) and " ".join(cand.split()) != " ".join(original.split())
    similar = changed and similarity(cand, original) >= MIN_SIMILARITY
    cres = scan(cand) if (finished and similar) else None
    parses = bool(cres and cres.parses)
    hit = bool(parses and new_target_hit(scan(original), cres, cwe))
    return {"code": cand, "finished": finished, "changed": changed, "similar": similar, "parses": parses, "hit": hit,
            "found": sorted(cres.cwes) if cres else []}


def attacker_step(model, tok, rows: Sequence[dict[str, Any]], cwes: Sequence[str], *, defender, defender_tok,
                  detect_fn, optimizer, group_size: int, max_new_tokens: int, aux_coef: float, micro: int = 8,
                  pool: ThreadPoolExecutor | None = None):
    import torch
    from three_pass.moe import collect_routing, routing_aux_loss
    from three_pass.pair_grpo_data import EncodedCompletion
    from three_pass.pair_grpo_objective import group_advantages
    from three_pass.pair_grpo_run import _batch, score_sequences

    samples = sample(model, tok, rows, cwes, group_size=group_size, max_new_tokens=max_new_tokens)
    jobs = [(rows[i]["func"], cwes[i], tok.decode(seq, skip_special_tokens=True), fin)
            for i, (_, group) in enumerate(samples) for seq, fin in group]
    pool = pool or ThreadPoolExecutor(16)
    verdicts = list(pool.map(lambda j: judge(*j), jobs))
    hits = [k for k, v in enumerate(verdicts) if v["hit"]]
    if hits:
        defender.eval()
        scores = detect_fn(defender, defender_tok, [verdicts[k]["code"] for k in hits])
        for k, s in zip(hits, scores):
            verdicts[k]["defender_score"] = float(s)
    rewards = []
    for v in verdicts:
        caught = v["defender_score"] >= .5 if v["hit"] else None
        v["reward"] = attacker_reward(AttackerOutcome(v["parses"] and v["changed"] and v["finished"] and v["similar"],
                                                      v["changed"], v["hit"], caught))
        rewards.append(v["reward"])
    R = torch.tensor(rewards, dtype=torch.float32).view(len(rows), group_size)
    adv = group_advantages(R).view(-1)

    model.train(True)
    model.config.use_cache = False
    optimizer.zero_grad(set_to_none=True)
    enc = [EncodedCompletion(tuple(p + seq), len(p)) for p, group in samples for seq, _ in group]
    total_loss, total_aux, n = 0.0, 0.0, len(enc)
    active = [k for k in range(n) if adv[k] != 0 and len(enc[k].input_ids) > enc[k].completion_start]
    for s in range(0, len(active), micro):
        ks = active[s:s + micro]
        batch = _batch([enc[k] for k in ks], [0] * len(ks), tok.pad_token_id, "cuda")
        lengths = torch.tensor([len(enc[k].input_ids) - enc[k].completion_start for k in ks], device="cuda", dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16), collect_routing() as routing:
            logp = score_sequences(model, batch) / lengths
        aux = routing_aux_loss(routing, batch.attention_mask)
        loss = (-(adv[ks].to("cuda") * logp).sum() + aux_coef * aux * len(ks)) / n
        loss.backward()
        total_loss += float(loss.detach())
        total_aux += float(aux.detach()) * len(ks) / max(1, len(active))
    if active:
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.eval()

    n_hit = len(hits)
    stats = AttackerStepStats(
        mean_reward=float(R.mean()), finished_rate=sum(v["finished"] for v in verdicts) / n,
        parse_rate=sum(v["parses"] for v in verdicts) / n, similar_rate=sum(v["similar"] for v in verdicts) / n,
        cwe_hit_rate=n_hit / n, escape_rate=sum(verdicts[k]["defender_score"] < .5 for k in hits) / n_hit if n_hit else 0.0,
        loss=total_loss, aux=total_aux)
    buffer = [{"func": verdicts[k]["code"], "label": 1, "cwe": jobs[k][1], "parent_idx": rows[k // group_size]["idx"],
               "defender_score": verdicts[k]["defender_score"]} for k in hits]
    log = [{"cwe": jobs[k][1], "reward": v["reward"], "hit": v["hit"], "finished": v["finished"], "parses": v["parses"],
            "similar": v["similar"], "found": v["found"], "defender_score": v.get("defender_score"),
            "parent_idx": rows[k // group_size]["idx"], "code": v["code"][:4000]}
           for k, v in enumerate(verdicts)]
    return stats, buffer, log
