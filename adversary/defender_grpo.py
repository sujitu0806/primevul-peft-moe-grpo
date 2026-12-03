"""Defender YES/NO GRPO on the PrimeVul + attacker mix, with the pipeline's own detection prompt.

Fixes vs. the first version:
- On-policy single update: old log-probs are the detached current ones (before: eval-mode vs train-mode, so the
  PPO ratio measured dropout noise).
- Default G=8 sampled verdicts per function (one forward pass scores both verdicts, so extra samples are free);
  with G=2 most groups had identical actions and zero advantage.
- Router load-balancing loss kept during RL.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class DefenderStepStats:
    mean_reward: float
    accuracy: float
    p_yes_on_positives: float
    p_yes_on_negatives: float
    loss: float
    aux: float


def defender_step(model, tok, batch: Sequence[dict[str, Any]], *, optimizer, group_size: int, aux_coef: float,
                  max_length: int = 2048, micro: int = 8):
    import torch
    from three_pass.moe import collect_routing, routing_aux_loss
    from three_pass.pair_grpo_data import encode_function, function_batch
    from three_pass.pair_grpo_objective import group_advantages
    from three_pass.pair_grpo_run import score_verdicts
    from .rewards import defender_reward

    enc = [encode_function(tok, {"func": r["func"], "label": int(r["label"]), "idx": i}, max_length=max_length)
           for i, r in enumerate(batch)]
    labels = torch.tensor([int(r["label"]) for r in batch], device="cuda")
    model.train(True)
    model.config.use_cache = False
    optimizer.zero_grad(set_to_none=True)
    total_loss = total_aux = 0.0
    all_rewards, all_actions, p_yes = [], [], []
    for s in range(0, len(enc), micro):
        fb = function_batch(enc[s:s + micro], tok.pad_token_id, "cuda")
        y = labels[s:s + micro]
        with torch.autocast("cuda", dtype=torch.bfloat16), collect_routing() as routing:
            logp = score_verdicts(model, fb)                         # [b, 2] = (NO, YES)
        aux = routing_aux_loss(routing, fb.attention_mask)
        with torch.no_grad():
            actions = (torch.rand(len(y), group_size, device="cuda") < logp[:, None, 1].exp()).long()
            rewards = torch.tensor([[defender_reward(prediction_vulnerable=bool(a), label_vulnerable=bool(t))
                                     for a in row] for row, t in zip(actions.tolist(), y.tolist())], device="cuda")
        adv = group_advantages(rewards)
        chosen = logp[:, None, :].expand(-1, group_size, -1).gather(-1, actions[..., None]).squeeze(-1)
        loss = (-(adv * chosen).mean(-1).sum() + aux_coef * aux * len(y)) / len(enc)
        loss.backward()
        total_loss += float(loss.detach())
        total_aux += float(aux.detach()) * len(y) / len(enc)
        all_rewards.append(rewards.cpu())
        all_actions.append((actions == y[:, None]).float().cpu())
        p_yes += list(zip(logp[:, 1].detach().exp().tolist(), y.tolist()))
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    pos = [p for p, t in p_yes if t == 1]
    neg = [p for p, t in p_yes if t == 0]
    return DefenderStepStats(
        mean_reward=float(torch.cat(all_rewards).mean()), accuracy=float(torch.cat(all_actions).mean()),
        p_yes_on_positives=sum(pos) / max(1, len(pos)), p_yes_on_negatives=sum(neg) / max(1, len(neg)),
        loss=total_loss, aux=total_aux)
