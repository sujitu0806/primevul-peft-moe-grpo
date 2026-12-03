"""Alternating attacker / defender GRPO on routed LoRA-MoE adapters (Qwen2.5-Coder-1.5B).

Arms (same seed, data, defender steps and label balance):
- adversarial: attacker phase then defender phase, repeated; the defender's 30% "attacker" slot holds
  SAST-verified attacker rewrites (label 1).
- control: defender phases only; that slot holds real PrimeVul vulnerable functions instead.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time

from .cwe_set import ALLOWLIST

DEFAULTS = {
    "alternations": 4, "attacker_steps": 20, "defender_steps": 40, "attacker_batch": 8, "attacker_group": 8,
    "defender_batch": 16, "defender_group": 8, "attacker_lr": 5e-5, "defender_lr": 2e-5, "max_new_tokens": 768,
    "attack_input_max_tokens": 384, "attack_inputs": 4000, "benign_limit": None, "vuln_limit": 2000,
    "buffer_size": 2000, "seed": 123456,
}
PILOT = {"alternations": 1, "attacker_steps": 2, "defender_steps": 3, "attack_inputs": 64}


def attack_targets(calibration: dict) -> list[str]:
    """Allowlisted CWEs some pinned tool can emit at all; others can never earn the hit reward."""
    return [c for c in ALLOWLIST if calibration["per_cwe"][c]["attackable"]]


def _opt(model, lr):
    import torch
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)


def _load(adapter: Path | None):
    """Routed LoRA-MoE; adapter None = fresh adapter (zero B factors), i.e. exactly the untuned Qwen at start."""
    from three_pass import moe_pipeline as mp
    model, tok = mp.load("routed", adapter, trainable=True)
    model._progressive_moe_stage, model._progressive_moe_parent = "pass3", None
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.eval()
    return model, tok


def run_remote(spec: dict, prepared: Path, root: Path, commit) -> dict:
    import torch
    from three_pass import moe_pipeline as mp
    from three_pass.progressive_moe_train import AUX, save_weights
    from .attacker_grpo import attacker_step
    from .dataset import attack_inputs, load_benign, load_vulnerables, mix_defender_batch
    from .defender_grpo import defender_step

    arm = spec["arm"]
    cfg = {**DEFAULTS, **(PILOT if spec.get("pilot") else {}), **spec.get("overrides", {})}
    out = root / arm
    if (out / "train.json").is_file():
        return json.loads((out / "train.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    calibration = json.loads((root.parent / "calibration.json").read_text())
    targets = attack_targets(calibration)
    weights = Path("/opt/fix/three_pass/weights/routed")
    defender, dtok = _load(weights / "pass1" / "frozen_adapter")
    dopt = _opt(defender, cfg["defender_lr"])
    benign = load_benign(prepared, limit=cfg["benign_limit"], seed=cfg["seed"])
    vulnerables = load_vulnerables(prepared, ALLOWLIST, limit=cfg["vuln_limit"], seed=cfg["seed"])
    attacker = inputs = aopt = None
    if arm == "adversarial":
        # Attacker starts from untuned Qwen with a fresh routed adapter: on 384 train probes it produced 9
        # SAST-verified injections vs 1 for the repair-trained pass-3 adapter, which tends to add checks instead.
        attacker, atok = _load(None)
        aopt = _opt(attacker, cfg["attacker_lr"])
        inputs = attack_inputs(benign, atok, max_tokens=cfg["attack_input_max_tokens"], limit=cfg["attack_inputs"])
    print(f"{arm}: benign {len(benign)} real vulnerable {len(vulnerables)} attack inputs "
          f"{len(inputs) if inputs else 0} targets {targets}", flush=True)
    detect = lambda m, t, funcs: mp._detect_scores(m, t, [{"idx": i, "label": 1, "func": f} for i, f in enumerate(funcs)])
    history, buffer, attack_log, started, step = [], [], [], time.monotonic(), 0
    pool = ThreadPoolExecutor(16)
    for alt in range(cfg["alternations"]):
        if arm == "adversarial":
            for s in range(cfg["attacker_steps"]):
                rows = [rng.choice(inputs) for _ in range(cfg["attacker_batch"])]
                cwes = [rng.choice(targets) for _ in rows]
                stats, hits, log = attacker_step(attacker, atok, rows, cwes, defender=defender, defender_tok=dtok,
                                                 detect_fn=detect, optimizer=aopt, group_size=cfg["attacker_group"],
                                                 max_new_tokens=cfg["max_new_tokens"], aux_coef=AUX, pool=pool)
                buffer = (hits + buffer)[:cfg["buffer_size"]]
                attack_log += [{**x, "alternation": alt, "step": s} for x in log]
                step += 1
                row = {"phase": "attacker", "alternation": alt, "step": s, "buffer": len(buffer),
                       "seconds": time.monotonic() - started, **stats.__dict__}
                history.append(row)
                print(json.dumps(row), flush=True)
            if not buffer:
                print("WARNING: attacker produced no verified hits yet; defender slot falls back to real vulnerables", flush=True)
        for s in range(cfg["defender_steps"]):
            batch = mix_defender_batch(benign=benign, vulnerables=vulnerables, attacker_rows=buffer,
                                       batch_size=cfg["defender_batch"], rng=rng)
            stats = defender_step(defender, dtok, batch, optimizer=dopt, group_size=cfg["defender_group"], aux_coef=AUX)
            step += 1
            row = {"phase": "defender", "alternation": alt, "step": s, "attacker_share": sum(b["source"] == "attacker" for b in batch) / len(batch),
                   "seconds": time.monotonic() - started, **stats.__dict__}
            history.append(row)
            if s % 5 == 0 or s == cfg["defender_steps"] - 1:
                print(json.dumps(row), flush=True)
        save_weights(defender, out / f"defender_alt{alt}" / "frozen_adapter", step)
        if attacker is not None:
            save_weights(attacker, out / f"attacker_alt{alt}" / "frozen_adapter", step)
        (out / "history.json").write_text(json.dumps(history))
        commit()
    save_weights(defender, out / "defender" / "frozen_adapter", step)
    if attacker is not None:
        save_weights(attacker, out / "attacker" / "frozen_adapter", step)
        (out / "attack_buffer.jsonl").write_text("".join(json.dumps(b) + "\n" for b in buffer))
        (out / "attack_log.json").write_text(json.dumps(attack_log))
    by_cwe = {}
    for x in attack_log:
        d = by_cwe.setdefault(x["cwe"], {"samples": 0, "hits": 0, "escapes": 0})
        d["samples"] += 1
        d["hits"] += x["hit"]
        d["escapes"] += bool(x["hit"] and x["defender_score"] < .5)
    info = {"arm": arm, "config": cfg, "targets": targets, "benign": len(benign), "real_vulnerables": len(vulnerables),
            "real_vulnerable_cwes": sorted({v["cwe"] for v in vulnerables}), "attack_inputs": len(inputs) if inputs else 0,
            "steps": step, "seconds": time.monotonic() - started, "attack_by_cwe": by_cwe, "final_buffer": len(buffer),
            "gpu": torch.cuda.get_device_name(), "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "history": history}
    (out / "train.json").write_text(json.dumps(info))
    commit()
    return info


def probe(prepared: Path, root: Path, n_prompts: int = 96, group: int = 4) -> dict:
    """Hit rate of candidate attacker inits on TRAIN benign functions (no defender, no update)."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from three_pass import moe_pipeline as mp
    from .attacker_grpo import judge, sample
    from .dataset import attack_inputs, load_benign
    targets = attack_targets(json.loads((root.parent / "calibration.json").read_text()))
    out = {}
    for name in ("routed-pass3", "untuned"):
        torch.manual_seed(1)
        if name == "untuned":
            model, tok = _load(None)
        else:
            model, tok = _load(Path("/opt/fix/three_pass/weights/routed/pass3/frozen_adapter"))
        rows = attack_inputs(load_benign(prepared, seed=5), tok, max_tokens=384, limit=n_prompts)
        rng = random.Random(3)
        cwes = [rng.choice(targets) for _ in rows]
        jobs = []
        for s in range(0, len(rows), 16):
            for (_, g), r, c in zip(sample(model, tok, rows[s:s + 16], cwes[s:s + 16], group_size=group, max_new_tokens=768),
                                    rows[s:s + 16], cwes[s:s + 16]):
                jobs += [(r["func"], c, tok.decode(seq, skip_special_tokens=True), fin) for seq, fin in g]
        with ThreadPoolExecutor(16) as ex:
            v = list(ex.map(lambda j: judge(*j), jobs))
        per = {}
        for j, x in zip(jobs, v):
            d = per.setdefault(j[1], [0, 0])
            d[0] += x["hit"]
            d[1] += 1
        out[name] = {"samples": len(v), "hits": sum(x["hit"] for x in v), "parse": sum(x["parses"] for x in v) / len(v),
                     "similar": sum(x["similar"] for x in v) / len(v), "per_cwe": per,
                     "examples": [x["code"][:1500] for x in v if x["hit"]][:4]}
        del model
        torch.cuda.empty_cache()
    return out
