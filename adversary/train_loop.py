"""Alternating attacker / defender GRPO train loop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any

from three_pass.artifacts import write_json
from three_pass.load import detect
from .attacker_grpo import attacker_step
from .dataset import load_allowlisted_vulnerables, load_benign, mix_defender_batch
from .defender_grpo import defender_step
from .model_io import load_routed, save_routed, set_trainable


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--attacker-init", type=Path, required=True,
                   help="Path to routed frozen_adapter (usually pass3)")
    p.add_argument("--defender-init", type=Path, required=True,
                   help="Path to routed frozen_adapter (pass1 or pass3)")
    p.add_argument("--benign-limit", type=int, default=1000)
    p.add_argument("--vuln-limit", type=int, default=2000)
    p.add_argument("--group-size", type=int, default=2)
    p.add_argument("--attacker-batch", type=int, default=2)
    p.add_argument("--defender-batch", type=int, default=8)
    p.add_argument("--steps-per-phase", type=int, default=50)
    p.add_argument("--alternations", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=123456)
    p.add_argument("--save-every-phase", action="store_true", default=True)
    return p


def _optimizer(model, lr: float):
    import torch
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=0.0)


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Adversary GRPO expects a CUDA GPU")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    benign = load_benign(args.prepared_dir, limit=args.benign_limit, seed=args.seed)
    vulnerables = load_allowlisted_vulnerables(
        args.prepared_dir, limit=args.vuln_limit, seed=args.seed
    )
    print(f"Loaded benign={len(benign)} allowlisted_vuln={len(vulnerables)}", flush=True)

    attacker, attacker_tok = load_routed(args.attacker_init, trainable=True)
    defender, defender_tok = load_routed(args.defender_init, trainable=True)
    attacker_opt = _optimizer(attacker, args.lr)
    defender_opt = _optimizer(defender, args.lr)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    attacker_buffer: list[dict[str, Any]] = []
    global_step = 0

    for alt in range(args.alternations):
        # ---- Attacker phase ----
        set_trainable(attacker, True)
        set_trainable(defender, False)
        defender.eval()
        for step in range(args.steps_per_phase):
            batch = [dict(rng.choice(benign)) for _ in range(args.attacker_batch)]
            stats = attacker_step(
                attacker,
                attacker_tok,
                batch,
                defender=defender,
                defender_tokenizer=defender_tok,
                detect_fn=detect,
                optimizer=attacker_opt,
                group_size=args.group_size,
                max_new_tokens=args.max_new_tokens,
                rng=rng,
            )
            buf = getattr(attacker, "_last_attacker_buffer", [])
            attacker_buffer = (buf + attacker_buffer)[:2000]
            global_step += 1
            row = {"phase": "attacker", "alternation": alt, "step": step, **stats.__dict__}
            history.append(row)
            if step == 0 or (step + 1) % 5 == 0:
                print(f"alt{alt} attacker {step+1}/{args.steps_per_phase}: {row}", flush=True)

        if args.save_every_phase:
            save_routed(attacker, out / f"attacker_alt{alt}" / "frozen_adapter", max(1, global_step))

        # ---- Defender phase ----
        set_trainable(defender, True)
        set_trainable(attacker, False)
        attacker.eval()
        for step in range(args.steps_per_phase):
            batch = mix_defender_batch(
                benign=benign,
                vulnerables=vulnerables,
                attacker_rows=attacker_buffer,
                batch_size=args.defender_batch,
                rng=rng,
            )
            stats = defender_step(
                defender,
                defender_tok,
                batch,
                optimizer=defender_opt,
                group_size=args.group_size,
            )
            global_step += 1
            row = {"phase": "defender", "alternation": alt, "step": step, **stats.__dict__}
            history.append(row)
            if step == 0 or (step + 1) % 5 == 0:
                print(f"alt{alt} defender {step+1}/{args.steps_per_phase}: {row}", flush=True)

        if args.save_every_phase:
            save_routed(defender, out / f"defender_alt{alt}" / "frozen_adapter", max(1, global_step))

    save_routed(attacker, out / "attacker_final" / "frozen_adapter", max(1, global_step))
    save_routed(defender, out / "defender_final" / "frozen_adapter", max(1, global_step))
    summary = {
        "benign": len(benign),
        "allowlisted_vulnerables": len(vulnerables),
        "alternations": args.alternations,
        "steps_per_phase": args.steps_per_phase,
        "group_size": args.group_size,
        "history": history,
    }
    write_json(out / "train_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    summary = run(args)
    print(json.dumps({k: summary[k] for k in summary if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
