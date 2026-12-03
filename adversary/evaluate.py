"""Score defenders on held-out PrimeVul splits (and held-out synthetic attacks). Metrics are computed locally by
adversary.report from the saved per-function scores.

Models: routed-pass1 (the defender before RL), control (defender GRPO on real data only), adversarial.
"""
from __future__ import annotations

import json
from pathlib import Path
import random

PARTS = ["test_paired", "val_paired", "test_0", "test_1", "test_2", "test_3", "val_cwe", "attacks"]
ATTACKERS = ["initial-attacker", "adversarial-attacker"]
N_TEST = 25911


def _rows(prepared: Path, name: str):
    return [json.loads(l) for l in (prepared / f"{name}.jsonl").open() if l.strip()]


def _keep(r):
    return {k: r.get(k) for k in ("idx", "label", "pair_id", "cwes")}


def part_rows(prepared: Path, part: str, root: Path, pilot: bool):
    if part == "test_paired":
        rows = _rows(prepared, "pass1_test_paired")
    elif part == "val_paired":
        rows = _rows(prepared, "pass1_validation_paired")
    elif part.startswith("test_"):
        i = int(part[-1])
        rows = _rows(prepared, "pass1_test")[i * N_TEST // 4:(i + 1) * N_TEST // 4]
    elif part == "val_cwe":   # every CWE-labeled vulnerable validation function + 5000 random benign ones
        allv = _rows(prepared, "pass1_validation")
        ben = [r for r in allv if r["label"] == 0]
        rows = [r for r in allv if r["label"] == 1 and r.get("cwes")] + random.Random(0).sample(ben, 5000)
    elif part == "attacks":
        rows = []
        for a in ATTACKERS:   # each verified attack (label 1) plus its benign test parent (label 0)
            hits = [json.loads(l) for l in (root / "attacks" / f"{a}.jsonl").open()]
            rows += [{**r, "attacker": a} for r in hits]
            parents = {r["parent_idx"]: r["parent_func"] for r in hits}
            rows += [{"idx": f"{a}:parent:{i}", "parent_idx": i, "label": 0, "cwes": [], "func": f, "attacker": a}
                     for i, f in parents.items()]
    else:
        raise ValueError(part)
    return rows[:48] if pilot else rows


def make_attacks(prepared: Path, root: Path, attacker: str, pilot: bool) -> dict:
    """SAST-verified rewrites of held-out TEST benign functions (never seen in RL), 2 samples per input."""
    import torch
    from .attacker_grpo import judge, sample
    from .dataset import attack_inputs
    from .train_loop import _load, attack_targets
    out = root / "attacks" / f"{attacker}.jsonl"
    if out.is_file():
        return {"cached": True}
    torch.manual_seed(7)
    weights = None if attacker == "initial-attacker" else root / "adversarial" / "attacker" / "frozen_adapter"
    model, tok = _load(weights)
    targets = attack_targets(json.loads((root.parent / "calibration.json").read_text()))
    test = [r for r in _rows(prepared, "pass1_test") if r["label"] == 0]
    random.Random(11).shuffle(test)
    inputs = attack_inputs([{"idx": r["idx"], "func": r["func"], "label": 0} for r in test], tok, max_tokens=384,
                           limit=32 if pilot else 600)
    rng = random.Random(13)
    cwes = [rng.choice(targets) for _ in inputs]
    hits, n = [], 0
    for s in range(0, len(inputs), 16):
        rows, cw = inputs[s:s + 16], cwes[s:s + 16]
        for (prompt, group), r, c in zip(sample(model, tok, rows, cw, group_size=2, max_new_tokens=768), rows, cw):
            for seq, fin in group:
                n += 1
                v = judge(r["func"], c, tok.decode(seq, skip_special_tokens=True), fin)
                if v["hit"]:
                    hits.append({"idx": f"{attacker}:{r['idx']}:{len(hits)}", "parent_idx": r["idx"], "label": 1,
                                 "cwes": [c], "func": v["code"], "parent_func": r["func"]})
        print(f"attacks {attacker} {min(s + 16, len(inputs))}/{len(inputs)} hits {len(hits)}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(h) + "\n" for h in hits))
    return {"inputs": len(inputs), "samples": n, "hits": len(hits)}


def run_remote(spec: dict, prepared: Path, pipe: Path, commit) -> dict:
    from three_pass import moe_pipeline as mp
    from .train_loop import _load
    root = pipe / spec["run"]
    if spec["part"] == "make_attacks":
        r = make_attacks(prepared, root, spec["model"], spec.get("pilot"))
        commit()
        return r
    out = root / "eval" / f"{spec['model']}-{spec['part']}.json"
    if out.is_file():
        return json.loads(out.read_text())
    rows = part_rows(prepared, spec["part"], root, spec.get("pilot"))
    adapter = Path("/opt/fix/three_pass/weights/routed/pass1/frozen_adapter") if spec["model"] == "routed-pass1" \
        else root / spec["model"] / "defender" / "frozen_adapter"
    model, tok = _load(adapter)
    scores = mp._detect_scores(model, tok, [{"idx": i, "label": r["label"], "func": r["func"]} for i, r in enumerate(rows)])
    result = [{**_keep(r), **({"attacker": r["attacker"], "parent_idx": r["parent_idx"]} if "attacker" in r else {}),
               "score": s} for r, s in zip(rows, scores)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    commit()
    return result
