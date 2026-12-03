"""Compare defenders by CWE scope from saved scores (local, numpy only).

    python -m adversary.report --results adversary_runs/full --calibration adversary_runs/calibration.json

Scopes restrict the VULNERABLE side only; negatives are always every benign function of the split (AUC does not
depend on prevalence; AP does, so compare AP only within a scope). PrimeVul's test release labels a CWE on only
35 of 695 vulnerable test functions, so CWE-scoped numbers rest on few positives: read the CIs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .cwe_set import ALLOWLIST

MODELS = ["routed-pass1", "control", "adversarial"]
THREE_PASS = Path(__file__).resolve().parents[1] / "three_pass" / "results"


def auc(y, s):
    """Mann-Whitney AUC with average ranks for ties (scores are bf16-coarse, so ties are common)."""
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if not pos or not neg:
        return float("nan")
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    avg = upper - (counts - 1) / 2.0
    ranks = avg[inv]
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def ap(y, s):
    o = np.argsort(-s, kind="mergesort")
    yy = y[o]
    tp = np.cumsum(yy)
    return float((tp / np.arange(1, len(yy) + 1))[yy == 1].sum() / max(1, yy.sum()))


def sast_verifiable(cal, min_pairs=10, min_rate=.1):
    """Fixed from training data before any RL model was scored: allowlisted CWEs a pinned tool can emit
    (attackable) AND that the tools flag on the real vulnerable member of >= min_pairs TRAIN pairs at least
    min_rate of the time. (A first rule, vulnerable flagged more than its patch in >= 20% of pairs, selected no
    CWE at all: the best was CWE-120 at 10%.)"""
    return sorted(c for c, v in cal["per_cwe"].items() if v["attackable"]
                  and v["train_pairs_both_parse"] >= min_pairs and (v["vuln_flagged_rate"] or 0) >= min_rate)


def scopes(cal):
    return {"all": None, "cwe_labeled": "any", "rl_trained_cwes": set(ALLOWLIST),
            "sast_attackable": {c for c, v in cal["per_cwe"].items() if v["attackable"]}, "sast_verifiable": set(sast_verifiable(cal))}


def in_scope(row, scope):
    if row["label"] == 0 or scope is None:
        return True
    c = row.get("cwes") or []
    if scope == "any":
        return len(c) > 0
    return len(c) == 1 and c[0] in scope


def load(results, model, parts):
    rows = []
    for p in parts:
        f = results / f"eval-{model}-{p}.json"
        if not f.is_file():
            return None
        rows += json.loads(f.read_text())
    return rows


def boot_delta(y, a, b, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = []
    for _ in range(n):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d.append(fn(y[i], a[i]) - fn(y[i], b[i]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def detection_block(by_model, scope):
    ref = next(iter(by_model.values()))
    keep = np.array([in_scope(r, scope) for r in ref])
    y = np.array([r["label"] for r in ref])[keep]
    s = {m: np.array([r["score"] for r in rows])[keep] for m, rows in by_model.items()}
    out = {"positives": int(y.sum()), "negatives": int((y == 0).sum()), "models": {}}
    for m, v in s.items():
        out["models"][m] = {"auc": auc(y, v), "ap": ap(y, v), "recall_at_0_5": float((v[y == 1] >= .5).mean()) if y.sum() else None,
                            "fpr_at_0_5": float((v[y == 0] >= .5).mean())}
    if "adversarial" in s and y.sum() >= 2:
        for other in ("control", "routed-pass1"):
            if other in s:
                out[f"adversarial_minus_{other}_auc_95ci"] = boot_delta(y, s["adversarial"], s[other], auc)
    return out


def paired_block(by_model, scope):
    out = {}
    for m, rows in by_model.items():
        pairs = {}
        for r in rows:
            pairs.setdefault(r["pair_id"], {})[r["label"]] = r
        good = [p for p in pairs.values() if 0 in p and 1 in p and in_scope(p[1], scope)]
        v = np.array([p[1]["score"] for p in good])
        b = np.array([p[0]["score"] for p in good])
        out[m] = {"pairs": len(good), "pair_correct_at_0_5": int(((v >= .5) & (b < .5)).sum()),
                  "vuln_scored_higher": float((v > b).mean()) if len(good) else None}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    a = p.parse_args()
    cal = json.loads(a.calibration.read_text())
    sc = scopes(cal)
    rep = {"scopes": {k: (sorted(v) if isinstance(v, set) else v) for k, v in sc.items()},
           "sast_verifiable_rule": sast_verifiable.__doc__.strip(), "test": {}, "validation_cwe": {}, "pooled_cwe": {},
           "paired_test": {}, "paired_val": {}, "attacks": {}}
    test = {m: load(a.results, m, [f"test_{i}" for i in range(4)]) for m in MODELS}
    test = {m: r for m, r in test.items() if r}
    # context: untuned Qwen and routed pass 3 from three_pass/results (same test rows, same prompt)
    for name, prefix in (("base", "base"), ("routed-pass3", "routed-pass3")):
        parts = sorted(THREE_PASS.glob(f"{prefix}-detect_test_[0-9]*_[0-9]*.json"), key=lambda f: int(f.stem.split("_")[-2]))
        rows = [r for f in parts for r in json.loads(f.read_text())]
        ref = next(iter(test.values()))
        if len(rows) == len(ref) and [r["idx"] for r in rows] == [r["idx"] for r in ref]:
            test[name] = [{**x, "score": r["score"]} for x, r in zip(ref, rows)]
    val = {m: load(a.results, m, ["val_cwe"]) for m in MODELS}
    val = {m: r for m, r in val.items() if r}
    for k, scope in sc.items():
        rep["test"][k] = detection_block(test, scope)
        if k != "all":
            rep["validation_cwe"][k] = detection_block(val, scope)
            pooled = {m: test[m] + val[m] for m in val if m in test}
            rep["pooled_cwe"][k] = detection_block(pooled, scope)
        for split in ("test", "val"):
            pr = {m: load(a.results, m, [f"{split}_paired"]) for m in MODELS}
            rep[f"paired_{split}"][k] = paired_block({m: r for m, r in pr.items() if r}, scope)
    att = {m: load(a.results, m, ["attacks"]) for m in MODELS}
    for attacker in ("initial-attacker", "adversarial-attacker"):
        blk = {}
        for m, rows in att.items():
            if not rows:
                continue
            rr = [r for r in rows if r["attacker"] == attacker]
            y = np.array([r["label"] for r in rr])
            s = np.array([r["score"] for r in rr])
            parent = {r["parent_idx"]: r["score"] for r in rr if r["label"] == 0}
            hi = [r["score"] > parent[r["parent_idx"]] for r in rr if r["label"] == 1]
            blk[m] = {"attacks": int(y.sum()), "detected_at_0_5": float((s[y == 1] >= .5).mean()) if y.sum() else None,
                      "auc_attack_vs_parent": auc(y, s), "attack_scored_above_parent": float(np.mean(hi)) if hi else None}
        rep["attacks"][attacker] = blk
    (a.results / "comparison.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
