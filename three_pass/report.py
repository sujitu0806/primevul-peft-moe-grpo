"""Compare the untuned Qwen base with plain LoRA and routed LoRA-MoE after passes 1-3. Writes comparison.json.

Local files only (no GPU). Ungated, single seed, exploratory. Repair scoring needs codebleu + tree-sitter grammars:
    pip install numpy "codebleu>=0.7" "tree-sitter-language-pack>=0.7" tree-sitter-c tree-sitter-cpp
    python -m three_pass.report --results three_pass/results --prepared PATH/TO/prepared
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .evaluate import _corpus_codebleu, _source_language, _syntax_valid
from .metrics import binary_metrics, paired_metrics

MODELS = {"base": "Untuned Qwen2.5-Coder-1.5B", "plain-pass3": "Method 1: plain LoRA, after pass 3",
          "routed-pass3": "Method 2: routed LoRA-MoE, after pass 3"}
FENCE = re.compile(r"^\s*```[a-zA-Z+]*\s*\n(.*?)\n?```\s*$", re.S)


def auc(y, s):
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = ((np.cumsum(cnt) - cnt) + (cnt + 1) / 2)[inv]
    p = y.sum(); n = len(y) - p
    return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * n))



def ap(y, s):
    o = np.argsort(-s, kind="stable"); s2, y2 = s[o], y[o]
    last = np.r_[s2[1:] != s2[:-1], True]
    tp, k = np.cumsum(y2)[last], np.arange(1, len(y2) + 1)[last]
    return float((np.diff(np.r_[0, tp]) * tp / k).sum() / y.sum())



def recall_at_fpr(y, s, f=.01):
    neg = np.sort(s[y == 0])[::-1]
    t = neg[int(f * len(neg))]
    return float((s[y == 1] > t).mean())



def order(pairs):
    by = {}
    for r in pairs:
        by.setdefault(r["pair_id"], {})[r["label"]] = r["score"]
    v = [1 if p[1] > p[0] else .5 if p[1] == p[0] else 0 for p in by.values()]
    return sum(v) / len(v)



def load(run, name):
    f = run / f"{name}.json"
    return json.loads(f.read_text()) if f.is_file() else None


def full_test(run, m):
    parts = sorted(run.glob(f"{m}-detect_test_[0-9]*_[0-9]*.json"), key=lambda f: int(f.stem.split("_")[-2]))
    rows = [r for f in parts for r in json.loads(f.read_text())]
    return rows if len(rows) == 25911 else None


def strip(c):
    m = FENCE.match(c or "")
    return m.group(1) if m else (c or "")


def repair(run, m, gold_rows):
    r = load(run, f"{m}-repair")
    if r is None:
        return None
    pred = r["predictions"]
    assert [str(p["idx"]) for p in pred] == [str(g["idx"]) for g in gold_rows], "repair rows differ"
    langs = [_source_language(g) for g in gold_rows]
    out = {k: r[k] for k in ("rows", "labeled_cwe", "detected", "cwe_correct", "pipeline_ready", "pipeline_ready_rate_labeled")}
    for name, sel in (("labeled", [i for i, g in enumerate(gold_rows) if g.get("cwe")]), ("all", list(range(len(pred))))):
        refs, ls = [gold_rows[i]["target_text"] for i in sel], [langs[i] for i in sel]
        funcs = [gold_rows[i]["func"] for i in sel]
        s = {"rows": len(sel), "identity_codebleu": _corpus_codebleu(refs, funcs, ls)}
        for mode, f in (("raw", lambda c: c or ""), ("unfenced", strip)):
            cand = [f(pred[i]["candidate"]) for i in sel]
            s[mode] = {"syntax_valid": float(np.mean([bool(_syntax_valid(c, l)) for c, l in zip(cand, ls)])),
                       "codebleu": _corpus_codebleu(refs, cand, ls),
                       "changed": float(np.mean([c.strip() != x.strip() for c, x in zip(cand, funcs)]))}
        s["detector_flip_rate"] = float(np.mean([pred[i]["candidate_detection_score"] < .5 for i in sel]))
        s["truncated_prompt"] = sum(bool(pred[i]["truncated_prompt"]) for i in sel)
        out[name] = s
    return out


def cwe(run, m):
    r = load(run, f"{m}-cwe")
    if r is None:
        return None
    return {split: {"macro_f1": v["oracle_detection"]["macro_f1"], "accuracy": v["oracle_detection"]["accuracy"],
                    "parsed": v["oracle_detection"]["coverage"], "majority_macro_f1": v["majority_baseline"]["macro_f1"],
                    "majority_accuracy": v["majority_baseline"]["accuracy"], "rows": v["oracle_detection"]["rows"]}
            for split, v in r.items()}


def paired(rows, t=.5):
    return paired_metrics(rows, threshold=t)["counts"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    p.add_argument("--prepared", type=Path, required=True)
    a = p.parse_args()
    run = a.results
    gold = [json.loads(l) for l in (a.prepared / "pass3_test.jsonl").read_text().splitlines() if l.strip()]
    rng = np.random.default_rng(0)
    report = {"status": "ungated, single seed (123456), exploratory; no tuned cutoff (only paired validation, 50% vulnerable, was scored)",
              "models": {}, "passes": {}}
    base_full = full_test(run, "base")
    y = np.array([r["label"] for r in base_full])
    boot = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
    sb = np.array([r["score"] for r in base_full])
    bb = {"auc": np.array([auc(y[i], sb[i]) for i in boot]), "ap": np.array([ap(y[i], sb[i]) for i in boot])}
    for m, label in MODELS.items():
        full, tp = full_test(run, m), load(run, f"{m}-detect_test_paired_0_1128")
        e = {"label": label}
        if full:
            assert [r["idx"] for r in full] == [r["idx"] for r in base_full]
            s = np.array([r["score"] for r in full])
            e["test"] = {"auc": auc(y, s), "ap": ap(y, s), "recall_at_1pct_fpr": recall_at_fpr(y, s),
                         "f1_at_0_5": binary_metrics(y.tolist(), s.tolist())["f1"],
                         "fp_at_0_5": binary_metrics(y.tolist(), s.tolist())["counts"]["fp"]}
            if m != "base":
                for k, f in (("auc", auc), ("ap", ap)):
                    d = np.array([f(y[i], s[i]) for i in boot]) - bb[k]
                    e["test"][f"d{k}_vs_base_95ci"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            e["test_pairs_at_0_5"] = paired(tp)
            e["test_pair_order"] = order(tp)
        e["cwe"], e["repair"] = cwe(run, m), repair(run, m, gold)
        report["models"][m] = e
    for fam in ("plain", "routed"):
        for st in ("pass1", "pass2", "pass3"):
            vp, tp, tr = (load(run, f"{fam}-{st}-detect_validation_paired_0_1124"), load(run, f"{fam}-{st}-detect_test_paired_0_1128"),
                          load(run, f"train-{fam}-{st}"))
            if tp is None:
                continue
            report["passes"][f"{fam}/{st}"] = {
                "val_pairs": paired(vp), "test_pairs": paired(tp), "test_pair_order": order(tp),
                "test_paired_auc": auc(np.array([r["label"] for r in tp]), np.array([r["score"] for r in tp])),
                "cwe": cwe(run, f"{fam}-{st}") if st == "pass2" else None,
                "train_minutes": tr["seconds"] / 60 if tr else None, "steps": tr["steps_run"] if tr else None,
                "examples": tr.get("examples") if tr else None, "skipped": tr.get("skipped_target_too_long") if tr else None}
    bp, bv = load(run, "base-detect_test_paired_0_1128"), load(run, "base-detect_validation_paired_0_1124")
    report["passes"]["base"] = {"val_pairs": paired(bv), "test_pairs": paired(bp), "test_pair_order": order(bp),
                                "test_paired_auc": auc(np.array([r["label"] for r in bp]), np.array([r["score"] for r in bp]))}
    for st in ("pass1", "pass3"):
        r = load(run, f"routed-{st}-routing")
        if r:
            report.setdefault("routing", {})[st] = {k: r[k] for k in r if k != "shares"}
    # UniXcoder reference on the same full test split (computed from the team's saved scores, not reproducible here).
    report["unixcoder_reference"] = {"auc": 0.8244, "ap": 0.1666, "recall_at_1pct_fpr": 0.1727, "f1_at_0_5": 0.2284,
                                     "pair_order": 0.4326}
    tests = load(run, "moe-tests")
    report["moe_tests"] = tests["tail"].strip().splitlines()[-1] if tests else None
    (run / "comparison.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
