"""Measure what the pinned SAST tools can verify, per allowlisted CWE, on TRAINING data only.

- attackable: some tool emits this CWE (or an alias) at all, so an attacker targeting it can earn reward.
- pair_diff_rate: on real train vulnerable/patched pairs labeled with this CWE, how often the vulnerable member
  has more target findings than its patch (the tools "see" the real bug).
The SAST-verifiable evaluation subset is fixed from this file before any adversarially trained model is scored.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

from .cwe_set import ALLOWLIST, aliases_for
from .sast import language_of, scan, target_count


def _scan(code):
    lang = language_of(code)
    r = scan(code, language=lang or "c")
    return {"lang": lang, "parses": r.parses, "counts": r.counts, "rules": [list(x) for x in r.rules]}


def calibrate(prepared: Path, *, benign_sample: int = 1500, seed: int = 123456, workers: int = 16) -> dict:
    from three_pass.contracts import single_cwe
    pairs = defaultdict(dict)
    for line in (prepared / "pass1_train_paired.jsonl").open():
        r = json.loads(line)
        pairs[r["pair_id"]][r["label"]] = r
    chosen = []
    for pid, m in sorted(pairs.items()):
        c = single_cwe(m[1].get("cwes"))
        if c in ALLOWLIST and 0 in m:
            chosen.append((c, m[1]["func"], m[0]["func"]))
    benign = [json.loads(l) for l in (prepared / "pass1_train.jsonl").open()]
    benign = [r["func"] for r in benign if r["label"] == 0 and r.get("pair_id") is None]
    benign = random.Random(seed).sample(benign, min(benign_sample, len(benign)))
    codes = [v for _, v, _ in chosen] + [p for _, _, p in chosen] + benign
    with ProcessPoolExecutor(workers) as ex:
        scans = list(ex.map(_scan, codes, chunksize=8))
    n = len(chosen)
    vul, pat, ben = scans[:n], scans[n:2 * n], scans[2 * n:]
    emitted = Counter(c for s in scans for c in s["counts"])
    rule_cwes = Counter(f"{t}:{rule}:{c}" for s in scans for t, rule, c in s["rules"])

    def tc(s, cwe):
        return sum(k for c, k in s["counts"].items() if c in aliases_for(cwe))

    per = {}
    for cwe in ALLOWLIST:
        idx = [i for i, (c, _, _) in enumerate(chosen) if c == cwe]
        both = [i for i in idx if vul[i]["parses"] and pat[i]["parses"]]
        per[cwe] = {
            "aliases": sorted(aliases_for(cwe)),
            "attackable": any(c in aliases_for(cwe) for c in emitted),
            "train_pairs": len(idx), "train_pairs_both_parse": len(both),
            "vuln_flagged_rate": sum(tc(vul[i], cwe) > 0 for i in both) / len(both) if both else None,
            "pair_diff_rate": sum(tc(vul[i], cwe) > tc(pat[i], cwe) for i in both) / len(both) if both else None,
            "pair_diff_n": sum(tc(vul[i], cwe) > tc(pat[i], cwe) for i in both),
            "benign_flag_rate": sum(tc(s, cwe) > 0 for s in ben if s["parses"]) / max(1, sum(s["parses"] for s in ben)),
        }
    return {"pairs_scanned": n, "benign_scanned": len(ben),
            "parse_rate": {"vulnerable": sum(s["parses"] for s in vul) / max(1, n),
                           "patched": sum(s["parses"] for s in pat) / max(1, n),
                           "benign": sum(s["parses"] for s in ben) / max(1, len(ben)),
                           "benign_c": sum(s["lang"] == "c" for s in ben) / max(1, len(ben))},
            "emitted_cwes": dict(emitted.most_common()), "top_rules": dict(rule_cwes.most_common(60)), "per_cwe": per}
