#!/usr/bin/env python3
"""Pre-registered analysis (paper_brevity/natcomm/PREREG_L8_FORCED.md): R1-Distill-Llama-8B, untouched model (base) vs
shortest-replay student (S), new 32k generations (seed 2713, K=4, MATH-500) with forced answers at 8k, 16k and 32k.
Per sample at budget t (rows of runs_synth/agent_l8fz_<arm>_s2713/forced.jsonl):
  cut-as-wrong  finished within t and correct;   forced  correct with the answer forced at t (correct_t).
Per problem: mean over the 4 samples. Paired bootstrap over problems, B = 10,000, numpy default_rng(0), 95% percentile
interval, P = 2 min(share <= 0, share >= 0).
H1: at 32k, D = (forced S - forced base) - (cut S - cut base) > 0 with P < 0.05 (the deficit of S shrinks with forcing).
H2: at 32k, forced S - forced base has a 95% lower bound above -1 point (non-inferior within 1 point).
Secondary: the same quantities at 8k and 16k; finished shares; tokens.
    python3 synth/natcomm_l8_forced_analysis.py [--root runs_synth] [--out paper_brevity/data/l8_forced.json]
"""
import argparse, json
from collections import defaultdict
import numpy as np

B = 10_000
BUDGETS = (8192, 16384, 32768)

def load(root, arm):
    d = defaultdict(lambda: defaultdict(list))
    for l in open(f"{root}/agent_l8fz_{arm}_s2713/forced.jsonl"):
        r = json.loads(l)
        if r["status"] == "not_evaluable" or r["correct_t"] is None:
            continue
        fin = r["status"] == "finished"
        d[r["task_id"]][r["budget"]].append((float(fin and r["correct_t"]), float(r["correct_t"]), float(fin)))
    return d

def boot(x):
    rng = np.random.default_rng(0); n = len(x); bs = np.empty(B)
    for i0 in range(0, B, 1000):
        idx = rng.integers(0, n, size=(min(1000, B - i0), n)); bs[i0:i0 + len(idx)] = x[idx].mean(1)
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return dict(est=round(float(x.mean()), 3), ci95=[round(float(np.percentile(bs, q)), 3) for q in (2.5, 97.5)], P=round(float(p), 4))

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="runs_synth"); ap.add_argument("--out", default="paper_brevity/data/l8_forced.json")
a = ap.parse_args()
D = {k: load(a.root, k) for k in ("base", "S")}
ids = sorted(t for t in set(D["base"]) & set(D["S"]) if all(len(D[k][t][b]) == 4 for k in D for b in BUDGETS))
res = dict(n_problems=len(ids), arms={}, budgets={})
M = {k: {b: np.array([np.mean(D[k][t][b], axis=0) for t in ids]) for b in BUDGETS} for k in D}
for k in D:
    res["arms"][k] = {str(b): dict(cut_as_wrong=round(100 * M[k][b][:, 0].mean(), 2), forced=round(100 * M[k][b][:, 1].mean(), 2),
                                   finished=round(100 * M[k][b][:, 2].mean(), 2)) for b in BUDGETS}
for b in BUDGETS:
    cut = (M["S"][b][:, 0] - M["base"][b][:, 0]) * 100; frc = (M["S"][b][:, 1] - M["base"][b][:, 1]) * 100
    res["budgets"][str(b)] = dict(S_minus_base_cut=boot(cut), S_minus_base_forced=boot(frc), D=boot(frc - cut))
r32 = res["budgets"]["32768"]
res["H1"] = dict(D=r32["D"], supported=r32["D"]["est"] > 0 and r32["D"]["P"] < 0.05)
res["H2"] = dict(forced=r32["S_minus_base_forced"], supported=r32["S_minus_base_forced"]["ci95"][0] > -1)
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
