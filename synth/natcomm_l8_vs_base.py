#!/usr/bin/env python3
"""Exploratory (2026-11-30), not part of the pre-registered replication (PREREG_L8_MIXED_32K.md):
(1) the untouched R1-Distill-Llama-8B against the two replay students on the same 500 problems at 32k: accuracy
    (finished and correct attempts / all attempts) and correct answers per million generated tokens, with paired
    problem-bootstrap 95% intervals (10,000 resamples, numpy default_rng(0));
(2) a rescaling check of the path-choice reading, for Llama-8B and Qwen3-4B: multiply every random-replay length by the
    ratio of the shortest- to random-replay median lengths (all attempts) and count the rescaled lengths above the
    threshold on the mixed-length problems; compare with the observed shortest-replay share.
    python3 synth/natcomm_l8_vs_base.py [--l8 runs_synth_l8/runs_synth] [--qwen paper_brevity/data/nc32_records]
Writes paper_brevity/data/natcomm_l8_vs_base.json.
"""
import argparse, glob, json
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--l8", default="runs_synth_l8/runs_synth")
ap.add_argument("--qwen", default="paper_brevity/data/nc32_records")
a = ap.parse_args()

def l8(arm):
    d = defaultdict(list)
    for f in glob.glob(f"{a.l8}/agent_l832mix_{arm}_s*/shard_*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            d[r["task_id"]] += [(L, int(o and fi), fi) for L, o, fi in zip(r["lens"], r["oks"], r["fins"])]
    return d

def qw(arm):
    d = defaultdict(list)
    for f in glob.glob(f"{a.qwen}/agent_nc32_q4_{arm}_s*/forced.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r["budget"] == 32768:
                fin = r["status"] == "finished"
                d[r["task_id"]].append((r["n_tokens"], int(fin and bool(r["correct_t"])), fin))
    return d

B = 10_000
def boot(x, y, stat, seed=0):
    rng = np.random.default_rng(seed); n = len(x); bs = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n); bs[i] = stat(x[idx], y[idx])
    return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]

out = {}
L = {k: l8(k) for k in ("base", "S", "R")}
ids = sorted(set.intersection(*[set(v) for v in L.values()]))
acc = {k: np.array([np.mean([c for _, c, _ in L[k][t]]) for t in ids]) for k in L}
cor = {k: np.array([sum(c for _, c, _ in L[k][t]) for t in ids], float) for k in L}
tok = {k: np.array([sum(n for n, _, _ in L[k][t]) for t in ids], float) for k in L}
res = dict(n_problems=len(ids), accuracy_pct={k: round(100 * acc[k].mean(), 3) for k in L},
           correct_per_million={k: round(1e6 * cor[k].sum() / tok[k].sum(), 2) for k in L})
for k in ("S", "R"):
    res[f"{k}_minus_base_acc_pts"] = round(100 * (acc[k] - acc["base"]).mean(), 3)
    res[f"{k}_minus_base_acc_ci"] = [round(100 * v, 3) for v in boot(acc[k], acc["base"], lambda x, y: (x - y).mean())]
    xk = np.stack([cor[k], tok[k]], 1); xb = np.stack([cor["base"], tok["base"]], 1)
    res[f"{k}_minus_base_cpm"] = round(res["correct_per_million"][k] - res["correct_per_million"]["base"], 2)
    res[f"{k}_minus_base_cpm_ci"] = boot(xk, xb, lambda x, y: 1e6 * (x[:, 0].sum() / x[:, 1].sum() - y[:, 0].sum() / y[:, 1].sum()))
out["llama_untouched_vs_students"] = res

def rescale_check(D, thr, name):
    base, S, R = D["base"], D["S"], D["R"]
    mixed = [t for t in base if min(n for n, _, _ in base[t]) <= thr < max(n for n, _, _ in base[t]) and t in S and t in R]
    medS = np.median([n for t in S for n, _, _ in S[t]]); medR = np.median([n for t in R for n, _, _ in R[t]])
    lam = medS / medR
    obsR = np.mean([n > thr for t in mixed for n, _, _ in R[t]]); obsS = np.mean([n > thr for t in mixed for n, _, _ in S[t]])
    pred = np.mean([n * lam > thr for t in mixed for n, _, _ in R[t]])
    return dict(model=name, threshold=thr, n_mixed=len(mixed), median_ratio=round(float(lam), 3),
                random_long_pct=round(100 * obsR, 1), shortest_long_pct=round(100 * obsS, 1), rescaled_random_long_pct=round(100 * pred, 1))
thr_l8 = float(np.median([n for t in L["base"] for n, _, _ in L["base"][t]]))
out["rescaling_check"] = [rescale_check(L, thr_l8, "R1-Distill-Llama-8B"),
                          rescale_check({k: qw(k) for k in ("base", "S", "R")}, 3217, "Qwen3-4B")]
json.dump(out, open("paper_brevity/data/natcomm_l8_vs_base.json", "w"), indent=1)
print(json.dumps(out, indent=1))
