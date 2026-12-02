#!/usr/bin/env python3
"""EXPLORATORY cost control for the published-methods test (MATH-500): give spontaneous answers the same maximum total
length as forced ones. At budgets t = 4k and 8k a forced answer may add up to 24 instruction tokens and 1,024 answer
tokens, so a spontaneous attempt is counted correct if it finished correctly within t + 1,048 tokens. Same contrasts,
per-problem means and paired bootstrap (10,000, default_rng(0)) as synth/natcomm_ext_analysis.py.
    python3 synth/natcomm_ext_equal_cap.py [--root runs_synth] -> paper_brevity/data/natcomm_ext_equal_cap.json"""
import argparse, glob, json
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="runs_synth")
ap.add_argument("--out", default="paper_brevity/data/natcomm_ext_equal_cap.json"); a = ap.parse_args()
PAIRS = [("arora_a02", "r1base"), ("thinkprune", "r1base"), ("dler", "r1base"), ("l1max4k", "dsr")]


def spont(arm, cap):
    d = {}
    for f in glob.glob(f"{a.root}/agent_ncx_{arm}_s0/shard_*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            d[r["task_id"]] = np.mean([o and fi and L <= cap for o, fi, L in zip(r["oks"], r["fins"], r["lens"])])
    return d


def forced(arm, t):
    acc = defaultdict(list)
    for line in open(f"{a.root}/agent_ncx_{arm}_s0/forced.jsonl"):
        r = json.loads(line)
        if r["budget"] == t and r["status"] != "not_evaluable" and r["correct_t"] is not None:
            acc[r["task_id"]].append(r["correct_t"])
    return {k: np.mean(v) for k, v in acc.items()}


def boot(d):
    rng = np.random.default_rng(0); n = len(d)
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10000)])
    return dict(est=round(float(d.mean()), 3), ci95=[round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])])


cs, cf, ids, cells = [], [], None, []
for t in (4096, 8192):
    for m, b in PAIRS:
        sm, sb, fm, fb = spont(m, t + 1048), spont(b, t + 1048), forced(m, t), forced(b, t)
        ids = ids or sorted(set(sm) & set(sb) & set(fm) & set(fb))
        x = np.array([sm[i] - sb[i] for i in ids]) * 100; y = np.array([fm[i] - fb[i] for i in ids]) * 100
        cs.append(x); cf.append(y); cells.append(dict(a=m, b=b, budget=t, spont_tplus=round(float(x.mean()), 2),
                                                      forced=round(float(y.mean()), 2)))
S, F = np.mean(cs, axis=0), np.mean(cf, axis=0)
out = dict(n=len(ids), spont_at_t_plus_1048=boot(S), forced_at_t=boot(F), difference=boot(F - S), cells=cells)
json.dump(out, open(a.out, "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "cells"}))
