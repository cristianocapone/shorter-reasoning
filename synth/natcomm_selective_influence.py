#!/usr/bin/env python3
"""EXPLORATORY selective-influence check of the first-passage description (written 2026-12-01 after an independent
reading noted that drift and boundary are a reparametrisation of the location and spread of lengths).
Same weights, different instruction: L1-Qwen-1.5B-Max told to think for at most 1,024 tokens (ncx_l1max1k_s0) against the
same model told 4,096 (ncx_l1max4k_s0), MATH-500, 16k generations, fit of synth/natcomm_phase_ddm.py, paired bootstrap
of synth/natcomm_phase_ddm.boot_ratios. A budget instruction should move mainly the boundary.
    python3 synth/natcomm_selective_influence.py [--root runs_synth] -> paper_brevity/data/natcomm_selective_influence.json"""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import natcomm_phase_ddm as P  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="runs_synth")
ap.add_argument("--out", default="paper_brevity/data/natcomm_selective_influence.json"); a = ap.parse_args()


def load(arm, cap=16384):
    d = {}
    for f in glob.glob(f"{a.root}/agent_ncx_{arm}_s0/shard_*.jsonl"):
        for line in open(f):
            r = json.loads(line); L = np.array(r["lens"], float); fin = np.array(r["fins"], bool) & (L <= cap)
            d[r["task_id"]] = (np.minimum(L, cap) / 1000, ~fin)
    return d


x, y = load("l1max1k"), load("l1max4k"); ids = sorted(set(x) & set(y))
fx, fy = P.fit(x, ids), P.fit(y, ids)
ct, cs = P.boot_ratios(fx, fy, ids, ids)
out = dict(comparison="L1-Max told 1k vs told 4k", n=len(ids), boundary=round(float(fx["a"] / fy["a"]), 3), boundary_ci95=ct,
           drift=round(float(np.median(fx["v"] / fy["v"])), 3), drift_ci95=cs,
           median_length_k=[float(np.median(np.concatenate([x[t][0] for t in ids]))),
                            float(np.median(np.concatenate([y[t][0] for t in ids])))])
json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out))
