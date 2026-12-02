#!/usr/bin/env python3
"""EXPLORATORY follow-up of the Llama-8B forced-answer test (PREREG_L8_FORCED.md; written 2026-12-01 after its result):
where does the remaining forced-answer deficit of shortest replay come from?
  - unfinished attempts at 32k, the accuracy of their forced answers, and whether they end in a repeated passage
    (zlib compression ratio of the last 6,000 characters < 0.15);
  - the forced-answer difference split into problems on which shortest replay left an attempt unfinished and the rest;
  - accuracy on problems on which every attempt of both models finished.
    python3 synth/natcomm_l8_forced_loops.py [--root runs_synth] [--out paper_brevity/data/l8_forced_loops.json]
"""
import argparse, glob, gzip, json, zlib
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="runs_synth")
ap.add_argument("--out", default="paper_brevity/data/l8_forced_loops.json")
a = ap.parse_args()


def ratio(s):
    b = s[-6000:].encode()
    return len(zlib.compress(b)) / max(1, len(b))


out, per = {}, {}
for arm in ("base", "S"):
    d = f"{a.root}/agent_l8fz_{arm}_s2713"
    F = [r for r in map(json.loads, open(f"{d}/forced.jsonl")) if int(r["budget"]) == 32768]
    T = {}
    for f in glob.glob(f"{d}/shard_*.texts.jsonl.gz"):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            T[(r["task_id"], str(r["k"]))] = r["text"]
    un = [r for r in F if r["status"] != "finished"]
    rat = [ratio(T[(r["task_id"], str(r["k"]))]) for r in un]
    fin_rat = [ratio(T[(r["task_id"], str(r["k"]))]) for r in F if r["status"] == "finished"]
    out[arm] = dict(attempts=len(F), unfinished=len(un), unfinished_repeated=int(sum(x < 0.15 for x in rat)),
                    forced_acc_unfinished=round(float(np.mean([int(r["correct_t"]) for r in un])) * 100, 1) if un else None,
                    tail_ratio_unfinished_median=round(float(np.median(rat)), 3) if rat else None,
                    tail_ratio_finished_median=round(float(np.median(fin_rat)), 3))
    p = defaultdict(list)
    for r in F:
        p[r["task_id"]].append((r["status"] == "finished", int(r["correct_t"])))
    per[arm] = p
acc = {arm: {t: np.mean([c for _, c in v]) for t, v in per[arm].items()} for arm in per}
n = len(acc["S"])
P = [t for t, v in per["S"].items() if any(not f for f, _ in v)]
Q = [t for t in per["S"] if t not in P and all(f for f, _ in per["base"][t])]
out["problems_S_unfinished"] = dict(n=len(P), base=round(float(np.mean([acc["base"][t] for t in P])) * 100, 1),
                                    S=round(float(np.mean([acc["S"][t] for t in P])) * 100, 1),
                                    contribution_pts=round(sum(acc["S"][t] - acc["base"][t] for t in P) / n * 100, 2))
out["other_problems_contribution_pts"] = round(sum(acc["S"][t] - acc["base"][t] for t in acc["S"] if t not in P) / n * 100, 2)
out["all_finished_problems"] = dict(n=len(Q), base=round(float(np.mean([acc["base"][t] for t in Q])) * 100, 2),
                                    S=round(float(np.mean([acc["S"][t] for t in Q])) * 100, 2))
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out, indent=1))
