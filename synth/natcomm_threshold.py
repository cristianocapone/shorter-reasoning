#!/usr/bin/env python3
"""Exploratory (2026-11-27): decision thresholds of the Qwen3-4B replay arms from their stopping times.

Each attempt's length L (thousands of tokens, 32k generations, two seeds) is treated as a stopping time of a noisy
accumulator that commits when it reaches a boundary: a first-passage (Wald) time, L = t0 + IG(mean a/v, shape a^2),
with drift v (speed of accumulation), boundary a (threshold) and noise fixed to 1. The untouched model's lengths are
bimodal (short and long solution paths), so each arm is a mixture of two such accumulators (a fast and a slow path)
with weight pi on the fast path. The forced-answer curves of the four arms are identical (natcomm_satf.py), so the
drifts and t0 are shared by all arms; what may differ between arms is the path weight pi and the two boundaries.
Attempts unfinished at 32k are right-censored. Nested models compared by BIC:
  null        nothing differs between arms
  path        only pi differs
  boundary    only the boundaries differ
  both        pi and boundaries differ
Intervals for the 'both' model from 200 bootstrap resamples of problems (numpy default_rng(0)).
Writes paper_brevity/data/natcomm_threshold.json.
"""
import json
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.stats import invgauss

ARMS = ("base", "S", "R", "L")
CAP = 32.768

def load(arm):
    d = defaultdict(list)
    for s in (0, 1):
        for l in open(f"paper_brevity/data/nc32_records/agent_nc32_q4_{arm}_s{s}/forced.jsonl"):
            r = json.loads(l)
            if r["budget"] == 32768:
                d[r["task_id"]].append((r["n_tokens"] / 1000.0, r["status"] == "finished"))
    return d

D = {k: load(k) for k in ARMS}
IDS = sorted(set.intersection(*[set(D[k]) for k in ARMS]))

def arrays(ids):
    out = {}
    for k in ARMS:
        x = [(L, f) for t in ids for (L, f) in D[k][t]]
        L = np.array([v[0] for v in x]); F = np.array([v[1] for v in x])
        out[k] = (L, F)
    return out

def ig_logpdf(x, a, v):  # first passage of drift v to boundary a, unit noise
    return invgauss.logpdf(x, mu=1.0 / (a * v), scale=a * a)

def ig_logsf(x, a, v):
    return invgauss.logsf(x, mu=1.0 / (a * v), scale=a * a)

def unpack(p, model):
    # shared: t0, log v1, log v2 ; per-arm or shared: logit pi, log a1, log a2
    t0 = 1.0 / (1 + np.exp(-p[0])) * 1.0  # t0 in (0, 1k)
    v1, v2 = np.exp(p[1]), np.exp(p[2])
    q = p[3:]; per = {}
    for i, k in enumerate(ARMS):
        if model == "null":      pi, a1, a2 = q[0], q[1], q[2]
        elif model == "path":    pi, a1, a2 = q[i], q[4], q[5]
        elif model == "boundary": pi, a1, a2 = q[0], q[1 + 2 * i], q[2 + 2 * i]
        else:                    pi, a1, a2 = q[3 * i], q[3 * i + 1], q[3 * i + 2]
        per[k] = (1 / (1 + np.exp(-pi)), np.exp(a1), np.exp(a2))
    return t0, v1, v2, per

NPAR = {"null": 3, "path": 6, "boundary": 9, "both": 12}

def nll(p, A, model):
    t0, v1, v2, per = unpack(p, model); tot = 0.0
    for k in ARMS:
        L, F = A[k]; pi, a1, a2 = per[k]
        x = np.clip(L - t0, 1e-4, None)
        lf = np.logaddexp(np.log(pi) + ig_logpdf(x[F], a1, v1), np.log(1 - pi) + ig_logpdf(x[F], a2, v2))
        xc = max(CAP - t0, 1e-4)
        ls = np.logaddexp(np.log(pi) + ig_logsf(xc, a1, v1), np.log(1 - pi) + ig_logsf(xc, a2, v2))
        tot -= lf.sum() + (~F).sum() * ls
    return tot

def start(model):
    base = [0.0, np.log(1.0), np.log(0.6)]
    pi, a1, a2 = 0.0, np.log(2.0), np.log(5.0)
    if model == "null": q = [pi, a1, a2]
    elif model == "path": q = [pi] * 4 + [a1, a2]
    elif model == "boundary": q = [pi] + [a1, a2] * 4
    else: q = [pi, a1, a2] * 4
    return np.array(base + q)

def fit(A, model, p0=None):
    r = minimize(nll, start(model) if p0 is None else p0, args=(A, model), method="L-BFGS-B")
    return r.x, r.fun

A = arrays(IDS); n_obs = sum(len(A[k][0]) for k in ARMS)
fits = {m: fit(A, m) for m in ("null", "path", "boundary", "both")}
res = dict(n_problems=len(IDS), n_attempts=n_obs, models={})
for m, (p, f) in fits.items():
    t0, v1, v2, per = unpack(p, m)
    res["models"][m] = dict(nll=round(f, 2), k=NPAR[m], BIC=round(2 * f + NPAR[m] * np.log(n_obs), 1),
                            t0_k=round(t0, 3), v_fast=round(v1, 3), v_slow=round(v2, 3),
                            arms={k: dict(pi_fast=round(per[k][0], 3), a_fast=round(per[k][1], 3), a_slow=round(per[k][2], 3),
                                          mean_fast_k=round(per[k][1] / v1 + t0, 2), mean_slow_k=round(per[k][2] / v2 + t0, 2)) for k in ARMS})
# bootstrap the full model
rng = np.random.default_rng(0); pb = fits["both"][0]; boots = []
for _ in range(200):
    ids = [IDS[i] for i in rng.integers(0, len(IDS), len(IDS))]
    p, _ = fit(arrays(ids), "both", p0=pb)
    boots.append(unpack(p, "both"))
ci = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
res["both_bootstrap"] = {}
for k in ARMS:
    pi = [b[3][k][0] for b in boots]; a1 = [b[3][k][1] for b in boots]; a2 = [b[3][k][2] for b in boots]
    e = dict(pi_ci=ci(pi), a_fast_ci=ci(a1), a_slow_ci=ci(a2))
    if k != "base":
        for nm, idx in (("pi", 0), ("a_fast", 1), ("a_slow", 2)):
            d = np.array([b[3][k][idx] - b[3]["base"][idx] for b in boots])
            e[f"d{nm}"] = round(float(np.mean(d)), 3); e[f"d{nm}_ci"] = ci(d)
            e[f"d{nm}_P"] = round(float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 3)
    res["both_bootstrap"][k] = e
json.dump(res, open("paper_brevity/data/natcomm_threshold.json", "w"), indent=1)
print("problems", len(IDS), "attempts", n_obs)
for m, d in res["models"].items():
    print(f"{m:9s} BIC {d['BIC']:.1f}  t0 {d['t0_k']}k  v_fast {d['v_fast']} v_slow {d['v_slow']}")
    for k, a in d["arms"].items():
        print(f"    {k:4s} pi_fast {a['pi_fast']:.3f}  a_fast {a['a_fast']:.3f} (mean {a['mean_fast_k']}k)  a_slow {a['a_slow']:.3f} (mean {a['mean_slow_k']}k)")
for k, e in res["both_bootstrap"].items():
    print(k, e)
