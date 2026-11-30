#!/usr/bin/env python3
"""Exploratory (2026-11-27): third parameter of the speed-accuracy description, the stopping lag.

Response-signal (forced) accuracy:   A_f(t) = lam - (lam - a0) exp(-beta t)        (natcomm_satf.py)
Free-response accuracy (cut attempts scored wrong, an attempt counts only if it stops by itself within t):
    A_cut(t) = A_f(t - V)  for t > V, else 0
i.e. an attempt stops V tokens (thousands) after its answer becomes available: the forced curve shifted right by a
stopping lag V, with depth, speed and a0 fixed from the forced fit. V plays the role of caution (decision threshold,
verification after the answer is in hand) in sequential-sampling models. A second variant lets the lag vary between
attempts, exponential with mean V (hypo-exponential stop time); both are reported.
Per family: joint SATF fit (shared a0) on forced accuracies, then V per arm on cut-as-wrong accuracies; 1,000 paired
bootstrap resamples of problems refit everything (numpy default_rng(0)). Writes paper_brevity/data/natcomm_satf_stop.json.
"""
import glob, json
from collections import defaultdict
import numpy as np
from scipy.optimize import least_squares, minimize_scalar

def load(path_glob, budgets, field):
    acc = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(path_glob):
        for l in open(f):
            r = json.loads(l)
            if r["budget"] in budgets and r.get("correct_t") is not None and r["status"] != "not_evaluable":
                v = float(r["correct_t"]) if field == "forced" else float(r["status"] == "finished" and bool(r["correct_t"]))
                acc[r["task_id"]][r["budget"]].append(v)
    return acc

def mats(paths, budgets):
    F = {k: load(p, budgets, "forced") for k, p in paths.items()}
    C = {k: load(p, budgets, "cut") for k, p in paths.items()}
    ids = sorted(set.intersection(*[set(a) for a in F.values()]))
    ids = [t for t in ids if all(all(len(F[k][t][b]) > 0 for b in budgets) for k in F)]
    mk = lambda A: {k: np.array([[np.mean(A[k][t][b]) for b in budgets] for t in ids]) for k in A}
    return ids, mk(F), mk(C)

def fit_forced(y, arms, T):
    def resid(p):
        a0 = p[0]; return np.concatenate([p[1+2*i] - (p[1+2*i]-a0)*np.exp(-np.exp(p[2+2*i])*T) - y[k] for i, k in enumerate(arms)])
    p0 = [0.3] + sum([[y[k][-1], np.log(0.5)] for k in arms], [])
    r = least_squares(resid, p0, bounds=([0]+[0, np.log(1e-3)]*len(arms), [1]+[1, np.log(20)]*len(arms)))
    p = r.x; return p[0], {k: (p[1+2*i], float(np.exp(p[2+2*i]))) for i, k in enumerate(arms)}

def Af(t, a0, lam, beta):
    return np.where(t > 0, lam - (lam - a0) * np.exp(-beta * np.clip(t, 0, None)), 0.0)

def Acut_shift(T, V, a0, lam, beta):
    return Af(T - V, a0, lam, beta)

def Acut_exp(T, V, a0, lam, beta):
    # stop = availability (point mass a0/lam at 0, else Exp(beta)) + lag ~ Exp(1/V); P(stop <= t) * lam
    m = max(V, 1e-6); g = 1.0 / m
    p_imm = a0 / lam
    cdf_lag = 1 - np.exp(-g * T)
    if abs(g - beta) < 1e-6:
        hypo = 1 - np.exp(-beta * T) * (1 + beta * T)
    else:
        hypo = 1 - (g * np.exp(-beta * T) - beta * np.exp(-g * T)) / (g - beta)
    return lam * (p_imm * cdf_lag + (1 - p_imm) * hypo)

def fit_V(ycut, a0, lam, beta, T, model):
    f = Acut_shift if model == "shift" else Acut_exp
    r = minimize_scalar(lambda V: np.sum((f(T, V, a0, lam, beta) - ycut) ** 2), bounds=(0.0, 30.0), method="bounded")
    V = float(r.x); return V, float(np.sqrt(np.mean((f(T, V, a0, lam, beta) - ycut) ** 2)) * 100)

def run(name, paths, budgets, ref, B=1000):
    arms = list(paths); T = np.array(budgets) / 1000.0
    ids, MF, MC = mats(paths, budgets)
    def one(idx):
        a0, P = fit_forced({k: MF[k][idx].mean(0) for k in arms}, arms, T)
        out = {}
        for k in arms:
            lam, beta = P[k]
            out[k] = {m: fit_V(MC[k][idx].mean(0), a0, lam, beta, T, m) for m in ("shift", "exp")}
        return out
    est = one(np.arange(len(ids)))
    rng = np.random.default_rng(0)
    boots = [one(rng.integers(0, len(ids), len(ids))) for _ in range(B)]
    res = dict(family=name, n=len(ids), arms={})
    for k in arms:
        d = {}
        for m in ("shift", "exp"):
            v = np.array([b[k][m][0] for b in boots])
            d[m] = dict(V_k=round(est[k][m][0], 3), V_ci=[round(float(np.percentile(v, q)), 3) for q in (2.5, 97.5)],
                        rmse_pts=round(est[k][m][1], 2))
            if k != ref:
                dv = v - np.array([b[ref][m][0] for b in boots])
                d[m].update(dV_k=round(est[k][m][0] - est[ref][m][0], 3), dV_ci=[round(float(np.percentile(dv, q)), 3) for q in (2.5, 97.5)],
                            dV_P=round(float(min(1, 2 * min((dv <= 0).mean(), (dv >= 0).mean()))), 4))
        res["arms"][k] = d
    return res

EXT = "runs_synth_ext/runs_synth/agent_ncx_{}_s0/forced.jsonl"; Bx = [1024, 2048, 4096, 8192, 16384]
QW = "paper_brevity/data/nc32_records/agent_nc32_q4_{}_s*/forced.jsonl"; Bq = [4096, 8192, 16384, 32768]
out = [run("R1-Distill-Qwen-1.5B", {k: EXT.format(k) for k in ("r1base", "arora_a0", "arora_a02", "thinkprune", "dler")}, Bx, "r1base"),
       run("DeepScaleR-1.5B", {k: EXT.format(k) for k in ("dsr", "l1max4k")}, Bx, "dsr"),
       run("Qwen3-4B", {k: QW.format(k) for k in ("base", "S", "R", "L")}, Bq, "base")]
json.dump(out, open("paper_brevity/data/natcomm_satf_stop.json", "w"), indent=1)
for r in out:
    print("==", r["family"], "n =", r["n"])
    for k, d in r["arms"].items():
        s = "  ".join(f"{m}: V {d[m]['V_k']:.2f}k {d[m]['V_ci']} rmse {d[m]['rmse_pts']}" + (f" dV {d[m]['dV_k']:+.2f} {d[m]['dV_ci']} P={d[m]['dV_P']}" if 'dV_k' in d[m] else "") for m in ("shift", "exp"))
        print(f"  {k:10s} {s}")
