#!/usr/bin/env python3
"""Exploratory (2026-11-27): speed-accuracy trade-off functions (SATF) from the response-signal paradigm of cognitive
psychology (Reed 1973; Wickelgren 1977; McElree & Dosher 1989), fitted to accuracy with a forced answer at budget t:

    A(t) = lam - (lam - a0) * exp(-beta * t)        t in thousands of tokens

lam   asymptote: accuracy with unlimited reasoning (depth)
beta  rate: how fast accuracy approaches the asymptote, per 1k tokens (speed of processing)
a0    accuracy with no reasoning, shared by the arms of one model family

Families (each arm vs its starting model): R1-Distill-Qwen-1.5B (r1base, arora_a0, arora_a02, thinkprune, dler; budgets
1k-16k), DeepScaleR (dsr, l1max4k; 1k-16k), Qwen3-4B (base, S, R, L; 4k-32k, two seeds). Per problem, accuracy is
averaged over samples; the family is fitted jointly (own lam and beta per arm, shared a0) by least squares on the
per-budget means; 95% intervals from 1,000 paired bootstrap resamples of problems (numpy default_rng(0)).
Writes paper_brevity/data/natcomm_satf.json.
"""
import glob, json, os
from collections import defaultdict
import numpy as np
from scipy.optimize import least_squares

ROOT = "paper_brevity/data"


def load(path_glob, budgets):
    acc = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(path_glob):
        for l in open(f):
            r = json.loads(l)
            if r["budget"] in budgets and r.get("correct_t") is not None and r["status"] != "not_evaluable":
                acc[r["task_id"]][r["budget"]].append(float(r["correct_t"]))
    return acc


def matrix(accs, budgets):
    ids = sorted(set.intersection(*[set(a) for a in accs.values()]))
    ids = [t for t in ids if all(all(len(a[t][b]) > 0 for b in budgets) for a in accs.values())]
    return ids, {k: np.array([[np.mean(a[t][b]) for b in budgets] for t in ids]) for k, a in accs.items()}


def fit_family(M, arms, T):
    """M: arm -> (n_problems, n_budgets) per-problem accuracy; joint fit with shared a0."""
    y = {k: M[k].mean(0) for k in arms}

    def resid(p):
        a0 = p[0]; out = []
        for i, k in enumerate(arms):
            lam, lb = p[1 + 2 * i], p[2 + 2 * i]
            out.append(lam - (lam - a0) * np.exp(-np.exp(lb) * T) - y[k])
        return np.concatenate(out)
    p0 = [0.3] + sum([[y[k][-1], np.log(0.5)] for k in arms], [])
    lo = [0.0] + sum([[0.0, np.log(1e-3)] for _ in arms], [])
    hi = [1.0] + sum([[1.0, np.log(20.0)] for _ in arms], [])
    r = least_squares(resid, p0, bounds=(lo, hi))
    p = r.x
    return {"a0": p[0], **{k: dict(lam=p[1 + 2 * i], beta=float(np.exp(p[2 + 2 * i]))) for i, k in enumerate(arms)},
            "rmse_pts": float(np.sqrt(np.mean(r.fun ** 2)) * 100)}


def run(name, accs, budgets, ref, B=1000):
    arms = list(accs)
    ids, M = matrix(accs, budgets)
    T = np.array(budgets) / 1000.0
    est = fit_family(M, arms, T)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(B):
        idx = rng.integers(0, len(ids), len(ids))
        boots.append(fit_family({k: M[k][idx] for k in arms}, arms, T))
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    out = dict(family=name, n=len(ids), budgets=budgets, a0=round(est["a0"], 4), a0_ci=ci([b["a0"] for b in boots]),
               rmse_pts=round(est["rmse_pts"], 2), arms={})
    for k in arms:
        lam = [b[k]["lam"] for b in boots]; beta = [b[k]["beta"] for b in boots]
        d = dict(lam=round(est[k]["lam"], 4), lam_ci=ci(lam), beta=round(est[k]["beta"], 4), beta_ci=ci(beta),
                 half_time_k=round(float(np.log(2) / est[k]["beta"]), 3))
        if k != ref:
            dl = np.array(lam) - np.array([b[ref]["lam"] for b in boots])
            db = np.log(np.array(beta) / np.array([b[ref]["beta"] for b in boots]))
            p = lambda v: round(float(min(1, 2 * min((v <= 0).mean(), (v >= 0).mean()))), 4)
            d.update(dlam_pts=round((est[k]["lam"] - est[ref]["lam"]) * 100, 2), dlam_ci_pts=[round(x * 100, 2) for x in ci(dl)],
                     dlam_P=p(dl), beta_ratio=round(est[k]["beta"] / est[ref]["beta"], 3),
                     beta_ratio_ci=[round(float(np.exp(x)), 3) for x in ci(db)], beta_P=p(db))
        out["arms"][k] = d
    return out


res = []
EXT = "runs_synth_ext/runs_synth/agent_ncx_{}_s0/forced.jsonl"
Bx = [1024, 2048, 4096, 8192, 16384]
res.append(run("R1-Distill-Qwen-1.5B", {k: load(EXT.format(k), Bx) for k in ("r1base", "arora_a0", "arora_a02", "thinkprune", "dler")}, Bx, "r1base"))
res.append(run("DeepScaleR-1.5B", {k: load(EXT.format(k), Bx) for k in ("dsr", "l1max4k")}, Bx, "dsr"))
Bq = [4096, 8192, 16384, 32768]
QW = ROOT + "/nc32_records/agent_nc32_q4_{}_s*/forced.jsonl"
res.append(run("Qwen3-4B", {k: load(QW.format(k), Bq) for k in ("base", "S", "R", "L")}, Bq, "base"))
json.dump(res, open(ROOT + "/natcomm_satf.json", "w"), indent=1)
for r in res:
    print(f"== {r['family']}  n={r['n']}  a0={r['a0']} {r['a0_ci']}  rmse={r['rmse_pts']} pts")
    for k, d in r["arms"].items():
        extra = f" | dlam {d['dlam_pts']:+.2f} {d['dlam_ci_pts']} P={d['dlam_P']} | beta x{d['beta_ratio']} {d['beta_ratio_ci']} P={d['beta_P']}" if "dlam_pts" in d else ""
        print(f"  {k:10s} lam {d['lam']:.3f} {d['lam_ci']}  beta {d['beta']:.3f}/1k {d['beta_ci']}  half-time {d['half_time_k']}k{extra}")
