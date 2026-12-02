#!/usr/bin/env python3
"""EXPLORATORY: a first-passage (drift-diffusion) description of reasoning lengths, for the phase diagram.

Each attempt is a diffusion with unit noise that starts at 0, drifts at a problem-specific rate v_p and stops when it
first reaches a boundary a shared by all problems of one model: its length (in thousands of tokens) follows a Wald
(inverse-Gaussian) law, f(x) = a / sqrt(2 pi x^3) exp(-(a - v x)^2 / (2 x)). Attempts cut at the cap are censored.
For each arm we fit a (one number) and v_p (one per problem) by profile maximum likelihood on a grid, then compare an arm
with its reference by
    threshold ratio  a_arm / a_ref                       (where it stops)
    speed ratio      median over problems of v_p,arm / v_p,ref   (how fast it progresses)
Pure rescaling of all lengths by c moves an arm along a -> sqrt(c) a, v -> v / sqrt(c) (the 'rescaling line').
Also: predicted vs observed share finished at each budget (goodness of fit) and bootstrap over problems.
    python3 synth/natcomm_phase_ddm.py  -> paper_brevity/data/natcomm_phase_ddm.json
Reads runs_synth_ext/runs_synth/agent_ncx_*_s0/shard_*.jsonl (16k cap) and paper_brevity/data/nc32_records (32k cap).
"""
import glob, json, os
import numpy as np
from scipy.special import log_ndtr, logsumexp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A_GRID = np.exp(np.linspace(np.log(0.3), np.log(30), 361))
V_GRID = np.exp(np.linspace(np.log(0.01), np.log(30), 301))
BUDGETS = (1024, 2048, 4096, 8192, 16384, 32768)


def load_ext(arm):
    rows = []
    for f in sorted(glob.glob(f"{REPO}/runs_synth_ext/runs_synth/agent_ncx_{arm}_s0/shard_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            rows.append((r["task_id"], [x / 1000 for x in r["lens"]], [not fi for fi in r["fins"]]))
    return dict((t, (np.array(L), np.array(C))) for t, L, C in rows), 16.384


def load_q(arm):
    d = {}
    for s in (0, 1):
        for line in open(f"{REPO}/paper_brevity/data/nc32_records/agent_nc32_q4_{arm}_s{s}/forced.jsonl"):
            r = json.loads(line)
            if r["budget"] == 32768:
                fin = r["status"] == "finished"
                d.setdefault(r["task_id"], ([], []))
                d[r["task_id"]][0].append(r["n_tokens"] / 1000 if fin else 32.768)
                d[r["task_id"]][1].append(not fin)
    return {t: (np.array(L), np.array(C)) for t, (L, C) in d.items()}, 32.768


def logpdf(x, a, v):
    return np.log(a) - 0.5 * np.log(2 * np.pi * x ** 3) - (a - v * x) ** 2 / (2 * x)


def logsf(x, a, v):
    sx = np.sqrt(x)
    # S = Phi((a - v x)/sqrt x) - exp(2 a v) Phi(-(a + v x)/sqrt x)
    l1 = log_ndtr((a - v * x) / sx)
    l2 = 2 * a * v + log_ndtr(-(a + v * x) / sx)
    d = np.clip(l2 - l1, None, -1e-12)
    return l1 + np.log1p(-np.exp(d))


def fit(data, ids):
    """profile likelihood: M[p, i] = max over v of the log-likelihood of problem p at boundary A_GRID[i]"""
    L = np.array([data[t][0] for t in ids])           # (P, K)
    C = np.array([data[t][1] for t in ids])
    P = len(ids)
    x, c, v = L[:, :, None], C[:, :, None], V_GRID[None, None, :]
    M = np.empty((P, len(A_GRID))); J = np.empty((P, len(A_GRID)), dtype=int)
    for i, a in enumerate(A_GRID):
        ll = np.where(c, logsf(x, a, v), logpdf(x, a, v)).sum(axis=1)   # (P, V)
        J[:, i] = ll.argmax(axis=1); M[:, i] = ll[np.arange(P), J[:, i]]
    i = M.sum(axis=0).argmax()
    return dict(a=A_GRID[i], v=V_GRID[J[:, i]], ll=M[:, i].sum(), M=M, J=J)


def boot_ratios(fm, fb, im, ib, B=1000, seed=0):
    """paired bootstrap over the problems both arms share: boundary ratio and median drift ratio"""
    ids = sorted(set(im) & set(ib)); pm = {t: k for k, t in enumerate(im)}; pb = {t: k for k, t in enumerate(ib)}
    xm = np.array([pm[t] for t in ids]); xb = np.array([pb[t] for t in ids])
    rng = np.random.default_rng(seed); thr, spd = [], []
    for _ in range(B):
        s = rng.integers(0, len(ids), len(ids))
        im_ = fm["M"][xm[s]].sum(axis=0).argmax(); ib_ = fb["M"][xb[s]].sum(axis=0).argmax()
        thr.append(A_GRID[im_] / A_GRID[ib_])
        spd.append(np.median(V_GRID[fm["J"][xm[s], im_]] / V_GRID[fb["J"][xb[s], ib_]]))
    q = lambda z: [round(float(np.percentile(z, 2.5)), 3), round(float(np.percentile(z, 97.5)), 3)]
    return q(thr), q(spd)


def F_pred(a, v, t):
    """share of attempts finished by t (thousands of tokens), averaged over problems"""
    return float(np.mean(1 - np.exp(logsf(t, a, v))))


def summary(name, data, cap, ids):
    f = fit(data, ids)
    L = np.array([data[t][0] for t in ids]); C = np.array([data[t][1] for t in ids])
    obs = {b: float(np.mean((~C) & (L <= b / 1000))) for b in BUDGETS if b / 1000 <= cap + 1e-9}
    pred = {b: F_pred(f["a"], f["v"], b / 1000) for b in obs}
    return f, obs, pred


def main():
    pairs = [("arora_a0", "r1base", "ext"), ("arora_a02", "r1base", "ext"), ("thinkprune", "r1base", "ext"),
             ("dler", "r1base", "ext"), ("dsr", "r1base", "ext"), ("l1max4k", "dsr", "ext"),
             ("S", "base", "q"), ("R", "base", "q"), ("L", "base", "q"), ("KA", "base", "q")]
    cache, out = {}, dict(arms={}, contrasts={})
    for m, b, src in pairs:
        for arm in (m, b):
            if (arm, src) not in cache:
                cache[(arm, src)] = load_ext(arm) if src == "ext" else load_q(arm)
    fits = {}
    for (arm, src), (data, cap) in cache.items():
        ids = sorted(data)
        f, obs, pred = summary(arm, data, cap, ids)
        fits[(arm, src)] = (f, ids)
        out["arms"][f"{arm}|{src}"] = dict(a=round(float(f["a"]), 3), v_median=round(float(np.median(f["v"])), 4),
                                         F_obs={str(k): round(v * 100, 1) for k, v in obs.items()},
                                         F_pred={str(k): round(v * 100, 1) for k, v in pred.items()})
        print(f"{arm:11s} {src:3s} a={f['a']:.2f} med v={np.median(f['v']):.3f} | obs/pred F: " +
              " ".join(f"{k // 1024}k {obs[k]*100:.0f}/{pred[k]*100:.0f}" for k in obs))
    for m, b, src in pairs:
        (fm, im), (fb, ib) = fits[(m, src)], fits[(b, src)]
        ids = sorted(set(im) & set(ib))
        vm = dict(zip(im, fm["v"])); vb = dict(zip(ib, fb["v"]))
        speed = float(np.median([vm[t] / vb[t] for t in ids]))
        thr = float(fm["a"] / fb["a"])
        ci_t, ci_s = boot_ratios(fm, fb, im, ib)
        out["contrasts"][f"{m}-{b}"] = dict(threshold_ratio=round(thr, 3), threshold_ci95=ci_t,
                                            speed_ratio=round(speed, 3), speed_ci95=ci_s)
        print(f"{m}-{b}: threshold x{thr:.2f} {ci_t}  speed x{speed:.2f} {ci_s}")
    json.dump(out, open(f"{REPO}/paper_brevity/data/natcomm_phase_ddm.json", "w"), indent=1)


if __name__ == "__main__":
    main()
