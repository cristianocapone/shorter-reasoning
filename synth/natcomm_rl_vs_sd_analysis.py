#!/usr/bin/env python3
"""Analysis of the RL-versus-self-distillation test (paper_brevity/natcomm/PREREG_RL_VS_SD.md).

Arms (runs_synth/agent_<tag>/shard_*.jsonl, per-sample lens / fins / oks; 500 MATH-500 problems, 4 samples):
  ref  ncx_r1base_s0     RL  ncx_arora_a0_s0   (16k generations, censored here at 8,192 tokens)
  S  ncsd_S_s0     R  ncsd_R_s0   (8k generations; minimal design: no sham, no forced answers)
First-passage fit of synth/natcomm_phase_ddm.py (unchanged): boundary a per arm, drift v_p per problem, cut attempts
censored at the cap. Ratios against ref: boundary a_X / a_ref; drift k_X = median_p v_X,p / v_ref,p.
Bootstrap: 10,000 resamples of the 500 problems (numpy default_rng(0)); the same resample for every arm; each arm's
profile likelihood is re-maximised on each resample (counts x per-problem profile matrix), so boundaries and drifts are
refitted. 95% percentile intervals; P = 2 min(share <= 0, share >= 0).
  H1  log k_RL - log k_R > 0
  H2  on problems where ref has attempts on both sides of its median length (cut = cap), share of attempts longer than
      that median: S - R < 0 (paired bootstrap over those problems, 10,000, default_rng(0))
Secondary: every ratio with its interval, log k_RL - log k_S, S vs R, accuracies with forced answers per budget
(forced.jsonl), drift-only prediction of forced accuracy (ref curve at k t inside the measured range).
    python3 synth/natcomm_rl_vs_sd_analysis.py [--root runs_synth] [--out paper_brevity/data/rl_vs_sd.json]
"""
import argparse, glob, json, os, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import natcomm_phase_ddm as P                       # noqa: E402

B = 10_000
CAP = 8.192
BUDGETS = (1024, 2048, 4096, 8192, 16384)
TAGS = dict(ref="ncx_r1base_s0", RL="ncx_arora_a0_s0", S="ncsd_S_s0", R="ncsd_R_s0")   # minimal design: no sham


def load(root, tag):
    d = {}
    for f in sorted(glob.glob(f"{root}/agent_{tag}/shard_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            L = np.array(r["lens"], float); fin = np.array(r["fins"], bool) & (L <= CAP * 1000)   # censor at 8k
            d[r["task_id"]] = dict(L=np.minimum(L, CAP * 1000) / 1000, C=~fin, ok=np.array(r["oks"], float) * fin,
                                   fin=fin.astype(float))
    return d


def forced_curve(root, tag):
    f = f"{root}/agent_{tag}/forced.jsonl"
    if not os.path.exists(f):
        return None
    acc = defaultdict(list)
    for line in open(f):
        r = json.loads(line)
        if r["status"] != "not_evaluable" and r["correct_t"] is not None:
            acc[int(r["budget"])].append(float(r["correct_t"]))
    return {b: round(float(np.mean(acc[b])) * 100, 2) for b in BUDGETS if acc.get(b)}


def interval(x):
    x = np.asarray(x)
    p = min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean()))
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)], round(float(p), 4)


def wmedian(r, w):
    o = np.argsort(r); c = np.cumsum(w[o])
    return r[o][np.searchsorted(c, c[-1] / 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_synth"); ap.add_argument("--out", default="paper_brevity/data/rl_vs_sd.json")
    ap.add_argument("--boot", type=int, default=B)
    a = ap.parse_args()
    D = {k: load(a.root, t) for k, t in TAGS.items()}
    arms = [k for k in TAGS if D[k]]
    ids = sorted(set.intersection(*[set(D[k]) for k in arms]))
    n = len(ids)
    fits = {}
    for k in arms:
        data = {t: (D[k][t]["L"], D[k][t]["C"]) for t in ids}
        fits[k] = P.fit(data, ids)
    res = dict(n_problems=n, arms=arms, ratios={}, accuracy={}, forced={}, tests={})
    for k in arms:
        res["accuracy"][k] = dict(cut_as_wrong_8k=round(float(np.mean([D[k][t]["ok"].sum() / len(D[k][t]["ok"])
                                                                         for t in ids])) * 100, 2),
                                  finished_8k=round(float(np.mean([D[k][t]["fin"].mean() for t in ids])) * 100, 2))
        res["forced"][k] = forced_curve(a.root, TAGS[k])
    # joint bootstrap
    rng = np.random.default_rng(0)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=a.boot).astype(float)          # (B, n)
    best = {k: (counts @ fits[k]["M"]).argmax(axis=1) for k in arms}                   # boundary index per resample
    point = {k: int(fits[k]["M"].sum(axis=0).argmax()) for k in arms}
    vgrid, agrid = P.V_GRID, P.A_GRID
    boot = defaultdict(list)
    for b in range(a.boot):
        w = counts[b]
        vr = vgrid[fits["ref"]["J"][:, best["ref"][b]]]
        for k in arms:
            if k == "ref":
                continue
            boot[("thr", k)].append(np.log(agrid[best[k][b]] / agrid[best["ref"][b]]))
            boot[("k", k)].append(np.log(wmedian(vgrid[fits[k]["J"][:, best[k][b]]] / vr, w)))
    vr0 = vgrid[fits["ref"]["J"][:, point["ref"]]]
    for k in arms:
        if k == "ref":
            continue
        thr = agrid[point[k]] / agrid[point["ref"]]
        kk = float(np.median(vgrid[fits[k]["J"][:, point[k]]] / vr0))
        ct, _ = interval(np.exp(boot[("thr", k)])); ck, _ = interval(np.exp(boot[("k", k)]))
        res["ratios"][k] = dict(boundary=round(float(thr), 3), boundary_ci95=ct, drift=round(kk, 3), drift_ci95=ck)

    def diff(x, y, name):
        if ("k", x) in boot and ("k", y) in boot:
            d = np.array(boot[("k", x)]) - np.array(boot[("k", y)])
            est = float(np.log(res["ratios"][x]["drift"]) - np.log(res["ratios"][y]["drift"]))
            ci, p = interval(d)
            res["tests"][name] = dict(est_log=round(est, 4), ci95_log=ci, P=p)
    diff("RL", "R", "H1_logk_RL_minus_R")
    diff("RL", "S", "logk_RL_minus_S")
    diff("S", "R", "logk_S_minus_R")
    if "H1_logk_RL_minus_R" in res["tests"]:
        t = res["tests"]["H1_logk_RL_minus_R"]; t["supported"] = bool(t["est_log"] > 0 and t["P"] < 0.05)
    # H2: long attempts on mixed problems
    allL = np.concatenate([D["ref"][t]["L"] for t in ids]); med = float(np.median(allL))
    mixed = [t for t in ids if (D["ref"][t]["L"] <= med).any() and (D["ref"][t]["L"] > med).any()]
    if "S" in D and "R" in D and D["S"] and D["R"]:
        x = np.array([(D["S"][t]["L"] > med).mean() - (D["R"][t]["L"] > med).mean() for t in mixed]) * 100
        rng2 = np.random.default_rng(0)
        bs = np.array([x[rng2.integers(0, len(x), len(x))].mean() for _ in range(a.boot)])
        ci, p = interval(bs)
        res["tests"]["H2_long_share_S_minus_R"] = dict(
            median_tokens=round(med * 1000), n_mixed=len(mixed), est=round(float(x.mean()), 3), ci95=ci, P=p,
            S_share=round(float(np.mean([(D["S"][t]["L"] > med).mean() for t in mixed])) * 100, 2),
            R_share=round(float(np.mean([(D["R"][t]["L"] > med).mean() for t in mixed])) * 100, 2),
            supported=bool(x.mean() < 0 and p < 0.05))
    if "sham" in res["ratios"]:
        s = res["ratios"]["sham"]
        dacc = res["accuracy"]["sham"]["cut_as_wrong_8k"] - res["accuracy"]["ref"]["cut_as_wrong_8k"]
        res["tests"]["validity_sham"] = dict(acc_diff=round(dacc, 2), drift=s["drift"], boundary=s["boundary"],
                                             neutral=bool(abs(dacc) <= 2 and 0.9 <= s["drift"] <= 1.1 and 0.9 <= s["boundary"] <= 1.1))
    # drift-only prediction of forced accuracy (secondary)
    fr = res["forced"].get("ref")
    if fr:
        Bs = sorted(fr); A = np.array([fr[b] for b in Bs])
        res["drift_only_prediction"] = {}
        for k in ("RL", "S", "R"):
            if k in res["ratios"] and res["forced"].get(k):
                kk = res["ratios"][k]["drift"]
                res["drift_only_prediction"][k] = {
                    str(t): dict(observed=round(res["forced"][k][t] - fr[t], 2),
                                 predicted=round(float(np.interp(np.log2(kk * t), np.log2(Bs), A)) - fr[t], 2))
                    for t in Bs if kk * t <= Bs[-1]}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["ratios"], indent=1)); print(json.dumps(res["tests"], indent=1))


if __name__ == "__main__":
    main()
