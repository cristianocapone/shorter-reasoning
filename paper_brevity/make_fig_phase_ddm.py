#!/usr/bin/env python3
"""Draft: phase diagram of shortened reasoning in first-passage coordinates (exploratory).
 a  each method relative to its reference in the plane (drift ratio, boundary ratio) of a Wald first-passage fit to its
    reasoning lengths; colour = forced-answer gain at 8k (4k for L1-Max); guide lines: same mean length, pure rescaling
 b  forced-answer gain predicted from the drift ratio alone (reference forced curve read at k t) against observed,
    every budget; methods above the diagonal give better answers than faster progress explains
 c  share of attempts finished by each budget: Wald fit against observation (all arms and budgets)
    python3 paper_brevity/make_fig_phase_ddm.py -> paper_brevity/figures/fig_phase_ddm.{pdf,png}
Reads data/natcomm_phase_ddm.json (synth/natcomm_phase_ddm.py), data/natcomm_ext.json, data/natcomm_32k.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(ROOT, "data", "natcomm_phase_ddm.json")))
E = json.load(open(os.path.join(ROOT, "data", "natcomm_ext.json")))
Q = json.load(open(os.path.join(ROOT, "data", "natcomm_32k.json")))
INK, INK2, MUTED, AXIS, GRID = "#1d1d1b", "#4f4e4a", "#6f6e69", "#a3a29b", "#ebeae6"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
                     "axes.linewidth": 0.6, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": AXIS,
                     "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "pdf.fonttype": 42})
COL = {"arora_a02": "#1b7f6e", "arora_a0": "#7aa9a0", "thinkprune": "#c98a2b", "dler": "#6a4c93", "dsr": "#8a8fa3",
       "l1max4k": "#c4573a", "S": "#2f3e5c", "R": "#8c96ab", "L": "#b9a27a", "KA": "#a3a29b"}
NAME = {"arora_a02": "length penalty", "arora_a0": "RL, no penalty", "thinkprune": "ThinkPrune", "dler": "DLER",
        "dsr": "DeepScaleR", "l1max4k": "L1-Max", "S": "shortest replay", "R": "random replay", "L": "longest replay",
        "KA": "keep-all"}
PAIRS = [("arora_a0", "r1base"), ("arora_a02", "r1base"), ("thinkprune", "r1base"), ("dler", "r1base"),
         ("dsr", "r1base"), ("l1max4k", "dsr"), ("S", "base"), ("R", "base"), ("L", "base"), ("KA", "base")]
EXT_B = [1024, 2048, 4096, 8192, 16384]
Q_B = [4096, 8192, 16384, 32768]


def forced_curve(arm):
    if arm in E["arms"]:
        return EXT_B, np.array([E["arms"][arm][str(b)]["forced"] for b in EXT_B])
    return Q_B, np.array([Q["forced"]["arms"][arm][str(b)]["forced"] for b in Q_B])


def at(B, A, t):
    return float(np.interp(np.log2(min(t, B[-1])), np.log2(B), A))


fig = plt.figure(figsize=(7.2, 3.4))
axa = fig.add_axes([0.062, 0.2, 0.318, 0.72])
axb = fig.add_axes([0.452, 0.3, 0.232, 0.62])
axc = fig.add_axes([0.758, 0.3, 0.232, 0.62])

# At unit noise E[T] = a/v, so constant model-implied duration is y - x = constant.
norm = TwoSlopeNorm(vmin=-7, vcenter=0, vmax=7); cmap = plt.get_cmap("RdBu")
xmin, xmax, ymin, ymax = -1.5, 2.85, -1.65, 2.5
x = np.linspace(xmin, xmax, 400)
axa.fill_between(x, ymin, np.clip(x, ymin, ymax), color="#e2f0ec", zorder=-3)
axa.fill_between(x, np.clip(x, ymin, ymax), ymax, color="#f6e8d9", zorder=-3)
for shift, label, xpos in ((1, "2×", -1.36), (0, "1×", 1.87), (-1, "½×", 2.32)):
    axa.plot(x, x + shift, color="#857a69" if shift >= 0 else "#68847b",
             lw=0.85 if shift == 0 else 0.55, ls="-" if shift == 0 else "--", zorder=-1)
    axa.text(xpos, xpos + shift + 0.07, label, fontsize=5.8, color=INK2,
             ha="left", va="bottom")
axa.plot(x, -x, color="#716d81", lw=0.8, ls=(0, (1, 2)), zorder=-1)
axa.text(-1.43, 1.39, "pure rescaling", fontsize=5.5, color="#615b6a", va="bottom")
axa.text(-1.42, 2.25, "Longer fitted duration", fontsize=6.1, color="#79583b")
axa.text(2.77, -1.52, "Shorter fitted duration", fontsize=6.1, color="#355e56", ha="right")
axa.axhline(0, color="white", lw=0.7, zorder=-2)
axa.axvline(0, color="white", lw=0.7, zorder=-2)
for m, b in PAIRS:
    c = D["contrasts"][f"{m}-{b}"]
    xs, ys = np.log2(c["speed_ratio"]), np.log2(c["threshold_ratio"])
    B, Am = forced_curve(m); _, Ab = forced_curve(b)
    tb = 4096 if m == "l1max4k" else 8192
    g = at(B, Am, tb) - at(B, Ab, tb)
    ex = np.abs(np.log2(c["speed_ci95"]) - xs)[:, None]; ey = np.abs(np.log2(c["threshold_ci95"]) - ys)[:, None]
    axa.errorbar([xs], [ys], xerr=ex, yerr=ey, fmt="none", ecolor=AXIS, elinewidth=0.6, capsize=0, zorder=2)
    axa.scatter([xs], [ys], s=34, c=[g], cmap=cmap, norm=norm, edgecolors=INK2, linewidths=0.5, zorder=3,
                marker="o" if b in ("r1base", "dsr") else "s")
    off = {"arora_a02": (0.12, 0, "left"), "arora_a0": (0.14, -0.28, "left"), "thinkprune": (0.12, 0.0, "left"),
           "dler": (-0.14, 0.05, "right"), "dsr": (-0.14, 0.12, "right"), "l1max4k": (0.14, -0.14, "left"),
           "S": (-0.18, 0.18, "center"), "R": (-0.04, -0.24, "center"), "L": (-0.1, -0.12, "right"), "KA": (0.25, 0.05, "left")}[m]
    lab = {"S": "S", "R": "R", "L": "L", "KA": "KA"}.get(m, NAME[m])
    if m == "l1max4k":   # two markers share this spot (DeepScaleR above): label with a leader line
        axa.annotate(lab, xy=(xs, ys), xytext=(xs + 0.55, ys + 0.42), fontsize=5.8, color=INK2, va="center",
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1, shrinkB=3))
    else:
        axa.text(xs + off[0], ys + off[1], lab, fontsize=5.8, color=INK2, va="center", ha=off[2])
# pre-registered tests on the RL starting model (data/rl_vs_sd.json, data/sd_dose.json; 8k cap, no forced answers):
# open triangles in a, with an inset zooming on rounds 1 -> 3 of self-distillation
_sd = os.path.join(ROOT, "data", "sd_dose.json")
if os.path.exists(_sd):
    SD = json.load(open(_sd))["ratios"]
    for arm in ("R", "S"):
        c = SD[f"{arm}1"]
        axa.scatter([np.log2(c["drift"])], [np.log2(c["boundary"])], s=30, marker="^", facecolors="white",
                    edgecolors=INK, linewidths=0.8, zorder=4)
    zx, zy = (-0.22, 0.5), (-0.36, 0.14)
    axa.add_patch(plt.Rectangle((zx[0], zy[0]), zx[1] - zx[0], zy[1] - zy[0], fill=False, ec=INK2, lw=0.5, ls=(0, (2, 1)),
                                zorder=4.5))
    ins = axa.inset_axes([1.02, -1.2, 1.7, 0.98], transform=axa.transData)
    ins.set_facecolor("white")
    ins.axhline(0, color=GRID, lw=0.6, zorder=0); ins.axvline(0, color=GRID, lw=0.6, zorder=0)
    for arm, dl in (("R", (-0.06, 0.0)), ("S", (0.0, 0.06))):
        pts = [(np.log2(SD[f"{arm}{r}"]["drift"]), np.log2(SD[f"{arm}{r}"]["boundary"])) for r in (1, 2, 3)]
        c3 = SD[f"{arm}3"]
        ex = np.abs(np.log2(c3["drift_ci95"]) - pts[2][0])[:, None]
        ey = np.abs(np.log2(c3["boundary_ci95"]) - pts[2][1])[:, None]
        ins.errorbar([pts[2][0]], [pts[2][1]], xerr=ex, yerr=ey, fmt="none", ecolor=AXIS, elinewidth=0.5, capsize=0, zorder=1)
        for a_, b_ in ((0, 1), (1, 2)):
            ins.annotate("", xy=pts[b_], xytext=pts[a_],
                         arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6, mutation_scale=5, shrinkA=3, shrinkB=3))
        ins.scatter([pts[0][0]], [pts[0][1]], s=22, marker="^", facecolors="white", edgecolors=INK, linewidths=0.7, zorder=3)
        ins.scatter([pts[1][0]], [pts[1][1]], s=8, color=INK, zorder=3)
        ins.scatter([pts[2][0]], [pts[2][1]], s=22, marker="^", color=INK, zorder=3)
        ins.text(pts[0][0] + dl[0], pts[0][1] + dl[1], f"{arm}′", fontsize=5.5, color=INK, ha="center", va="center")
        ins.text(pts[2][0] + 0.03, pts[2][1] - 0.05, f"{arm}′$_3$", fontsize=5.5, color=INK, ha="left", va="center")
    ins.set_xlim(*zx); ins.set_ylim(*zy); ins.set_xticks([0, 0.2, 0.4]); ins.set_yticks([-0.2, 0])
    ins.tick_params(labelsize=4.6, length=1.5, pad=1)
    for s in ins.spines.values():
        s.set_linewidth(0.5); s.set_edgecolor(INK2); s.set_linestyle((0, (2, 1)))
    ins.text(0.03, 0.95, "self-distillation, rounds 1→3", transform=ins.transAxes, fontsize=5.0, color=INK2, va="top")
axa.set_xlim(xmin, xmax); axa.set_ylim(ymin, ymax)
axa.set_xlabel("drift ratio (log$_2$)")
axa.set_ylabel("boundary ratio (log$_2$)")
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cax = axa.inset_axes([0.01, -0.23, 0.23, 0.033])
cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-6, 0, 6])
cb.ax.tick_params(labelsize=5, length=1.5, pad=0.8); cb.outline.set_linewidth(0.35)
axa.text(0.26, -0.22, "Forced-answer gain (points)", transform=axa.transAxes,
         fontsize=5.6, va="center", color=INK2)

# ---- b: drift-only prediction of the forced-answer gain ----
LAB = {}
LAB_OFF = {"dler": (0.3, -1.5, "left"), "thinkprune": (0.4, -1.3, "left"), "dsr": (0.4, -1.2, "left"),
           "arora_a0": (0.4, -1.4, "left"), "l1max4k": (0.5, -0.9, "left"), "arora_a02": (0.9, 3.6, "left")}
axb.fill_between([-10, 25], [-12, 23], [-8, 27], color=GRID, lw=0, zorder=0)       # within 2 points
axb.plot([-10, 25], [-10, 25], color=AXIS, lw=0.6, zorder=1)
for m, b in PAIRS:
    k = D["contrasts"][f"{m}-{b}"]["speed_ratio"]
    B, Am = forced_curve(m); _, Ab = forced_curve(b)
    valid = [i for i, t in enumerate(B) if B[0] <= k * t <= B[-1] and (m != "l1max4k" or t <= 4096)]
    if not valid:
        continue
    pred = np.array([at(B, Ab, k * B[i]) - Ab[i] for i in valid])
    obs = (Am - Ab)[valid]
    pub = b in ("r1base", "dsr")
    axb.plot(pred, obs, "-", color=COL[m], lw=0.6, alpha=0.6, zorder=2)
    if m in LAB_OFF:
        dx, dy, ha = LAB_OFF[m]; i_ = int(np.argmax(pred)); LAB[m] = (pred[i_] + dx, obs[i_] + dy, ha)
    sizes = 2.2 + 0.9 * np.arange(len(valid))                                      # larger marker = larger budget
    for x_, y_, s_ in zip(pred, obs, sizes):
        axb.plot([x_], [y_], "o" if pub else "s", ms=s_, color=COL[m], mew=0, alpha=0.95, zorder=3)
# prospective test on 1,200 new problems at 1,024 tokens (data/phase_transfer/result.json; pre-registered)
_pt = os.path.join(ROOT, "data", "phase_transfer", "predictions.json")
PT = {"dler": (19.2, 18.5), "arora_a02": (0.0, 12.9)}
for m, (pr, ob) in PT.items():
    axb.plot([pr], [ob], marker="*", ms=7.5, mfc="white", mec=COL[m], mew=0.9, zorder=4)
for m, (xx, yy, ha) in LAB.items():
    axb.text(xx, yy, NAME[m], fontsize=5.6, color=COL[m], ha=ha, va="center")
axb.plot([], [], "o", ms=3.2, color=INK2, mew=0, label="published, MATH-500")
axb.plot([], [], "s", ms=3.2, color=INK2, mew=0, label="replay, Qwen3-4B")
axb.plot([], [], "*", ms=6, mfc="white", mec=INK2, mew=0.8, label="new problems, 1k (pre-reg.)")
axb.legend(frameon=False, fontsize=5.2, loc="lower right", handletextpad=0.2, borderaxespad=0.2, labelspacing=0.3)
axb.set_xlim(-2, 21); axb.set_ylim(-8, 21)
axb.set_xlabel("gain predicted from drift alone (points)")
axb.set_ylabel("observed forced-answer gain (points)")
axb.text(0.03, 0.97, "marker size: budget", transform=axb.transAxes, fontsize=5.0, color=MUTED, va="top")

# ---- c: finished share, fit against observation ----
axc.fill_between([0, 101], [-2, 99], [2, 103], color=GRID, lw=0, zorder=0)
axc.plot([0, 101], [0, 101], color=AXIS, lw=0.6, zorder=1)
BUD = ["1024", "2048", "4096", "8192", "16384", "32768"]
errs = []
for key, v in D["arms"].items():
    arm, fam = key.split("|")
    col = COL.get(arm, "#2f3e5c")
    ks = [b for b in BUD if b in v["F_obs"]]
    o = np.array([v["F_obs"][b] for b in ks]); p = np.array([v["F_pred"][b] for b in ks])
    errs += list(p - o)
    axc.plot(p, o, "-", color=col, lw=0.5, alpha=0.5, zorder=2)
    axc.scatter(p, o, s=[4 + 3 * BUD.index(b) for b in ks], marker="o" if fam == "ext" else "s", color=col,
                edgecolors="white", linewidths=0.3, zorder=3)
errs = np.abs(np.array(errs))
w = D["arms"]["arora_a02|ext"]
axc.annotate("length penalty, 1k", xy=(w["F_pred"]["1024"], w["F_obs"]["1024"]), xytext=(38, 12), fontsize=5.4,
             color=COL["arora_a02"], arrowprops=dict(arrowstyle="-", color=COL["arora_a02"], lw=0.5, shrinkB=2))
axc.text(0.03, 0.97, f"{len(errs)} model–budget cells\nmedian error {np.median(errs):.1f} points\n"
         f"{(errs <= 2).mean() * 100:.0f}% within 2 points (grey band)", transform=axc.transAxes, fontsize=5.2,
         color=INK2, va="top", linespacing=1.3)
axc.set_xlim(0, 101); axc.set_ylim(0, 101)
axc.set_xlabel("finished by the budget, Wald fit (%)")
axc.set_ylabel("finished by the budget, observed (%)")
for ax, k in ((axa, "a"), (axb, "b"), (axc, "c")):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(-0.15, 1.04, k, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(ROOT, "figures", f"fig_phase_ddm.{ext}"), dpi=240)
print("wrote figures/fig_phase_ddm.png")
