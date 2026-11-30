#!/usr/bin/env python3
"""Phase-diagram figure (exploratory; all from existing runs).
 a  apparent gain (cut attempts scored wrong) -> gain with forced answers, against the change in tokens, at 4k and 8k
 b  how each method compresses the length distribution: scale (median ratio) x shape (q90 ratio / median ratio),
    colour = gain with forced answers at 8k (4k for L1-Max)
 c  rescaling test: finished share of a method against the starting model's distribution rescaled by the median ratio
    python3 paper_brevity/make_phase_fig.py -> paper_brevity/figures/fig_phase.{pdf,png}
Needs runs_synth_ext/ (published-methods records) and paper_brevity/data/nc32_records/ (Qwen3-4B 32k records)."""
import bisect, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(ROOT)
E = json.load(open(os.path.join(ROOT, "data", "natcomm_ext.json")))
A = json.load(open(os.path.join(ROOT, "data", "conf4500_forced.json")))
Q = json.load(open(os.path.join(ROOT, "data", "natcomm_32k.json")))
INK, INK2, MUTED, AXIS, GRID = "#1d1d1b", "#4f4e4a", "#6f6e69", "#a3a29b", "#ebeae6"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
                     "axes.linewidth": 0.6, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": AXIS,
                     "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "pdf.fonttype": 42})
COL = {"arora_a02": "#1b7f6e", "thinkprune": "#c98a2b", "dler": "#6a4c93", "l1max4k": "#c4573a", "S": "#2f3e5c"}
NAME = {"arora_a02": "length penalty", "thinkprune": "ThinkPrune", "dler": "DLER", "l1max4k": "L1-Max",
        "S": "shortest replay", "arora_a0": "RL, no penalty", "dsr": "DeepScaleR", "R": "random replay",
        "L": "longest replay", "KA": "keep-all"}


def lens_ext(arm, finished_only=False):
    L = []
    for f in glob.glob(f"{REPO}/runs_synth_ext/runs_synth/agent_ncx_{arm}_s0/shard_*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            L += [x if (fi or not finished_only) else 10 ** 9 for x, fi in zip(r["lens"], r["fins"])]
    return np.sort(np.array(L, dtype=float))


def lens_q(arm):
    L = []
    for s in (0, 1):
        for l in open(f"{ROOT}/data/nc32_records/agent_nc32_q4_{arm}_s{s}/forced.jsonl"):
            r = json.loads(l)
            if r["budget"] == 32768:
                L.append(r["n_tokens"] if r["status"] == "finished" else 10 ** 9)
    return np.sort(np.array(L, dtype=float))


fig = plt.figure(figsize=(7.2, 2.75))
axa = fig.add_axes([0.065, 0.17, 0.27, 0.70])
axb = fig.add_axes([0.415, 0.17, 0.265, 0.70])
axc = fig.add_axes([0.765, 0.17, 0.225, 0.70])

# ---- a: apparent -> forced gain against the change in tokens ----
pts = []
for c in E["contrasts"]:
    if (c["a"], c["b"]) in (("arora_a02", "r1base"), ("thinkprune", "r1base"), ("dler", "r1base"), ("l1max4k", "dsr")) \
            and c["budget"] in (4096, 8192):
        pts.append((c["a"], c["budget"], c["tokens_rel_pct"], c["cut_as_wrong"]["est"], c["forced"]["est"]))
for b in ("4096", "8192"):
    r = A["budgets"][b]
    pts.append(("S", int(b), r["tokens_forced_rel_pct"]["est"], r["S_minus_R_cut_as_wrong"]["est"], r["S_minus_R_forced"]["est"]))
axa.axhspan(-1, 1, color=GRID, lw=0, zorder=0)
axa.axhline(0, color=AXIS, lw=0.5)
for m, b, x, ycut, yf in pts:
    c = COL[m]; mk = "o" if b == 4096 else "s"
    axa.annotate("", xy=(x, yf), xytext=(x, ycut),
                 arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, mutation_scale=6, shrinkA=2, shrinkB=2))
    axa.plot([x], [ycut], mk, ms=3.8, mfc="white", mec=c, mew=0.9, zorder=3)
    axa.plot([x], [yf], mk, ms=3.8, color=c, zorder=3)
lab = {"dler": (-38.5, 24.6), "thinkprune": (-41.6, 19.4), "arora_a02": (-38.8, 15.4), "l1max4k": (-43.0, -4.6),
       "S": (-19, 9.5)}
for m, (x, y) in lab.items():
    axa.text(x, y, NAME[m] if m != "S" else "shortest vs\nrandom replay", color=COL[m], fontsize=6.4, va="center")
axa.text(-22, -1.4, "within 1 point, fewer tokens", fontsize=6.0, color=MUTED, va="top", ha="center")
axa.set_xlim(-62, 2); axa.set_ylim(-15, 27)
axa.set_xlabel("change in tokens generated (%)")
axa.set_ylabel("accuracy gain (points)")
axa.plot([], [], "o", ms=3.8, mfc="white", mec=INK2, label="cut attempts scored wrong")
axa.plot([], [], "o", ms=3.8, color=INK2, label="forced answer")
axa.plot([], [], "o", ms=3.8, color="#999", label="4k"); axa.plot([], [], "s", ms=3.8, color="#999", label="8k")
axa.legend(frameon=False, fontsize=5.8, loc="lower right", bbox_to_anchor=(1.04, -0.02), handletextpad=0.3, ncol=2, columnspacing=0.8)

# ---- b: scale x shape of the compression of the length distribution ----
pairs = [("arora_a0", "r1base", "ext"), ("arora_a02", "r1base", "ext"), ("thinkprune", "r1base", "ext"),
         ("dler", "r1base", "ext"), ("dsr", "r1base", "ext"), ("l1max4k", "dsr", "ext"),
         ("S", "base", "q"), ("R", "base", "q"), ("L", "base", "q"), ("KA", "base", "q")]
forced_gain = {}
for m, b, src in pairs:
    if src == "ext":
        budget = "4096" if m == "l1max4k" else "8192"
        forced_gain[m] = E["arms"][m][budget]["forced"] - E["arms"][b][budget]["forced"]
    else:
        forced_gain[m] = Q["forced"]["arms"][m]["8192"]["forced"] - Q["forced"]["arms"]["base"]["8192"]["forced"]
axb.axhspan(0.85, 1.15, color=GRID, lw=0, zorder=0)
axb.text(0.205, 1.0, "rescaling", fontsize=6.2, color=MUTED, va="center")
axb.text(0.205, 0.5, "tail cut", fontsize=6.2, color=MUTED, va="center")
axb.text(0.205, 1.45, "bulk compressed", fontsize=6.2, color=MUTED, va="center")
norm = TwoSlopeNorm(vmin=-7, vcenter=0, vmax=7)
cmap = plt.get_cmap("RdBu")
for m, b, src in pairs:
    Lm = lens_ext(m) if src == "ext" else lens_q(m)
    Lb = lens_ext(b) if src == "ext" else lens_q(b)
    Lm = np.where(Lm > 1e8, np.nan, Lm); Lb = np.where(Lb > 1e8, np.nan, Lb)
    if src == "q":  # unfinished at 32k: count as 32768
        Lm = np.nan_to_num(Lm, nan=32768); Lb = np.nan_to_num(Lb, nan=32768)
    scale = np.quantile(Lm, 0.5) / np.quantile(Lb, 0.5)
    shape = (np.quantile(Lm, 0.9) / np.quantile(Lb, 0.9)) / scale
    axb.scatter([scale], [shape], s=34, c=[forced_gain[m]], cmap=cmap, norm=norm, edgecolors=INK2, linewidths=0.5, zorder=3)
    off = {"arora_a0": (0.0, 0.07, "center"), "R": (0.0, 0.07, "center"), "KA": (0.0, -0.07, "center"),
           "L": (0.0, -0.07, "center"), "arora_a02": (0.03, 0.0, "left"), "S": (0.03, 0.0, "left"),
           "thinkprune": (0.03, 0.0, "left"), "dler": (0.03, 0.0, "left"), "dsr": (0.03, 0.0, "left"),
           "l1max4k": (0.03, 0.0, "left")}[m]
    axb.text(scale + off[0], shape + off[1], NAME[m], fontsize=5.9, color=INK2, va="center", ha=off[2])
axb.set_xlim(0.2, 1.32); axb.set_ylim(0.3, 1.62)
axb.set_xlabel("scale: median length ratio")
axb.set_ylabel("shape: tail ratio / median ratio")
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cax = axb.inset_axes([0.6, 0.93, 0.38, 0.035])
cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-6, 0, 6])
cax.set_title("forced-answer gain (points)", fontsize=5.6, color=INK2, pad=2)
cb.ax.tick_params(labelsize=5.8); cb.outline.set_linewidth(0.4)

# ---- c: rescaling test ----
t = np.logspace(np.log10(500), np.log10(16384), 120)
Lb = lens_ext("r1base", finished_only=True)
Fb = lambda x: np.searchsorted(Lb, x, side="right") / len(Lb)
axc.plot(t, Fb(t), color="#2f3e5c", lw=1.3, label="starting model")
for m in ("arora_a02", "dler"):
    Lm = lens_ext(m, finished_only=True)
    lam = np.median(lens_ext(m)) / np.median(lens_ext("r1base"))
    axc.plot(t, np.searchsorted(Lm, t, side="right") / len(Lm), color=COL[m], lw=1.5)
    observed = t <= lam * 16384
    axc.plot(t[observed], Fb(t[observed] / lam), color=COL[m], lw=1.0, ls=(0, (3, 2)))
axc.text(520, 0.74, "length penalty", color=COL["arora_a02"], fontsize=6.2)
axc.text(1700, 0.95, "DLER", color=COL["dler"], fontsize=6.2, va="bottom")
axc.text(3600, 0.36, "starting\nmodel", color="#2f3e5c", fontsize=6.2)
axc.set_xscale("log", base=2)
axc.set_xticks([512, 1024, 2048, 4096, 8192, 16384]); axc.set_xticklabels(["0.5k", "1k", "2k", "4k", "8k", "16k"])
axc.set_ylim(0, 1.04)
axc.set_xlabel("token budget")
axc.set_ylabel("share of attempts finished")
axc.plot([], [], color=INK2, lw=1.4, label="observed"); axc.plot([], [], color=INK2, lw=1.0, ls=(0, (3, 2)), label="prediction: starting model's\nlengths \u00d7 \u03bb")
h, l = axc.get_legend_handles_labels()
axc.legend(h[1:], l[1:], frameon=False, fontsize=5.8, loc="lower right")
for ax, k in ((axa, "a"), (axb, "b"), (axc, "c")):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(-0.2, 1.05, k, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(ROOT, "figures", f"fig_phase.{ext}"), dpi=240)
print("wrote figures/fig_phase.png")
for m, b, s in pairs:
    print(m, round(forced_gain[m], 2))
