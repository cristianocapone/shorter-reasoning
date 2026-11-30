#!/usr/bin/env python3
"""Fig. 2: three ways of shortening reasoning (exploratory, existing runs).
 a-c  reasoning-length distributions of a method and its starting model: rescaling (length penalty), tail cut (DLER),
      path choice (shortest replay)
 d    scale x shape map of every model, colour = gain with forced answers at 8k
 e    share of long attempts on mixed-length problems after random and shortest replay: Qwen3-4B (exploratory, 32k)
      and R1-Distill-Llama-8B (pre-registered replication, data/l832mix_result.json)
 f    tokens before and after the final answer first appears, short vs long attempts on the same mixed problems
      (untouched Qwen3-4B; data/natcomm_trace_content.jsonl)
    python3 paper_brevity/make_fig_mechanisms.py -> paper_brevity/figures/fig_mechanisms.{pdf,png}"""
import glob, json, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(ROOT)
E = json.load(open(os.path.join(ROOT, "data", "natcomm_ext.json")))
Q = json.load(open(os.path.join(ROOT, "data", "natcomm_32k.json")))
INK, INK2, MUTED, AXIS, GRID = "#1d1d1b", "#4f4e4a", "#6f6e69", "#a3a29b", "#ebeae6"
COL = {"arora_a02": "#1b7f6e", "dler": "#6a4c93", "S": "#2f3e5c", "R": "#90959e", "base": "#c9ccd3"}
NAME = {"arora_a0": "RL, no penalty", "arora_a02": "length penalty", "thinkprune": "ThinkPrune", "dler": "DLER",
        "dsr": "DeepScaleR", "l1max4k": "L1-Max", "S": "shortest replay", "R": "random replay", "L": "longest replay",
        "KA": "keep-all"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
                     "axes.linewidth": 0.6, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": AXIS,
                     "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "pdf.fonttype": 42})


def ext(arm, fins=False):
    x = []
    for f in glob.glob(f"{REPO}/runs_synth_ext/runs_synth/agent_ncx_{arm}_s0/shard_*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            x += [v if (fi or not fins) else 1e9 for v, fi in zip(r["lens"], r["fins"])]
    return np.sort(np.array(x, float))


def qw(arm, by_task=False):
    d = defaultdict(list)
    for s in (0, 1):
        for l in open(f"{ROOT}/data/nc32_records/agent_nc32_q4_{arm}_s{s}/forced.jsonl"):
            r = json.loads(l)
            if r["budget"] == 32768:
                d[r["task_id"]].append(r["n_tokens"])
    return d if by_task else np.sort(np.concatenate([np.array(v, float) for v in d.values()]))


fig = plt.figure(figsize=(7.2, 4.7))
# ---- a-c: distributions ----
P = [("rescaling: length penalty", ext("r1base"), ext("arora_a02"), "R1-Distill-Qwen-1.5B", "length penalty", COL["arora_a02"], 16384),
     ("tail cut: DLER", ext("r1base"), ext("dler"), "R1-Distill-Qwen-1.5B", "DLER", COL["dler"], 16384),
     ("shorter attempts after replay", qw("base"), qw("S"), "Qwen3-4B, untouched", "shortest replay", COL["S"], 32768)]
for k, (title, b, m, bn, mn, c, cap) in enumerate(P):
    ax = fig.add_axes([0.04 + k * 0.33, 0.60, 0.29, 0.27])
    bins = np.logspace(np.log10(150), np.log10(cap * 1.05), 40)
    ax.hist(b, bins=bins, weights=np.ones(len(b)) / len(b), histtype="stepfilled", color="#d3d6dc", label=bn)
    ax.hist(m, bins=bins, weights=np.ones(len(m)) / len(m), histtype="step", color=c, lw=1.5, label=mn)
    ax.set_xscale("log"); ax.set_yticks([])
    ax.set_title(title, fontsize=7.2, pad=3, color=INK, loc="left")
    ax.set_xlabel("reasoning length (tokens)", fontsize=6.6)
    ax.legend(frameon=False, fontsize=5.6, loc="upper right", bbox_to_anchor=(1.0, 1.32), ncol=1)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.text(-0.05, 1.08, "abc"[k], transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom")

# ---- d: scale x shape ----
axd = fig.add_axes([0.06, 0.09, 0.27, 0.38])
pairs = [("arora_a0", "r1base", "e"), ("arora_a02", "r1base", "e"), ("thinkprune", "r1base", "e"), ("dler", "r1base", "e"),
         ("dsr", "r1base", "e"), ("l1max4k", "dsr", "e"), ("S", "base", "q"), ("R", "base", "q"), ("L", "base", "q"), ("KA", "base", "q")]
norm = TwoSlopeNorm(vmin=-7, vcenter=0, vmax=7); cmap = plt.get_cmap("RdBu")
axd.axhspan(0.85, 1.15, color=GRID, lw=0, zorder=0)
for txt, y in (("rescaling", 1.0), ("tail cut", 0.5), ("wider spread", 1.42)):
    axd.text(0.21, y, txt, fontsize=6.0, color=MUTED, va="center")
off = {"arora_a0": (0, 0.08, "center"), "R": (0, 0.08, "center"), "KA": (0, -0.08, "center"), "L": (0, -0.08, "center")}
for m, b, src in pairs:
    Lm, Lb = (ext(m), ext(b)) if src == "e" else (qw(m), qw(b))
    sc = np.quantile(Lm, 0.5) / np.quantile(Lb, 0.5)
    sh = (np.quantile(Lm, 0.9) / np.quantile(Lb, 0.9)) / sc
    bud = "4096" if m == "l1max4k" else "8192"
    g = (E["arms"][m][bud]["forced"] - E["arms"][b][bud]["forced"]) if src == "e" else \
        (Q["forced"]["arms"][m]["8192"]["forced"] - Q["forced"]["arms"]["base"]["8192"]["forced"])
    axd.scatter([sc], [sh], s=30, c=[g], cmap=cmap, norm=norm, edgecolors=INK2, linewidths=0.5, zorder=3)
    dx, dy, ha = off.get(m, (0.03, 0, "left"))
    axd.text(sc + dx, sh + dy, NAME[m], fontsize=5.6, color=INK2, va="center", ha=ha)
axd.set_xlim(0.2, 1.35); axd.set_ylim(0.3, 1.62)
axd.set_xlabel("scale: median length ratio", fontsize=6.6)
axd.set_ylabel("shape: tail ratio / median ratio", fontsize=6.6)
cax = axd.inset_axes([0.58, 0.93, 0.4, 0.035])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=[-6, 0, 6])
cax.set_title("gain, forced answers, 8k", fontsize=5.4, color=INK2, pad=2); cb.ax.tick_params(labelsize=5.4); cb.outline.set_linewidth(0.4)

# ---- e: path choice on mixed-length problems: Qwen3-4B (exploratory) and R1-Distill-Llama-8B (pre-registered) ----
axe = fig.add_axes([0.415, 0.11, 0.23, 0.34])
base, shortest, random = qw("base", True), qw("S", True), qw("R", True)
threshold = 3217
mixed = sorted(task for task, lengths in base.items() if min(lengths) <= threshold < max(lengths))
L8 = json.load(open(os.path.join(ROOT, "data", "l832mix_result.json")))["primary"]
vals = [("Qwen3-4B", 100 * np.mean(np.array([random[t] for t in mixed]) > threshold),
         100 * np.mean(np.array([shortest[t] for t in mixed]) > threshold), f"{len(mixed)} problems\nexploratory"),
        ("Llama-8B", 100 * L8["R_long"] / L8["n_per_arm"], 100 * L8["S_long"] / L8["n_per_arm"],
         f"{L8['n_problems']} problems\npre-registered")]
for g, (name, r_, s_, note) in enumerate(vals):
    for j, (v, c, lab) in enumerate(((r_, COL["R"], "random"), (s_, COL["S"], "shortest"))):
        x = g + (j - 0.5) * 0.36
        axe.bar(x, v, width=0.33, color=c, label=lab if g == 0 else None)
        axe.text(x, v + 1.2, f"{v:.0f}", ha="center", fontsize=6.2, color=INK)
    axe.text(g, -6, f"{name}\n{note}", ha="center", va="top", fontsize=5.9, color=INK2)
axe.set_xticks([]); axe.set_ylim(0, 60); axe.set_yticks([0, 20, 40, 60])
axe.set_ylabel("long attempts on mixed-length problems (%)", fontsize=6.4)
axe.legend(frameon=False, fontsize=5.8, loc="upper right", title="replayed solution", title_fontsize=5.8)

# ---- f: what fills the long path: tokens before and after the final answer first appears (same mixed problems) ----
axf = fig.add_axes([0.75, 0.11, 0.23, 0.34])
TC = [json.loads(l) for l in open(os.path.join(ROOT, "data", "natcomm_trace_content.jsonl"))]
byp = defaultdict(list)
for r in TC:
    if r["arm"] == "base":
        byp[r["task_id"]].append(r)
pre = {"short": [], "long": []}; post = {"short": [], "long": []}; acc = {"short": [], "long": []}
for t in mixed:
    v = [x for x in byp.get(t, []) if x["ok"] and x["ans_tok"] is not None]
    sh = [x for x in v if x["n"] <= threshold]; lo = [x for x in v if x["n"] > threshold]
    allv = byp.get(t, [])
    if sh and lo:
        for key, grp in (("short", sh), ("long", lo)):
            pre[key].append(np.median([x["ans_tok"] for x in grp])); post[key].append(np.median([x["n"] - x["ans_tok"] for x in grp]))
    s_all = [x["ok"] for x in allv if x["n"] <= threshold]; l_all = [x["ok"] for x in allv if x["n"] > threshold]
    if s_all and l_all:  # accuracy over all attempts, correct or not
        acc["short"].append(np.mean(s_all)); acc["long"].append(np.mean(l_all))
for yy, key in ((1, "short"), (0, "long")):
    a, b = np.median(pre[key]), np.median(post[key])
    axf.barh(yy, a, color="#2f3e5c", height=0.5); axf.barh(yy, b, left=a, color="#c98a2b", height=0.5)
    axf.text(a + b + 120, yy, f"{100 * np.mean(acc[key]):.1f}% correct", va="center", fontsize=6.0, color=INK2)
axf.set_yticks([1, 0], ["short\nattempts", "long\nattempts"]); axf.set_xlim(0, 7200)
axf.set_xlabel("tokens (median over problems)", fontsize=6.4)
from matplotlib.patches import Patch
axf.legend(handles=[Patch(color="#2f3e5c", label="before the final answer first appears"), Patch(color="#c98a2b", label="after it")],
           frameon=False, fontsize=5.6, loc="upper right", bbox_to_anchor=(1.02, 1.18))
for ax, k in ((axd, "d"), (axe, "e"), (axf, "f")):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(-0.2, 1.04, k, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom")
for ext_ in ("pdf", "png"):
    fig.savefig(os.path.join(ROOT, "figures", f"fig_mechanisms.{ext_}"), dpi=240)
print("wrote figures/fig_mechanisms.png")
