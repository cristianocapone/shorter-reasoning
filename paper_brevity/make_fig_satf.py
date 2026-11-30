"""Plot the archived exploratory speed–accuracy and exponential stopping-lag fits."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / "data" / name).read_text())


fits = read("natcomm_satf.json")
qwen = next(f for f in fits if f["family"] == "Qwen3-4B")
lags = next(f["arms"] for f in read("natcomm_satf_stop.json") if f["family"] == qwen["family"])
external_obs = read("natcomm_ext.json")["arms"]
qwen_obs = read("natcomm_32k.json")["forced"]["arms"]
# Symbols identify overlapping replay curves and interval estimates across panels.
styles = {
    "r1base": ("R1-Distill", "#273954", "o"), "arora_a0": ("RL, no penalty", "#737880", "s"),
    "arora_a02": ("Length penalty", "#197b69", "^"), "thinkprune": ("ThinkPrune", "#ac6c18", "D"),
    "dler": ("DLER", "#714e92", "P"), "dsr": ("DeepScaleR", "#394d79", "v"),
    "l1max4k": ("L1-Max (4k)", "#b84836", "X"), "base": ("Untouched", "#273954", "o"),
    "S": ("Shortest", "#197b69", "^"), "R": ("Random", "#737880", "s"),
    "L": ("Longest", "#b84836", "D"),
}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.85))
fig.subplots_adjust(left=.072, right=.98, top=.92, bottom=.11, hspace=.68, wspace=.42)


def curves(ax, family, spontaneous=False):
    budgets = family["budgets"]
    x = np.array(budgets) / 1000
    t = np.linspace(x[0], x[-1], 300)
    records = qwen_obs if family["family"] == qwen["family"] else external_obs
    for arm, est in family["arms"].items():
        name, color, marker = styles[arm]
        lam, beta, a0 = est["lam"], est["beta"], family["a0"]
        pred = lam - (lam-a0)*np.exp(-beta*t)
        if spontaneous:
            gamma = 1/lags[arm]["exp"]["V_k"]
            # Convolution of exponential approach and independent exponential lag.
            if np.isclose(gamma, beta):
                delayed = 1 - (1 + beta*t)*np.exp(-beta*t)
            else:
                delayed = 1 - (gamma*np.exp(-beta*t) - beta*np.exp(-gamma*t))/(gamma-beta)
            pred = a0*(-np.expm1(-gamma*t)) + (lam-a0)*delayed
        key = "convention" if spontaneous else "forced"
        ax.plot(t, 100*pred, color=color, lw=1.2)
        ax.plot(x, [records[arm][str(b)][key] for b in budgets], linestyle="none", marker=marker,
                color=color, markerfacecolor="none", ms=4.2, mew=.8, label=name)
    ax.set_xlabel("Budget (thousand tokens)")
    ax.set_ylabel("Accuracy (%)")
    if family is qwen:
        ax.set_ylim(32, 98)
    else:
        ax.set_ylim(44, 90)
    if not spontaneous:
        ax.legend(frameon=False, fontsize=6.2, loc="lower right", handletextpad=.15, labelspacing=.2)


def point(ax, arm, x, xci, y, yci):
    _, color, marker = styles[arm]
    ax.errorbar(x, y, xerr=[[x-xci[0]], [xci[1]-x]], yerr=[[y-yci[0]], [yci[1]-y]],
                fmt=marker, ms=4.5, color=color, mfc="white", mew=.9, elinewidth=.7, capsize=1.2)


for ax, family in zip(axes[0], fits):
    curves(ax, family)
    ax.set_title(family["family"] + " · forced", fontsize=8)
curves(axes[1, 0], qwen, spontaneous=True)
axes[1, 0].set_title("Qwen3-4B · spontaneous", fontsize=8)
for family in fits:
    for arm, est in family["arms"].items():
        point(axes[1, 1], arm, est["beta"], est["beta_ci"], 100*est["lam"], 100*np.array(est["lam_ci"]))
for arm, est in qwen["arms"].items():
    lag = lags[arm]["exp"]
    point(axes[1, 2], arm, est["beta"], est["beta_ci"], 1/lag["V_k"], 1/np.array(lag["V_ci"][::-1]))
axes[1, 1].set(title="All models", xscale="log", ylabel="Asymptote λ (%)")
axes[1, 2].set(title="Qwen3-4B replay", ylabel="Stopping rate γ (per 1k tokens)")
for ax in axes[1, 1:]:
    ax.set_xlabel("Approach rate β (per 1k tokens)")
for ax, letter in zip(axes.flat, "abcdef"):
    ax.text(0, 1.075, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
for ext in ("pdf", "png"):
    fig.savefig(ROOT / "figures" / ("fig_satf." + ext), dpi=240)
