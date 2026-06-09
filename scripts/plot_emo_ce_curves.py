#!/usr/bin/env python3
"""
Plot forward-KL training loss for the matched EMO / StdMoE distillation
comparison (DO-ACP, K=k=7). Style matches plot_scaleup_val_ce_loss.py.

Data source:
  agents/emo_data/training_curves.json (per-step scalars exported from tfevents)

Output: paper/arxiv/figures/emo_ce_curves.pdf
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{times}",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 16,
    "axes.labelsize": 20,
    "axes.titlesize": 20,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 17,
})

PAL_DOAWP = "#005F02"  # dark green (paper palette)
PAL_D2D   = "#E16A54"  # coral (paper palette)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(SCRIPT_DIR, "..")
DATA = os.path.join(PROJECT_DIR, "agents/emo_data/training_curves.json")
OUT  = os.path.join(PROJECT_DIR, "paper/arxiv/figures/emo_ce_curves.pdf")

CONFIG = "do_acp_K7_round_robin_uniform"

data = json.load(open(DATA))
emo = data["emo"][CONFIG]["ce_loss"]
std = data["stdmoe"][CONFIG]["ce_loss"]

fig, ax = plt.subplots(figsize=(6, 4))

for d, label, color in [
    (emo, "Modularity-aware pretrained", PAL_DOAWP),
    (std, "Regular MoE",                 PAL_D2D),
]:
    ax.plot(d["step"], d["value"], color=color, linewidth=2.2, label=label,
            marker="o", markersize=4,
            markeredgecolor=color, markerfacecolor=color)

ax.set_xlabel("Distillation step", fontsize=20)
ax.set_ylabel("Training CE loss", fontsize=20)
ax.set_xticks([0, 50, 100, 150, 200])
ax.set_xlim(0, 205)
ax.set_ylim(top=7)
ax.legend(loc="upper right", framealpha=0.9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
fig.savefig(OUT, bbox_inches="tight", dpi=200)
print(f"Saved: {OUT}")
plt.close()
