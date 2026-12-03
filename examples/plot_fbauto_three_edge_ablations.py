"""Plot matched FB-AUTO binary filtered test MRR for path-rule ablations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).parent
data = json.loads((HERE / "fbauto_three_edge_ablations.json").read_text())
seeds = list(data["splits"])
values = {
    "Frozen graph `w2`": [data["splits"][s]["frozen_w2_mrr"] for s in seeds],
    "Unweighted 3-link paths": [
        data["splits"][s]["variants"]["three_edge_unweighted"]["direct1_mrr"]
        for s in seeds],
    "Learned path rules": [
        data["splits"][s]["variants"]["three_edge_rule_corrected"]["direct1_mrr"]
        for s in seeds],
    "Rules, direct-link support excluded": [
        data["splits"][s]["variants"]["three_edge_rule_no_direct_support"]["direct1_mrr"]
        for s in seeds],
}
colors = ["#64748b", "#d97706", "#2563eb", "#059669"]
fig, ax = plt.subplots(figsize=(9, 4.7), dpi=160)
x = np.arange(len(seeds))
width = 0.19
for i, (label, row) in enumerate(values.items()):
    ax.bar(x + (i - 1.5) * width, row, width, label=label, color=colors[i])
ax.set_xticks(x, seeds)
ax.set_xlabel("FB-AUTO relation-stratified resplit seed")
ax.set_ylabel("Filtered MRR, binary test queries")
ax.set_ylim(0.43, 0.59)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
ax.legend(loc="upper left", fontsize=8, frameon=False)
ax.set_title("Three-link path rules transfer to unseen binary links")
fig.text(0.01, 0.01,
         "Same source corpus across splits; exploratory comparison after prior test inspection.",
         fontsize=8, color="#475569")
fig.tight_layout(rect=(0, 0.035, 1, 1))
fig.savefig(HERE / "fbauto_three_edge_ablations.png")
