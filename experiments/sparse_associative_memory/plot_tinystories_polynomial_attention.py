#!/usr/bin/env python3
"""Plot the controlled position-aware attention results."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
GROUPS = [
    ("Cross-entropy, seed 1", ["softmax_pos_ce", "cubic_pos_ce", "cubic_pos_dynamic_ce"]),
    ("Cross-entropy, seed 2", ["softmax_pos_ce_seed20261110", "cubic_pos_dynamic_ce_seed20261110"]),
    ("Energy loss, seed 1", ["softmax_pos_energy", "cubic_pos_dynamic_energy", "cubic_pos_dynamic_energy_norm"]),
    ("Energy loss, seed 2", ["softmax_pos_energy_seed20261110", "cubic_pos_dynamic_energy_norm_seed20261110"]),
]


def label(name):
    if "softmax" in name:
        return "Softmax"
    if "norm" in name:
        return "Cubic + norm penalty"
    if "dynamic" in name:
        return "Cubic, learned scale"
    return "Cubic, fixed scale"


fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharey=True)
for ax, (title, names) in zip(axes.ravel(), GROUPS):
    x = np.arange(2)
    width = .8 / len(names)
    for j, name in enumerate(names):
        data = json.loads((HERE / f"tinystories_attention_{name}_results.json").read_text())
        rates = [data["results"][split]["correct"] / 1600 for split in ("near", "far")]
        bars = ax.bar(x - .4 + (j + .5) * width, rates, width, label=label(name))
        for bar, rate in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, rate + .006, f"{rate:.1%}",
                    ha="center", fontsize=7)
    ax.set_title(title)
    ax.set_xticks(x, ["Nearby", "Distant"])
    ax.set_ylim(0, .53)
    ax.legend(fontsize=7, loc="upper right")
for ax in axes[:, 0]:
    ax.set_ylabel("Next-token top-1 accuracy")
fig.suptitle("TinyStories: causal attention activation comparison", fontsize=13)
fig.tight_layout()
fig.savefig(HERE / "tinystories_polynomial_attention.png", dpi=180)
plt.close(fig)
