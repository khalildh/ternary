#!/usr/bin/env python3
"""Plot held-out prediction and training quantization for s-means probes."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
NAMES = ("E-means, 5 epochs", "S-means, 1 epoch", "S-means, 5 epochs")
COLORS = ("#5177a9", "#e49447", "#4a9a73")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
for idx, (seed, suffix) in enumerate(((20261109, ""), (20261110, "_seed20261110"))):
    data = []
    for stem in ("emeans_learned_unit", "smeans_learned_unit_e1", "smeans_learned_unit_e5"):
        data.append(json.loads((HERE / f"tinystories_{stem}{suffix}_results.json").read_text()))
    rows = [d["results"]["e_means"] if "e_means_epochs" in d else d["results"] for d in data]
    for method in range(3):
        for split_idx, split in enumerate(("near", "far")):
            xpos = idx * 2 + split_idx + (method - 1) * .24
            value = rows[method][split]["correct"] / 1600
            axes[0].bar(xpos, value, width=.23, color=COLORS[method],
                        label=NAMES[method] if idx == split_idx == 0 else None)
            axes[0].text(xpos, value + .003, str(rows[method][split]["correct"]),
                         ha="center", va="bottom", fontsize=7)
    mse = [r["train_context_mse"] if "train_context_mse" in r else d["train_context_mse"]
           for r, d in zip(rows, data)]
    for method, value in enumerate(mse):
        xpos = idx + (method - 1) * .24
        axes[1].bar(xpos, value, width=.23, color=COLORS[method])
        axes[1].text(xpos, value + .001, f"{value:.4f}", ha="center", fontsize=7)
axes[0].set_xticks(range(4), ["Near\nseed 1", "Far\nseed 1", "Near\nseed 2", "Far\nseed 2"])
axes[0].set_ylim(0, .38)
axes[0].set_ylabel("Next-token top-1 accuracy")
axes[0].legend(fontsize=8, loc="lower left")
axes[0].set_title("Held-out prediction (higher is better)")
axes[1].set_xticks([0, 1], ["Seed 1", "Seed 2"])
axes[1].set_ylim(0, .40)
axes[1].set_ylabel("Training context MSE")
axes[1].set_title("Quantization (lower is better)")
fig.suptitle("Classwise prototype memory: 5,560 centers, learned unit cues")
fig.tight_layout()
fig.savefig(HERE / "tinystories_smeans_graph.png", dpi=180)
plt.close(fig)
