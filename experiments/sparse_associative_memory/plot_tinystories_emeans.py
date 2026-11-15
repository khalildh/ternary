#!/usr/bin/env python3
"""Plot matched next-token accuracy for e-means prototype memory."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent


def main():
    comparison = json.loads((HERE / "tinystories_emeans_comparison.json").read_text())
    keys = ("e_means", "lloyd", "trigram", "softmax")
    labels = ("e-means prototypes", "Lloyd prototypes", "Trigram", "Softmax reader")
    colors = ("#2b8290", "#79a6a9", "#b57551", "#4166a5")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), sharey=True)
    for ax, split, title in zip(axes, ("near", "far"),
                                ("Validation rows 48–127", "Validation rows 10,000–10,079")):
        x = np.arange(len(keys))
        for index, seed, mark in ((0, "20261109", "o"), (1, "20261110", "s")):
            counts = comparison["seeds"][seed][split]["correct_out_of_1600"]
            ax.scatter(x + (index - .5) * .16, [counts[key] / 16 for key in keys],
                       marker=mark, s=75, c=colors, edgecolors="white", linewidths=.5,
                       label=f"Seed {seed}" if split == "near" else None)
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylim(20, 50)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Top-one accuracy (%)")
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle("Nearest-prototype memory versus matched next-token baselines")
    fig.tight_layout(rect=(0, 0, 1, .94))
    path = HERE / "tinystories_emeans_graph.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
