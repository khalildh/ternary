#!/usr/bin/env python3
"""Plot held-out accuracy for energy and softmax training objectives."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent


def main():
    summary = json.loads((HERE / "tinystories_energy_comparison.json").read_text())
    labels = ("Trigram", "Hardest negative", "Top 16 negatives", "Softmax")
    keys = ("trigram", "energy_hard", "energy_topk16", "softmax")
    colors = ("#a9684e", "#b99048", "#6b83a7", "#3471a6")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, split, title in zip(axes, ("near", "far"),
                                ("Validation rows 48–127", "Validation rows 10,000–10,079")):
        counts = summary["seeds"]["20261109"][split]["correct_out_of_1600"]
        x = np.arange(len(keys))
        ax.bar(x, [counts[key] / 16 for key in keys], color=colors)
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.set_ylim(30, 48)
    axes[0].set_ylabel("Top-one accuracy (%)")
    fig.suptitle("Energy objectives on matched TinyStories token queries, seed 20261109")
    fig.tight_layout(rect=(0, 0, 1, .94))
    path = HERE / "tinystories_energy_graph.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
