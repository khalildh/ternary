#!/usr/bin/env python3
"""Plot held-out accuracy of polynomial-margin energy objectives."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent


def main():
    summary = json.loads((HERE / "tinystories_polynomial_energy_comparison.json").read_text())
    keys = ("poly2_all", "poly3_all", "poly2_topk16", "poly3_topk16",
            "softplus_topk16", "trigram", "softmax")
    labels = ("Quadratic\nall", "Cubic\nall", "Quadratic\ntop 16", "Cubic\ntop 16",
              "Softplus\ntop 16", "Trigram", "Softmax")
    colors = ("#c79d72", "#ad8068", "#438e9a", "#7babb0",
              "#8973a4", "#b56d52", "#3d70a5")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), sharey=True)
    for ax, split, title in zip(axes, ("near", "far"),
                                ("Validation rows 48–127", "Validation rows 10,000–10,079")):
        counts = summary["seeds"]["20261109"][split]["correct_out_of_1600"]
        x = np.arange(len(keys))
        ax.bar(x, [counts[key] / 16 for key in keys], color=colors)
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.set_ylim(20, 50)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Top-one accuracy (%)")
    fig.suptitle("Polynomial energy losses versus matched next-token baselines")
    fig.tight_layout(rect=(0, 0, 1, .94))
    path = HERE / "tinystories_polynomial_energy_graph.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
