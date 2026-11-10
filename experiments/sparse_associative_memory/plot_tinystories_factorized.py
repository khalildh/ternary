#!/usr/bin/env python3
"""Plot rank-32 factorized accuracy versus factor count on matched prompts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ORDERS = (2, 3, 4, 8)


def main():
    rows = {order: json.loads((HERE / f"tinystories_factorized_3072_o{order}_r32_results.json").read_text())
            for order in ORDERS}
    explicit = json.loads((HERE / "tinystories_bilinear_3072_f16_results.json").read_text())
    linear = json.loads((HERE / "tinystories_softmax_3072_results.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, split, title in zip(axes, ("near", "far"),
                                ("Validation rows 48–127", "Validation rows 10,000–10,079")):
        ax.plot(ORDERS, [rows[o]["results"][split]["correct"] / 16 for o in ORDERS],
                marker="o", linewidth=2.2, color="#6d68b2", label="Factorized, rank 32")
        ax.axhline(explicit["results"][split]["correct"] / 16, linestyle="--",
                   color="#3c82a8", label="Explicit two-factor")
        ax.axhline(linear["results"]["linear"][split]["correct"] / 16,
                   linestyle=":", color="#be664b", label="Linear")
        ax.set_xticks(ORDERS)
        ax.set_xlabel("Number of learned factors")
        ax.set_title(title)
        ax.grid(alpha=.2)
        ax.set_ylim(30, 43)
    axes[0].set_ylabel("Top-one accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(.5, -.04), frameon=False)
    fig.suptitle("Factorized next-token accuracy by interaction order")
    fig.tight_layout(rect=(0, .09, 1, .95))
    path = HERE / "tinystories_factorized_graph.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
