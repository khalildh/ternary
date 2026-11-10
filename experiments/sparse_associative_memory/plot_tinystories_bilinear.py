#!/usr/bin/env python3
"""Plot paired linear, bilinear, and trilinear memory accuracy by load."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
LOADS = (48, 192, 768, 3072)


def read(load, split):
    linear = json.loads((HERE / f"tinystories_softmax_{load}_results.json").read_text())
    pair = json.loads((HERE / f"tinystories_bilinear_{load}_f16_results.json").read_text())
    triple = json.loads((HERE / f"tinystories_trilinear_{load}_f8_results.json").read_text())
    suffix = "" if split == "near" else "_external"
    prior = json.loads((HERE / f"tinystories_error_trained_{load}{suffix}_summary.json").read_text())
    return (linear["results"]["linear"][split]["correct"],
            pair["results"][split]["correct"],
            triple["results"][split]["correct"],
            prior["models"]["trigram_backoff"]["correct"])


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.2), sharey=True)
    names = ("Linear", "Two-factor", "Three-factor", "Trigram")
    colors = ("#c65a3a", "#4c79b1", "#a66abe", "#434a54")
    marks = ("D", "o", "^", "x")
    for ax, split, title in zip(axes, ("near", "far"),
                                ("Validation rows 48–127", "Validation rows 10,000–10,079")):
        data = [read(load, split) for load in LOADS]
        for i, (name, color, marker) in enumerate(zip(names, colors, marks)):
            ax.plot(LOADS, [row[i] / 16 for row in data], color=color,
                    marker=marker, linewidth=2, label=name)
        ax.set_xscale("log", base=4)
        ax.set_xticks(LOADS, [str(v) for v in LOADS])
        ax.set_xlabel("Training stories")
        ax.set_title(title)
        ax.grid(alpha=.2)
        ax.set_ylim(15, 45)
    axes[0].set_ylabel("Top-one accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               bbox_to_anchor=(.5, -.04), frameon=False)
    fig.suptitle("Learned two- and three-factor interactions")
    fig.tight_layout(rect=(0, .09, 1, .95))
    path = HERE / "tinystories_bilinear_graph.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
