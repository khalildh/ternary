#!/usr/bin/env python3
"""Plot independent next-token accuracy on the two TinyStories test slices."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
LOADS = (48, 192, 768, 3072)


def read(load, split):
    trained = json.loads((HERE / f"tinystories_softmax_{load}_results.json").read_text())
    ridge_suffix = "" if split == "near" else "_external"
    ridge = json.loads((HERE / f"tinystories_error_trained_{load}{ridge_suffix}_summary.json").read_text())
    code_feature = ridge["code_output_selection"]["feature"]
    exact_feature = ridge["exact_output_selection"]["feature"]
    return (ridge["models"]["code_" + code_feature]["correct"],
            ridge["models"]["exact_" + exact_feature]["correct"],
            trained["results"]["linear"][split]["correct"],
            trained["results"]["signed_cubic_cues"][split]["correct"],
            ridge["models"]["trigram_backoff"]["correct"])


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), sharey=True)
    names = ("Ridge, sparse output", "Ridge, direct output", "Softmax, linear cue",
             "Softmax, cubic cue", "Trigram")
    colors = ("#7a8da8", "#36a495", "#cc5b38", "#a96ac8", "#424b5a")
    markers = ("o", "s", "D", "^", "x")
    for ax, split, title in zip(axes, ("near", "far"),
                                ("Validation rows 48–127", "Validation rows 10,000–10,079")):
        data = [read(load, split) for load in LOADS]
        for i, (name, color, marker) in enumerate(zip(names, colors, markers)):
            ax.plot(LOADS, [row[i] / 16 for row in data], color=color,
                    marker=marker, linewidth=2, label=name)
        ax.set_xscale("log", base=4)
        ax.set_xticks(LOADS, [str(v) for v in LOADS])
        ax.set_xlabel("Training stories")
        ax.set_title(title)
        ax.grid(alpha=.2)
        ax.set_ylim(15, 45)
    axes[0].set_ylabel("Top-one accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(.5, -.07), frameon=False)
    fig.suptitle("Training the same sparse-code memory with prediction errors")
    fig.tight_layout(rect=(0, .08, 1, .95))
    destination = HERE / "tinystories_softmax_graph.png"
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    print(destination)


if __name__ == "__main__":
    main()
