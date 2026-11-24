#!/usr/bin/env python3
"""Plot matched held-out next-token accuracy as training stories increase."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
LOADS = (48, 192, 768, 3072)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, split, suffix, title in zip(
        axes, ("near", "far"), ("", "_external"),
        ("Validation rows 48–127", "Validation rows 10,000–10,079"),
    ):
        learned, trigram, explicit = [], [], []
        for load in LOADS:
            result = json.loads((HERE / f"tinystories_learned_state_{load}_r2_results.json").read_text())
            learned.append(result["results"][split]["correct"] / 16)
            with gzip.open(HERE / f"tinystories_error_trained_{load}{suffix}_queries.json.gz", "rt") as f:
                rows = json.load(f)
            trigram.append(sum(str(row["target"]) == row["trigram_backoff_prediction"]
                               for row in rows) / 16)
            if load == 3072:
                pair = json.loads((HERE / "tinystories_bilinear_3072_f16_results.json").read_text())
                explicit.append(pair["results"][split]["correct"] / 16)
        ax.plot(LOADS, learned, marker="o", linewidth=2.2, color="#326fa8",
                label="Learned state, 2 recent roles")
        ax.plot(LOADS, trigram, marker="s", linestyle="--", linewidth=1.8,
                color="#ba654c", label="Trigram backoff")
        ax.scatter([3072], explicit, marker="D", s=55, color="#7c68a4",
                   label="Explicit pair at 3,072 stories")
        ax.set_xscale("log", base=2)
        ax.set_xticks(LOADS, [str(v) for v in LOADS])
        ax.set_title(title)
        ax.set_xlabel("Training stories")
        ax.grid(alpha=.2)
        ax.set_ylim(18, 50)
    axes[0].set_ylabel("Top-one accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(.5, -.05), frameon=False)
    fig.suptitle("Learned rolling state versus matched next-token baselines")
    fig.tight_layout(rect=(0, .09, 1, .95))
    path = HERE / "tinystories_learned_state_graph.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
