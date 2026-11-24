#!/usr/bin/env python3
"""Plot held-out generalization against training-story count."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

LOADS = (48, 192, 768, 3072)
MODELS = (("trigram_backoff", "Trigram backoff", "#1f77b4"),
          ("combined", "Sparse target code", "#ff7f0e"),
          ("exact_combined", "Exact target output", "#2ca02c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path,
                        default=Path("tinystories_generalization_graph.png"))
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    for ax, suffix, title in zip(
            axes, ("", "_external"),
            ("Validation rows 48–127", "Validation rows 10,000–10,079")):
        results = []
        for load in LOADS:
            if suffix:
                filename = f"tinystories_generalization_{load}_external_summary.json"
            else:
                filename = f"tinystories_generalization_{load}_seed20261109_summary.json"
            results.append(json.loads((args.directory / filename).read_text()))
        for model, label, color in MODELS:
            score = [row["test"]["models"][model]["correct"] / 16
                     for row in results]
            ax.plot(range(len(LOADS)), score, "o-", label=label, color=color)
        ax.set_xticks(range(len(LOADS)), [str(load) for load in LOADS])
        ax.set_xlabel("Training stories")
        ax.set_title(title)
        ax.set_ylim(0, 50)
        ax.set_ylabel("Top 1 correct (%)" if ax is axes[0] else "")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("1,600 new-story token positions per test slice")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
