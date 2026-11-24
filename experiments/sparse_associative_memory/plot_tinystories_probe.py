#!/usr/bin/env python3
"""Plot the fixed-query TinyStories capacity and held-out tests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load(directory, name):
    return json.loads((directory / name).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory
    heldout = [load(directory, name) for name in (
        "tinystories_width64_results.json",
        "tinystories_192train_width64_results.json",
        "tinystories_768train_width64_results.json")]
    stored = [load(directory, name) for name in (
        "tinystories_48train_in_sample_short_width64_results.json",
        "tinystories_192train_in_sample_width64_results.json",
        "tinystories_768train_in_sample_width64_results.json")]
    for group in (heldout, stored):
        positions = [[(row["story_idx"], row["position"]) for row in item["query_ranks"]]
                     for item in group]
        if not positions[0] == positions[1] == positions[2]:
            raise ValueError("Plot runs do not share the same evaluation positions")
    widths = [48, 192, 768]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    styles = (("tensor_4way", "Rolling 4-way", "#2563eb", "-"),
              ("constant_4way", "Fixed-context 4-way", "#f97316", "-"),
              ("bigram", "Bigram counts", "#16a34a", "-"),
              ("trigram", "Trigram counts", "#7c3aed", "--"))
    for axis, datasets, title in zip(axes, (heldout, stored),
                                     ("Held-out stories", "Stored story prompts")):
        for key, label, color, linestyle in styles:
            values = [100 * item["metrics_all_queries"][key]["top1"] /
                      item["evaluated_positions"] for item in datasets]
            axis.plot(widths, values, marker="o", color=color, linestyle=linestyle,
                      linewidth=2, label=label)
        axis.set_xscale("log", base=4)
        axis.set_xticks(widths, [str(value) for value in widths])
        axis.set_xlabel("Training stories, first 64 tokens each")
        axis.set_title(title)
        axis.grid(alpha=0.2)
        axis.set_ylim(0, 85)
    axes[0].set_ylabel("Top-one next-token accuracy (%)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("TinyStories sparse-memory probe · width 64 · 120 token positions per run")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
