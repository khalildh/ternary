#!/usr/bin/env python3
"""Plot top-five and full-valued rolling-state TinyStories comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load(directory, name):
    return json.loads((directory / name).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory
    modes = (("top5_trits", "Five trits", "#2563eb"),
             ("full_read_sparse_write", "All values at read", "#16a34a"),
             ("all_values", "All values at write/read", "#f97316"))
    original = [load(directory, name) for name in (
        "tinystories_dense_state_48_w256_results.json",
        "tinystories_dense_state_48_w256_seed20261110_results.json",
        "tinystories_dense_state_48_w256_seed20261111_results.json")]
    fresh = [load(directory, name) for name in (
        "tinystories_dense_state_48_w256_fresh_results.json",
        "tinystories_dense_state_48_w256_fresh_seed20261110_results.json",
        "tinystories_dense_state_48_w256_fresh_seed20261111_results.json")]
    loads = [original[0],
             load(directory, "tinystories_dense_state_192_w256_results.json"),
             load(directory, "tinystories_dense_state_768_w256_results.json")]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), sharey=True)
    offsets = [-0.24, 0, 0.24]
    for (key, label, color), offset in zip(modes, offsets):
        values = []
        errors = []
        for group in (original, fresh):
            scores = np.array([row["heldout"]["metrics"][key]["top1"]
                               for row in group])
            values.append(float(np.mean(scores)))
            errors.append(float(np.std(scores)))
        axes[0].bar(np.arange(2) + offset, values, width=0.23,
                    yerr=errors, capsize=3, color=color, label=label)
        axes[1].plot([48, 192, 768],
                     [row["heldout"]["metrics"][key]["top1"] for row in loads],
                     color=color, marker="o", linewidth=2, label=label)
    axes[0].set_xticks([0, 1], ["First 12 validation stories", "Next 12 validation stories"])
    axes[0].set_title("48 training stories · mean of 3 seeds")
    axes[0].set_ylabel("Top-one correct out of 120")
    axes[1].set_xscale("log", base=4)
    axes[1].set_xticks([48, 192, 768], ["48", "192", "768"])
    axes[1].set_xlabel("Training stories")
    axes[1].set_title("First 12 validation stories · seed 20261109")
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.set_ylim(0, 55)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("TinyStories · width 256 · rolling-state representation")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
