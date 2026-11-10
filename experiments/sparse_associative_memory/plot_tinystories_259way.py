#!/usr/bin/env python3
"""Plot the measured role-count tradeoff from committed JSON snapshots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load(path):
    return json.loads(path.read_text())["results"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path,
                        default=Path("tinystories_259way_48_first_results.json"))
    parser.add_argument("--fresh", type=Path,
                        default=Path("tinystories_259way_48_fresh_results.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("tinystories_259way_graph.png"))
    args = parser.parse_args()
    first, fresh = load(args.first), load(args.fresh)
    sizes = [row["mask_size"] for row in first]
    if sizes != [row["mask_size"] for row in fresh]:
        raise ValueError("Mask sizes differ between validation groups")
    x = list(range(len(sizes)))
    labels = [str(size) for size in sizes]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    axes[0].plot(x, [r["stored"]["top1"] for r in first], "o-", label="Stored prompts")
    axes[0].plot(x, [r["heldout"]["top1"] for r in first], "o-", label="Held out: first 12")
    axes[0].plot(x, [r["heldout"]["top1"] for r in fresh], "o-", label="Held out: next 12")
    axes[0].set_title("Correct next token")
    axes[0].set_ylabel("Top 1 out of 120")
    axes[0].set_ylim(0, 125)
    axes[0].legend(fontsize=8)
    axes[1].plot(x, [r["heldout"]["queries_with_matched_cell"] for r in first],
                 "o-", label="First 12")
    axes[1].plot(x, [r["heldout"]["queries_with_matched_cell"] for r in fresh],
                 "o-", label="Next 12")
    axes[1].set_title("Held-out queries finding a cell")
    axes[1].set_ylabel("Matched out of 120")
    axes[1].set_ylim(0, 125)
    axes[1].legend(fontsize=8)
    axes[2].plot(x, [r["storage"]["packed_cell_bytes"] / 2**20 for r in first], "o-")
    axes[2].set_title("Sparse cell payload")
    axes[2].set_ylabel("MiB; excludes Python lookup")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.set_xlabel("Rolling-state roles per cell")
        ax.grid(alpha=0.2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
