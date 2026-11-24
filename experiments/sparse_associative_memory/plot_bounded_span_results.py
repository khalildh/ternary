#!/usr/bin/env python3
"""Plot the bounded span tensor's seed-controlled retrieval results."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    result = json.loads(args.results.read_text())
    conditions = ["clean", "one_erasure_each", "one_sign_flip_each"]
    labels = ["Clean cues", "1 erased trit\nper cue", "1 flipped trit\nper cue"]
    metrics = [
        ("top_one_is_target", "Top answer is fox or wolf"),
        ("both_targets_top_two", "Fox and wolf are top two"),
        ("both_targets_top_five", "Fox and wolf are in top five"),
    ]
    denominator = result["queries_per_condition"]
    x = np.arange(len(conditions))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for index, (key, name) in enumerate(metrics):
        offset = (index - 1) * 0.24
        values = [result["aggregate"][condition][key] for condition in conditions]
        bars = ax.bar(x + offset, [100 * value / denominator for value in values],
                      width=0.22, label=name)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{value}/{denominator}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Seed-query trials meeting criterion (%)")
    ax.set_title("Bounded span tensor: unseen adjective–verb combinations")
    ax.legend(loc="upper right", fontsize=9)
    ax.text(0, -0.2, "8 distinct held-out contexts × 3 random seeds; 18 training sentences; spans ≤5 characters",
            transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=170, bbox_inches="tight")


if __name__ == "__main__":
    main()
