"""Plot tie-aware raw shortlist coverage for the fixed M-FB15K memory."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())["raw_shortlist"]
    sizes = sorted((int(size) for size in data))
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for key, label, color in (
        ("guaranteed_fraction", "Guaranteed under all ties", "#245d8c"),
        ("average_rank_fraction", "At average tie rank", "#548aa7"),
        ("possible_fraction", "Possible under some tie order", "#9abbd0"),
    ):
        ax.plot(sizes, [data[str(size)][key] for size in sizes],
                marker="o", label=label, color=color)
    ax.set_xscale("log")
    ax.set_xticks(sizes, [str(size) for size in sizes])
    ax.set_xlabel("Raw candidate shortlist size")
    ax.set_ylabel("Fraction containing the target")
    ax.set_ylim(0, 1)
    ax.set_title("Full M-FB15K: candidate coverage before filtering")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
