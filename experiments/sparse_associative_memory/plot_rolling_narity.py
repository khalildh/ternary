#!/usr/bin/env python3
"""Plot integrated rolling-state and N-way tensor prediction latency."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width64", type=Path, required=True)
    parser.add_argument("--width256", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for path, label, color in ((args.width64, "Width 64", "#1565c0"),
                               (args.width256, "Width 256", "#c62828")):
        result = json.loads(path.read_text())
        rows = result["timing"]["timing"]
        ax.plot([row["initial_context_tokens"] for row in rows],
                [row["median_predict_and_append_ms"] for row in rows],
                "o-", label=label, color=color)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Initial context length (tokens)")
    ax.set_ylabel("Predict and append time (ms)")
    ax.set_title("Rolling context cue + four-way sparse tensor")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    main()
