"""Plot raw versus filtered MRR for the pinned M-FB15K relation audit."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    labels = ["sports*sport\n(5 roles)", "people*ethnicity\n(3 roles)"]
    names = ["sports", "ethnicity"]
    data = {}
    for name in names:
        for setting in ("raw", "filtered"):
            suffix = "_raw" if setting == "raw" else ""
            path = args.directory / f"mfb15k_{name}{suffix}_summary.json"
            data[name, setting] = json.loads(path.read_text())["test"]["all"]
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    width = 0.2
    series = [("Raw factor", "raw", "f0", "#9db9d1"),
              ("Raw selected", "raw", "selected", "#246898"),
              ("Filtered factor", "filtered", "f0", "#a9cdb4"),
              ("Filtered selected", "filtered", "selected", "#268753")]
    for index, (label, setting, mode, color) in enumerate(series):
        heights = [data[name, setting][mode]["mrr"] for name in names]
        ax.bar(x + (index - 1.5) * width, heights, width,
               label=label, color=color)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean reciprocal rank")
    ax.set_ylim(0, 1.05)
    ax.set_title("M-FB15K relation slices: filtering can hide ambiguity")
    ax.legend(ncol=2, frameon=False, loc="upper center")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
