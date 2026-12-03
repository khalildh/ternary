"""Plot full filtered MRR on preregistered FB-AUTO resplits."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = json.loads(args.summary.read_text())["runs"]
    seeds = sorted(runs)
    x = np.arange(len(seeds))
    ram = [runs[s]["ram"]["test_mrr"] for s in seeds]
    worst = [runs[s]["tern"]["worst_tie_mrr"] for s in seeds]
    average = [runs[s]["tern"]["average_tie_mrr"] for s in seeds]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.2, 6),
                                      gridspec_kw={"height_ratios": [3, 1.4]},
                                      layout="constrained")
    width = 0.25
    top.bar(x-width, ram, width, label="RAM", color="#516b8a")
    top.bar(x, worst, width, label="Tern, worst tie", color="#d15a4b")
    top.bar(x+width, average, width, label="Tern, average tie", color="#e6a241")
    top.set_ylim(0, 1)
    top.set_ylabel("Filtered all-position MRR")
    top.set_xticks(x, seeds)
    top.grid(axis="y", alpha=0.2)
    top.legend(frameon=False, ncol=3, fontsize=8)
    margins = np.array(worst)-np.array(ram)
    bottom.axhline(0, color="black", linewidth=1)
    bottom.bar(x, margins, width=0.45,
               color=["#2d8a68" if value > 0 else "#b94b54" for value in margins])
    bottom.set_xticks(x, seeds)
    bottom.set_ylabel("Worst tie − RAM")
    bottom.set_xlabel("Split seed")
    bottom.grid(axis="y", alpha=0.2)
    fig.savefig(args.output, dpi=170)
    print(args.output)
