"""Plot exact raw and filtered rank bounds for the full M-FB15K run."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tie_summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = json.loads(args.tie_summary.read_text())
    assert "raw" in result
    arities = sorted(result["by_arity"], key=int)
    x = np.arange(len(arities))
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    width = 0.2
    series = [
        ("Raw, worst ties", "raw", "pessimistic_mrr", "#9cb9d3"),
        ("Raw, average ties", "raw", "average_rank_mrr", "#286b99"),
        ("Filtered, worst ties", "filtered", "pessimistic_mrr", "#a5cfaf"),
        ("Filtered, average ties", "filtered", "average_rank_mrr", "#268451"),
    ]
    for index, (label, setting, metric, color) in enumerate(series):
        groups = result["raw"]["by_arity"] if setting == "raw" else result["by_arity"]
        values = [groups[arity][metric] for arity in arities]
        ax.bar(x + (index - 1.5) * width, values, width, label=label, color=color)
    counts = [result["by_arity"][arity]["queries"] for arity in arities]
    ax.set_xticks(x, [f"{arity} roles\n(n={count:,})" for arity, count in zip(arities, counts)])
    ax.set_ylabel("Mean reciprocal rank")
    ax.set_ylim(0, 1.05)
    ax.set_title("Full M-FB15K: raw and filtered masked-role ranking")
    ax.legend(ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
