#!/usr/bin/env python3
"""Plot correlation and error-trained associative readers against trigram."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

LOADS = (48, 192, 768, 3072)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path,
                        default=Path("tinystories_error_trained_graph.png"))
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    models = (("trigram", "Trigram backoff", "#1f77b4"),
              ("correlation_code", "Correlation memory", "#ff7f0e"),
              ("ridge_code", "Error-trained code", "#2ca02c"),
              ("ridge_exact", "Error-trained direct", "#d62728"))
    for ax, suffix, title in zip(
            axes, ("", "_external"),
            ("Validation rows 48–127", "Validation rows 10,000–10,079")):
        columns = {key: [] for key, _, _ in models}
        for load in LOADS:
            old_name = (f"tinystories_generalization_{load}_seed20261109_summary.json"
                        if not suffix else
                        f"tinystories_generalization_{load}_external_summary.json")
            old = json.loads((args.directory / old_name).read_text())
            new = json.loads((args.directory /
                              f"tinystories_error_trained_{load}{suffix}_summary.json").read_text())
            code_name = "code_" + new["code_output_selection"]["feature"]
            exact_name = "exact_" + new["exact_output_selection"]["feature"]
            columns["trigram"].append(new["models"]["trigram_backoff"]["correct"] / 16)
            columns["correlation_code"].append(old["test"]["models"]["combined"]["correct"] / 16)
            columns["ridge_code"].append(new["models"][code_name]["correct"] / 16)
            columns["ridge_exact"].append(new["models"][exact_name]["correct"] / 16)
        for key, label, color in models:
            ax.plot(range(len(LOADS)), columns[key], "o-", color=color, label=label)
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
