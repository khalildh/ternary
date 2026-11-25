#!/usr/bin/env python3
"""Plot measured rolling-context latency and context-vector norm."""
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
    datasets = [json.loads(args.width64.read_text()), json.loads(args.width256.read_text())]
    fig, (timing_ax, norm_ax) = plt.subplots(1, 2, figsize=(11, 4.4))
    for result, color in zip(datasets, ("#1565c0", "#c62828")):
        rows = result["timing"]["by_context_length"]
        x = [row["initial_context_tokens"] for row in rows]
        width = result["width"]
        timing_ax.plot(x, [row["rolling_prediction_ms"] for row in rows], "o-",
                       color=color, label=f"Rolling, width {width}")
        timing_ax.plot(x, [row["full_scan_prediction_ms"] for row in rows], "s--",
                       color=color, label=f"Full rescan, width {width}")
        norm_ax.plot(x, [row["context_vector_l2"] for row in rows], "o-",
                     color=color, label=f"Width {width}")
    timing_ax.set_xscale("log", base=2)
    timing_ax.set_yscale("log")
    timing_ax.set_xlabel("Initial context length (tokens)")
    timing_ax.set_ylabel("Prediction time (ms, log scale)")
    timing_ax.set_title("Measured local Python latency")
    timing_ax.grid(alpha=0.25)
    timing_ax.legend(fontsize=8)
    norm_ax.set_xscale("log", base=2)
    norm_ax.set_xlabel("Initial context length (tokens)")
    norm_ax.set_ylabel("Context-vector L2 norm")
    norm_ax.set_title("Signal size still changes with length")
    norm_ax.grid(alpha=0.25)
    norm_ax.legend(fontsize=8)
    fig.suptitle("Incremental signed context memory, recent window = 2")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    main()
