"""Check Tern graph-path ranks against the earlier control and summarize them."""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def fields(line):
    return dict(re.findall(r"(\w+)=([\w]+)", line))


def metrics(rows, key):
    ranks = np.array([int(row[key]) for row in rows])
    return {"count": len(ranks), "mrr": float(np.mean(2 / ranks)),
            "hits1": float(np.mean(ranks == 2)),
            "hits10": float(np.mean(ranks <= 20))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("graph_log", type=Path)
    parser.add_argument("control_log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    graph_lines = args.graph_log.read_text().splitlines()
    old = {int(row["index"]): row for row in
           (fields(line) for line in args.control_log.read_text().splitlines()
            if line.startswith("QUERY split=test "))}
    rows = [fields(line) for line in graph_lines if line.startswith("QUERY ")]
    assert len(rows) == 2 * 5297
    for row in rows:
        control = old[int(row["index"])]
        assert row["f0"] == control["global_factor_rank_x2"]
        assert row["q0"] == control["global_qualifier_rank_x2"]
    selections = {int(row["kind"]): int(row["mode"]) for row in
                  (fields(line) for line in graph_lines if line.startswith("SELECT "))}
    assert len(selections) == 2
    names = ("f0", "f1", "f2", "f4", "q0", "q1", "q2", "q4")
    for row in rows:
        assert row["selected"] == row[names[selections[int(row["kind"])]]]
    summary = next(fields(line) for line in graph_lines
                   if line.startswith("SUMMARY split=test "))
    groups = {"subject": [row for row in rows if row["kind"] == "0"],
              "object": [row for row in rows if row["kind"] == "1"],
              "both": rows}
    result = {"baseline_rank_mismatches": 0,
              "validation_selected_modes": selections,
              "groups": {group: {name: metrics(group_rows, name)
                                 for name in (*names, "selected")}
                         for group, group_rows in groups.items()},
              "mean_test_query_ms_tern": int(summary["elapsed_ns"]) / len(rows) / 1e6}
    assert round(result["groups"]["both"]["selected"]["hits1"] * len(rows)) == int(summary["hits1"])
    assert round(result["groups"]["both"]["selected"]["hits10"] * len(rows)) == int(summary["hits10"])
    # Statement-level resampling keeps subject and object queries together.
    paired = np.array([2/int(row["selected"])-2/int(row["q0"]) for row in rows])
    paired = paired.reshape(-1, 2)
    rng = np.random.default_rng(20261125)
    samples = np.array([paired[rng.integers(0, len(paired), len(paired))].mean()
                        for _ in range(2000)])
    result["selected_minus_q0"] = {
        "delta_mrr": float(paired.mean()),
        "bootstrap_95_percent": [float(x) for x in np.quantile(samples, [0.025, 0.975])],
        "resamples": 2000, "unit": "statement", "seed": 20261125}
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for i, (name, label, color) in enumerate((("f0", "factor count", "tab:green"),
                                               ("q0", "other cues", "tab:orange"),
                                               ("selected", "with graph path", "tab:purple"))):
        ax.bar([j+(i-1)*0.26 for j in range(2)],
               [result["groups"][group][name]["mrr"] for group in ("subject", "object")],
               width=0.24, label=label, color=color)
    ax.set_xticks([0, 1], ["Subject", "Object"])
    ax.set_ylabel("Filtered all-entity MRR")
    ax.set_ylim(0, 0.28)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    print(json.dumps({"selected_minus_q0": result["selected_minus_q0"],
                      "test": {group: {mode: round(result["groups"][group][mode]["mrr"], 4)
                                       for mode in ("f0", "q0", "selected")}
                               for group in ("subject", "object", "both")}}, indent=2))


if __name__ == "__main__":
    main()
