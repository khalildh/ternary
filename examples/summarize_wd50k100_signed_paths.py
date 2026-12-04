"""Summarize frozen Tern ranks and cross-check a validation-only role gate."""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def fields(line):
    return dict(re.findall(r"(\w+)=([\w]+)", line))


def mrr(rows, key):
    return sum(2 / int(row[key]) for row in rows) / len(rows)


def metric(rows, key):
    rank = np.array([int(row[key]) for row in rows])
    return {"count": len(rank), "mrr": float(np.mean(2 / rank)),
            "hits1": float(np.mean(rank == 2)), "hits10": float(np.mean(rank <= 20))}


def crossfit(details):
    valid = [row for row in details if row["split"] == "valid"]
    statement = -1
    for row in valid:
        if row["kind"] == "0":
            statement += 1
        row["statement"] = statement
    assert statement + 1 == 3279
    order = list(range(statement + 1))
    random.Random(20261125).shuffle(order)
    fold = {item: index % 5 for index, item in enumerate(order)}
    selected_ranks = []
    for held in range(5):
        gains = defaultdict(list)
        for row in valid:
            if fold[row["statement"]] != held:
                gains[(row["kind"], row["role"])].append(
                    2 / int(row["u1tn1"]) - 2 / int(row["u1"]))
        chosen = {key for key, values in gains.items()
                  if len(values) >= 10 and sum(values) > 0}
        for row in valid:
            if fold[row["statement"]] == held:
                rank = row["u1tn1"] if (row["kind"], row["role"]) in chosen else row["u1"]
                selected_ranks.append((int(row["u1"]), int(rank)))
    assert len(selected_ranks) == len(valid) == 6558
    return {"queries": len(valid), "folds": 5, "seed": 20261125,
            "unit": "statement", "minimum_training_queries_per_role": 10,
            "untyped_mrr": sum(2 / a for a, _ in selected_ranks) / len(valid),
            "role_gate_mrr": sum(2 / b for _, b in selected_ranks) / len(valid)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("signed_log", type=Path)
    parser.add_argument("untyped_log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lines = args.signed_log.read_text().splitlines()
    details = [fields(line) for line in lines if line.startswith("DETAIL ")]
    rows = [fields(line) for line in lines if line.startswith("QUERY ")]
    old = {int(row["index"]): row for row in
           (fields(line) for line in args.untyped_log.read_text().splitlines()
            if line.startswith("QUERY "))}
    assert len(rows) == len(old) == 10594
    for row in rows:
        control = old[int(row["index"])]
        assert row["q0"] == control["q0"]
        assert row["u1"] == control["q1"]
        expected = row["u1tn1"] if row["selected_mode"] == "5" else row["u1"]
        assert row["selected"] == expected
    role_gate = next(fields(line) for line in lines if line.startswith("ROLE_GATE "))
    assert int(role_gate["selected"]) == 22
    assert int(role_gate["minimum_valid_queries"]) == 10
    groups = {"subject": [row for row in rows if row["kind"] == "0"],
              "object": [row for row in rows if row["kind"] == "1"],
              "both": rows}
    result = {"baseline_rank_mismatches": 0, "role_gate": role_gate,
              "validation_crossfit": crossfit(details),
              "test": {group: {name: metric(group_rows, name)
                               for name in ("q0", "u1", "u1tn1", "selected")}
                       for group, group_rows in groups.items()}}
    summary = next(fields(line) for line in lines
                   if line.startswith("SUMMARY split=test "))
    assert sum(int(row["selected"]) == 2 for row in rows) == int(summary["hits1"])
    assert sum(int(row["selected"]) <= 20 for row in rows) == int(summary["hits10"])
    result["test"]["elapsed_seconds_tern"] = int(summary["elapsed_ns"]) / 1e9
    delta = np.array([2 / int(row["selected"]) - 2 / int(row["u1"]) for row in rows])
    rng = np.random.default_rng(20261125)
    paired = delta.reshape(-1, 2)
    samples = np.array([paired[rng.integers(0, len(paired), len(paired))].mean()
                        for _ in range(2000)])
    result["test"]["gate_minus_untyped"] = {
        "delta_mrr": float(delta.mean()),
        "bootstrap_95_percent": [float(x) for x in np.quantile(samples, [0.025, 0.975])],
        "resamples": 2000, "unit": "statement", "seed": 20261125,
        "caution": "The gate rule was developed after inspecting test behavior."}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for i, (name, label, color) in enumerate((("u1", "untyped", "tab:orange"),
                                               ("selected", "relation gate", "tab:purple"))):
        ax.bar([j + (i - 0.5) * 0.32 for j in range(2)],
               [result["test"][group][name]["mrr"] for group in ("subject", "object")],
               width=0.3, label=label, color=color)
    ax.set_xticks([0, 1], ["Subject", "Object"])
    ax.set_ylabel("Filtered all-entity MRR")
    ax.set_ylim(0, 0.3)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    print(json.dumps({"validation_crossfit": result["validation_crossfit"],
                      "test_delta": result["test"]["gate_minus_untyped"]}, indent=2))


if __name__ == "__main__":
    main()
