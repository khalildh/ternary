"""Audit selected-score rank bounds against a prior Tern run."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from summarize_nary_adaptive_paths import PAIR_WALK_MODES, fields, read_log_lines


def queries(path):
    return [fields(line) for line in read_log_lines(path) if line.startswith("QUERY ")]


def metrics(rows):
    return {"queries": len(rows),
            "ties": sum(int(row["selected_worst"]) > int(row["selected_best"])
                        for row in rows),
            "mean_tied_competitors": sum(int(row["selected_worst"]) -
                                         int(row["selected_best"]) for row in rows) / len(rows),
            "optimistic_mrr": sum(1 / int(row["selected_best"]) for row in rows) / len(rows),
            "average_rank_mrr": sum(2 / int(row["selected"]) for row in rows) / len(rows),
            "pessimistic_mrr": sum(1 / int(row["selected_worst"]) for row in rows) / len(rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("reference_log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    current_lines = read_log_lines(args.log)
    prior_lines = read_log_lines(args.reference_log)
    for prefix in ("DETAIL split=valid ", "SELECT ", "ROLE_GATE "):
        assert [line for line in current_lines if line.startswith(prefix)] == [
            line for line in prior_lines if line.startswith(prefix)]
    rows, reference = queries(args.log), queries(args.reference_log)
    assert len(rows) == len(reference)
    statement = -1
    statement_ids = []
    for row, old in zip(rows, reference):
        for key in ("index", "kind", "role", "selected_mode", "selected",
                    *PAIR_WALK_MODES):
            assert row[key] == old[key], (row["index"], key)
        assert int(row["selected_best"]) + int(row["selected_worst"]) == int(row["selected"])
        if row["kind"] == "0":
            statement += 1
        statement_ids.append(statement)
    assert statement >= 0 and min(statement_ids) == 0
    names = {0: "subject", 1: "object", 2: "qualifier"}
    result = {"log": args.log.name, "reference_log": args.reference_log.name,
              "validation_details_and_gates_identical": True,
              "all": metrics(rows),
              "by_kind": {name: metrics([row for row in rows if row["kind"] == str(kind)])
                          for kind, name in names.items()},
              "statement_count": statement + 1}
    sums = np.zeros(statement + 1)
    sizes = np.zeros(statement + 1, dtype=int)
    for row, sid in zip(rows, statement_ids):
        sums[sid] += 1 / int(row["selected_worst"])
        sizes[sid] += 1
    rng = np.random.default_rng(20261125)
    samples = []
    for _ in range(2000):
        sampled = rng.integers(0, statement + 1, statement + 1)
        samples.append(float(sums[sampled].sum() / sizes[sampled].sum()))
    result["pessimistic_mrr_statement_bootstrap_95_percent"] = [
        float(x) for x in np.quantile(samples, [0.025, 0.975])]
    result["bootstrap_resamples"] = 2000
    result["seed"] = 20261125
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for offset, key, title in ((-0.24, "pessimistic_mrr", "Worst tie order"),
                               (0, "average_rank_mrr", "Average rank"),
                               (0.24, "optimistic_mrr", "Best tie order")):
        ax.bar([i + offset for i in range(3)],
               [result["by_kind"][name][key] for name in names.values()],
               width=0.23, label=title)
    ax.set_xticks(range(3), [name.capitalize() for name in names.values()])
    ax.set_ylabel("Filtered all-entity MRR")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
