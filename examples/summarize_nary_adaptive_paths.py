"""Audit Tern validation selection and summarize n-ary path energies."""

import argparse
import gzip
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BASE_MODES = ("f0", "f1", "f1tn", "q0", "q1", "q1tn")
PAIR_MODES = BASE_MODES + ("p1", "p2", "p4", "up1", "up2", "up4")
WALK_MODES = BASE_MODES + ("w1", "w2", "qw1")
PAIR_WALK_MODES = PAIR_MODES + ("w1", "w2", "qw1")
TRIPLE_MODES = PAIR_MODES + ("t1", "t2", "t4", "pt1", "pt2", "pt4",
                            "upt1", "upt2", "upt4")
KINDS = ("subject", "object", "qualifier")


def read_log_lines(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as source:
            return source.read().splitlines()
    return path.read_text().splitlines()


def fields(line):
    return dict(re.findall(r"(\w+)=([\w]+)", line))


def rounded_quotient(a, b):
    q, r = divmod(a, b)
    return q + (2 * r > b)


def metrics(rows, key):
    ranks = np.array([int(row[key]) for row in rows])
    return {"count": len(ranks), "mrr": float(np.mean(2 / ranks)),
            "hits1": float(np.mean(ranks == 2)),
            "hits10": float(np.mean(ranks <= 20))}


def selections(rows, modes):
    by_kind = defaultdict(lambda: [0] * len(modes))
    by_role = defaultdict(lambda: [0] * len(modes))
    role_n = Counter()
    for row in rows:
        kind, role = int(row["kind"]), int(row["role"])
        role_n[role] += 1
        for mode, name in enumerate(modes):
            rr = rounded_quotient(2_000_000, int(row[name]))
            by_kind[kind][mode] += rr
            by_role[role][mode] += rr
    global_gate = {kind: max(range(len(modes)), key=lambda mode: by_kind[kind][mode])
                   for kind in range(3)}
    role_gate = {role: max(range(len(modes)), key=lambda mode: sums[mode])
                 for role, sums in by_role.items() if role_n[role] >= 10}
    return global_gate, role_gate


def crossfit(rows, statement_count, modes):
    statement = -1
    for row in rows:
        if row["kind"] == "0":
            statement += 1
        row["statement"] = statement
    assert statement + 1 == statement_count
    order = list(range(statement_count))
    random.Random(20261125).shuffle(order)
    fold = {item: index % 5 for index, item in enumerate(order)}
    ranks = []
    for held in range(5):
        train = [row for row in rows if fold[row["statement"]] != held]
        global_gate, role_gate = selections(train, modes)
        for row in rows:
            if fold[row["statement"]] == held:
                kind, role = int(row["kind"]), int(row["role"])
                ranks.append((int(row["f0"]),
                              int(row[modes[global_gate[kind]]]),
                              int(row[modes[role_gate.get(role, global_gate[kind])]])))
    assert len(ranks) == len(rows)
    return {"queries": len(rows), "statement_folds": 5, "seed": 20261125,
            "minimum_validation_queries_per_role": 10,
            "factor_mrr": sum(2 / a for a, _, _ in ranks) / len(ranks),
            "global_gate_mrr": sum(2 / b for _, b, _ in ranks) / len(ranks),
            "role_gate_mrr": sum(2 / c for _, _, c in ranks) / len(ranks)}


def paired_statement_bootstrap(rows, statement_count, left, right):
    sums = np.zeros(statement_count)
    sizes = np.zeros(statement_count, dtype=int)
    statement = -1
    for row in rows:
        if row["kind"] == "0":
            statement += 1
        sums[statement] += 2 / int(row[left]) - 2 / int(row[right])
        sizes[statement] += 1
    assert statement + 1 == statement_count and sizes.sum() == len(rows)
    rng = np.random.default_rng(20261125)
    samples = []
    for _ in range(2000):
        indices = rng.integers(0, statement_count, statement_count)
        samples.append(float(sums[indices].sum() / sizes[indices].sum()))
    return {"delta_mrr": float(sums.sum() / sizes.sum()),
            "bootstrap_95_percent": [float(x) for x in np.quantile(samples, [0.025, 0.975])],
            "resamples": 2000, "unit": "statement", "seed": 20261125}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pair", action="store_true", help="include six two-cue energies")
    parser.add_argument("--triple", action="store_true", help="include three-cue energies")
    parser.add_argument("--walk", action="store_true", help="include three relation-walk energies")
    parser.add_argument("--pair-walk", action="store_true",
                        help="select among two-cue and relation-walk energies")
    parser.add_argument("--baseline-log", type=Path,
                        help="matched prior-model Tern log for factor comparison")
    parser.add_argument("--alternate-log", type=Path,
                        help="compare selected ranks with another run on identical queries")
    args = parser.parse_args()
    assert sum((args.pair, args.triple, args.walk, args.pair_walk)) <= 1
    modes = (PAIR_WALK_MODES if args.pair_walk else
             TRIPLE_MODES if args.triple else
             PAIR_MODES if args.pair else
             WALK_MODES if args.walk else BASE_MODES)
    manifest = json.loads((args.data / "manifest.json").read_text())
    lines = read_log_lines(args.log)
    valid = [fields(line) for line in lines if line.startswith("DETAIL split=valid ")]
    test = [fields(line) for line in lines if line.startswith("QUERY ")]
    assert len(valid) == manifest["counts"]["valid"]
    assert len(test) == manifest["counts"]["test"]
    global_gate, role_gate = selections(valid, modes)
    logged_gate = {int(row["kind"]): int(row["mode"]) for row in
                   (fields(line) for line in lines if line.startswith("SELECT "))}
    assert logged_gate == global_gate
    logged_roles = next(fields(line) for line in lines if line.startswith("ROLE_GATE "))
    assert int(logged_roles["selected"]) == len(role_gate)
    for row in test:
        kind, role = int(row["kind"]), int(row["role"])
        mode = role_gate.get(role, global_gate[kind])
        assert int(row["selected_mode"]) == mode
        assert row["selected"] == row[modes[mode]]
        row["global"] = row[modes[global_gate[kind]]]
    logged_summary = next(fields(line) for line in lines
                          if line.startswith("SUMMARY split=test "))
    assert sum(int(row["selected"]) == 2 for row in test) == int(logged_summary["hits1"])
    assert sum(int(row["selected"]) <= 20 for row in test) == int(logged_summary["hits10"])
    groups = {name: [row for row in test if row["kind"] == str(kind)]
              for kind, name in enumerate(KINDS)}
    groups["all"] = test
    result = {"dataset": manifest, "raw_log": args.log.name,
              "validation_global_modes": {KINDS[kind]: modes[mode]
                                          for kind, mode in global_gate.items()},
              "validation_role_gate_count": len(role_gate),
              "validation_crossfit": crossfit(valid, manifest["statement_counts"]["valid"],
                                               modes),
              "test": {group: {name: metrics(rows, name)
                               for name in (*modes, "global", "selected")}
                       for group, rows in groups.items()},
              "test_paired": {
                  "selected_minus_fixed_factor": paired_statement_bootstrap(
                      test, manifest["statement_counts"]["test"], "selected", "f0"),
                  "selected_minus_global_gate": paired_statement_bootstrap(
                      test, manifest["statement_counts"]["test"], "selected", "global")},
              "test_elapsed_seconds_tern": int(logged_summary["elapsed_ns"]) / 1e9,
              "caution": "Read the dataset report for test-set development history and protocol limits."}
    if args.pair or args.triple or args.walk or args.pair_walk:
        result["validation_crossfit_six_mode_control"] = crossfit(
            valid, manifest["statement_counts"]["valid"], BASE_MODES)
        six_global, six_role = selections(valid, BASE_MODES)
        for row in test:
            kind, role = int(row["kind"]), int(row["role"])
            row["six_mode_selected"] = row[BASE_MODES[six_role.get(role, six_global[kind])]]
        result["six_mode_control_from_same_ranks"] = metrics(test, "six_mode_selected")
        result["test_paired"]["selected_minus_six_mode_control_from_same_ranks"] = (
            paired_statement_bootstrap(test, manifest["statement_counts"]["test"],
                                       "selected", "six_mode_selected"))
    if args.triple or args.pair_walk:
        result["validation_crossfit_twelve_mode_control"] = crossfit(
            valid, manifest["statement_counts"]["valid"], PAIR_MODES)
    if args.baseline_log:
        assert args.pair or args.triple or args.walk or args.pair_walk, "a matched baseline needs added factors"
        comparison_modes = PAIR_MODES if args.triple or args.pair_walk else BASE_MODES
        label = "twelve" if args.triple or args.pair_walk else "six"
        baseline = [fields(line) for line in read_log_lines(args.baseline_log)
                    if line.startswith("QUERY ")]
        assert len(baseline) == len(test)
        for row, control in zip(test, baseline):
            assert row["index"] == control["index"]
            for name in comparison_modes:
                assert row[name] == control[name], (row["index"], name)
            row["baseline_selected"] = control["selected"]
        result[f"matched_{label}_mode_baseline"] = metrics(test, "baseline_selected")
        result["test_paired"][f"selected_minus_{label}_mode_baseline"] = (
            paired_statement_bootstrap(test, manifest["statement_counts"]["test"],
                                       "selected", "baseline_selected"))
    if args.alternate_log:
        alternate = [fields(line) for line in read_log_lines(args.alternate_log)
                     if line.startswith("QUERY ")]
        assert len(alternate) == len(test)
        for row, control in zip(test, alternate):
            assert (row["index"], row["kind"], row["role"]) == (
                control["index"], control["kind"], control["role"])
            row["alternate_selected"] = control["selected"]
        result["alternate_log"] = args.alternate_log.name
        result["alternate_selected"] = metrics(test, "alternate_selected")
        result["test_paired"]["selected_minus_alternate"] = (
            paired_statement_bootstrap(test, manifest["statement_counts"]["test"],
                                       "selected", "alternate_selected"))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(7, 3.9))
    for i, (name, label, color) in enumerate((("f0", "fixed factor", "tab:green"),
                                               ("global", "global validation", "tab:orange"),
                                               ("selected", "role validation", "tab:purple"))):
        ax.bar([j + (i - 1) * 0.25 for j in range(3)],
               [result["test"][group][name]["mrr"] for group in KINDS],
               width=0.23, label=label, color=color)
    ax.set_xticks([0, 1, 2], [name.capitalize() for name in KINDS])
    ax.set_ylabel("Filtered all-entity MRR")
    max_mrr = max(result["test"][group][name]["mrr"]
                  for group in KINDS for name in ("f0", "global", "selected"))
    ax.set_ylim(0, min(1, max_mrr * 1.12))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    print(json.dumps({"dataset": manifest["dataset"],
                      "crossfit": result["validation_crossfit"],
                      "test": {group: {mode: round(result["test"][group][mode]["mrr"], 4)
                                       for mode in ("f0", "global", "selected")}
                               for group in (*KINDS, "all")}}, indent=2))


if __name__ == "__main__":
    main()
