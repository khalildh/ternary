"""Summarize Tern WD50K_100 masked subject, object, and qualifier ranks."""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def fields(line):
    return dict(re.findall(r"(\w+)=([\w]+)", line))


def metrics(rows, key):
    rank = [int(row[key]) for row in rows]
    return {"count": len(rank), "mrr": sum(2/r for r in rank)/len(rank),
            "hits1": sum(r == 2 for r in rank)/len(rank),
            "hits10": sum(r <= 20 for r in rank)/len(rank)}


def paired_interval(rows, left, right):
    delta = np.asarray([2/int(row[left])-2/int(row[right]) for row in rows])
    rng = np.random.default_rng(20261125)
    n = len(delta)
    samples = np.sort(np.concatenate([
        delta[rng.integers(0, n, size=(100, n))].mean(axis=1)
        for _ in range(20)]))
    return {"delta_mrr": float(delta.mean()),
            "bootstrap_95_percent": [float(samples[49]), float(samples[1949])],
            "resamples": 2000, "seed": 20261125}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.data/"manifest.json").read_text())
    assert manifest["target"] == "all entity roles"
    lines = args.log.read_text().splitlines()
    rows = {split: [fields(line) for line in lines
                    if line.startswith(f"QUERY split={split} ")]
            for split in ("valid", "test")}
    summaries = {fields(line)["split"]: fields(line) for line in lines
                 if line.startswith("SUMMARY ")}
    selections = [fields(line) for line in lines if line.startswith("GATE_SELECT ")]
    gate_rows = {int(row["index"]): row for row in
                 (fields(line) for line in lines if line.startswith("GATE_QUERY "))}
    gate_summary = next((fields(line) for line in lines
                         if line.startswith("GATE_SUMMARY ")), None)
    names = ("global_head", "global_factor", "global_qualifier")
    result = {"dataset": manifest, "raw_log": args.log.name, "evaluation": {}}
    if selections:
        assert [int(row["kind"]) for row in selections] == [0, 1, 2]
        assert all(0 <= int(row["mode"]) < 3 for row in selections)
        result["validation_gate"] = selections
    for split, qrows in rows.items():
        kinds = (args.data/f"{split}.kind.txt").read_text().splitlines()
        assert int(kinds[0]) == len(qrows) == manifest["counts"][split]
        assert len(kinds) == len(qrows)+1
        assert len(qrows) == int(summaries[split]["count"])
        groups = {"all": qrows}
        if split == "test" and gate_rows:
            assert len(gate_rows) == len(qrows)
            for index, row in enumerate(qrows):
                gate = gate_rows[index]
                mode = names[int(gate["mode"])]
                assert gate["rank_x2"] == row[mode+"_rank_x2"]
                row["gate_rank_x2"] = gate["rank_x2"]
        for kind in ("h", "t", "q"):
            groups[kind] = [row for row, label in zip(qrows, kinds[1:]) if label == kind]
            assert groups[kind]
        evaluations = {group: {**{name: metrics(group_rows, name+"_rank_x2")
                                 for name in names},
                             "factor_minus_head": paired_interval(
                                 group_rows, "global_factor_rank_x2", "global_head_rank_x2"),
                             "factor_minus_qualifier": paired_interval(
                                 group_rows, "global_factor_rank_x2", "global_qualifier_rank_x2")}
                       for group, group_rows in groups.items()}
        if split == "test" and gate_rows:
            for group, group_rows in groups.items():
                evaluations[group]["gate"] = metrics(group_rows, "gate_rank_x2")
                evaluations[group]["gate_minus_qualifier"] = paired_interval(
                    group_rows, "gate_rank_x2", "global_qualifier_rank_x2")
            assert round(evaluations["all"]["gate"]["hits1"]*len(qrows)) == int(gate_summary["hits1"])
            assert round(evaluations["all"]["gate"]["hits10"]*len(qrows)) == int(gate_summary["hits10"])
        result["evaluation"][split] = {
            "mean_query_ms_tern": int(summaries[split]["query_ns"])/len(qrows)/1e6,
            "groups": evaluations,
        }
        for name in names:
            m = result["evaluation"][split]["groups"]["all"][name]
            assert round(m["hits1"]*len(qrows)) == int(summaries[split][name+"_h1"])
            assert round(m["hits10"]*len(qrows)) == int(summaries[split][name+"_h10"])
    result["protocol"] = ("One masked entity per subject, object, and qualifier "
                          "position of WD50K_100 statements. All source entities are "
                          "candidates; other known true values for the exact cue are "
                          "filtered; exact ties receive average rank.")
    args.output.write_text(json.dumps(result, indent=2)+"\n")

    test = result["evaluation"]["test"]["groups"]
    fig, ax = plt.subplots(figsize=(7, 4))
    groups = ("h", "t", "q")
    labels = ("subject", "object", "qualifier")
    models = (("global_head", "head", "tab:blue"),
              ("global_factor", "factorized", "tab:green"),
              ("global_qualifier", "qualifiers only", "tab:orange"),
              ("gate", "validation gate", "tab:purple"))
    for i, (model, label, color) in enumerate(models):
        ax.bar([j+(i-1.5)*0.2 for j in range(3)],
               [test[group][model]["mrr"] for group in groups],
               width=0.19, label=label, color=color)
    ax.set_xticks(list(range(3)), [f"{label}\n(n={test[group]['global_head']['count']})"
                                      for label, group in zip(labels, groups)])
    ax.set_ylabel("Filtered all-entity MRR")
    ax.set_ylim(0, 0.43)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    for group in ("all", *groups):
        print(group, {model: round(test[group][model]["mrr"], 4)
                      for model in (*names, "gate")})


if __name__ == "__main__":
    main()
