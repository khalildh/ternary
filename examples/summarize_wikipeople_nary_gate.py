"""Summarize the Tern contrastive and validation-gated WikiPeople probe."""

import argparse
import json
import random
import re
from pathlib import Path

import matplotlib.pyplot as plt


def fields(line):
    return dict(re.findall(r"(\w+)=([\w]+)", line))


def metrics(rows, key):
    ranks = [int(row[key]) for row in rows]
    return {"count": len(rows), "mrr": sum(2 / r for r in ranks) / len(ranks),
            "hits1": sum(r == 2 for r in ranks) / len(ranks),
            "hits10": sum(r <= 20 for r in ranks) / len(ranks)}


def interval(rows):
    differences = [2 / int(row["rank_x2"]) - 2 / int(row["head_rank_x2"])
                   for row in rows]
    rng = random.Random(20261125)
    n = len(differences)
    samples = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n
                     for _ in range(2000))
    return {"delta_mrr": sum(differences) / n,
            "paired_bootstrap_95_percent": [samples[49], samples[1949]],
            "resamples": 2000, "seed": 20261125}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("baseline_log", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    lines = args.log.read_text().splitlines()
    rows = {split: [fields(line) for line in lines
                    if line.startswith(f"QUERY split={split} ")]
            for split in ("valid", "test")}
    baseline = {(row["split"], row["index"]): row for row in
                (fields(line) for line in args.baseline_log.read_text().splitlines()
                 if line.startswith("QUERY "))}
    epochs = [line for line in lines if line.startswith("EPOCH ")]
    chosen = next(line for line in lines if line.startswith("CHOSEN "))
    gates = [fields(line) for line in lines if line.startswith("GATE ")]
    assert len(gates) == 2 and len(epochs) == 5
    assert [int(gate["mode"]) for gate in gates] == [0, 1]
    summaries = {fields(line)["split"]: fields(line) for line in lines
                 if line.startswith("SUMMARY ")}
    result = {"raw_log": args.log.name, "baseline_log": args.baseline_log.name,
              "training_epochs": epochs, "chosen": chosen,
              "gate_modes": {"3_roles": "head", "4_or_more_roles": "joint"},
              "evaluation": {}}
    for split, qrows in rows.items():
        assert len(qrows) == int(summaries[split]["count"])
        for row in qrows:
            old = baseline[(split, row["index"])]
            assert row["head_rank_x2"] == old["head_rank_x2"]
            assert row["joint_rank_x2"] == old["joint_rank_x2"]
            assert row["any_rank_x2"] == old["sparse_rank_x2"]
            assert int(row["mode"]) == (0 if int(row["arity"]) == 3 else 1)
            assert row["rank_x2"] == row[("head" if row["mode"] == "0" else "joint")+"_rank_x2"]
        groups = {"all": qrows}
        for arity in sorted({int(row["arity"]) for row in qrows}):
            groups[f"arity_{arity}"] = [row for row in qrows if int(row["arity"]) == arity]
        result["evaluation"][split] = {
            "mean_query_ms_tern": int(summaries[split]["query_ns"]) / len(qrows) / 1e6,
            "groups": {group: {"head": metrics(group_rows, "head_rank_x2"),
                               "joint": metrics(group_rows, "joint_rank_x2"),
                               "contrastive": metrics(group_rows, "contrastive_rank_x2"),
                               "gate": metrics(group_rows, "rank_x2"),
                               "gate_minus_head": interval(group_rows)}
                       for group, group_rows in groups.items()},
        }
        whole = result["evaluation"][split]["groups"]["all"]["gate"]
        assert round(whole["hits1"]*len(qrows)) == int(summaries[split]["hits1"])
        assert round(whole["hits10"]*len(qrows)) == int(summaries[split]["hits10"])
    result["metric_note"] = ("Average-tie MRR over target values seen for the same role "
                              "in training. Validation selects the gate. This is not "
                              "the official filtered all-entity ranking protocol.")
    args.output.write_text(json.dumps(result, indent=2) + "\n")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.6))
    test = result["evaluation"]["test"]["groups"]
    names = ("head", "joint", "contrastive", "gate")
    colors = ("tab:blue", "tab:orange", "tab:gray", "tab:green")
    ax.bar(names, [test["all"][name]["mrr"] for name in names], color=colors)
    ax.set_ylabel("Test tail MRR")
    ax.set_ylim(0, 0.3)
    ax.grid(axis="y", alpha=0.2)
    for model, color in (("head", "tab:blue"), ("gate", "tab:green")):
        bx.plot((3, 4, 5),
                [test[f"arity_{a}"][model]["mrr"] for a in (3, 4, 5)],
                marker="o", label=model, color=color)
    bx.set_xticks((3, 4, 5))
    bx.set_xlabel("Fact arity")
    bx.set_ylabel("Test tail MRR")
    bx.set_ylim(0, 0.35)
    bx.grid(alpha=0.2)
    bx.legend()
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    print("test", {name: round(test["all"][name]["mrr"], 6) for name in names})
    print("gate minus head", test["all"]["gate_minus_head"])


if __name__ == "__main__":
    main()
