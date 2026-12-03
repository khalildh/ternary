"""Summarize integer Tern ranks from the WikiPeople-n diagnostic probe."""

import argparse
import json
import random
import re
from pathlib import Path

import matplotlib.pyplot as plt


def fields(line):
    return dict(re.findall(r"(\w+)=([\w]+)", line))


def score(rows, model):
    ranks = [int(row[f"{model}_rank_x2"]) for row in rows]
    return {"n": len(ranks),
            "hits1": sum(rank == 2 for rank in ranks) / len(ranks),
            "hits10": sum(rank <= 20 for rank in ranks) / len(ranks),
            "mrr_average_tie": sum(2 / rank for rank in ranks) / len(ranks)}


def paired_interval(rows, left="joint", right="head"):
    differences = [2 / int(row[f"{left}_rank_x2"])
                   - 2 / int(row[f"{right}_rank_x2"]) for row in rows]
    rng = random.Random(20261124)
    n = len(differences)
    means = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(2000))
    return {"mean_delta_mrr": sum(differences) / n,
            "paired_bootstrap_95_percent": [means[49], means[1949]],
            "resamples": 2000, "seed": 20261124}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lines = args.log.read_text().splitlines()
    rows = {split: [fields(line) for line in lines
                    if line.startswith(f"QUERY split={split} ")]
            for split in ("valid", "test")}
    summaries = {fields(line)["split"]: fields(line) for line in lines
                 if line.startswith("SUMMARY ")}
    manifest = json.loads(args.manifest.read_text())
    assert set(summaries) == set(rows) == {"valid", "test"}
    results = {"dataset": manifest, "evaluation": {}, "raw_log": args.log.name}
    for split, queries in rows.items():
        assert len(queries) == manifest["counts"][split]
        assert len(queries) == int(summaries[split]["count"])
        assert sum(row["seen"] == "false" for row in queries) == int(summaries[split]["unseen"])
        groups = {"all": queries}
        for arity in sorted({int(row["arity"]) for row in queries}):
            groups[f"arity_{arity}"] = [row for row in queries if int(row["arity"]) == arity]
        results["evaluation"][split] = {
            "unseen_target": int(summaries[split]["unseen"]),
            "mean_candidates_with_any_overlap": int(summaries[split]["candidates_total"]) / len(queries),
            "mean_query_ms_timed_tern": int(summaries[split]["query_ns"]) / len(queries) / 1e6,
            "groups": {group: {**{model: score(group_rows, model)
                                   for model in ("base", "head", "sparse", "joint")},
                               "joint_minus_head": paired_interval(group_rows)}
                       for group, group_rows in groups.items()},
        }
        for model in ("base", "head", "sparse", "joint"):
            s = results["evaluation"][split]["groups"]["all"][model]
            assert round(s["hits1"] * len(queries)) == int(summaries[split][f"{model}_hits1"])
            assert round(s["hits10"] * len(queries)) == int(summaries[split][f"{model}_hits10"])
    results["metric_note"] = ("Rank among target values seen for the same tail role in training. "
                              "Equal scores use average rank; unseen targets rank after the domain. "
                              "This is not the official filtered all-entity protocol.")
    args.output.write_text(json.dumps(results, indent=2) + "\n")

    test = results["evaluation"]["test"]["groups"]
    groups = ["arity_3", "arity_4", "arity_5"]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(groups))
    names = ("base", "head", "sparse", "joint")
    for i, model in enumerate(names):
        ax.bar([v + (i-1.5)*0.19 for v in x],
               [test[group][model]["mrr_average_tie"] for group in groups],
               width=0.18, label=model)
    ax.set_xticks(list(x), [f"{g.split('_')[1]} roles (n={test[g]['base']['n']})" for g in groups])
    ax.set_ylabel("Tail prediction MRR, average ties")
    ax.set_ylim(0, 0.4)
    ax.legend(ncol=4, fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    for split in ("valid", "test"):
        metrics = results["evaluation"][split]["groups"]["all"]
        print(split, " ".join(f"{m}:MRR={metrics[m]['mrr_average_tie']:.3f},H@1={metrics[m]['hits1']:.3f}"
                              for m in names))


if __name__ == "__main__":
    main()
