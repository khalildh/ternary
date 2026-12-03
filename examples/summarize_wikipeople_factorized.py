"""Summarize Tern WikiPeople-n factorized memory and filtered tail ranks."""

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
    return {"count": len(rows), "mrr": sum(2 / rank for rank in ranks) / len(rows),
            "hits1": sum(rank == 2 for rank in ranks) / len(rows),
            "hits10": sum(rank <= 20 for rank in ranks) / len(rows)}


def paired_interval(rows, left, right):
    diff = [2/int(row[left])-2/int(row[right]) for row in rows]
    rng = random.Random(20261125)
    n = len(diff)
    means = sorted(sum(diff[rng.randrange(n)] for _ in range(n))/n for _ in range(2000))
    return {"delta_mrr": sum(diff)/n, "bootstrap_95_percent": [means[49], means[1949]],
            "resamples": 2000, "seed": 20261125}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lines = args.log.read_text().splitlines()
    build = next(fields(line) for line in lines if line.startswith("BUILD "))
    rows = {split: [fields(line) for line in lines
                    if line.startswith(f"QUERY split={split} ")]
            for split in ("valid", "test")}
    summaries = {fields(line)["split"]: fields(line) for line in lines
                 if line.startswith("SUMMARY ")}
    manifest = json.loads(args.manifest.read_text())
    assert manifest["entity_candidates"] > 0
    names = ("head", "factor", "qualifier", "global_head", "global_factor",
             "global_qualifier")
    result = {"source": manifest, "build": build, "evaluation": {},
              "raw_log": args.log.name}
    for split, qrows in rows.items():
        assert len(qrows) == manifest["counts"][split] == int(summaries[split]["count"])
        groups = {"all": qrows}
        for arity in sorted({int(row["arity"]) for row in qrows}):
            groups[f"arity_{arity}"] = [row for row in qrows if int(row["arity"]) == arity]
        result["evaluation"][split] = {
            "mean_query_ms_tern": int(summaries[split]["query_ns"])/len(qrows)/1e6,
            "groups": {group: {**{name: metrics(group_rows, name+"_rank_x2")
                                   for name in names},
                               "global_factor_minus_head": paired_interval(
                                   group_rows, "global_factor_rank_x2", "global_head_rank_x2")}
                       for group, group_rows in groups.items()},
        }
        all_metrics = result["evaluation"][split]["groups"]["all"]
        for name in names:
            assert round(all_metrics[name]["hits1"]*len(qrows)) == int(summaries[split][name+"_h1"])
            assert round(all_metrics[name]["hits10"]*len(qrows)) == int(summaries[split][name+"_h10"])
    result["protocol"] = ("Tail prediction on the adapted source facts of arity >=3. "
                          "Global ranks use all source entity candidates, filter other "
                          "known true tails for the exact cue, and average exact score ties. "
                          "This is not the published all-role mixed-arity score.")
    args.output.write_text(json.dumps(result, indent=2)+"\n")

    test = result["evaluation"]["test"]["groups"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.7))
    labels = ("head", "factorized", "qualifier only")
    keys = ("global_head", "global_factor", "global_qualifier")
    ax.bar(labels, [test["all"][key]["mrr"] for key in keys],
           color=("tab:blue", "tab:green", "tab:gray"))
    ax.set_ylabel("Filtered all-entity tail MRR")
    ax.set_ylim(0, 0.36)
    ax.grid(axis="y", alpha=0.2)
    for key, label, color in (("global_head", "head", "tab:blue"),
                              ("global_factor", "factorized", "tab:green")):
        bx.plot((3, 4, 5), [test[f"arity_{n}"][key]["mrr"] for n in (3, 4, 5)],
                marker="o", label=label, color=color)
    bx.set_xlabel("Fact arity")
    bx.set_ylabel("Filtered all-entity tail MRR")
    bx.set_xticks((3, 4, 5))
    bx.set_ylim(0, 0.42)
    bx.grid(alpha=0.2)
    bx.legend()
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    print("test", {name: round(test["all"][name]["mrr"], 6) for name in names})
    print("factorized minus head", test["all"]["global_factor_minus_head"])


if __name__ == "__main__":
    main()
