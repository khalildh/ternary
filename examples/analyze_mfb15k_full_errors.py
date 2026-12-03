"""Break full M-FB15K Tern ranks down by relation and target support."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        yield from source


def fields(line):
    return {key: int(value) for key, value in re.findall(r"(\w+)=([0-9]+)", line)}


def counted(path):
    with path.open() as source:
        expected = int(next(source))
        for index, line in enumerate(source):
            yield line
        assert index + 1 == expected


def group_metrics(group):
    n = len(group)
    return {"queries": n,
            "filtered_mrr": sum(2 / row["selected"] for row in group) / n,
            "filtered_f0_mrr": sum(2 / row["f0"] for row in group) / n,
            "raw_mrr": sum(2 / row["selected_raw"] for row in group) / n,
            "raw_f0_mrr": sum(2 / row["f0_raw"] for row in group) / n,
            "mean_filtered_alternatives": sum(row["alternatives"] for row in group) / n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    relations = sorted({line.split("\t", 1)[0]
                        for split in ("train", "valid", "test")
                        for line in (args.source / f"{split}.txt").read_text().splitlines()})
    arity = {}
    for split in ("train", "valid", "test"):
        for line in (args.source / f"{split}.txt").read_text().splitlines():
            relation = line.split("\t", 1)[0]
            arity[relation] = line.count("\t")
    role_names = sorted(f"{relation}:{position}" for relation in relations
                        for position in range(arity[relation]))
    seen = set()
    for line in counted(args.prepared / "train.facts.txt"):
        role, value = map(int, line.split()[:2])
        seen.add((role, value))
    queries = [fields(line) for line in lines(args.log) if line.startswith("QUERY ")]
    facts = counted(args.prepared / "test.facts.txt")
    filters = counted(args.prepared / "test.filter.txt")
    groups = defaultdict(list)
    support = defaultdict(list)
    role_groups = defaultdict(list)
    for row, fact, excluded in zip(queries, facts, filters, strict=True):
        assert row["index"] == len(support["all"])
        role, value = map(int, fact.split()[:2])
        assert role == row["role"]
        relation, _ = role_names[role].rsplit(":", 1)
        row["alternatives"] = int(excluded.split()[0])
        groups[relation].append(row)
        role_groups[role_names[role]].append(row)
        support["seen" if (role, value) in seen else "unseen"].append(row)
        support["all"].append(row)
    manifest = json.loads((args.prepared / "manifest.json").read_text())
    assert len(queries) == manifest["counts"]["test"]
    result = {"dataset": manifest["dataset"],
              "source_commit": manifest["source_commit"],
              "all": group_metrics(support["all"]),
              "target_role_value_support": {
                  key: group_metrics(support[key]) for key in ("seen", "unseen")
                  if support[key]},
              "by_relation": {name: {"arity": arity[name], **group_metrics(group)}
                              for name, group in sorted(groups.items())},
              "by_role": {name: group_metrics(group)
                          for name, group in sorted(role_groups.items())}}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name, values in sorted(result["by_relation"].items(),
                               key=lambda item: item[1]["queries"], reverse=True)[:10]:
        print(name, values["queries"], round(values["filtered_mrr"], 4),
              round(values["raw_mrr"], 4))
    print("support", result["target_role_value_support"])


if __name__ == "__main__":
    main()
