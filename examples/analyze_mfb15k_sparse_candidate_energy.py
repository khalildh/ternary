"""Summarize Tern sparse-candidate-energy logs without changing their ranks."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        yield from source


def fields(line):
    return {key: value for key, value in
            (part.split("=", 1) for part in line.split()[1:])}


def summarize(path):
    by_role = defaultdict(lambda: defaultdict(int))
    calibration = {}
    weights = {}
    totals = {}
    for line in lines(path):
        if line.startswith("QUERY "):
            row = fields(line)
            role = int(row["role"])
            by_role[role]["queries"] += 1
            for name in ("base", "learned", "selected"):
                rank2 = int(row[name])
                by_role[role][name + "_rr_sum"] += 2 / rank2
                by_role[role][name + "_hits1"] += rank2 == 2
        elif line.startswith("CAL role="):
            row = fields(line)
            calibration[int(row["role"])] = {
                "queries": int(row["queries"]),
                "base_mrr": int(row["base_sum"]) / (1_000_000 * int(row["queries"])),
                "learned_mrr": int(row["learned_sum"]) / (1_000_000 * int(row["queries"])),
                "selected": row["select_learned"] == "true",
            }
        elif line.startswith("WEIGHT "):
            prefix, value = line.split(" value=", 1)
            role = int(fields(prefix)["role"])
            weights[role] = json.loads(value)
        elif line.startswith("SUMMARY "):
            totals = fields(line)
    assert totals
    n = int(totals["queries"])
    assert sum(group["queries"] for group in by_role.values()) == n
    result = {"log": str(path), "queries": n, "calibration": calibration,
              "weights": weights, "by_role": {}, "total": {}}
    for role, group in sorted(by_role.items()):
        result["by_role"][role] = {
            "queries": group["queries"],
            **{name + "_mrr": group[name + "_rr_sum"] / group["queries"]
               for name in ("base", "learned", "selected")},
            **{name + "_hits1": group[name + "_hits1"]
               for name in ("base", "learned", "selected")}}
    for name in ("base", "learned", "selected"):
        result["total"][name + "_mrr"] = int(totals[name + "_sum"]) / (1_000_000 * n)
        result["total"][name + "_hits1"] = int(totals[name + "_hits1"])
        assert sum(group[name + "_hits1"] for group in by_role.values()) == result["total"][name + "_hits1"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    data = [summarize(path) for path in args.logs]
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    for run in data:
        print(run["log"], run["total"])


if __name__ == "__main__":
    main()
