"""Measure the unattainable per-query oracle of the existing 15 Tern energies."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


MODES = "f0 f1 f1tn q0 q1 q1tn p1 p2 p4 up1 up2 up4 w1 w2 qw1".split()


def read_lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        yield from source


def fields(line):
    return {key: int(value) for key, value in re.findall(r"(\w+)=([0-9]+)", line)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    splits = defaultdict(lambda: defaultdict(float))
    for line in read_lines(args.log):
        if line.startswith("DETAIL split=valid "):
            split = "valid"
        elif line.startswith("QUERY "):
            split = "test"
        else:
            continue
        row = fields(line)
        best = min(row[name] for name in args.modes)
        splits[split]["queries"] += 1
        splits[split]["oracle_rr"] += 2 / best
        splits[split]["oracle_hits1"] += best == 2
        if split == "test":
            splits[split]["selected_rr"] += 2 / row["selected"]
            splits[split]["selected_hits1"] += row["selected"] == 2
    result = {
        "dataset": manifest["dataset"],
        "source_commit": manifest["source_commit"],
        "source_log": str(args.log),
        "modes": args.modes,
        "caution": "Uses the true target to select a mode per query; not a deployable model.",
    }
    for split in ("valid", "test"):
        counts = splits[split]
        n = int(counts["queries"])
        assert n == manifest["counts"][split]
        entry = {"queries": n, "oracle_mrr": counts["oracle_rr"] / n,
                 "oracle_hits1": counts["oracle_hits1"] / n}
        if split == "test":
            entry["selected_mrr"] = counts["selected_rr"] / n
            entry["selected_hits1"] = counts["selected_hits1"] / n
        result[split] = entry
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
