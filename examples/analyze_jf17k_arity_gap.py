"""Locate the remaining JF17K gap by query arity and target position."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


def queries(path):
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rt") as source:
        for line in source:
            if line.startswith("QUERY "):
                row = {key: int(value) for key, value in
                       re.findall(r"(\w+)=([0-9]+)", line)}
                assert row["index"] == len(rows)
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("old_log", type=Path)
    parser.add_argument("new_log", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    old = queries(args.old_log)
    new = queries(args.new_log)
    assert len(old) == len(new) == manifest["counts"]["test"]
    by_group = defaultdict(lambda: [0, 0.0, 0.0])
    for a, b in zip(old, new):
        assert (a["index"], a["kind"], a["role"], a["arity"]) == (
            b["index"], b["kind"], b["role"], b["arity"])
        keys = [(str(b["kind"]), str(b["arity"])),
                ("all", "binary" if b["arity"] == 2 else "arity_ge_3")]
        for key in keys:
            row = by_group[key]
            row[0] += 1
            row[1] += 2 / a["selected"]
            row[2] += 2 / b["selected"]
    result = {"dataset": manifest["dataset"],
              "source_commit": manifest["source_commit"],
              "old_log": str(args.old_log), "new_log": str(args.new_log),
              "groups": {}}
    for (kind, arity), (n, previous, current) in sorted(by_group.items()):
        result["groups"][f"{kind}:{arity}"] = {
            "queries": n, "previous_mrr": previous / n,
            "current_mrr": current / n,
            "delta_mrr": (current - previous) / n,
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
