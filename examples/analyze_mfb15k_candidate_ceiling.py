"""Quantify current-mode oracle and tie-aware raw shortlist ceilings."""

import argparse
import gzip
import json
import re
from pathlib import Path


MODES = ("f0", "f1", "f1tn", "q0", "q1", "q1tn", "p1", "p2", "p4",
         "up1", "up2", "up4", "w1", "w2", "qw1")
SHORTLIST_SIZES = (10, 25, 50, 100, 250, 500, 1000)


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        yield from source


def fields(line):
    return {key: int(value) for key, value in re.findall(r"(\w+)=([0-9]+)", line)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    valid_count = 0
    valid_oracle = 0.0
    test = []
    for line in lines(args.log):
        if line.startswith("DETAIL split=valid "):
            row = fields(line)
            valid_count += 1
            valid_oracle += 2 / min(row[mode] for mode in MODES)
        elif line.startswith("QUERY "):
            test.append(fields(line))
    assert valid_count == manifest["counts"]["valid"]
    assert len(test) == manifest["counts"]["test"]
    n = len(test)
    result = {
        "dataset": manifest["dataset"],
        "source_commit": manifest["source_commit"],
        "validation_queries": valid_count,
        "validation_per_query_mode_oracle_mrr": valid_oracle / valid_count,
        "test_queries": n,
        "test_selected_mrr": sum(2 / row["selected"] for row in test) / n,
        "test_per_query_mode_oracle_mrr": sum(2 / min(row[mode] for mode in MODES)
                                               for row in test) / n,
        "test_per_query_mode_oracle_hits1": sum(
            min(row[mode] for mode in MODES) == 2 for row in test) / n,
        "raw_shortlist": {},
        "caution": "The mode oracle uses the true answer per query and is not deployable. "
                   "Rank bounds are for this fixed model and these exact test queries."
    }
    for size in SHORTLIST_SIZES:
        result["raw_shortlist"][str(size)] = {
            "guaranteed_fraction": sum(row["selected_raw_worst"] <= size
                                       for row in test) / n,
            "average_rank_fraction": sum(row["selected_raw"] <= 2 * size
                                         for row in test) / n,
            "possible_fraction": sum(row["selected_raw_best"] <= size
                                     for row in test) / n,
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
