"""Compare Tern bilinear validation probes with the matched sparse baseline."""

import argparse
import gzip
import json
import re
from pathlib import Path


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        yield from source


def fields(line):
    return {key: int(value) for key, value in re.findall(r"(\w+)=([0-9]+)", line)}


def mrr(ranks):
    return sum(2 / rank for rank in ranks) / len(ranks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prepared", type=Path)
    parser.add_argument("baseline_log", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.prepared / "manifest.json").read_text())
    index_lines = (args.prepared / "valid.probe.indices.txt").read_text().splitlines()
    count = int(index_lines[0])
    indices = [int(index) for index in index_lines[1:]]
    assert len(indices) == count == manifest["validation_probe_queries"]
    lookup = set(indices)
    baseline = {}
    for line in lines(args.baseline_log):
        if line.startswith("DETAIL split=valid "):
            row = fields(line)
            if row["index"] in lookup:
                baseline[row["index"]] = row
    assert len(baseline) == count
    runs = []
    for path in args.runs:
        first = None
        rows = []
        summary = None
        for line in lines(path):
            if line.startswith("TRAIN "):
                assert first is None
                first = fields(line)
            elif line.startswith("PROBE "):
                rows.append(fields(line))
            elif line.startswith("SUMMARY "):
                summary = fields(line)
        assert len(rows) == count and first and summary
        assert summary["queries"] == count
        for position, row in enumerate(rows):
            assert row["index"] == position
            assert row["role"] == baseline[indices[position]]["role"]
        run = {"log": path.name,
               "training": first,
               "validation": {"queries": count,
                              "filtered_mrr": mrr([row["filtered"] for row in rows]),
                              "raw_mrr": mrr([row["raw"] for row in rows])}}
        runs.append(run)
    result = {"source_commit": manifest["source_commit"],
              "negative_seed": manifest["seed"],
              "probe_queries": count,
              "baseline_f0_filtered_mrr": mrr([baseline[index]["f0"] for index in indices]),
              "runs": runs}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"baseline": result["baseline_f0_filtered_mrr"],
                      "runs": [{"seed": run["training"]["seed"],
                                **run["validation"]} for run in runs]}, indent=2))


if __name__ == "__main__":
    main()
