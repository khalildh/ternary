"""Summarize optimistic, average, and pessimistic ranks in a Tern query log."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        yield from source


def fields(line):
    return {key: int(value) for key, value in re.findall(r"(\w+)=([0-9]+)", line)}


def metrics(rows, raw=False):
    count = len(rows)
    assert count
    prefix = "selected_raw" if raw else "selected"
    control = "f0_raw" if raw else "f0"
    best = prefix + "_best"
    worst = prefix + "_worst"
    return {"queries": count,
            "tied_queries": sum(row[best] < row[worst]
                                for row in rows),
            "optimistic_mrr": sum(1 / row[best] for row in rows) / count,
            "average_rank_mrr": sum(2 / row[prefix] for row in rows) / count,
            "f0_average_rank_mrr": sum(2 / row[control] for row in rows) / count,
            "pessimistic_mrr": sum(1 / row[worst] for row in rows) / count,
            "pessimistic_hits1": sum(row[worst] == 1 for row in rows) / count,
            "pessimistic_hits10": sum(row[worst] <= 10 for row in rows) / count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    rows = [fields(line) for line in lines(args.log) if line.startswith("QUERY ")]
    assert len(rows) == manifest["counts"]["test"]
    for index, row in enumerate(rows):
        assert row["index"] == index
        assert row["selected"] == row["selected_best"] + row["selected_worst"]
        if "selected_raw" in row:
            assert row["selected_raw"] == row["selected_raw_best"] + row["selected_raw_worst"]
    by_arity = defaultdict(list)
    by_kind = defaultdict(list)
    for row in rows:
        by_arity[row["arity"]].append(row)
        by_kind[row["kind"]].append(row)
    statement_count = manifest["statement_counts"]["test"]
    sums = np.zeros(statement_count)
    raw_sums = np.zeros(statement_count)
    raw_delta = np.zeros(statement_count)
    sizes = np.zeros(statement_count, dtype=np.int64)
    statement = -1
    for row in rows:
        if row["kind"] == 0:
            statement += 1
        assert 0 <= statement < statement_count
        sums[statement] += 1 / row["selected_worst"]
        if "selected_raw" in row:
            raw_sums[statement] += 1 / row["selected_raw_worst"]
            raw_delta[statement] += (2 / row["selected_raw"] - 2 / row["f0_raw"])
        sizes[statement] += 1
    assert statement + 1 == statement_count and sizes.sum() == len(rows)
    rng = np.random.default_rng(20261125)
    samples = np.empty(2000)
    raw_samples = np.empty(2000)
    delta_samples = np.empty(2000)
    for index in range(2000):
        drawn = rng.integers(0, statement_count, statement_count)
        samples[index] = sums[drawn].sum() / sizes[drawn].sum()
        raw_samples[index] = raw_sums[drawn].sum() / sizes[drawn].sum()
        delta_samples[index] = raw_delta[drawn].sum() / sizes[drawn].sum()
    dual = all("selected_raw" in row for row in rows)
    result = {"log": args.log.name, "dataset": manifest["dataset"],
              "source_commit": manifest["source_commit"],
              "all": metrics(rows),
              "by_arity": {str(arity): metrics(group)
                           for arity, group in sorted(by_arity.items())},
              "by_kind": {str(kind): metrics(group)
                          for kind, group in sorted(by_kind.items())},
              "pessimistic_mrr_statement_bootstrap_95_percent": [float(value)
                  for value in np.quantile(samples, [0.025, 0.975])],
              "bootstrap_resamples": 2000, "seed": 20261125}
    if dual:
        result["raw"] = {"all": metrics(rows, raw=True),
                         "f0_average_rank_mrr": sum(2 / row["f0_raw"] for row in rows) / len(rows),
                         "by_arity": {str(arity): metrics(group, raw=True)
                                      for arity, group in sorted(by_arity.items())},
                         "by_kind": {str(kind): metrics(group, raw=True)
                                     for kind, group in sorted(by_kind.items())},
                         "pessimistic_mrr_statement_bootstrap_95_percent": [float(value)
                             for value in np.quantile(raw_samples, [0.025, 0.975])],
                         "selected_minus_f0_average_mrr": float(raw_delta.sum()/len(rows)),
                         "selected_minus_f0_statement_bootstrap_95_percent": [float(value)
                             for value in np.quantile(delta_samples, [0.025, 0.975])]}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["all"]))


if __name__ == "__main__":
    main()
