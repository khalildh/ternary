"""Audit the seventeenth cross-relation energy against the prior JF17K run."""

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np


MODES = "f0 f1 f1tn q0 q1 q1tn p1 p2 p4 up1 up2 up4 w1 w2 qw1 mcs".split()


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    result = {"valid": [], "test": []}
    with opener(path, "rt") as source:
        for line in source:
            split = ("valid" if line.startswith("DETAIL split=valid ") else
                     "test" if line.startswith("QUERY ") else None)
            if split is None:
                continue
            row = {key: int(value) for key, value in
                   re.findall(r"(\w+)=([0-9]+)", line)}
            assert row["index"] == len(result[split])
            result[split].append(row)
    return result


def metrics(rows, key):
    ranks = np.array([row[key] for row in rows])
    return {"queries": len(rows), "mrr": float(np.mean(2 / ranks)),
            "hits1": float(np.mean(ranks == 2)),
            "hits10": float(np.mean(ranks <= 20))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("original_log", type=Path)
    parser.add_argument("multicue_log", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    source_test = args.source / "test.txt"
    assert hashlib.sha256(source_test.read_bytes()).hexdigest() == (
        manifest["source_sha256"]["test"])
    old = rows(args.original_log)
    new = rows(args.multicue_log)
    for split in ("valid", "test"):
        assert len(old[split]) == len(new[split]) == manifest["counts"][split]
        for a, b in zip(old[split], new[split]):
            assert (a["index"], a["kind"], a["role"], a["arity"]) == (
                b["index"], b["kind"], b["role"], b["arity"])
            assert all(a[mode] == b[mode] for mode in MODES)
    old_test, new_test = old["test"], new["test"]
    result = {
        "dataset": manifest["dataset"],
        "source_commit": manifest["source_commit"],
        "queries": len(new_test),
        "original_modes_checked": len(MODES),
        "original_mode_rank_mismatches": 0,
        "original": metrics(old_test, "selected"),
        "cross_relation": metrics(new_test, "selected"),
        "cross_relation_mode_test_queries": sum(row["selected_mode"] == 16 for row in new_test),
        "by_kind": {},
    }
    for kind, name in enumerate(("subject", "object", "qualifier")):
        a = [row for row in old_test if row["kind"] == kind]
        b = [row for row in new_test if row["kind"] == kind]
        result["by_kind"][name] = {"original": metrics(a, "selected"),
                                   "cross_relation": metrics(b, "selected")}
    delta = np.array([2 / b["selected"] - 2 / a["selected"]
                      for a, b in zip(old_test, new_test)])
    statement_sums = []
    statement_sizes = []
    offset = 0
    for line in source_test.read_text().splitlines():
        arity = len(line.split()) - 1
        statement_sums.append(float(delta[offset:offset + arity].sum()))
        statement_sizes.append(arity)
        offset += arity
    assert offset == len(delta) and len(statement_sums) == (
        manifest["statement_counts"]["test"])
    sums = np.array(statement_sums)
    sizes = np.array(statement_sizes)
    rng = np.random.default_rng(20261125)
    samples = []
    for _ in range(2000):
        indices = rng.integers(0, len(sums), len(sums))
        samples.append(float(sums[indices].sum() / sizes[indices].sum()))
    result["paired_change"] = {
        "mrr": float(delta.mean()),
        "statement_bootstrap_95_percent": [float(x) for x in
                                           np.quantile(samples, [0.025, 0.975])],
        "resamples": 2000, "seed": 20261125,
    }
    result["caution"] = (
        "The test set has been examined in earlier experiments; this is an "
        "exploratory comparison, not an independent benchmark win.")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
