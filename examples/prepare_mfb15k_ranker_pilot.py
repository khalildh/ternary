"""Make a statement-grouped validation fit/holdout split for one M-FB15K relation."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def read_counted(path):
    with path.open() as source:
        count = int(next(source))
        rows = [[int(value) for value in line.split()] for line in source]
    assert len(rows) == count
    return rows


def write_counted(path, rows):
    path.write_text(f"{len(rows)}\n" +
                    "\n".join(" ".join(map(str, row)) for row in rows) + "\n")


def key(row):
    return row[0], tuple(row[3:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--relation", default="music*artist")
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--fit-percent", type=int, default=80)
    parser.add_argument("--train-queries", type=int, default=3000)
    args = parser.parse_args()
    assert 0 < args.fit_percent < 100
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.prepared / "manifest.json").read_text())
    assert manifest["dataset"] == "M-FB15K"
    valid_source = args.source / "valid.txt"
    assert hashlib.sha256(valid_source.read_bytes()).hexdigest() == (
        manifest["source_sha256"]["valid"])
    statements = [line.split("\t") for line in valid_source.read_text().splitlines()]
    valid = read_counted(args.prepared / "valid.facts.txt")
    assert len(statements) == manifest["statement_counts"]["valid"]
    chosen = [index for index, row in enumerate(statements) if row[0] == args.relation]
    assert chosen
    rng = random.Random(args.seed)
    shuffled = chosen.copy()
    rng.shuffle(shuffled)
    fit_n = len(chosen) * args.fit_percent // 100
    fit_statements = set(shuffled[:fit_n])
    fit = []
    holdout = []
    fit_indices = []
    holdout_indices = []
    offset = 0
    for statement_index, row in enumerate(statements):
        arity = len(row) - 1
        for index in range(offset, offset + arity):
            if row[0] == args.relation:
                if statement_index in fit_statements:
                    fit.append(valid[index]); fit_indices.append(index)
                else:
                    holdout.append(valid[index]); holdout_indices.append(index)
        offset += arity
    assert offset == len(valid)
    assert len(fit) + len(holdout) == len(chosen) * (len(statements[chosen[0]]) - 1)
    assert 0 < args.train_queries < len(fit)
    known_fit = defaultdict(set)
    for row in read_counted(args.prepared / "train.facts.txt"):
        known_fit[key(row)].add(row[1])
    known_train = defaultdict(set, {k: values.copy() for k, values in known_fit.items()})
    for row in fit[:args.train_queries]:
        known_train[key(row)].add(row[1])
    for row in fit:
        known_fit[key(row)].add(row[1])
    known_eval = defaultdict(set, {k: values.copy() for k, values in known_fit.items()})
    for row in holdout:
        known_eval[key(row)].add(row[1])
    for name, rows, indices, known in (
        ("fit", fit, fit_indices, known_fit),
        ("holdout", holdout, holdout_indices, known_eval),
    ):
        write_counted(args.output / f"{name}.facts.txt", rows)
        write_counted(args.output / f"{name}.filter.txt", [
            [len(other), *other] for row in rows
            for other in [sorted(known[key(row)] - {row[1]})]])
        write_counted(args.output / f"{name}.indices.txt", [[index] for index in indices])
    write_counted(args.output / "fit.train.filter.txt", [
        [len(other), *other] for row in fit[:args.train_queries]
        for other in [sorted(known_train[key(row)] - {row[1]})]])
    result = {"source_commit": manifest["source_commit"],
              "source_valid_sha256": manifest["source_sha256"]["valid"],
              "relation": args.relation, "seed": args.seed,
              "fit_percent": args.fit_percent,
              "relation_validation_statements": len(chosen),
              "fit_statements": fit_n,
              "holdout_statements": len(chosen) - fit_n,
              "fit_queries": len(fit), "holdout_queries": len(holdout),
              "train_queries": args.train_queries,
              "train_filter": "source training plus first train_queries fit masks only",
              "fit_filter": "source training plus all fit validation facts",
              "holdout_filter": "training plus all validation facts; test facts excluded"}
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
