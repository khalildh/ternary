"""Compare integer shared-state pilot ranks with the same JF17K sparse queries."""

import argparse
import gzip
import json
import re
from pathlib import Path


def rows(path, prefix):
    opener = gzip.open if path.suffix == ".gz" else open
    result = {}
    with opener(path, "rt") as source:
        for line in source:
            if line.startswith(prefix):
                row = {key: int(value) for key, value in
                       re.findall(r"(\w+)=([0-9]+)", line)}
                result[row["index"]] = row
    return result


def metrics(ranks):
    return {"queries": len(ranks),
            "mrr": sum(2 / rank for rank in ranks) / len(ranks),
            "hits1": sum(rank == 2 for rank in ranks) / len(ranks)}


def role_targets(data, indices):
    seen = set()
    with (data / "train.facts.txt").open() as facts, (data / "train.kind.txt").open() as kinds:
        n = int(facts.readline())
        assert n == int(kinds.readline())
        for _ in range(n):
            parts = list(map(int, facts.readline().split()))
            if kinds.readline().strip() in ("h", "t"):
                seen.add((parts[0], parts[1]))
    targets = {}
    with (data / "valid.facts.txt").open() as facts:
        n = int(facts.readline())
        for i in range(n):
            parts = list(map(int, facts.readline().split()))
            if i in indices:
                targets[i] = (parts[0], parts[1])
    assert len(targets) == len(indices)
    return {i: target in seen for i, target in targets.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sparse_log", type=Path)
    parser.add_argument("integer_logs", nargs="+", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sparse = rows(args.sparse_log, "DETAIL split=valid ")
    pilots = [(str(path), rows(path, "QUERY ")) for path in args.integer_logs]
    indices = list(pilots[0][1])
    assert indices and all(list(run) == indices for _, run in pilots)
    assert all(sparse[i]["arity"] == 2 and sparse[i]["kind"] < 2
               for i in indices)
    models = {}
    for path, run in pilots:
        ranks = [run[i]["rank2"] for i in indices]
        baseline = [sparse[i]["cross"] for i in indices]
        models[path] = {**metrics(ranks),
                        "better_than_sparse_queries": sum(a < b for a, b in zip(ranks, baseline)),
                        "oracle_mrr": sum(max(2 / a, 2 / b) for a, b in zip(ranks, baseline)) / len(ranks)}
    result = {"query_indices": indices,
              "sparse_cross": metrics([sparse[i]["cross"] for i in indices]),
              "sparse_walk": metrics([sparse[i]["w2"] for i in indices]),
              "integer_models": models,
              "caution": "Seeded first-256-binary-query validation probe; no full test claim."}
    if args.data:
        support = role_targets(args.data, set(indices))
        result["target_support_audit"] = {}
        for label, present in (("seen_target_role", True), ("unseen_target_role", False)):
            subset = [i for i in indices if support[i] == present]
            result["target_support_audit"][label] = {
                "queries": len(subset),
                "sparse_mrr": metrics([sparse[i]["cross"] for i in subset])["mrr"],
                "integer_mrr": {path: metrics([run[i]["rank2"] for i in subset])["mrr"]
                                for path, run in pilots},
            }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key != "query_indices"}, indent=2))


if __name__ == "__main__":
    main()
