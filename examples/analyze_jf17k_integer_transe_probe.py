"""Compare integer TransE pilot ranks with the same JF17K sparse queries."""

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sparse_log", type=Path)
    parser.add_argument("integer_logs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sparse = rows(args.sparse_log, "DETAIL split=valid ")
    pilots = [(str(path), rows(path, "QUERY ")) for path in args.integer_logs]
    indices = list(pilots[0][1])
    assert indices and all(list(run) == indices for _, run in pilots)
    assert all(sparse[i]["arity"] == 2 and sparse[i]["kind"] < 2
               for i in indices)
    result = {"query_indices": indices,
              "sparse_cross": metrics([sparse[i]["cross"] for i in indices]),
              "sparse_walk": metrics([sparse[i]["w2"] for i in indices]),
              "integer_models": {path: metrics([run[i]["rank2"] for i in indices])
                                 for path, run in pilots},
              "caution": "Seeded first-256-binary-query validation probe; no full test claim."}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key != "query_indices"}, indent=2))


if __name__ == "__main__":
    main()
