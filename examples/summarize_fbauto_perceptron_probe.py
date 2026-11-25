"""Summarize Tern sparse-perceptron logs without refitting or rescoring."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"([a-zA-Z0-9_]+)=([^ ]+)", line))


def read(path: Path) -> tuple[dict[str, str], dict[str, dict[str, float | int]]]:
    build: dict[str, str] | None = None
    evals: dict[str, dict[str, float | int]] = {}
    for line in path.read_text().splitlines():
        if line.startswith("BUILD "):
            build = fields(line)
        if line.startswith("EVAL "):
            f = fields(line)
            n = int(f["queries"])
            evals[f["label"]] = {
                "queries": n,
                "rr_sum_micro": int(f["rr_sum"]),
                "mrr": int(f["rr_sum"]) / (1_000_000 * n),
                "hits1": int(f["hits1"]) / n,
                "hits10": int(f["hits10"]) / n,
                "elapsed_ns": int(f["elapsed_ns"]),
            }
    if build is None or not evals:
        raise ValueError(f"missing BUILD or EVAL in {path}")
    return build, evals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    result: dict[str, object] = {
        "method": "Tern integer sparse feature perceptron, warm started from log-bucket counts",
        "selection": "10 epochs chosen from validation on seed 903101; fixed for all test runs",
        "filtered_tie_policy": "average rank",
        "splits": {},
    }
    splits: dict[str, object] = result["splits"]  # type: ignore[assignment]
    for seed in (903101, 903102, 903103):
        stem = args.directory / f"fbauto_resplit_{seed}_perceptron_warm"
        valid_build, valid = read(stem.with_name(stem.name + "_valid.log"))
        test_build, test = read(stem.with_name(stem.name + "_test.log"))
        assert test_build["eval_split"] == "test"
        assert int(test_build["eval_facts"]) == 8564
        assert int(valid_build.get("valid", valid_build.get("eval_facts", "0"))) == 8895
        assert test.keys() == {"counts", "perceptron_10"}
        assert valid["counts"]["queries"] == 8895
        assert test["counts"]["queries"] == 8564
        valid_10 = valid["perceptron_10"]
        test_10 = test["perceptron_10"]
        splits[str(seed)] = {
            "valid": {"counts": valid["counts"], "perceptron_10": valid_10},
            "test": {"counts": test["counts"], "perceptron_10": test_10},
            "test_mrr_gain": test_10["mrr"] - test["counts"]["mrr"],
        }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
