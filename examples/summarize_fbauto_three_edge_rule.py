"""Compare frozen FB-AUTO binary ranks with a pre-test three-edge rule probe."""

from __future__ import annotations

import gzip
import argparse
import json
import random
import re
from pathlib import Path


HERE = Path(__file__).parent


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line))


def frozen(seed: int, split: str) -> dict[int, dict[str, int]]:
    rows = {}
    with gzip.open(HERE / f"fbauto_resplit_{seed}_tern.log.gz", "rt") as handle:
        for line in handle:
            if (split == "valid" and line.startswith("DETAIL split=valid ")) or (
                split == "test" and line.startswith("QUERY ")
            ):
                d = fields(line)
                if int(d["kind"]) < 2 and int(d["arity"]) == 2:
                    rows[int(d["index"])] = {k: int(v) for k, v in d.items()
                                                   if k != "split"}
    return rows


def rule(seed: int, corrected: bool) -> tuple[dict[str, list[dict[str, int]]], dict[str, int]]:
    rows = {"valid": [], "test": []}
    build = {}
    variant = "three_edge_rule_corrected" if corrected else "three_edge_rule"
    with gzip.open(HERE / f"fbauto_resplit_{seed}_{variant}_full.log.gz", "rt") as handle:
        for line in handle:
            if line.startswith("QUERY "):
                d = fields(line)
                split = d.pop("split")
                rows[split].append({k: int(v) for k, v in d.items()})
            elif line.startswith(("BUILD ", "TRAIN ")):
                build.update({k: int(v) for k, v in fields(line).items()})
    assert len(rows["valid"]) == 1562
    assert len(rows["test"]) == 1528
    return rows, build


def metrics(rows: list[dict[str, int]], baseline: dict[int, dict[str, int]]) -> dict:
    result = {}
    for kind in (0, 1, 2):
        chosen = [row for row in rows if kind == 2 or row["kind"] == kind]
        assert all(row["index"] in baseline and
                   baseline[row["index"]]["kind"] == row["kind"] for row in chosen)
        n = len(chosen)
        result[{0: "subject", 1: "object", 2: "all"}[kind]] = {
            "queries": n,
            "rule_mrr": sum(2 / row["direct1"] for row in chosen) / n,
            "frozen_w2_mrr": sum(2 / baseline[row["index"]]["w2"] for row in chosen) / n,
            "raw_target_path_coverage": sum(row["raw_target_paths"] > 0 for row in chosen),
            "positive_target_path_coverage": sum(row["target_path_score"] > 0
                                                 for row in chosen),
        }
    return result


def bootstrap(rows: list[dict[str, int]], baseline: dict[int, dict[str, int]],
              seed: int) -> list[float]:
    # The 1,528 binary queries comprise two directions of 764 statements.
    assert len(rows) == 1528
    groups = []
    for i in range(0, len(rows), 2):
        pair = rows[i:i + 2]
        assert [row["kind"] for row in pair] == [0, 1]
        assert pair[1]["index"] == pair[0]["index"] + 1
        groups.append(sum(2 / row["direct1"] -
                          2 / baseline[row["index"]]["w2"] for row in pair) / 2)
    rng = random.Random(seed)
    draws = sorted(sum(groups[rng.randrange(len(groups))] for _ in groups)
                   / len(groups) for _ in range(2000))
    return [draws[50], draws[1950]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corrected", action="store_true")
    args = parser.parse_args()
    out = {
        "pre_test_commit": "c6d9f299" if args.corrected else "eea423ff",
        "corrected_relation_labels": args.corrected,
        "criterion": "Fixed rule direct1 MRR > frozen w2 MRR on all three binary test splits",
        "tie_policy": "average rank among tied scores; filtered all-entity ranking",
        "bootstrap": "2000 paired resamples of whole binary statements",
        "splits": {},
    }
    passed = True
    for seed in (903101, 903102, 903103):
        rows, build = rule(seed, args.corrected)
        base_valid = frozen(seed, "valid")
        base_test = frozen(seed, "test")
        valid = metrics(rows["valid"], base_valid)
        test = metrics(rows["test"], base_test)
        interval = bootstrap(rows["test"], base_test, seed)
        passed &= test["all"]["rule_mrr"] > test["all"]["frozen_w2_mrr"]
        out["splits"][str(seed)] = {
            "build": build,
            "valid": valid,
            "test": test,
            "test_mrr_delta_95_percent_statement_bootstrap": interval,
        }
    out["criterion_passed"] = passed
    suffix = "_corrected" if args.corrected else ""
    path = HERE / f"fbauto_three_edge_rule{suffix}_summary.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
