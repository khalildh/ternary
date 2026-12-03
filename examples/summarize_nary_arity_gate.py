"""Check identical energies and score arity-aware validation selection."""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
from pathlib import Path


MODES = ("f0", "f1", "f1tn", "q0", "q1", "q1tn", "p1", "p2",
         "p4", "up1", "up2", "up4", "w1", "w2", "qw1", "learned_pair",
         "rule3")


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line))


def rows(path: Path) -> dict[str, list[dict[str, int]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    result = {"valid": [], "test": []}
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith("DETAIL split=valid "):
                result["valid"].append({k: int(v) for k, v in fields(line).items()
                                        if k != "split"})
            elif line.startswith("QUERY "):
                result["test"].append({k: int(v) for k, v in fields(line).items()})
    return result


def metrics(items: list[dict[str, int]]) -> dict:
    n = len(items)
    return {
        "queries": n,
        "average_tie_mrr": sum(2 / r["selected"] for r in items) / n,
        "worst_tie_mrr": sum(1 / r["selected_worst"] for r in items) / n,
        "rule_selected_queries": sum(r["selected_mode"] == 16 for r in items),
        "pair_selected_queries": sum(r["selected_mode"] == 15 for r in items),
    }


def interval(a: list[dict[str, int]], b: list[dict[str, int]], seed: int) -> list[float]:
    groups = []
    acc = 0.0
    n = 0
    for old, new in zip(a, b, strict=True):
        if old["kind"] == 0 and n:
            groups.append((acc, n))
            acc = 0.0
            n = 0
        acc += 2 / new["selected"] - 2 / old["selected"]
        n += 1
    if n:
        groups.append((acc, n))
    rng = random.Random(seed)
    draws = []
    for _ in range(2000):
        numerator = denominator = 0
        for _ in groups:
            value, count = groups[rng.randrange(len(groups))]
            numerator += value
            denominator += count
        draws.append(numerator / denominator)
    draws.sort()
    return [draws[50], draws[1950]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    old = rows(args.old)
    new = rows(args.new)
    for split in ("valid", "test"):
        assert len(old[split]) == len(new[split])
        for a, b in zip(old[split], new[split], strict=True):
            assert (a["index"], a["kind"], a["role"], a["arity"]) == (
                b["index"], b["kind"], b["role"], b["arity"])
            assert all(a[k] == b[k] for k in MODES), (
                split, a["index"], "energy changed")
    result = {
        "pre_run_commit": "63a968ab",
        "equal_energy_rows": sum(len(old[s]) for s in ("valid", "test")),
        "old": metrics(old["test"]),
        "arity_gate": metrics(new["test"]),
        "mrr_delta_95_percent_statement_bootstrap": interval(
            old["test"], new["test"], args.seed),
        "by_arity": {},
    }
    for arity in sorted({r["arity"] for r in old["test"]}):
        result["by_arity"][str(arity)] = {
            "old": metrics([r for r in old["test"] if r["arity"] == arity]),
            "arity_gate": metrics([r for r in new["test"] if r["arity"] == arity]),
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
