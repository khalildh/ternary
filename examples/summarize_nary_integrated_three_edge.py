"""Audit integrated Tern ranks against both frozen components on FB-AUTO."""

from __future__ import annotations

import gzip
import json
import random
import re
from pathlib import Path


HERE = Path(__file__).parent
OLD_MODES = ("f0", "f1", "f1tn", "q0", "q1", "q1tn", "p1", "p2",
             "p4", "up1", "up2", "up4", "w1", "w2", "qw1", "learned_pair")


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line))


def read(path: Path) -> tuple[dict[str, list[dict[str, int]]], dict[str, int]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows = {"valid": [], "test": []}
    build = {}
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith("DETAIL split=valid "):
                d = fields(line)
                rows["valid"].append({k: int(v) for k, v in d.items()
                                      if k != "split"})
            elif line.startswith("QUERY "):
                rows["test"].append({k: int(v) for k, v in fields(line).items()})
            elif line.startswith("RULE_BUILD "):
                build = {k: int(v) for k, v in fields(line).items()}
    return rows, build


def rule_rows(path: Path) -> dict[str, dict[int, dict[str, int]]]:
    result = {"valid": {}, "test": {}}
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("QUERY split="):
                d = fields(line)
                split = d.pop("split")
                row = {k: int(v) for k, v in d.items()}
                result[split][row["index"]] = row
    return result


def metrics(rows: list[dict[str, int]]) -> dict:
    n = len(rows)
    return {
        "queries": n,
        "average_tie_mrr": sum(2 / r["selected"] for r in rows) / n,
        "worst_tie_mrr": sum(1 / r["selected_worst"] for r in rows) / n,
        "hits1": sum(r["selected"] == 2 for r in rows) / n,
        "hits10": sum(r["selected"] <= 20 for r in rows) / n,
        "rule_selected_queries": sum(r["selected_mode"] == 16 for r in rows),
    }


def bootstrap(old: list[dict[str, int]], new: list[dict[str, int]],
              seed: int) -> list[float]:
    groups = []
    delta = 0.0
    count = 0
    for a, b in zip(old, new, strict=True):
        if a["kind"] == 0 and count:
            groups.append((delta, count))
            delta = 0.0
            count = 0
        delta += 2 / b["selected"] - 2 / a["selected"]
        count += 1
    if count:
        groups.append((delta, count))
    assert len(groups) == 2180
    rng = random.Random(seed)
    draws = []
    for _ in range(2000):
        sample = [groups[rng.randrange(len(groups))] for _ in groups]
        draws.append(sum(x for x, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    return [draws[50], draws[1950]]


def main() -> None:
    output = {
        "integrated_pre_run_commit": "eba97684",
        "comparison": "Same source data; original 16 scores and standalone binary rule checked exactly",
        "splits": {},
    }
    for seed in (903101, 903102, 903103):
        old, _ = read(HERE / f"fbauto_resplit_{seed}_pair_aligned_test.log.gz")
        new, build = read(HERE / f"fbauto_resplit_{seed}_integrated_full.log.gz")
        rules = rule_rows(HERE / f"fbauto_resplit_{seed}_three_edge_rule_no_direct_support_full.log.gz")
        assert len(old["valid"]) == len(new["valid"]) == 8895
        assert len(old["test"]) == len(new["test"]) == 8564
        compared = 0
        for split in ("valid", "test"):
            for a, b in zip(old[split], new[split], strict=True):
                assert (a["index"], a["kind"], a["role"], a["arity"]) == (
                    b["index"], b["kind"], b["role"], b["arity"])
                assert all(a[key] == b[key] for key in OLD_MODES), (
                    seed, split, a["index"], "old mode changed")
                if b["arity"] == 2:
                    assert b["rule3"] == rules[split][b["index"]]["direct1"], (
                        seed, split, b["index"], "rule rank changed")
                    compared += 1
                else:
                    assert b["rule3"] == b["q0"]
        a = old["test"]
        b = new["test"]
        split_result = {
            "rule_rank_matches": compared,
            "rule_build": build,
            "old": metrics(a),
            "integrated": metrics(b),
            "by_arity": {},
            "average_tie_mrr_delta_95_percent_statement_bootstrap": bootstrap(a, b, seed),
        }
        for arity in sorted({r["arity"] for r in b}):
            old_rows = [r for r in a if r["arity"] == arity]
            new_rows = [r for r in b if r["arity"] == arity]
            split_result["by_arity"][str(arity)] = {
                "old": metrics(old_rows),
                "integrated": metrics(new_rows),
            }
        output["splits"][str(seed)] = split_result
    target = HERE / "fbauto_nary_integrated_three_edge_summary.json"
    target.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
