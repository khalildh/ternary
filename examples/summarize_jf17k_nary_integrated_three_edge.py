"""Audit the complete JF17K integrated n-ary scorer against frozen components."""

from __future__ import annotations

import gzip
import json
import random
import re
from pathlib import Path


HERE = Path(__file__).parent
OLD_MODES = ("f0", "f1", "f1tn", "q0", "q1", "q1tn", "p1", "p2",
             "p4", "up1", "up2", "up4", "w1", "w2", "qw1")


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line))


def model_rows(path: Path) -> tuple[dict[str, list[dict[str, int]]], dict[str, int]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows = {"valid": [], "test": []}
    rule_build = {}
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith("DETAIL split=valid "):
                d = fields(line)
                rows["valid"].append({k: int(v) for k, v in d.items() if k != "split"})
            elif line.startswith("QUERY "):
                rows["test"].append({k: int(v) for k, v in fields(line).items()})
            elif line.startswith("RULE_BUILD "):
                rule_build = {k: int(v) for k, v in fields(line).items()}
    return rows, rule_build


def rule_rows(path: Path) -> dict[str, dict[int, int]]:
    rows = {"valid": {}, "test": {}}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("QUERY split="):
                d = fields(line)
                rows[d["split"]][int(d["index"])] = int(d["direct1"])
    return rows


def metrics(rows: list[dict[str, int]]) -> dict:
    n = len(rows)
    result = {
        "queries": n,
        "average_tie_mrr": sum(2 / r["selected"] for r in rows) / n,
        "hits1": sum(r["selected"] == 2 for r in rows) / n,
        "hits10": sum(r["selected"] <= 20 for r in rows) / n,
        "pair_selected_queries": sum(r["selected_mode"] == 15 for r in rows),
        "rule_selected_queries": sum(r["selected_mode"] == 16 for r in rows),
    }
    if "selected_worst" in rows[0]:
        result["worst_tie_mrr"] = sum(1 / r["selected_worst"] for r in rows) / n
    return result


def bootstrap(old: list[dict[str, int]], new: list[dict[str, int]]) -> list[float]:
    groups = []
    acc = 0.0
    count = 0
    for a, b in zip(old, new, strict=True):
        if a["kind"] == 0 and count:
            groups.append((acc, count))
            acc = 0.0
            count = 0
        acc += 2 / b["selected"] - 2 / a["selected"]
        count += 1
    if count:
        groups.append((acc, count))
    rng = random.Random(20261125)
    draws = []
    for _ in range(2000):
        numerator = denominator = 0
        for _ in groups:
            a, n = groups[rng.randrange(len(groups))]
            numerator += a
            denominator += n
        draws.append(numerator / denominator)
    draws.sort()
    return [draws[50], draws[1950]]


def main() -> None:
    frozen, _ = model_rows(HERE / "jf17k_pair_walk_energy_results.txt.gz")
    integrated, build = model_rows(HERE / "jf17k_nary_integrated_three_edge_full.log.gz")
    rules = rule_rows(HERE / "jf17k_three_edge_no_direct_support_all_binary.log.gz")
    matches = 0
    for split in ("valid", "test"):
        assert len(frozen[split]) == len(integrated[split])
        for a, b in zip(frozen[split], integrated[split], strict=True):
            assert (a["index"], a["kind"], a["role"], a["arity"]) == (
                b["index"], b["kind"], b["role"], b["arity"])
            assert all(a[k] == b[k] for k in OLD_MODES), (
                split, a["index"], "original mode changed")
            if b["arity"] == 2:
                assert b["rule3"] == rules[split][b["index"]], (
                    split, b["index"], "binary rule mismatch")
                matches += 1
            else:
                assert b["rule3"] == b["q0"]
    old, new = frozen["test"], integrated["test"]
    output = {
        "pre_run_commit": "eba97684",
        "matched_binary_rule_ranks": matches,
        "rule_build": build,
        "old": metrics(old),
        "integrated": metrics(new),
        "average_tie_mrr_delta_95_percent_statement_bootstrap": bootstrap(old, new),
        "by_arity": {},
    }
    for arity in sorted({r["arity"] for r in new}):
        output["by_arity"][str(arity)] = {
            "old": metrics([r for r in old if r["arity"] == arity]),
            "integrated": metrics([r for r in new if r["arity"] == arity]),
        }
    path = HERE / "jf17k_nary_integrated_three_edge_summary.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
