"""Compare fixed typed three-edge rules with frozen JF17K sparse ranks."""

from __future__ import annotations

import gzip
import json
import random
import re
from pathlib import Path


HERE = Path(__file__).parent


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line))


def frozen() -> dict[str, dict[int, dict[str, int]]]:
    out = {"valid": {}, "test": {}}
    with gzip.open(HERE / "jf17k_pair_walk_energy_results.txt.gz", "rt") as f:
        for line in f:
            split = None
            if line.startswith("DETAIL split=valid "):
                split = "valid"
            elif line.startswith("QUERY "):
                split = "test"
            if split:
                row = fields(line)
                if int(row["kind"]) < 2 and int(row["arity"]) == 2:
                    out[split][int(row["index"])] = {
                        key: int(value) for key, value in row.items() if key != "split"}
    return out


def rule(path: Path) -> tuple[dict[str, list[dict[str, int]]], dict[str, int]]:
    out = {"valid": [], "test": []}
    build = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith("QUERY "):
                row = fields(line)
                split = row.pop("split")
                out[split].append({key: int(value) for key, value in row.items()})
            elif line.startswith(("BUILD ", "TRAIN ")):
                build.update({key: int(value) for key, value in fields(line).items()})
    return out, build


def bootstrap(reference: list[dict[str, int]],
              competitor: list[dict[str, int]],
              base: dict[int, dict[str, int]] | None, seed: int) -> list[float]:
    assert len(reference) == len(competitor) == 20834
    groups = []
    for i in range(0, len(reference), 2):
        pair = reference[i:i + 2]
        other = competitor[i:i + 2]
        assert [r["kind"] for r in pair] == [0, 1]
        assert [r["index"] for r in pair] == [r["index"] for r in other]
        if base is None:
            groups.append(sum(2 / r["direct1"] - 2 / o["direct1"]
                              for r, o in zip(pair, other, strict=True)) / 2)
        else:
            groups.append(sum(2 / r["direct1"] -
                              2 / base[r["index"]]["selected"] for r in pair) / 2)
    rng = random.Random(seed)
    draws = sorted(sum(groups[rng.randrange(len(groups))] for _ in groups)
                   / len(groups) for _ in range(2000))
    return [draws[50], draws[1950]]


def report(rows: list[dict[str, int]], base: dict[int, dict[str, int]]) -> dict:
    result = {}
    for kind in (0, 1, 2):
        selected = [r for r in rows if kind == 2 or r["kind"] == kind]
        n = len(selected)
        assert n > 0
        assert all(r["index"] in base and base[r["index"]]["kind"] == r["kind"]
                   for r in selected)
        metrics = {
            "queries": n,
            "three_edge_rule_mrr": sum(2 / r["direct1"] for r in selected) / n,
            "three_edge_path_only_mrr": sum(2 / r["path"] for r in selected) / n,
            "frozen_w2_mrr": sum(2 / base[r["index"]]["w2"] for r in selected) / n,
            "frozen_qw1_mrr": sum(2 / base[r["index"]]["qw1"] for r in selected) / n,
            "raw_target_path_coverage": sum(r["raw_target_paths"] > 0 for r in selected),
            "positive_target_path_coverage": sum(r["target_path_score"] > 0
                                                 for r in selected),
        }
        if "selected" in base[selected[0]["index"]]:
            metrics["frozen_selected_mrr"] = sum(
                2 / base[r["index"]]["selected"] for r in selected) / n
        result[{0: "subject", 1: "object", 2: "all"}[kind]] = metrics
    return result


def main() -> None:
    path = HERE / "jf17k_three_edge_rule_all_binary.log.gz"
    rows, build = rule(path)
    no_direct, no_direct_build = rule(
        HERE / "jf17k_three_edge_no_direct_support_all_binary.log.gz")
    unweighted, unweighted_build = rule(
        HERE / "jf17k_three_edge_unweighted_all_binary.log.gz")
    for split in ("valid", "test"):
        expected = [(r["index"], r["kind"], r["role"]) for r in rows[split]]
        for variant in (no_direct, unweighted):
            assert [(r["index"], r["kind"], r["role"]) for r in
                    variant[split]] == expected
    reference = frozen()
    output = {
        "task": "JF17K all binary masked-role queries, filtered all 28645 entities",
        "source": "Fixed FB-AUTO corrected three-edge rule, min support 10",
        "build": build,
        "valid": report(rows["valid"], reference["valid"]),
        "test": report(rows["test"], reference["test"]),
        "ablations": {},
    }
    for split in ("valid", "test"):
        output["ablations"][split] = {
            "no_direct_support_mrr": sum(2 / r["direct1"] for r in no_direct[split])
                                     / len(no_direct[split]),
            "unweighted_mrr": sum(2 / r["direct1"] for r in unweighted[split])
                              / len(unweighted[split]),
        }
    output["ablations"]["no_direct_build"] = no_direct_build
    output["ablations"]["unweighted_build"] = unweighted_build
    output["test_delta_vs_frozen_selected_95_percent_statement_bootstrap"] = bootstrap(
        rows["test"], rows["test"], reference["test"], 20261125)
    output["test_delta_vs_unweighted_95_percent_statement_bootstrap"] = bootstrap(
        rows["test"], unweighted["test"], None, 20261126)
    assert output["valid"]["all"]["queries"] == 17536
    assert output["test"]["all"]["queries"] == 20834
    target = HERE / "jf17k_three_edge_rule_summary.json"
    target.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
