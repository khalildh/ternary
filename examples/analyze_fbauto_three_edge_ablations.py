"""Audit whether learned path rules, rather than raw path counts, add signal."""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

from summarize_fbauto_three_edge_rule import fields, frozen


HERE = Path(__file__).parent
VARIANTS = (
    "three_edge_rule_corrected",
    "three_edge_rule_no_direct_support",
    "three_edge_unweighted",
)


def rows(seed: int, variant: str) -> tuple[list[dict[str, int]], dict[str, int]]:
    path = HERE / f"fbauto_resplit_{seed}_{variant}_full.log.gz"
    queries = []
    build = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("QUERY split=test "):
                d = fields(line)
                queries.append({key: int(value) for key, value in d.items()
                                if key != "split"})
            elif line.startswith("TRAIN "):
                build = {key: int(value) for key, value in fields(line).items()}
    assert len(queries) == 1528
    return queries, build


def interval(a: list[dict[str, int]], b: list[dict[str, int]], seed: int) -> list[float]:
    assert len(a) == len(b) == 1528
    groups = []
    for i in range(0, 1528, 2):
        aa, bb = a[i:i + 2], b[i:i + 2]
        assert [q["kind"] for q in aa] == [0, 1]
        assert [q["index"] for q in aa] == [q["index"] for q in bb]
        groups.append(sum(2 / x["direct1"] - 2 / y["direct1"]
                          for x, y in zip(aa, bb, strict=True)) / 2)
    rng = random.Random(seed)
    draws = sorted(sum(groups[rng.randrange(len(groups))] for _ in groups)
                   / len(groups) for _ in range(2000))
    return [draws[50], draws[1950]]


def main() -> None:
    output = {
        "task": "Matched FB-AUTO binary test queries; exploratory ablation after original test inspection",
        "variants": list(VARIANTS),
        "splits": {},
    }
    for seed in (903101, 903102, 903103):
        base = frozen(seed, "test")
        variants = {name: rows(seed, name) for name in VARIANTS}
        reference = variants[VARIANTS[0]][0]
        result = {
            "queries": len(reference),
            "frozen_w2_mrr": sum(2 / base[q["index"]]["w2"] for q in reference)
                             / len(reference),
            "variants": {},
        }
        for name, (queries, build) in variants.items():
            assert [(q["index"], q["kind"], q["role"]) for q in queries] == [
                (q["index"], q["kind"], q["role"]) for q in reference]
            result["variants"][name] = {
                "build": build,
                "path_only_mrr": sum(2 / q["path"] for q in queries) / len(queries),
                "direct1_mrr": sum(2 / q["direct1"] for q in queries) / len(queries),
                "target_positive_path_queries": sum(q["target_path_score"] > 0
                                                    for q in queries),
            }
        result["weighted_minus_unweighted_95_percent_statement_bootstrap"] = interval(
            reference, variants["three_edge_unweighted"][0], seed)
        output["splits"][str(seed)] = result
    path = HERE / "fbauto_three_edge_ablations.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
