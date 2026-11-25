"""Match integer bilinear validation queries to frozen FB-AUTO sparse ranks."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path


HERE = Path(__file__).parent


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line))


def frozen(seed: int) -> dict[int, dict[str, int]]:
    path = HERE / f"fbauto_resplit_{seed}_tern.log.gz"
    result: dict[int, dict[str, int]] = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("DETAIL split=valid "):
                row = {key: int(value) for key, value in fields(line).items()
                       if key not in ("split",)}
                if row["kind"] < 2 and row["arity"] == 2:
                    result[row["index"]] = row
    return result


def bilinear(path: Path) -> tuple[list[dict[str, int]], dict[str, int]]:
    rows = []
    summary = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("QUERY "):
                rows.append({k: int(v) for k, v in fields(line).items()})
            elif line.startswith("SUMMARY "):
                summary = {k: int(v) for k, v in fields(line).items()}
    assert len(rows) == 256 == summary["queries"]
    assert len({row["index"] for row in rows}) == 256
    # Tern rounds each integer division; Python's // truncates.
    assert abs(sum(2_000_000 / row["rank2"] for row in rows)
               - summary["rr_sum"]) <= len(rows)
    return rows, summary


def main() -> None:
    output = {
        "task": "First 256 binary FB-AUTO validation queries on each resplit",
        "training": "Tern integer diagonal bilinear; all 6778 training statements; seed 20261125",
        "tie_policy": "average rank for equal candidate scores, exact filtered alternatives",
        "results": {},
    }
    for seed in (903101, 903102, 903103):
        ranks = frozen(seed)
        names = ["32x100"]
        if seed == 903101:
            names += ["32x500", "64x500"]
        row_out = {}
        for name in names:
            path = HERE / f"fbauto_resplit_{seed}_distmult_valid_{name}.log.gz"
            queries, summary = bilinear(path)
            assert all(q["index"] in ranks and
                       q["kind"] == ranks[q["index"]]["kind"] for q in queries)
            row_out[name] = {
                "queries": 256,
                "bilinear_mrr": sum(2 / q["rank2"] for q in queries) / 256,
                "bilinear_hits1": summary["hits1"] / 256,
                "frozen_qw1_mrr": sum(2 / ranks[q["index"]]["qw1"] for q in queries) / 256,
                "frozen_w2_mrr": sum(2 / ranks[q["index"]]["w2"] for q in queries) / 256,
            }
        output["results"][str(seed)] = row_out
    path = HERE / "fbauto_distmult_validation_summary.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
