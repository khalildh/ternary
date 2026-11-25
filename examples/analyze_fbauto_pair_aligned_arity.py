"""Break down the frozen and aligned-pair FB-AUTO test ranks by arity."""

from __future__ import annotations

import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


def queries(path: Path) -> list[dict[str, int]]:
    with gzip.open(path, "rt") as handle:
        rows = []
        for line in handle:
            if line.startswith("QUERY "):
                fields = dict(re.findall(r"([a-zA-Z0-9_]+)=([^ ]+)", line))
                rows.append({key: int(value) for key, value in fields.items()})
    assert len(rows) == 8564
    return rows


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def main() -> None:
    here = Path(__file__).parent
    output: dict[str, object] = {
        "description": "Full filtered all-position test ranks by statement arity",
        "splits": {},
    }
    splits = output["splits"]
    assert isinstance(splits, dict)
    for seed in (903101, 903102, 903103):
        old = queries(here / f"fbauto_resplit_{seed}_tern.log.gz")
        new = queries(here / f"fbauto_resplit_{seed}_pair_aligned_test.log.gz")
        grouped: dict[int, list[tuple[dict[str, int], dict[str, int]]]] = defaultdict(list)
        for a, b in zip(old, new, strict=True):
            assert (a["index"], a["role"], a["arity"]) == (
                b["index"], b["role"], b["arity"]
            )
            grouped[a["arity"]].append((a, b))
        assert {arity: len(rows) for arity, rows in grouped.items()} == {
            2: 1528, 4: 176, 5: 6860
        }
        per_arity = {}
        for arity, rows in sorted(grouped.items()):
            old_avg = mean([2 / a["selected"] for a, _ in rows])
            new_avg = mean([2 / b["selected"] for _, b in rows])
            old_worst = mean([1 / a["selected_worst"] for a, _ in rows])
            new_worst = mean([1 / b["selected_worst"] for _, b in rows])
            changed = sum(a["selected"] != b["selected"] for a, b in rows)
            per_arity[str(arity)] = {
                "queries": len(rows),
                "frozen_average_tie_mrr": old_avg,
                "aligned_average_tie_mrr": new_avg,
                "average_tie_gain": new_avg - old_avg,
                "frozen_worst_tie_mrr": old_worst,
                "aligned_worst_tie_mrr": new_worst,
                "worst_tie_gain": new_worst - old_worst,
                "learned_mode_selected_queries": sum(
                    b["selected_mode"] == 15 for _, b in rows
                ),
                "changed_selected_ranks": changed,
            }
        assert per_arity["2"]["changed_selected_ranks"] == 0
        splits[str(seed)] = per_arity
    (here / "fbauto_pair_aligned_arity_audit.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
