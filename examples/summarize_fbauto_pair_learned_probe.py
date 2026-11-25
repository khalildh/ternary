"""Audit unchanged energies and summarize the held-out learned-pair probe."""

from __future__ import annotations

import gzip
import json
import random
import re
import argparse
from pathlib import Path


MODES = (
    "f0", "f1", "f1tn", "q0", "q1", "q1tn", "p1", "p2", "p4",
    "up1", "up2", "up4", "w1", "w2", "qw1",
)


def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line))


def read(path: Path) -> tuple[list[dict[str, int]], dict[str, int]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict[str, int]] = []
    build: dict[str, int] = {}
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith("TRAIN epoch=10 "):
                f = fields(line)
                build = {k: int(v) for k, v in f.items()}
            if line.startswith("QUERY "):
                f = fields(line)
                rows.append({k: int(v) for k, v in f.items()})
    if len(rows) != 8564:
        raise ValueError(f"{path}: expected 8564 test queries, found {len(rows)}")
    assert [r["index"] for r in rows] == list(range(8564))
    for r in rows:
        assert r["selected"] == r["selected_best"] + r["selected_worst"]
    return rows, build


def metrics(rows: list[dict[str, int]]) -> dict[str, float | int]:
    n = len(rows)
    return {
        "queries": n,
        "average_tie_mrr": sum(2 / r["selected"] for r in rows) / n,
        "worst_tie_mrr": sum(1 / r["selected_worst"] for r in rows) / n,
        "best_tie_mrr": sum(1 / r["selected_best"] for r in rows) / n,
        "hits1": sum(r["selected"] == 2 for r in rows) / n,
        "hits10": sum(r["selected"] <= 20 for r in rows) / n,
        "role15_average_tie_mrr": (
            sum(2 / r["selected"] for r in rows if r["role"] == 15)
            / sum(r["role"] == 15 for r in rows)
        ),
        "learned_mode_selected_queries": sum(r["selected_mode"] == 15 for r in rows),
    }


def statement_groups(
    old: list[dict[str, int]], new: list[dict[str, int]]
) -> list[tuple[float, float, int]]:
    groups: list[tuple[float, float, int]] = []
    avg = worst = 0.0
    count = 0
    for a, b in zip(old, new, strict=True):
        if a["kind"] == 0 and count:
            groups.append((avg, worst, count))
            avg = worst = 0.0
            count = 0
        avg += 2 / b["selected"] - 2 / a["selected"]
        worst += 1 / b["selected_worst"] - 1 / a["selected_worst"]
        count += 1
    if count:
        groups.append((avg, worst, count))
    assert len(groups) == 2180
    assert sum(n for _, _, n in groups) == 8564
    return groups


def bootstrap(groups: list[tuple[float, float, int]], seed: int) -> dict[str, list[float]]:
    rng = random.Random(seed)
    n = len(groups)
    avg_delta: list[float] = []
    worst_delta: list[float] = []
    for _ in range(2000):
        a = w = 0.0
        queries = 0
        for _ in range(n):
            da, dw, count = groups[rng.randrange(n)]
            a += da
            w += dw
            queries += count
        avg_delta.append(a / queries)
        worst_delta.append(w / queries)
    avg_delta.sort()
    worst_delta.sort()
    return {
        "average_tie_mrr_95_percent": [avg_delta[50], avg_delta[1950]],
        "worst_tie_mrr_95_percent": [worst_delta[50], worst_delta[1950]],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("pair_learned", "pair_aligned"),
                    default="pair_learned")
    args = ap.parse_args()
    directory = Path(__file__).parent
    output: dict[str, object] = {
        "method": f"Tern integer perceptron on sparse higher-order cue pairs ({args.variant})",
        "selection": "10 training epochs fixed before test; kind/role energy selected on validation",
        "tie_policy": "average and worst filtered ranks over all 3388 entity candidates",
        "bootstrap": "2000 resamples of whole test statements within each resplit",
        "splits": {},
    }
    splits = output["splits"]
    assert isinstance(splits, dict)
    for seed in (903101, 903102, 903103):
        old, _ = read(directory / f"fbauto_resplit_{seed}_tern.log.gz")
        new, build = read(directory / f"fbauto_resplit_{seed}_{args.variant}_test.log.gz")
        for a, b in zip(old, new, strict=True):
            assert (a["kind"], a["role"], a["arity"]) == (
                b["kind"], b["role"], b["arity"]
            )
            for mode in MODES:
                assert a[mode] == b[mode], (seed, a["index"], mode)
        old_metrics = metrics(old)
        new_metrics = metrics(new)
        groups = statement_groups(old, new)
        splits[str(seed)] = {
            "frozen": old_metrics,
            "learned_pair": new_metrics,
            "delta_average_tie_mrr": (
                new_metrics["average_tie_mrr"] - old_metrics["average_tie_mrr"]
            ),
            "delta_worst_tie_mrr": (
                new_metrics["worst_tie_mrr"] - old_metrics["worst_tie_mrr"]
            ),
            "paired_bootstrap": bootstrap(groups, seed),
            "training_epoch10": build,
            "original_15_mode_ranks_identical": True,
        }
    (directory / f"fbauto_resplit_{args.variant}_summary.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
