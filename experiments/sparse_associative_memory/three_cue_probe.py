#!/usr/bin/env python3
"""Recover role 5 from roles 1-3 in a 5-way sparse associative memory."""
import argparse
import csv
from pathlib import Path

import numpy as np

from tetradic_experiment import bits_from_indices, patterns, trial


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("three_cue_results"))
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--queries", type=int, default=64)
    p.add_argument("--loads", nargs="+", type=int, default=[1600, 25600, 76800])
    p.add_argument("--noise", nargs="+", type=int, default=[0, 1, 2])
    args = p.parse_args()
    args.loads = sorted(set(args.loads))
    args.noise = sorted(set(args.noise))
    args.output.mkdir(parents=True, exist_ok=True)
    raw = []
    for rep in range(args.reps):
        rng = np.random.default_rng(args.seed + 500000 + rep)
        five = patterns(rng, max(args.loads), 5, 64, 5)
        # Marginalizing role 4 multiplies every role-5 score by five. That
        # common factor cannot change the top-five ranking, so this exact
        # 4-role projection evaluates the 5-way tensor decoder's answer.
        for load in args.loads:
            projected = five[:load, [0, 1, 2, 4], :]
            bits = bits_from_indices(projected, 64)
            chosen = rng.choice(load, min(args.queries, load), replace=False)
            for swaps in args.noise:
                for row in chosen:
                    result = trial(projected, bits, int(row), 3, swaps, rng)
                    raw.append({"rep": rep, "load": load, "swaps": swaps,
                                "row": int(row), **result})
    summary = []
    for load in args.loads:
        for swaps in args.noise:
            subset = [r for r in raw if r["load"] == load and r["swaps"] == swaps]
            record = {"load": load, "swaps": swaps, "queries": len(subset),
                      "reps": args.reps}
            for metric in ("exact", "bit_recall"):
                means = np.array([np.mean([r[metric] for r in subset if r["rep"] == rep])
                                  for rep in range(args.reps)])
                record[metric] = float(means.mean())
                record[metric + "_se"] = float(means.std(ddof=1) / np.sqrt(args.reps))
            summary.append(record)
    write_csv(args.output / "raw.csv", raw)
    write_csv(args.output / "summary.csv", summary)
    for r in summary:
        print(f"{r['load']:>6} stored, {r['swaps']} swaps/cue: "
              f"exact={r['exact']:.4f}, bit recall={r['bit_recall']:.4f}")


if __name__ == "__main__":
    main()
