#!/usr/bin/env python3
"""Coverage test for sparse matching writes under cue and cell erasures.

One n-way relation has k active coordinates in each role. Each repetition
chooses independent permutations in all n roles and writes k aligned tensor
cells. The result measures whether every coordinate of a missing role has at
least one surviving write. It does not model cross-association interference.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def simulate(rng, n, k, retained, repetitions, cell_loss, trials, batch):
    recovered = 0
    per_bit = 0
    for start in range(0, trials, batch):
        size = min(batch, trials - start)
        # Last role is the target; each cue retains exactly `retained` of k.
        cue_order = np.argsort(rng.random((size, n - 1, k)), axis=-1)
        cue_mask = np.zeros((size, n - 1, k), dtype=bool)
        np.put_along_axis(cue_mask, cue_order[:, :, :retained], True, axis=-1)
        # For each repetition, target coordinate j is linked to one random
        # coordinate in every cue role. Permutations cover all k target bits.
        permutations = np.argsort(rng.random((size, repetitions, n - 1, k)), axis=-1)
        observed = np.take_along_axis(cue_mask[:, None, :, :], permutations, axis=-1)
        survive = observed.all(axis=2)
        if cell_loss:
            survive &= rng.random((size, repetitions, k)) >= cell_loss
        covered = survive.any(axis=1)
        recovered += int(covered.all(axis=1).sum())
        per_bit += int(covered.sum())
    return recovered / trials, per_bit / (trials * k)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("sparse_write_results"))
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--trials", type=int, default=10000)
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--retained", type=int, default=3,
                   help="Number of each cue's active positions retained")
    p.add_argument("--roles", type=int, nargs="+", default=[5, 8])
    p.add_argument("--repetitions", type=int, nargs="+", default=[1, 5, 20, 50, 100, 200, 250])
    p.add_argument("--cell-loss", type=float, nargs="+", default=[0.0, 0.2])
    args = p.parse_args()
    if not (0 < args.retained <= args.k < args.width):
        p.error("Require 0 < retained <= k < width")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                         for k, v in vars(args).items()}, indent=2) + "\n")
    rows = []
    for n in args.roles:
        for loss in args.cell_loss:
            for reps in args.repetitions:
                rng = np.random.default_rng(args.seed + n * 100000 + int(loss * 1000) * 1000 + reps)
                exact, bit = simulate(rng, n, args.k, args.retained, reps, loss,
                                      args.trials, args.batch)
                survival = (args.retained / args.k) ** (n - 1) * (1 - loss)
                # Union bound on any missing target coordinate, over random
                # matchings and independent cell losses, in an isolated record.
                failure_bound = min(1.0, args.k * (1 - survival) ** reps)
                rows.append({"roles": n, "cell_loss": loss, "matchings": reps,
                             "writes_per_association": args.k * reps,
                             "full_outer_product_writes": args.k ** n,
                             "trials": args.trials, "exact_recovery": exact,
                             "target_bit_recall": bit,
                             "failure_probability_union_bound": failure_bound})
                print(f"n={n} loss={loss:g} matchings={reps}: exact={exact:.4f}", flush=True)
    write_csv(args.output / "summary.csv", rows)
    fig, axs = plt.subplots(1, len(args.roles), figsize=(4.8 * len(args.roles), 3.8), layout="constrained")
    for ax, n in zip(np.atleast_1d(axs), args.roles):
        for loss, style in ((0.0, "-o"), (0.2, "--s")):
            subset = [r for r in rows if r["roles"] == n and r["cell_loss"] == loss]
            ax.plot([r["writes_per_association"] for r in subset],
                    [r["exact_recovery"] for r in subset], style,
                    label=f"{int(loss*100)}% write loss")
        ax.set_xscale("log")
        ax.set_ylim(-.04, 1.04)
        ax.set_xlabel("Sparse cell writes per association")
        ax.set_ylabel("Full target-vector recovery")
        ax.set_title(f"{n}-way; {args.retained} of {args.k} cue bits retained")
        ax.legend(frameon=False)
    fig.savefig(args.output / "coverage.png", dpi=180)
    plt.close(fig)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
