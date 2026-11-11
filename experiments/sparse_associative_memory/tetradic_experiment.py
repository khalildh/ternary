#!/usr/bin/env python3
"""Reproducible sparse N-way associative-memory experiment.

Run: python tetradic_experiment.py --output results
Dependencies: numpy, matplotlib.  Python 3.11+.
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


def patterns(rng: np.random.Generator, count: int, roles: int, width: int, k: int) -> np.ndarray:
    """Independent, uniformly sampled fixed-weight vectors, as sorted active indices."""
    return np.sort(np.argsort(rng.random((count, roles, width)), axis=2)[:, :, :k], axis=2).astype(np.int16)


def bits_from_indices(x: np.ndarray, width: int) -> np.ndarray:
    out = np.zeros((*x.shape[:2], width), dtype=np.uint8)
    rows = np.arange(x.shape[0])[:, None, None]
    roles = np.arange(x.shape[1])[None, :, None]
    out[rows, roles, x] = 1
    return out


def recall(x: np.ndarray, bits: np.ndarray, cue: list[np.ndarray], target: int,
           rng: np.random.Generator, excluded: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact tensor contraction, evaluated without materializing the dense tensor.

    M = sum_p x[p,0] outer ... outer x[p,R-1].  The contraction is
    sum_p x[p,target] * product_{r!=target} <cue[r], x[p,r]>.
    """
    n, roles, k = x.shape
    weights = np.ones(n, dtype=np.int64)
    for role in range(roles):
        if role != target:
            weights *= bits[:, role, cue[role]].sum(axis=1, dtype=np.int64)
    scores = np.bincount(x[:, target].reshape(-1),
                         weights=np.repeat(weights, k), minlength=bits.shape[2]).astype(np.int64)
    # Independent random tie priority; scores themselves remain exact integers.
    predicted = np.lexsort((rng.random(bits.shape[2]), -scores))[:k]
    if excluded is None:
        cross = scores
    else:
        own = np.zeros(bits.shape[2], dtype=np.int64)
        own[x[excluded, target]] = weights[excluded]
        cross = scores - own
    return predicted, scores, cross


def swap_noise(cue: np.ndarray, width: int, swaps: int, rng: np.random.Generator) -> np.ndarray:
    if swaps == 0:
        return cue.copy()
    keep = rng.choice(cue, len(cue) - swaps, replace=False)
    off = np.setdiff1d(np.arange(width), cue, assume_unique=True)
    add = rng.choice(off, swaps, replace=False)
    return np.sort(np.concatenate((keep, add))).astype(np.int16)


def trial(x: np.ndarray, bits: np.ndarray, row: int, target: int,
          swaps: int, rng: np.random.Generator) -> dict:
    n, roles, k = x.shape
    cue = [swap_noise(x[row, r], bits.shape[2], swaps, rng) for r in range(roles)]
    pred, scores, cross = recall(x, bits, cue, target, rng, excluded=row)
    truth = x[row, target]
    truth_mask = np.zeros(bits.shape[2], dtype=bool)
    truth_mask[truth] = True
    own_signal = (k - swaps) ** (roles - 1)
    false_max = int(cross[~truth_mask].max())
    # Exact cue collision: another stored relation matches every uncorrupted cue vector.
    collisions = 0
    if swaps == 0:
        match = np.ones(n, dtype=bool)
        for r in range(roles):
            if r != target:
                match &= np.all(x[:, r] == cue[r], axis=1)
        match[row] = False
        collisions = int(match.sum())
    return {
        "exact": int(np.array_equal(np.sort(pred), truth)),
        "bit_recall": int(np.isin(truth, pred).sum()) / k,
        "false_to_signal": false_max / own_signal if own_signal else float("nan"),
        "margin": int(scores[truth].min() - scores[~truth_mask].max()),
        "collision": int(collisions > 0),
    }


def summarize(values: list[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0


def run_sweep(args, out: Path) -> tuple[list[dict], list[dict]]:
    raw, summary = [], []
    for roles in args.roles:
        for rep in range(args.reps):
            rng = np.random.default_rng(args.seed + 100_000 * roles + rep)
            full = patterns(rng, max(args.loads), roles, args.width, args.k)
            for load in args.loads:
                x = full[:load]
                bits = bits_from_indices(x, args.width)
                q = min(args.queries, load)
                chosen = rng.choice(load, q, replace=False)
                for swaps in args.noise:
                    for row in chosen:
                        for target in range(roles):
                            result = trial(x, bits, int(row), target, swaps, rng)
                            raw.append({"roles": roles, "rep": rep, "load": load,
                                        "swaps": swaps, "row": int(row), "target": target, **result})
    for roles in args.roles:
        for load in args.loads:
            for swaps in args.noise:
                subset = [r for r in raw if r["roles"] == roles and r["load"] == load and r["swaps"] == swaps]
                record = {"roles": roles, "load": load, "swaps": swaps,
                          "queries": len(subset), "reps": args.reps}
                for metric in ("exact", "bit_recall", "false_to_signal", "margin", "collision"):
                    # Repetition is the unit for the standard error.
                    rep_means = [np.mean([r[metric] for r in subset if r["rep"] == rep]) for rep in range(args.reps)]
                    record[metric], record[metric + "_se"] = summarize(rep_means)
                summary.append(record)
    write_csv(out / "sweep_raw.csv", raw)
    write_csv(out / "sweep_summary.csv", summary)
    return raw, summary


def controlled_overlap(args, out: Path) -> list[dict]:
    """One target and three competing relations sharing h of k bits in every cue role.

    Competing target is disjoint from the target. h=k uses one competitor,
    since any further competitor would duplicate the whole relation.
    """
    rows = []
    for roles in args.roles:
        for h in range(args.k + 1):
            for rep in range(args.stress_reps):
                rng = np.random.default_rng(args.seed + 1_000_000 + roles * 100_000 + h * 10_000 + rep)
                base = patterns(rng, 1, roles, args.width, args.k)[0]
                target = roles - 1
                off_target = np.setdiff1d(np.arange(args.width), base[target])
                competing_target = np.sort(rng.choice(off_target, args.k, replace=False))
                competitors = []
                for j in range(1 if h == args.k else 3):
                    other = np.empty_like(base)
                    for r in range(roles - 1):
                        held = rng.choice(base[r], h, replace=False)
                        outside = np.setdiff1d(np.arange(args.width), base[r])
                        added = rng.choice(outside, args.k - h, replace=False)
                        other[r] = np.sort(np.concatenate((held, added)))
                    other[target] = competing_target
                    competitors.append(other)
                x = np.stack([base, *competitors])
                bits = bits_from_indices(x, args.width)
                result = trial(x, bits, 0, target, 0, rng)
                rows.append({"roles": roles, "shared_bits_per_cue": h,
                             "competitors": len(competitors), "rep": rep, **result})
    write_csv(out / "controlled_overlap_raw.csv", rows)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(summary: list[dict], stress: list[dict], args, out: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = {3: "#db6b32", 4: "#2563a6", 5: "#298662"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.7), layout="constrained")
    for roles in args.roles:
        sub = [r for r in summary if r["roles"] == roles and r["swaps"] == 0]
        x = np.array([r["load"] for r in sub])
        for ax, metric, ylabel in zip(axs,
                                      ("exact", "false_to_signal", "margin"),
                                      ("Exact vector recovery", "Max false score / own signal", "Min true score - max false score")):
            y = np.array([r[metric] for r in sub])
            se = np.array([r[metric + "_se"] for r in sub])
            ax.plot(x, y, "o-", label=f"{roles}-way", color=colors[roles])
            ax.fill_between(x, y - 1.96 * se, y + 1.96 * se, color=colors[roles], alpha=.13)
            ax.set_xscale("log")
            ax.set_xticks(args.loads)
            ax.set_xticklabels([f"{v/1000:g}k" if v >= 1000 else str(v)
                                for v in args.loads], rotation=35, ha="right")
            ax.minorticks_off()
            ax.set_xlabel("Stored associations")
            ax.set_ylabel(ylabel)
    axs[0].set_ylim(-.03, 1.03)
    axs[0].legend(frameon=False)
    fig.savefig(out / "capacity_interference.png", dpi=180)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for load in (args.loads[len(args.loads)//2], args.loads[-1]):
        for roles in args.roles:
            sub = [r for r in summary if r["roles"] == roles and r["load"] == load]
            x = [r["swaps"] for r in sub]
            for ax, metric in zip(axs, ("exact", "bit_recall")):
                ax.errorbar(x, [r[metric] for r in sub],
                            yerr=[1.96 * r[metric + "_se"] for r in sub],
                            marker="o", capsize=2, color=colors[roles],
                            linestyle="-" if load == args.loads[-1] else "--",
                            label=f"{roles}-way, {load} stored")
    for ax, label in zip(axs, ("Exact vector recovery", "Fraction of target bits recovered")):
        ax.set_xlabel("Bits swapped in each cue")
        ax.set_ylabel(label)
        ax.set_ylim(-.04, 1.04)
        ax.set_xticks(args.noise)
    axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "noise_recovery.png", dpi=180)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for roles in args.roles:
        xs, exact, ratio = [], [], []
        for h in range(args.k + 1):
            subset = [r for r in stress if r["roles"] == roles and r["shared_bits_per_cue"] == h]
            xs.append(h)
            exact.append(np.mean([r["exact"] for r in subset]))
            ratio.append(np.mean([r["false_to_signal"] for r in subset]))
        axs[0].plot(xs, exact, "o-", color=colors[roles], label=f"{roles}-way")
        axs[1].plot(xs, ratio, "o-", color=colors[roles], label=f"{roles}-way")
    axs[0].set_ylabel("Exact vector recovery")
    axs[0].set_ylim(-.04, 1.04)
    axs[1].set_ylabel("Max false score / own signal")
    axs[1].axhline(1, color="gray", linewidth=1, linestyle=":")
    for ax in axs:
        ax.set_xlabel("Shared bits in every cue vector")
        ax.set_xticks(range(args.k + 1))
    axs[0].legend(frameon=False)
    fig.savefig(out / "controlled_overlap.png", dpi=180)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--stress-reps", type=int, default=100)
    p.add_argument("--queries", type=int, default=64)
    p.add_argument("--loads", type=int, nargs="+", default=[25, 100, 400, 1600, 6400, 12800, 25600])
    p.add_argument("--noise", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--roles", type=int, nargs="+", default=[3, 4],
                   help="Model orders to compare; e.g. --roles 4 5")
    args = p.parse_args()
    if not (0 <= min(args.noise) and max(args.noise) <= args.k < args.width):
        p.error("Require 0 <= noise <= k < width")
    args.loads = sorted(set(args.loads))
    args.noise = sorted(set(args.noise))
    args.roles = sorted(set(args.roles))
    if not args.roles or any(r not in (3, 4, 5) for r in args.roles):
        p.error("Supported roles: 3, 4, 5")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                          for k, v in vars(args).items()}, indent=2) + "\n")
    _, summary = run_sweep(args, args.output)
    stress = controlled_overlap(args, args.output)
    plot_results(summary, stress, args, args.output)
    print(f"Wrote results to {args.output}")


if __name__ == "__main__":
    main()
