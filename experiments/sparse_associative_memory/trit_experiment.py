#!/usr/bin/env python3
"""Seeded 3-, 4-, and 5-way sparse ternary associative-memory benchmark.

Trits are {-1, 0, +1}; exactly k positions per vector are nonzero. Stores
signed outer products, retrieves top-k absolute scores and their signs.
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

from tetradic_experiment import patterns


def make_data(rng, count, roles, width, k):
    pos = patterns(rng, count, roles, width, k)
    sign = rng.choice(np.array([-1, 1], dtype=np.int8), size=pos.shape)
    dense = np.zeros((count, roles, width), dtype=np.int8)
    dense[np.arange(count)[:, None, None], np.arange(roles)[None, :, None], pos] = sign
    return pos, sign, dense


def make_cues(pos, sign, row, target, width, mode, rng):
    roles, k = pos.shape[1:]
    result = []
    for role in range(roles):
        if role == target:
            result.append(None)
            continue
        p = pos[row, role].copy()
        s = sign[row, role].copy()
        if mode.startswith("swap"):
            changes = int(mode[-1])
            removed = rng.choice(k, changes, replace=False)
            keep = np.ones(k, dtype=bool)
            keep[removed] = False
            outside = np.setdiff1d(np.arange(width), p, assume_unique=True)
            new_p = rng.choice(outside, changes, replace=False)
            new_s = rng.choice(np.array([-1, 1], dtype=np.int8), changes)
            p = np.concatenate((p[keep], new_p))
            s = np.concatenate((s[keep], new_s))
        elif mode.startswith("flip"):
            changes = int(mode[-1])
            s[rng.choice(k, changes, replace=False)] *= -1
        order = np.argsort(p)
        result.append((p[order], s[order]))
    return result


def scores(pos, sign, dense, cues, target, ternary):
    n, roles, k = pos.shape
    weights = np.ones(n, dtype=np.int64)
    for role in range(roles):
        if role == target:
            continue
        cue_pos, cue_sign = cues[role]
        cells = dense[:, role, cue_pos]
        if ternary:
            weights *= (cells * cue_sign).sum(axis=1, dtype=np.int64)
        else:
            weights *= (cells != 0).sum(axis=1, dtype=np.int64)
    contributions = np.repeat(weights, k)
    if ternary:
        contributions = contributions * sign[:, target].reshape(-1)
    result = np.bincount(pos[:, target].reshape(-1), weights=contributions,
                         minlength=dense.shape[2]).astype(np.int64)
    return result, weights


def evaluate(pos, sign, dense, cues, row, target, mode, ternary, rng):
    k = pos.shape[2]
    sc, weights = scores(pos, sign, dense, cues, target, ternary)
    priority = rng.random(dense.shape[2])
    rank_score = np.abs(sc) if ternary else sc
    chosen = np.lexsort((priority, -rank_score))[:k]
    truth_pos = pos[row, target]
    truth_sign = sign[row, target]
    support_hits = np.isin(truth_pos, chosen)
    support_exact = int(support_hits.all())
    if ternary:
        predicted_sign = np.sign(sc[chosen]).astype(np.int8)
        predicted_sign[predicted_sign == 0] = rng.choice(
            np.array([-1, 1], dtype=np.int8), size=(predicted_sign == 0).sum())
        predicted = dict(zip(chosen.tolist(), predicted_sign.tolist()))
        signed_hits = sum(predicted.get(int(p)) == int(s) for p, s in zip(truth_pos, truth_sign))
        exact = int(signed_hits == k)
        aligned_true = sc[truth_pos] * truth_sign
        false_score = np.abs(sc)
    else:
        signed_hits = int(support_hits.sum())
        exact = support_exact
        aligned_true = sc[truth_pos]
        false_score = sc
    mask = np.ones(dense.shape[2], dtype=bool)
    mask[truth_pos] = False
    swaps = int(mode[-1]) if mode.startswith("swap") else 0
    flips = int(mode[-1]) if mode.startswith("flip") else 0
    own_signal = (k - swaps - 2 * flips) ** (pos.shape[1] - 1) if ternary else (k - swaps) ** (pos.shape[1] - 1)
    # The margin compares signed truth evidence with strongest false magnitude.
    return {"exact": exact, "support_exact": support_exact,
            "signed_recall": signed_hits / k,
            "support_recall": int(support_hits.sum()) / k,
            "false_to_signal": float(false_score[mask].max()) / own_signal,
            "margin": int(aligned_true.min() - false_score[mask].max())}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    raw = []
    modes = ("clean", "swap1", "swap2", "flip1", "flip2")
    for roles in args.roles:
        for rep in range(args.reps):
            rng = np.random.default_rng(args.seed + 100000 * roles + rep)
            full_pos, full_sign, full_dense = make_data(rng, max(args.loads), roles, args.width, args.k)
            for load in args.loads:
                pos = full_pos[:load]
                sign = full_sign[:load]
                dense = full_dense[:load]
                chosen_rows = rng.choice(load, min(load, args.queries), replace=False)
                for row in chosen_rows:
                    for target in range(roles):
                        for mode in modes:
                            cues = make_cues(pos, sign, int(row), target, args.width, mode, rng)
                            trit = evaluate(pos, sign, dense, cues, int(row), target, mode, True, rng)
                            raw.append({"model": "trit", "roles": roles, "rep": rep,
                                        "load": load, "row": int(row), "target": target,
                                        "mode": mode, **trit})
                            if mode in ("clean", "swap1", "swap2"):
                                bit = evaluate(pos, sign, dense, cues, int(row), target, mode, False, rng)
                                raw.append({"model": "bit", "roles": roles, "rep": rep,
                                            "load": load, "row": int(row), "target": target,
                                            "mode": mode, **bit})
            print(f"Finished {roles}-way, repetition {rep + 1}/{args.reps}", flush=True)
    write_csv(args.output / "raw.csv", raw)
    summary = []
    for model in ("bit", "trit"):
        for roles in args.roles:
            for load in args.loads:
                for mode in modes:
                    subset = [r for r in raw if r["model"] == model and r["roles"] == roles
                              and r["load"] == load and r["mode"] == mode]
                    if not subset:
                        continue
                    record = {"model": model, "roles": roles, "load": load,
                              "mode": mode, "queries": len(subset), "reps": args.reps}
                    for metric in ("exact", "support_exact", "signed_recall",
                                   "support_recall", "false_to_signal", "margin"):
                        means = np.array([np.mean([r[metric] for r in subset if r["rep"] == rep])
                                          for rep in range(args.reps)])
                        record[metric] = float(means.mean())
                        record[metric + "_se"] = float(means.std(ddof=1) / np.sqrt(args.reps))
                    summary.append(record)
    write_csv(args.output / "summary.csv", summary)
    return summary


def plot(summary, args):
    colors = {3: "#d86936", 4: "#2662aa", 5: "#278662"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for roles in args.roles:
        for model, style in (("bit", "--"), ("trit", "-")):
            s = [r for r in summary if r["roles"] == roles and r["model"] == model and r["mode"] == "clean"]
            x = [r["load"] for r in s]
            label = f"{roles}-way {model}"
            axs[0].plot(x, [r["support_exact"] for r in s], style + "o", color=colors[roles], label=label)
            axs[1].plot(x, [r["exact"] for r in s], style + "o", color=colors[roles], label=label)
    for ax, title in zip(axs, ("Exact support", "Exact vector, including trit signs")):
        ax.set_xscale("log")
        ax.set_xticks(args.loads)
        ax.set_xticklabels([f"{v/1000:g}k" if v >= 1000 else str(v)
                            for v in args.loads], rotation=30, ha="right")
        ax.minorticks_off()
        ax.set_ylim(-.04, 1.04)
        ax.set_xlabel("Stored associations")
        ax.set_ylabel(title)
    axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(args.output / "capacity.png", dpi=180)
    plt.close(fig)

    fig, axs = plt.subplots(1, len(args.roles), figsize=(4.2 * len(args.roles), 3.8), layout="constrained")
    for ax, roles in zip(np.atleast_1d(axs), args.roles):
        for model, style in (("bit", "--"), ("trit", "-")):
            s = [r for r in summary if r["roles"] == roles and r["load"] == args.loads[-1]
                 and r["model"] == model and r["mode"] in ("clean", "swap1", "swap2")]
            ax.plot(range(3), [r["exact"] for r in s], style + "o",
                    color=colors[roles] if model == "trit" else "#777777", label=model)
        ax.set_title(f"{roles}-way at {args.loads[-1]:,} stored")
        ax.set_xticks(range(3), ("clean", "1 swap", "2 swaps"))
        ax.set_ylim(-.04, 1.04)
        ax.set_ylabel("Exact vector recovery")
        ax.legend(frameon=False)
    fig.savefig(args.output / "position_noise.png", dpi=180)
    plt.close(fig)

    fig, axs = plt.subplots(1, len(args.roles), figsize=(4.2 * len(args.roles), 3.8), layout="constrained")
    for ax, roles in zip(np.atleast_1d(axs), args.roles):
        for load, style in ((args.loads[len(args.loads)//2], "--"), (args.loads[-1], "-")):
            s = [r for r in summary if r["roles"] == roles and r["load"] == load
                 and r["model"] == "trit" and r["mode"] in ("clean", "flip1", "flip2")]
            ax.plot(range(3), [r["exact"] for r in s], style + "o",
                    color=colors[roles], label=f"{load:,} stored")
        ax.set_title(f"{roles}-way trits")
        ax.set_xticks(range(3), ("clean", "1 sign flip", "2 sign flips"))
        ax.set_ylim(-.04, 1.04)
        ax.set_ylabel("Exact vector recovery")
        ax.legend(frameon=False)
    fig.savefig(args.output / "sign_noise.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("trit_results"))
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--queries", type=int, default=32)
    p.add_argument("--roles", type=int, nargs="+", default=[3, 4, 5])
    p.add_argument("--loads", type=int, nargs="+", default=[400, 1600, 6400, 25600, 76800])
    args = p.parse_args()
    args.loads = sorted(set(args.loads))
    args.roles = sorted(set(args.roles))
    if args.k < 2 or args.width <= args.k or args.reps < 2 or not args.loads:
        p.error("Require 2 <= k < width, at least two repetitions, and positive loads")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                         for k, v in vars(args).items()}, indent=2) + "\n")
    summary = run(args)
    plot(summary, args)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
