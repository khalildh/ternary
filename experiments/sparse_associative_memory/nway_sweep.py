#!/usr/bin/env python3
"""General n-way associative-memory test: recover any 1 role from n-1 cues."""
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
from trit_experiment import evaluate, make_cues


def make_data_chunked(rng, count, roles, width, k, chunk=8192):
    """Draw independent fixed-weight supports and signs with bounded peak RAM."""
    pos = np.empty((count, roles, k), dtype=np.int16)
    sign = np.empty((count, roles, k), dtype=np.int8)
    dense = np.zeros((count, roles, width), dtype=np.int8)
    for start in range(0, count, chunk):
        end = min(start + chunk, count)
        pp = patterns(rng, end - start, roles, width, k)
        ss = rng.choice(np.array([-1, 1], dtype=np.int8), size=pp.shape)
        pos[start:end] = pp
        sign[start:end] = ss
        rows = np.arange(start, end)[:, None, None]
        dimensions = np.arange(roles)[None, :, None]
        dense[rows, dimensions, pp] = ss
    return pos, sign, dense


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    raw = []
    modes = ("clean", "swap2", "swap4", "flip1")
    for roles in args.roles:
        for rep in range(args.reps):
            rng = np.random.default_rng(args.seed + 100000 * roles + rep)
            all_pos, all_sign, all_dense = make_data_chunked(
                rng, max(args.loads), roles, args.width, args.k)
            for load in args.loads:
                pos, sign, dense = all_pos[:load], all_sign[:load], all_dense[:load]
                selected = rng.choice(load, min(args.queries, load), replace=False)
                for row in selected:
                    for target in range(roles):
                        for mode in modes:
                            cues = make_cues(pos, sign, int(row), target, args.width, mode, rng)
                            trit = evaluate(pos, sign, dense, cues, int(row), target, mode, True, rng)
                            raw.append({"model": "trit", "roles": roles, "rep": rep, "load": load,
                                        "row": int(row), "target": target, "mode": mode, **trit})
                            if mode != "flip1":
                                bit = evaluate(pos, sign, dense, cues, int(row), target, mode, False, rng)
                                raw.append({"model": "bit", "roles": roles, "rep": rep, "load": load,
                                            "row": int(row), "target": target, "mode": mode, **bit})
            print(f"Finished {roles}-way repetition {rep + 1}/{args.reps}", flush=True)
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
                    record = {"model": model, "roles": roles, "load": load, "mode": mode,
                              "queries": len(subset), "reps": args.reps}
                    for metric in ("exact", "support_exact", "false_to_signal", "margin"):
                        means = np.array([np.mean([r[metric] for r in subset if r["rep"] == rep])
                                          for rep in range(args.reps)])
                        record[metric] = float(means.mean())
                        record[metric + "_se"] = float(means.std(ddof=1) / np.sqrt(args.reps))
                    summary.append(record)
    write_csv(args.output / "summary.csv", summary)
    return summary


def plot(summary, args):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"bit": "#777777", "trit": "#247e71"}
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    for ax, mode in zip(axs, ("clean", "swap2", "swap4")):
        for model in ("bit", "trit"):
            rows = [r for r in summary if r["model"] == model and r["mode"] == mode
                    and r["load"] == args.loads[-1]]
            ax.errorbar([r["roles"] for r in rows], [r["exact"] for r in rows],
                        yerr=[1.96 * r["exact_se"] for r in rows], marker="o",
                        capsize=2, color=colors[model], label=model)
        ax.set_title(f"{mode}: {args.loads[-1]:,} stored")
        ax.set_xlabel("Number of roles n")
        ax.set_xticks(args.roles)
        ax.set_ylim(-.04, 1.04)
        ax.set_ylabel("Exact missing-vector recovery")
    axs[0].legend(frameon=False)
    fig.savefig(args.output / "recovery_vs_n.png", dpi=180)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, model in zip(axs, ("bit", "trit")):
        grid = np.array([[next(r["exact"] for r in summary if r["model"] == model
                               and r["roles"] == n and r["load"] == load and r["mode"] == "swap2")
                          for n in args.roles] for load in args.loads])
        im = ax.imshow(grid, origin="lower", aspect="auto", vmin=0, vmax=1, cmap="viridis")
        ax.set_title(f"{model}: two swaps per cue")
        ax.set_xticks(range(len(args.roles)), args.roles)
        ax.set_yticks(range(len(args.loads)), [f"{x/1000:g}k" for x in args.loads])
        ax.set_xlabel("Number of roles n")
        ax.set_ylabel("Stored associations")
        for i in range(len(args.loads)):
            for j in range(len(args.roles)):
                ax.text(j, i, f"{grid[i,j]:.2f}", ha="center", va="center",
                        color="white" if grid[i,j] < .6 else "black", fontsize=8)
    fig.colorbar(im, ax=axs, label="Exact recovery", shrink=.8)
    fig.savefig(args.output / "noise_heatmap.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
    for model in ("bit", "trit"):
        rows = [r for r in summary if r["model"] == model and r["mode"] == "clean"
                and r["load"] == args.loads[-1]]
        ax.plot([r["roles"] for r in rows], [r["false_to_signal"] for r in rows],
                "o-", label=model, color=colors[model])
    ax.set_yscale("log")
    ax.set_xticks(args.roles)
    ax.set_xlabel("Number of roles n")
    ax.set_ylabel("Max false score / own signal")
    ax.legend(frameon=False)
    fig.savefig(args.output / "interference_vs_n.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("nway_results"))
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--queries", type=int, default=16)
    p.add_argument("--roles", type=int, nargs="+", default=[3, 4, 5, 6, 7, 8])
    p.add_argument("--loads", type=int, nargs="+", default=[1600, 6400, 25600, 76800])
    args = p.parse_args()
    args.loads = sorted(set(args.loads))
    args.roles = sorted(set(args.roles))
    if args.k < 4 or args.k >= args.width or args.reps < 2 or min(args.loads) < 1:
        p.error("Require 4 <= k < width, two or more repetitions, and positive loads")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                         for k, v in vars(args).items()}, indent=2) + "\n")
    summary = run(args)
    plot(summary, args)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
