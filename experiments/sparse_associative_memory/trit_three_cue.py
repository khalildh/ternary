#!/usr/bin/env python3
"""Five-way signed-memory retrieval of role 5 from only roles 1-3."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from trit_experiment import make_cues, make_data


def decode(score, k, ternary, rng):
    rank = np.abs(score) if ternary else score
    chosen = np.lexsort((rng.random(len(score)), -rank))[:k]
    values = np.sign(score[chosen]).astype(np.int8) if ternary else np.ones(k, dtype=np.int8)
    zeros = values == 0
    if zeros.any():
        values[zeros] = rng.choice(np.array([-1, 1], dtype=np.int8), zeros.sum())
    return dict(zip(chosen.tolist(), values.tolist()))


def score_three_cues(pos, sign, dense, cues, ternary):
    n, _, k = pos.shape
    weights = np.ones(n, dtype=np.int64)
    for role in (0, 1, 2):
        cue_pos, cue_sign = cues[role]
        cells = dense[:, role, cue_pos]
        weights *= (cells * cue_sign).sum(axis=1, dtype=np.int64) if ternary else (cells != 0).sum(axis=1, dtype=np.int64)
    if ternary:
        weights *= dense[:, 3, :].sum(axis=1, dtype=np.int64)
    else:
        weights *= k
    contribution = np.repeat(weights, k)
    if ternary:
        contribution *= sign[:, 4].reshape(-1)
    return np.bincount(pos[:, 4].reshape(-1), weights=contribution,
                       minlength=dense.shape[2]).astype(np.int64)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("trit_three_cue_results"))
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--queries", type=int, default=64)
    p.add_argument("--loads", nargs="+", type=int, default=[1600, 6400, 25600, 76800])
    args = p.parse_args()
    args.loads = sorted(set(args.loads))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                         for k, v in vars(args).items()}, indent=2) + "\n")
    raw = []
    for rep in range(args.reps):
        rng = np.random.default_rng(args.seed + 500000 + rep)
        full_pos, full_sign, full_dense = make_data(rng, max(args.loads), 5, 64, 5)
        for load in args.loads:
            pos, sign, dense = full_pos[:load], full_sign[:load], full_dense[:load]
            chosen_rows = rng.choice(load, min(load, args.queries), replace=False)
            for row in chosen_rows:
                for mode in ("clean", "swap1"):
                    cues = make_cues(pos, sign, int(row), 4, 64, mode, rng)
                    for model in ("bit", "trit"):
                        ternary = model == "trit"
                        score = score_three_cues(pos, sign, dense, cues, ternary)
                        pred = decode(score, 5, ternary, rng)
                        truth = {int(p): int(s) for p, s in zip(pos[row, 4], sign[row, 4])}
                        support_exact = int(set(pred) == set(truth))
                        if ternary:
                            exact = int(pred == truth)
                            global_sign_equivalent = int(support_exact and
                                                         (pred == truth or pred == {p: -v for p, v in truth.items()}))
                        else:
                            exact = support_exact
                            global_sign_equivalent = support_exact
                        raw.append({"rep": rep, "load": load, "row": int(row),
                                    "mode": mode, "model": model,
                                    "unknown_role_sign_sum": int(dense[row, 3].sum()),
                                    "exact": exact, "support_exact": support_exact,
                                    "up_to_global_sign": global_sign_equivalent})
        print(f"Finished repetition {rep + 1}/{args.reps}", flush=True)
    write_csv(args.output / "raw.csv", raw)
    summary = []
    for model in ("bit", "trit"):
        for load in args.loads:
            for mode in ("clean", "swap1"):
                subset = [r for r in raw if r["model"] == model and r["load"] == load and r["mode"] == mode]
                record = {"model": model, "load": load, "mode": mode,
                          "queries": len(subset), "reps": args.reps}
                for metric in ("exact", "support_exact", "up_to_global_sign"):
                    means = np.array([np.mean([r[metric] for r in subset if r["rep"] == rep])
                                      for rep in range(args.reps)])
                    record[metric] = float(means.mean())
                    record[metric + "_se"] = float(means.std(ddof=1) / np.sqrt(args.reps))
                summary.append(record)
    write_csv(args.output / "summary.csv", summary)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, mode in zip(axs, ("clean", "swap1")):
        for model, metric, label, style, color in (
            ("bit", "exact", "binary exact", "--o", "#777777"),
            ("trit", "exact", "trit exact", "-o", "#278662"),
            ("trit", "up_to_global_sign", "trit up to global sign", ":s", "#cc6b35"),
        ):
            subset = [r for r in summary if r["model"] == model and r["mode"] == mode]
            ax.plot([r["load"] for r in subset], [r[metric] for r in subset],
                    style, color=color, label=label)
        ax.set_title("Clean cues" if mode == "clean" else "One position swap per cue")
        ax.set_xscale("log")
        ax.set_xticks(args.loads)
        ax.set_xticklabels([f"{v/1000:g}k" for v in args.loads], rotation=25, ha="right")
        ax.minorticks_off()
        ax.set_ylim(-.04, 1.04)
        ax.set_xlabel("Stored associations")
        ax.set_ylabel("Exact vector recovery")
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(args.output / "three_cue_recovery.png", dpi=180)
    plt.close(fig)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
