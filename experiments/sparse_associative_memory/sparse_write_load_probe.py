#!/usr/bin/env python3
"""Small loaded-memory test for sparse matching writes and cue erasures."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from trit_experiment import make_data


def build_edges(pos, sign, matchings, rng, cell_loss):
    count, roles, k = pos.shape
    edges = np.empty((count * matchings * k, roles), dtype=np.uint8)
    values = np.empty(count * matchings * k, dtype=np.int8)
    for m in range(matchings):
        perm = np.argsort(rng.random((count, roles, k)), axis=2)
        selected_pos = np.take_along_axis(pos, perm, axis=2)
        selected_sign = np.take_along_axis(sign, perm, axis=2)
        start, end = m * count * k, (m + 1) * count * k
        edges[start:end] = selected_pos.transpose(0, 2, 1).reshape(-1, roles)
        values[start:end] = selected_sign.transpose(0, 2, 1).prod(axis=2).reshape(-1).astype(np.int8)
    if cell_loss:
        keep = rng.random(len(values)) >= cell_loss
        edges, values = edges[keep], values[keep]
    return edges, values


def query(edges, values, cue, target, k, rng):
    weighted = values.astype(np.int16)
    for role in range(cue.shape[0]):
        if role != target:
            weighted *= cue[role, edges[:, role]]
    scores = np.bincount(edges[:, target], weights=weighted,
                         minlength=cue.shape[1]).astype(np.int64)
    positions = np.lexsort((rng.random(cue.shape[1]), -np.abs(scores)))[:k]
    signs = np.sign(scores[positions]).astype(np.int8)
    zeros = signs == 0
    if zeros.any():
        signs[zeros] = rng.choice(np.array([-1, 1], dtype=np.int8), zeros.sum())
    return dict(zip(positions.tolist(), signs.tolist()))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("sparse_write_load_results"))
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--load", type=int, default=1600)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--queries", type=int, default=16)
    p.add_argument("--cell-loss", type=float, default=0.2)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                         for k, v in vars(args).items()}, indent=2) + "\n")
    raw = []
    for roles, matchings in ((5, 50), (8, 250)):
        for rep in range(args.reps):
            rng = np.random.default_rng(args.seed + 100000 * roles + rep)
            pos, sign, dense = make_data(rng, args.load, roles, 64, 5)
            edges, values = build_edges(pos, sign, matchings, rng, args.cell_loss)
            selected = rng.choice(args.load, args.queries, replace=False)
            for row in selected:
                for erased in (0, 2):
                    cue = dense[row].copy()
                    for role in range(roles - 1):
                        if erased:
                            gone = rng.choice(pos[row, role], erased, replace=False)
                            cue[role, gone] = 0
                    pred = query(edges, values, cue, roles - 1, 5, rng)
                    truth = dict(zip(pos[row, roles - 1].tolist(),
                                     sign[row, roles - 1].tolist()))
                    raw.append({"roles": roles, "matchings": matchings,
                                "writes_per_association": 5 * matchings,
                                "rep": rep, "row": int(row), "erased_per_cue": erased,
                                "surviving_edges": len(edges),
                                "exact": int(pred == truth),
                                "support_exact": int(set(pred) == set(truth))})
            print(f"Finished {roles}-way repetition {rep+1}/{args.reps}", flush=True)
    write_csv(args.output / "raw.csv", raw)
    summary = []
    for roles, matchings in ((5, 50), (8, 250)):
        for erased in (0, 2):
            sub = [r for r in raw if r["roles"] == roles and r["erased_per_cue"] == erased]
            exact_by_rep = [np.mean([r["exact"] for r in sub if r["rep"] == rep]) for rep in range(args.reps)]
            summary.append({"roles": roles, "matchings": matchings,
                            "writes_per_association": 5 * matchings,
                            "stored_associations": args.load, "cell_loss": args.cell_loss,
                            "erased_per_cue": erased, "queries": len(sub),
                            "exact": float(np.mean(exact_by_rep)),
                            "exact_se": float(np.std(exact_by_rep, ddof=1) / np.sqrt(args.reps))})
    write_csv(args.output / "summary.csv", summary)
    for row in summary:
        print(f"n={row['roles']} erased={row['erased_per_cue']}: exact={row['exact']:.4f}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
