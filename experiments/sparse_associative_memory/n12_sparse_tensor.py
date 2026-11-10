#!/usr/bin/env python3
"""Actual 12-way sparse tensor cells: eleven cues recover the missing role."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sparse_write_load_probe import build_edges
from sparse_tensor_cells import read_scores, topk
from trit_experiment import make_data


def aggregate_byte_coordinates(edges, values):
    """Store an n-byte coordinate per cell, so n may exceed ten roles."""
    coordinates, inverse = np.unique(edges, axis=0, return_inverse=True)
    counter = np.bincount(inverse, weights=values).astype(np.int32)
    positive = np.bincount(inverse, weights=(values > 0).astype(np.int8)) > 0
    negative = np.bincount(inverse, weights=(values < 0).astype(np.int8)) > 0
    flags = positive.astype(np.uint8) | (negative.astype(np.uint8) << 1)
    return coordinates, counter, flags


def signed_active_list(pos, sign):
    return [{"position": int(p), "trit": int(s)} for p, s in zip(pos, sign)]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("n12_sparse_tensor_results"))
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--roles", type=int, default=12)
    p.add_argument("--load", type=int, default=1600)
    p.add_argument("--matchings", type=int, default=100)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--queries", type=int, default=64)
    p.add_argument("--cell-loss", type=float, default=0.2)
    args = p.parse_args()
    if args.roles < 2 or args.roles > 32:
        p.error("Require 2 <= roles <= 32 for this implementation")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                         for k, v in vars(args).items()}, indent=2) + "\n")
    raw, memory = [], []
    example = None
    for rep in range(args.reps):
        rng = np.random.default_rng(args.seed + args.roles * 100000 + rep)
        pos, sign, dense = make_data(rng, args.load, args.roles, 64, 5)
        edges, values = build_edges(pos, sign, args.matchings, rng, 0.0)
        coordinates, counter, flags = aggregate_byte_coordinates(edges, values)
        # Validate the materialized counter against its edge list.
        direct = read_scores(edges, values, dense[0], args.roles - 1)
        materialized = read_scores(coordinates, counter, dense[0], args.roles - 1)
        assert np.array_equal(direct, materialized)
        memory.append({"rep": rep, "roles": args.roles, "associations": args.load,
                       "matchings": args.matchings, "attempted_writes": len(edges),
                       "occupied_cells": len(coordinates),
                       "counter_payload_bytes": coordinates.nbytes + counter.nbytes,
                       "clipped_payload_bytes": coordinates.nbytes + flags.nbytes,
                       "coordinate_bytes_per_cell": args.roles})
        del edges, values
        keep = rng.random(len(coordinates)) >= args.cell_loss
        coordinates, counter, flags = coordinates[keep], counter[keep], flags[keep]
        clipped = np.where(flags == 1, 1, np.where(flags == 2, -1, 0)).astype(np.int8)
        selected = rng.choice(args.load, min(args.queries, args.load), replace=False)
        for row in selected:
            target = args.roles - 1
            truth = dict(zip(pos[row, target].tolist(), sign[row, target].tolist()))
            for erased in (0, 1):
                cue = dense[row].copy()
                if erased:
                    for role in range(args.roles - 1):
                        gone = rng.choice(pos[row, role], erased, replace=False)
                        cue[role, gone] = 0
                for kind, cells in (("counter", counter), ("clipped_trit", clipped)):
                    score = read_scores(coordinates, cells, cue, target)
                    pred = topk(score, 5, rng)
                    raw.append({"rep": rep, "row": int(row), "cell_kind": kind,
                                "erased_per_cue": erased, "exact": int(pred == truth),
                                "support_exact": int(set(pred) == set(truth))})
                    if example is None and rep == 0 and erased == 0 and kind == "counter":
                        example = {"cue_roles": list(range(args.roles - 1)),
                                   "cue_vectors": [signed_active_list(pos[row, role], sign[row, role])
                                                   for role in range(args.roles - 1)],
                                   "missing_role": target,
                                   "predicted_vector": signed_active_list(
                                       np.array(sorted(pred)), np.array([pred[p] for p in sorted(pred)])),
                                   "true_vector": signed_active_list(pos[row, target], sign[row, target]),
                                   "exact": pred == truth}
        print(f"Finished repetition {rep + 1}/{args.reps}", flush=True)
    write_csv(args.output / "memory.csv", memory)
    write_csv(args.output / "raw.csv", raw)
    summary = []
    for kind in ("counter", "clipped_trit"):
        for erased in (0, 1):
            subset = [r for r in raw if r["cell_kind"] == kind and r["erased_per_cue"] == erased]
            rep_means = [np.mean([r["exact"] for r in subset if r["rep"] == rep])
                         for rep in range(args.reps)]
            summary.append({"cell_kind": kind, "erased_per_cue": erased,
                            "queries": len(subset), "exact": float(np.mean(rep_means)),
                            "exact_se": float(np.std(rep_means, ddof=1) / np.sqrt(args.reps))})
    write_csv(args.output / "summary.csv", summary)
    (args.output / "example_query.json").write_text(json.dumps(example, indent=2) + "\n")
    for row in summary:
        print(f"{row['cell_kind']} erased={row['erased_per_cue']}: exact={row['exact']:.4f}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
