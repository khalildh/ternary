#!/usr/bin/env python3
"""Materialize sparse n-way tensor cells and measure their memory cost.

Uses 50 sparse matchings for 5-way, 250 for 8-way, at width 64/sparsity 5.
Stores sorted uint64 flattened addresses plus int32 counters or uint8
two-flag trit cells. Deletes 20% of occupied cells after aggregation.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sparse_write_load_probe import build_edges
from trit_experiment import make_data


def encode_coordinates(edges):
    keys = np.zeros(len(edges), dtype=np.uint64)
    for role in range(edges.shape[1]):
        keys = (keys << np.uint64(6)) | edges[:, role].astype(np.uint64)
    return keys


def aggregate(edges, values):
    flat = encode_coordinates(edges)
    keys, inverse = np.unique(flat, return_inverse=True)
    counter = np.bincount(inverse, weights=values).astype(np.int32)
    positive = np.bincount(inverse, weights=(values > 0).astype(np.int8)) > 0
    negative = np.bincount(inverse, weights=(values < 0).astype(np.int8)) > 0
    flags = positive.astype(np.uint8) | (negative.astype(np.uint8) << 1)
    return keys, counter, flags


def decode_coordinates(keys, roles):
    return np.stack([((keys >> np.uint64(6 * (roles - role - 1))) & np.uint64(63))
                     .astype(np.uint8) for role in range(roles)], axis=1)


def read_scores(coordinates, cells, cue, target):
    weight = cells.astype(np.int32)
    for role in range(cue.shape[0]):
        if role != target:
            weight *= cue[role, coordinates[:, role]]
    return np.bincount(coordinates[:, target], weights=weight,
                       minlength=cue.shape[1]).astype(np.int64)


def topk(scores, k, rng):
    chosen = np.lexsort((rng.random(len(scores)), -np.abs(scores)))[:k]
    sign = np.sign(scores[chosen]).astype(np.int8)
    zeros = sign == 0
    if zeros.any():
        sign[zeros] = rng.choice(np.array([-1, 1], dtype=np.int8), zeros.sum())
    return dict(zip(chosen.tolist(), sign.tolist()))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("sparse_tensor_cell_results"))
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--load", type=int, default=1600)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--queries", type=int, default=64)
    p.add_argument("--cell-loss", type=float, default=0.2)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                         for k, v in vars(args).items()}, indent=2) + "\n")
    data, memory = [], []
    for roles, matchings in ((5, 50), (8, 250)):
        for rep in range(args.reps):
            rng = np.random.default_rng(args.seed + 100000 * roles + rep)
            pos, sign, dense = make_data(rng, args.load, roles, 64, 5)
            edges, values = build_edges(pos, sign, matchings, rng, 0.0)
            keys, counter, flags = aggregate(edges, values)
            # Verify that aggregation preserves the additive tensor query.
            probe_cue = dense[0]
            raw_scores = read_scores(edges, values, probe_cue, roles - 1)
            all_coords = decode_coordinates(keys, roles)
            packed_scores = read_scores(all_coords, counter, probe_cue, roles - 1)
            assert np.array_equal(raw_scores, packed_scores)
            occupied = len(keys)
            memory.append({"roles": roles, "rep": rep, "associations": args.load,
                           "matchings": matchings, "attempted_writes": len(edges),
                           "occupied_cells": occupied,
                           "counter_payload_bytes": keys.nbytes + counter.nbytes,
                           "trit_payload_bytes": keys.nbytes + flags.nbytes,
                           "coordinate_cache_bytes": all_coords.nbytes,
                           "conflicted_cells": int((flags == 3).sum()),
                           "zero_counter_cells": int((counter == 0).sum())})
            del edges, values, all_coords
            keep = rng.random(occupied) >= args.cell_loss
            keys, counter, flags = keys[keep], counter[keep], flags[keep]
            coordinates = decode_coordinates(keys, roles)
            clipped = np.where(flags == 1, 1, np.where(flags == 2, -1, 0)).astype(np.int8)
            selected = rng.choice(args.load, min(args.queries, args.load), replace=False)
            for row in selected:
                for erased in (0, 2):
                    cue = dense[row].copy()
                    if erased:
                        for role in range(roles - 1):
                            gone = rng.choice(pos[row, role], erased, replace=False)
                            cue[role, gone] = 0
                    truth = dict(zip(pos[row, roles - 1].tolist(),
                                     sign[row, roles - 1].tolist()))
                    for kind, cells in (("counter", counter), ("clipped_trit", clipped)):
                        scores = read_scores(coordinates, cells, cue, roles - 1)
                        predicted = topk(scores, 5, rng)
                        data.append({"roles": roles, "rep": rep, "row": int(row),
                                     "cell_kind": kind, "erased_per_cue": erased,
                                     "exact": int(predicted == truth),
                                     "support_exact": int(set(predicted) == set(truth))})
            print(f"Finished {roles}-way repetition {rep + 1}/{args.reps}", flush=True)
    write_csv(args.output / "memory.csv", memory)
    write_csv(args.output / "raw.csv", data)
    summary = []
    for roles in (5, 8):
        for kind in ("counter", "clipped_trit"):
            for erased in (0, 2):
                subset = [r for r in data if r["roles"] == roles and r["cell_kind"] == kind
                          and r["erased_per_cue"] == erased]
                rep_means = [np.mean([r["exact"] for r in subset if r["rep"] == rep])
                             for rep in range(args.reps)]
                summary.append({"roles": roles, "cell_kind": kind,
                                "erased_per_cue": erased, "queries": len(subset),
                                "exact": float(np.mean(rep_means)),
                                "exact_se": float(np.std(rep_means, ddof=1) / np.sqrt(args.reps))})
    write_csv(args.output / "summary.csv", summary)
    for row in summary:
        print(f"n={row['roles']} {row['cell_kind']} erased={row['erased_per_cue']}: "
              f"exact={row['exact']:.4f}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
