#!/usr/bin/env python3
"""Return every stored role-5 answer supported by three sparse cues.

Run: python multi_answer_retrieval.py --output multi_answer_demo.json
The reusable function is retrieve_all_stored().
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tetradic_experiment import bits_from_indices, patterns, swap_noise


def retrieve_all_stored(
    associations: np.ndarray,
    cues: list[np.ndarray],
    cue_roles: tuple[int, int, int] = (0, 1, 2),
    target_role: int = 4,
    min_overlap_per_cue: int = 5,
) -> list[dict]:
    """Enumerate distinct stored target vectors whose cues meet a criterion.

    associations has shape (count, 5, 5), containing sorted active-bit indices.
    min_overlap_per_cue=5 means exact matching; 4 allows up to one swapped bit
    in each cue. This enumerates matches in the stored association list, not
    all patterns compatible with a superposed tensor alone.
    """
    if associations.ndim != 3 or associations.shape[1] != 5:
        raise ValueError("associations must have shape (count, 5, sparsity)")
    count, _, k = associations.shape
    if len(cues) != 3 or len(set(cue_roles)) != 3 or target_role in cue_roles:
        raise ValueError("supply three distinct cue roles, excluding target_role")
    if not 0 <= min_overlap_per_cue <= k:
        raise ValueError("min_overlap_per_cue must be between zero and sparsity")
    if any(len(c) != k for c in cues):
        raise ValueError("each cue must have the stored sparsity")
    width = int(max(np.max(associations), *(np.max(c) for c in cues))) + 1
    bits = bits_from_indices(associations, width)
    overlap = np.stack([bits[:, role, cue].sum(axis=1, dtype=np.int64)
                        for role, cue in zip(cue_roles, cues)], axis=1)
    rows = np.flatnonzero(np.all(overlap >= min_overlap_per_cue, axis=1))
    grouped: dict[tuple[int, ...], dict] = {}
    omitted_roles = [r for r in range(5) if r not in (*cue_roles, target_role)]
    for row in rows:
        key = tuple(int(v) for v in associations[row, target_role])
        if key not in grouped:
            grouped[key] = {"target_active_bits": list(key),
                            "supporting_rows": [], "support_weight": 0,
                            "other_missing_role": omitted_roles[0],
                            "other_missing_vectors": []}
        item = grouped[key]
        item["supporting_rows"].append(int(row))
        item["support_weight"] += int(np.prod(overlap[row]))
        other = [int(v) for v in associations[row, omitted_roles[0]]]
        if other not in item["other_missing_vectors"]:
            item["other_missing_vectors"].append(other)
    return sorted(grouped.values(), key=lambda x: (-x["support_weight"], x["target_active_bits"]))


def build_exact_index(
    associations: np.ndarray,
    cue_roles: tuple[int, int, int] = (0, 1, 2),
    target_role: int = 4,
) -> dict[tuple[int, ...], list[dict]]:
    """Index every exact three-cue key for efficient all-answer queries."""
    if associations.ndim != 3 or associations.shape[1] != 5:
        raise ValueError("associations must have shape (count, 5, sparsity)")
    if len(set(cue_roles)) != 3 or target_role in cue_roles:
        raise ValueError("supply three distinct cue roles, excluding target_role")
    omitted = next(r for r in range(5) if r not in (*cue_roles, target_role))
    index: dict[tuple[int, ...], dict[tuple[int, ...], dict]] = {}
    for row, association in enumerate(associations):
        key = tuple(int(v) for r in cue_roles for v in association[r])
        target = tuple(int(v) for v in association[target_role])
        by_target = index.setdefault(key, {})
        if target not in by_target:
            by_target[target] = {"target_active_bits": list(target),
                                 "supporting_rows": [], "support_weight": 0,
                                 "other_missing_role": omitted,
                                 "other_missing_vectors": []}
        item = by_target[target]
        item["supporting_rows"].append(row)
        item["support_weight"] += associations.shape[2] ** len(cue_roles)
        other = [int(v) for v in association[omitted]]
        if other not in item["other_missing_vectors"]:
            item["other_missing_vectors"].append(other)
    return {key: sorted(values.values(),
                        key=lambda x: (-x["support_weight"], x["target_active_bits"]))
            for key, values in index.items()}


def retrieve_all_exact_indexed(
    index: dict[tuple[int, ...], list[dict]], cues: list[np.ndarray]
) -> list[dict]:
    """Return every distinct fifth-role answer for an exact indexed cue key."""
    return index.get(tuple(int(v) for cue in cues for v in cue), [])


def make_demo(seed: int = 20261109) -> tuple[np.ndarray, list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    x = patterns(rng, 5, 5, 64, 5)
    # Three different fifth-role values share exactly the same three-cue key.
    x[1:3, :3] = x[0, :3]
    # A fourth relation is a one-bit-near cue, useful for the noisy example.
    x[3, :3] = x[0, :3]
    x[3, 0] = swap_noise(x[0, 0], 64, 1, rng)
    assert len({tuple(v) for v in x[:4, 4]}) == 4
    return x, [x[0, r].copy() for r in (0, 1, 2)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("multi_answer_demo.json"))
    p.add_argument("--associations", type=Path,
                   help="Optional .npy file containing (count, 5, 5) active-bit indices")
    p.add_argument("--cues", type=Path,
                   help="JSON file containing a list of three cue active-bit lists")
    p.add_argument("--min-overlap", type=int, default=5,
                   help="Required shared bits per cue; 5 means exact matching")
    args = p.parse_args()
    if bool(args.associations) != bool(args.cues):
        p.error("Provide both --associations and --cues, or neither for the demo")
    if args.associations:
        x = np.load(args.associations, allow_pickle=False)
        cues = [np.sort(np.asarray(c, dtype=np.int16)) for c in json.loads(args.cues.read_text())]
        candidates = retrieve_all_stored(x, cues, min_overlap_per_cue=args.min_overlap)
        result = {"cue_roles": [0, 1, 2], "target_role": 4,
                  "min_overlap_per_cue": args.min_overlap,
                  "cue_active_bits": [c.tolist() for c in cues],
                  "candidates": candidates,
                  "note": "These are all stored associations satisfying the stated cue criterion. "
                          "With relaxed matching they are candidates, not guaranteed true answers."}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Found {len(candidates)} distinct stored fifth-role candidates")
        print(f"Saved {args.output}")
        return
    x, cues = make_demo()
    exact = retrieve_all_stored(x, cues)
    near = retrieve_all_stored(x, cues, min_overlap_per_cue=4)
    assert len(exact) == 3 and len(near) == 4
    result = {
        "width": 64, "sparsity": 5, "stored_associations": len(x),
        "cue_roles": [0, 1, 2], "target_role": 4,
        "cue_active_bits": [c.tolist() for c in cues],
        "exact_matches": exact,
        "at_least_four_shared_bits_per_cue": near,
        "note": "Exact matches enumerate all distinct stored fifth-role values. "
                "The relaxed set includes near matches; it is not a guaranteed answer set for an unknown noisy cue.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Exact three-cue matches: {len(exact)} distinct fifth-role answers")
    for candidate in exact:
        print(f"  {candidate['target_active_bits']} from rows {candidate['supporting_rows']}")
    print(f"Near matches (>=4 shared bits in each cue): {len(near)} candidates")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
