#!/usr/bin/env python3
"""Paired story-bootstrap comparisons of s-means and prior e-means memories."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def read_gzip(name):
    with gzip.open(HERE / name, "rt") as stream:
        return json.load(stream)


def main():
    gold = {
        "near": np.asarray([int(r["target"]) for r in read_gzip(
            "tinystories_error_trained_3072_queries.json.gz")]),
        "far": np.asarray([int(r["target"]) for r in read_gzip(
            "tinystories_error_trained_3072_external_queries.json.gz")]),
    }
    rng = np.random.default_rng(20261116)
    output = {}
    for seed, suffix in ((20261109, ""), (20261110, "_seed20261110")):
        e = read_gzip(f"tinystories_emeans_learned_unit{suffix}_predictions.json.gz")["e_means"]
        s1 = read_gzip(f"tinystories_smeans_learned_unit_e1{suffix}_predictions.json.gz")
        s5 = read_gzip(f"tinystories_smeans_learned_unit_e5{suffix}_predictions.json.gz")
        output[str(seed)] = {}
        for title, baseline, candidate in (("s1_minus_e5", e, s1),
                                           ("s5_minus_e5", e, s5),
                                           ("s5_minus_s1", s1, s5)):
            output[str(seed)][title] = {}
            for split in ("near", "far"):
                target = gold[split]
                assert len(target) == len(baseline[split]) == len(candidate[split]) == 1600
                a = (np.asarray(baseline[split]) == target).reshape(80, 20).sum(axis=1)
                b = (np.asarray(candidate[split]) == target).reshape(80, 20).sum(axis=1)
                delta = b - a
                sampled = rng.integers(0, 80, size=(10000, 80))
                bootstrap = delta[sampled].sum(axis=1)
                output[str(seed)][title][split] = {
                    "baseline_correct": int(a.sum()),
                    "candidate_correct": int(b.sum()),
                    "candidate_minus_baseline": int(delta.sum()),
                    "story_bootstrap_95_interval": [int(v) for v in np.quantile(bootstrap, [.025, .975])],
                }
    (HERE / "tinystories_smeans_comparison.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
