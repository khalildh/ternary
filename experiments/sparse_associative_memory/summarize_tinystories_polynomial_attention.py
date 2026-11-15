#!/usr/bin/env python3
"""Paired, story-resampled comparisons of the saved attention predictions."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PAIRS = [
    ("mixed45_seed1_vs_mixed345", "mixed345_pos_ce", "mixed45_pos_ce"),
    ("mixed45_seed2_vs_mixed345", "mixed345_pos_ce_seed20261110", "mixed45_pos_ce_seed20261110"),
    ("mixed45_seed1_vs_mixed2345", "mixed2345_pos_ce", "mixed45_pos_ce"),
    ("mixed45_seed2_vs_mixed2345", "mixed2345_pos_ce_seed20261110", "mixed45_pos_ce_seed20261110"),
    ("mixed345_seed1_vs_mixed2345", "mixed2345_pos_ce", "mixed345_pos_ce"),
    ("mixed345_seed2_vs_mixed2345", "mixed2345_pos_ce_seed20261110", "mixed345_pos_ce_seed20261110"),
    ("mixed345_seed1_vs_cubic", "cubic_pos_ce", "mixed345_pos_ce"),
    ("mixed345_seed2_vs_cubic", "cubic_pos_ce_seed20261110", "mixed345_pos_ce_seed20261110"),
    ("mixed345_seed1_vs_mixed23", "mixed23_pos_ce", "mixed345_pos_ce"),
    ("mixed345_seed2_vs_mixed23", "mixed23_pos_ce_seed20261110", "mixed345_pos_ce_seed20261110"),
    ("mixed2345_seed1_vs_mixed234", "mixed234_pos_ce", "mixed2345_pos_ce"),
    ("mixed2345_seed2_vs_mixed234", "mixed234_pos_ce_seed20261110", "mixed2345_pos_ce_seed20261110"),
    ("mixed2345_seed1_vs_mixed23", "mixed23_pos_ce", "mixed2345_pos_ce"),
    ("mixed2345_seed2_vs_mixed23", "mixed23_pos_ce_seed20261110", "mixed2345_pos_ce_seed20261110"),
    ("mixed234_seed1_vs_mixed23", "mixed23_pos_ce", "mixed234_pos_ce"),
    ("mixed234_seed2_vs_mixed23", "mixed23_pos_ce_seed20261110", "mixed234_pos_ce_seed20261110"),
    ("mixed234_seed1_vs_softmax", "softmax_pos_ce", "mixed234_pos_ce"),
    ("mixed234_seed2_vs_softmax", "softmax_pos_ce_seed20261110", "mixed234_pos_ce_seed20261110"),
    ("mixed234_dynamic_seed1_vs_mixed23", "mixed23_pos_ce", "mixed234_pos_dynamic_ce"),
    ("mixed23_seed1_vs_cubic", "cubic_pos_ce", "mixed23_pos_ce"),
    ("mixed23_seed1_vs_softmax", "softmax_pos_ce", "mixed23_pos_ce"),
    ("mixed23_centered_seed1_vs_cubic", "cubic_pos_ce", "mixed23_centered_pos_ce"),
    ("mixed23_seed2_vs_softmax", "softmax_pos_ce_seed20261110", "mixed23_pos_ce_seed20261110"),
    ("mixed23_seed2_vs_cubic", "cubic_pos_ce_seed20261110", "mixed23_pos_ce_seed20261110"),
    ("ce_seed1_fixed", "softmax_pos_ce", "cubic_pos_ce"),
    ("ce_seed1_learned", "softmax_pos_ce", "cubic_pos_dynamic_ce"),
    ("ce_seed2_learned", "softmax_pos_ce_seed20261110", "cubic_pos_dynamic_ce_seed20261110"),
    ("energy_seed1_norm", "softmax_pos_energy", "cubic_pos_dynamic_energy_norm"),
    ("energy_seed2_norm", "softmax_pos_energy_seed20261110", "cubic_pos_dynamic_energy_norm_seed20261110"),
    ("energy_seed1_penalty_effect", "cubic_pos_dynamic_energy", "cubic_pos_dynamic_energy_norm"),
]


def read_gzip(name):
    with gzip.open(HERE / name, "rt") as stream:
        return json.load(stream)


def main():
    target = {
        "near": np.array([int(r["target"]) for r in read_gzip("tinystories_error_trained_3072_queries.json.gz")]),
        "far": np.array([int(r["target"]) for r in read_gzip("tinystories_error_trained_3072_external_queries.json.gz")]),
    }
    rng = np.random.default_rng(20261115)
    output = {}
    for title, baseline, candidate in PAIRS:
        a = read_gzip(f"tinystories_attention_{baseline}_predictions.json.gz")
        b = read_gzip(f"tinystories_attention_{candidate}_predictions.json.gz")
        output[title] = {}
        for split in ("near", "far"):
            gold = target[split]
            assert len(gold) == len(a[split]) == len(b[split]) == 1600
            ac = (np.asarray(a[split]) == gold).reshape(80, 20).sum(axis=1)
            bc = (np.asarray(b[split]) == gold).reshape(80, 20).sum(axis=1)
            difference = bc - ac
            resample = rng.integers(0, 80, (10000, 80))
            boot = difference[resample].sum(axis=1)
            output[title][split] = {
                "baseline_correct": int(ac.sum()),
                "candidate_correct": int(bc.sum()),
                "candidate_minus_baseline": int(difference.sum()),
                "story_bootstrap_95_interval": [int(v) for v in np.quantile(boot, [.025, .975])],
            }
    (HERE / "tinystories_polynomial_attention_comparisons.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
