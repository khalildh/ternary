#!/usr/bin/env python3
"""Paired story bootstrap for bilinear versus linear softmax predictions."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def read_predictions(summary):
    with gzip.open(HERE / summary["predictions_file"], "rt") as f:
        return json.load(f)


def summarize():
    rng = np.random.default_rng(20261110)
    result = {"bootstrap_seed": 20261110, "bootstrap_replicates": 10000,
              "sampling_unit": "story (20 query positions each)", "seeds": {}}
    for seed, suffix in ((20261109, ""), (20261110, "_seed20261110")):
        bilinear = json.loads((HERE / f"tinystories_bilinear_3072_f16{suffix}_results.json").read_text())
        baseline = json.loads((HERE / f"tinystories_softmax_3072{suffix}_results.json").read_text())
        pair_predictions = read_predictions(bilinear)
        linear_predictions = read_predictions(baseline)["linear"]
        splits = {}
        for split, prior_suffix in (("near", ""), ("far", "_external")):
            with gzip.open(HERE / f"tinystories_error_trained_3072{prior_suffix}_queries.json.gz", "rt") as f:
                prior = json.load(f)
            assert len(prior) == len(pair_predictions[split]) == len(linear_predictions[split]) == 1600
            target = np.asarray([r["target"] for r in prior])
            story = np.asarray([r["validation_row"] for r in prior])
            unique = np.unique(story)
            assert len(unique) == 80
            correct_pair = np.asarray(pair_predictions[split]) == target
            correct_linear = np.asarray(linear_predictions[split]) == target
            assert correct_pair.sum() == bilinear["results"][split]["correct"]
            assert correct_linear.sum() == baseline["results"]["linear"][split]["correct"]
            per_story = np.asarray([(correct_pair[story == row].mean() -
                                     correct_linear[story == row].mean()) for row in unique])
            draws = rng.integers(0, 80, (10000, 80))
            values = per_story[draws].mean(axis=1) * 100
            splits[split] = {"bilinear_correct": int(correct_pair.sum()),
                             "linear_correct": int(correct_linear.sum()),
                             "difference_percentage_points": round(float(per_story.mean() * 100), 3),
                             "ci95": [round(float(x), 3) for x in np.quantile(values, [.025, .975])]}
        result["seeds"][str(seed)] = splits
    return result


if __name__ == "__main__":
    path = HERE / "tinystories_bilinear_comparison.json"
    path.write_text(json.dumps(summarize(), indent=2) + "\n")
    print(path)
