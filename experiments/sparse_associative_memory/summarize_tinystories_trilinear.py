#!/usr/bin/env python3
"""Paired story-bootstrap comparison of two- and three-factor readers."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def load(name):
    summary = json.loads((HERE / name).read_text())
    with gzip.open(HERE / summary["predictions_file"], "rt") as f:
        predictions = json.load(f)
    return summary, predictions


def main():
    rng = np.random.default_rng(20261110)
    output = {"bootstrap_seed": 20261110, "bootstrap_replicates": 10000,
              "sampling_unit": "story (20 queries each)", "seeds": {}}
    for seed, suffix in ((20261109, ""), (20261110, "_seed20261110")):
        summaries = {}
        predictions = {}
        for name, file in (("trilinear_f8", f"tinystories_trilinear_3072_f8{suffix}_results.json"),
                           ("bilinear_f16", f"tinystories_bilinear_3072_f16{suffix}_results.json"),
                           ("linear", f"tinystories_softmax_3072{suffix}_results.json")):
            summaries[name], predictions[name] = load(file)
        if not suffix:
            summaries["trilinear_f6"], predictions["trilinear_f6"] = load(
                "tinystories_trilinear_3072_f6_results.json")
        output["seeds"][str(seed)] = {}
        for split, prior_suffix in (("near", ""), ("far", "_external")):
            with gzip.open(HERE / f"tinystories_error_trained_3072{prior_suffix}_queries.json.gz", "rt") as f:
                prior = json.load(f)
            target = np.asarray([r["target"] for r in prior])
            story = np.asarray([r["validation_row"] for r in prior])
            unique = np.unique(story)
            assert len(unique) == 80
            correct = {}
            for name, prediction in predictions.items():
                values = prediction["linear"][split] if name == "linear" else prediction[split]
                correct[name] = np.asarray(values) == target
                count = (summaries[name]["results"]["linear"][split]["correct"]
                         if name == "linear" else summaries[name]["results"][split]["correct"])
                assert len(values) == len(prior) == 1600 and correct[name].sum() == count
            samples = rng.integers(0, 80, (10000, 80))
            comparisons = {}
            pairs = [("trilinear_f8", "bilinear_f16"), ("trilinear_f8", "linear")]
            if not suffix:
                pairs.append(("trilinear_f6", "bilinear_f16"))
            for first, second in pairs:
                per_story = np.asarray([(correct[first][story == row].mean() -
                                         correct[second][story == row].mean()) for row in unique])
                boot = per_story[samples].mean(axis=1) * 100
                comparisons[first + "_minus_" + second] = {
                    "percentage_points": round(float(per_story.mean() * 100), 3),
                    "ci95": [round(float(v), 3) for v in np.quantile(boot, [.025, .975])]}
            output["seeds"][str(seed)][split] = {
                "correct_out_of_1600": {name: int(v.sum()) for name, v in correct.items()},
                "comparisons": comparisons}
    path = HERE / "tinystories_trilinear_comparison.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
