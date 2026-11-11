#!/usr/bin/env python3
"""Story-bootstrap comparison of factorized N-way and earlier readers."""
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
        names = {"factorized_order4": f"tinystories_factorized_3072_o4_r32{suffix}_results.json",
                 "explicit_order2": f"tinystories_bilinear_3072_f16{suffix}_results.json",
                 "linear": f"tinystories_softmax_3072{suffix}_results.json"}
        if not suffix:
            names.update({"factorized_order2": "tinystories_factorized_3072_o2_r32_results.json",
                          "factorized_order3": "tinystories_factorized_3072_o3_r32_results.json",
                          "factorized_order8": "tinystories_factorized_3072_o8_r32_results.json"})
        loaded = {name: load(file) for name, file in names.items()}
        output["seeds"][str(seed)] = {}
        for split, prior_suffix in (("near", ""), ("far", "_external")):
            with gzip.open(HERE / f"tinystories_error_trained_3072{prior_suffix}_queries.json.gz", "rt") as f:
                prior = json.load(f)
            target = np.asarray([r["target"] for r in prior])
            story = np.asarray([r["validation_row"] for r in prior])
            unique = np.unique(story)
            assert len(unique) == 80
            correct = {}
            for name, (summary, predictions) in loaded.items():
                if name == "linear":
                    values = predictions["linear"][split]
                    expected = summary["results"]["linear"][split]["correct"]
                else:
                    values = predictions[split]
                    expected = summary["results"][split]["correct"]
                correct[name] = np.asarray(values) == target
                assert len(values) == len(target) == 1600 and int(correct[name].sum()) == expected
            pairs = [("factorized_order4", "explicit_order2"),
                     ("factorized_order4", "linear")]
            if not suffix:
                pairs += [("factorized_order2", "explicit_order2"),
                          ("factorized_order8", "explicit_order2")]
            sampled = rng.integers(0, 80, (10000, 80))
            comparisons = {}
            for first, second in pairs:
                differences = np.asarray([(correct[first][story == row].mean() -
                                           correct[second][story == row].mean()) for row in unique])
                bootstrap = differences[sampled].mean(axis=1) * 100
                comparisons[first + "_minus_" + second] = {
                    "percentage_points": round(float(differences.mean() * 100), 3),
                    "ci95": [round(float(v), 3) for v in np.quantile(bootstrap, [.025, .975])]}
            output["seeds"][str(seed)][split] = {
                "correct_out_of_1600": {name: int(value.sum()) for name, value in correct.items()},
                "comparisons": comparisons}
    path = HERE / "tinystories_factorized_comparison.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
