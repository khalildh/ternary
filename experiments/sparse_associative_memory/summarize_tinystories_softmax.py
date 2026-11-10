#!/usr/bin/env python3
"""Check paired predictions and bootstrap story-level accuracy differences."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PAIRS = (("softmax_minus_ridge_code", "softmax", "ridge_code"),
         ("softmax_minus_ridge_direct", "softmax", "ridge_direct"),
         ("softmax_minus_trigram", "softmax", "trigram"),
         ("cubic_minus_softmax", "cubic", "softmax"))


def summarize():
    result = json.loads((HERE / "tinystories_softmax_3072_results.json").read_text())
    with gzip.open(HERE / result["predictions_file"], "rt") as f:
        predictions = json.load(f)
    rng = np.random.default_rng(20261110)
    output = {"bootstrap_seed": 20261110, "bootstrap_replicates": 10000,
              "sampling_unit": "validation story (20 queries each)", "splits": {}}
    for split, suffix in (("near", ""), ("far", "_external")):
        with gzip.open(HERE / f"tinystories_error_trained_3072{suffix}_queries.json.gz", "rt") as f:
            prior = json.load(f)
        linear = predictions["linear"][split]
        cubic = predictions["signed_cubic_cues"][split]
        assert len(prior) == len(linear) == len(cubic) == 1600
        rows = np.asarray([r["validation_row"] for r in prior])
        assert len(np.unique(rows)) == 80
        targets = np.asarray([r["target"] for r in prior])
        models = {"softmax": np.asarray(linear) == targets,
                  "cubic": np.asarray(cubic) == targets,
                  "ridge_code": np.asarray([r["code_state_token_binding_prediction"] == str(r["target"])
                                             for r in prior]),
                  "ridge_direct": np.asarray([r["exact_state_token_binding_prediction"] == str(r["target"])
                                               for r in prior]),
                  "trigram": np.asarray([r["trigram_backoff_prediction"] == str(r["target"])
                                         for r in prior])}
        assert all(int(v.sum()) == expected for v, expected in
                   ((models["softmax"], result["results"]["linear"][split]["correct"]),
                    (models["cubic"], result["results"]["signed_cubic_cues"][split]["correct"])))
        per_story = {name: np.asarray([correct[rows == row].mean() for row in np.unique(rows)])
                     for name, correct in models.items()}
        sampled = rng.integers(0, 80, size=(10000, 80))
        comparisons = {}
        for title, first, second in PAIRS:
            diffs = per_story[first] - per_story[second]
            bootstrap = diffs[sampled].mean(axis=1) * 100
            comparisons[title] = {"percentage_points": round(float(diffs.mean() * 100), 3),
                                  "ci95": [round(float(v), 3) for v in np.quantile(bootstrap, [.025, .975])]}
        output["splits"][split] = {"correct_out_of_1600": {k: int(v.sum()) for k, v in models.items()},
                                  "comparisons": comparisons}
    return output


if __name__ == "__main__":
    destination = HERE / "tinystories_softmax_comparison.json"
    destination.write_text(json.dumps(summarize(), indent=2) + "\n")
    print(destination)
