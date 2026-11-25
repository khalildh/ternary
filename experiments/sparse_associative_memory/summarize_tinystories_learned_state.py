#!/usr/bin/env python3
"""Paired story-bootstrap comparisons for learned rolling-state readers."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def load(name):
    summary = json.loads((HERE / name).read_text())
    with gzip.open(HERE / summary["predictions_file"], "rt") as f:
        guesses = json.load(f)
    return summary, guesses


def main():
    rng = np.random.default_rng(20261110)
    output = {"bootstrap_seed": 20261110, "bootstrap_replicates": 10000,
              "sampling_unit": "story (20 queries each)", "seeds": {}}
    for seed, suffix in ((20261109, ""), (20261110, "_seed20261110")):
        names = {"learned_two_roles": f"tinystories_learned_state_3072_r2{suffix}_results.json",
                 "explicit_pair": f"tinystories_bilinear_3072_f16{suffix}_results.json"}
        if not suffix:
            names.update({"fixed_update_two_roles": "tinystories_learned_state_3072_r2_fixed_results.json",
                          "learned_four_roles": "tinystories_learned_state_3072_r4_results.json",
                          "learned_eight_roles": "tinystories_learned_state_3072_r8_results.json"})
        data = {key: load(file) for key, file in names.items()}
        output["seeds"][str(seed)] = {}
        for split, prior_suffix in (("near", ""), ("far", "_external")):
            with gzip.open(HERE / f"tinystories_error_trained_3072{prior_suffix}_queries.json.gz", "rt") as f:
                prior = json.load(f)
            targets = np.asarray([row["target"] for row in prior])
            story = np.asarray([row["validation_row"] for row in prior])
            unique = np.unique(story)
            assert len(unique) == 80
            correct = {"trigram": np.asarray([row["trigram_backoff_prediction"] ==
                                               str(row["target"]) for row in prior])}
            for name, (summary, guesses) in data.items():
                assert len(guesses[split]) == len(targets) == 1600
                correct[name] = np.asarray(guesses[split]) == targets
                assert int(correct[name].sum()) == summary["results"][split]["correct"]
            pairs = [("learned_two_roles", "trigram"),
                     ("learned_two_roles", "explicit_pair")]
            if not suffix:
                pairs += [("learned_two_roles", "fixed_update_two_roles"),
                          ("learned_four_roles", "learned_two_roles"),
                          ("learned_eight_roles", "learned_two_roles")]
            sampled = rng.integers(0, 80, (10000, 80))
            comparisons = {}
            for first, second in pairs:
                per_story = np.asarray([(correct[first][story == row].mean() -
                                         correct[second][story == row].mean()) for row in unique])
                boot = per_story[sampled].mean(axis=1) * 100
                comparisons[first + "_minus_" + second] = {
                    "percentage_points": round(float(per_story.mean() * 100), 3),
                    "ci95": [round(float(v), 3) for v in np.quantile(boot, [.025, .975])]}
            output["seeds"][str(seed)][split] = {
                "correct_out_of_1600": {k: int(v.sum()) for k, v in correct.items()},
                "comparisons": comparisons}
    path = HERE / "tinystories_learned_state_comparison.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
