#!/usr/bin/env python3
"""Compare polynomial-margin energy readers on matched TinyStories prompts."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def load(filename):
    summary = json.loads((HERE / filename).read_text())
    with gzip.open(HERE / summary["predictions_file"], "rt") as f:
        guesses = json.load(f)
    return summary, guesses


def main():
    rng = np.random.default_rng(20261115)
    output = {"training_stories": 3072, "bootstrap_seed": 20261115,
              "bootstrap_replicates": 10000, "sampling_unit": "story (20 queries)",
              "seeds": {}}
    for seed, names in (
        (20261109, {
            "softmax": "tinystories_learned_state_3072_r2_results.json",
            "softplus_topk16": "tinystories_learned_state_3072_r2_energy_topk16_results.json",
            "poly2_all": "tinystories_learned_state_3072_r2_energy_poly2_results.json",
            "poly3_all": "tinystories_learned_state_3072_r2_energy_poly3_results.json",
            "poly2_topk16": "tinystories_learned_state_3072_r2_energy_poly_topk2_results.json",
            "poly3_topk16": "tinystories_learned_state_3072_r2_energy_poly_topk3_results.json"}),
        (20261110, {
            "softmax": "tinystories_learned_state_3072_r2_seed20261110_results.json",
            "softplus_topk16": "tinystories_learned_state_3072_r2_energy_topk16_seed20261110_results.json",
            "poly2_topk16": "tinystories_learned_state_3072_r2_energy_poly_topk2_seed20261110_results.json"}),
    ):
        data = {name: load(filename) for name, filename in names.items()}
        output["seeds"][str(seed)] = {}
        for split, suffix in (("near", ""), ("far", "_external")):
            with gzip.open(HERE / f"tinystories_error_trained_3072{suffix}_queries.json.gz", "rt") as f:
                prior = json.load(f)
            targets = np.asarray([row["target"] for row in prior])
            stories = np.asarray([row["validation_row"] for row in prior])
            unique = np.unique(stories)
            assert len(targets) == 1600 and len(unique) == 80
            correct = {"trigram": np.asarray([
                row["trigram_backoff_prediction"] == str(row["target"]) for row in prior])}
            for name, (summary, guesses) in data.items():
                correct[name] = np.asarray(guesses[split]) == targets
                assert int(correct[name].sum()) == summary["results"][split]["correct"]
            sampled = rng.integers(0, 80, (10000, 80))
            comparisons = {}
            pairs = [("poly2_topk16", "softplus_topk16"),
                     ("poly2_topk16", "softmax"), ("poly2_topk16", "trigram")]
            if seed == 20261109:
                pairs += [("poly3_topk16", "poly2_topk16")]
            for first, second in pairs:
                per_story = np.asarray([
                    correct[first][stories == row].mean() - correct[second][stories == row].mean()
                    for row in unique])
                boot = per_story[sampled].mean(axis=1) * 100
                comparisons[first + "_minus_" + second] = {
                    "percentage_points": round(float(per_story.mean() * 100), 3),
                    "ci95": [round(float(v), 3) for v in np.quantile(boot, [.025, .975])]}
            output["seeds"][str(seed)][split] = {
                "correct_out_of_1600": {name: int(flags.sum()) for name, flags in correct.items()},
                "comparisons": comparisons}
    path = HERE / "tinystories_polynomial_energy_comparison.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
