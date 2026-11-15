#!/usr/bin/env python3
"""Compare energy objectives with matched softmax and trigram predictions."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
def main():
    rng = np.random.default_rng(20261115)
    output = {"training_stories": 3072,
              "bootstrap_seed": 20261115, "bootstrap_replicates": 10000,
              "sampling_unit": "story (20 queries)", "seeds": {}}
    for seed, names in (
        (20261109, {
            "softmax": "tinystories_learned_state_3072_r2_results.json",
            "energy_hard": "tinystories_learned_state_3072_r2_energy_results.json",
            "energy_topk16": "tinystories_learned_state_3072_r2_energy_topk16_results.json"}),
        (20261110, {
            "softmax": "tinystories_learned_state_3072_r2_seed20261110_results.json",
            "energy_topk16": "tinystories_learned_state_3072_r2_energy_topk16_seed20261110_results.json"}),
    ):
        predictions = {}
        for name, filename in names.items():
            summary = json.loads((HERE / filename).read_text())
            with gzip.open(HERE / summary["predictions_file"], "rt") as f:
                guesses = json.load(f)
            predictions[name] = (summary, guesses)
        output["seeds"][str(seed)] = {}
        for split, suffix in (("near", ""), ("far", "_external")):
            with gzip.open(HERE / f"tinystories_error_trained_3072{suffix}_queries.json.gz", "rt") as f:
                rows = json.load(f)
            targets = np.asarray([row["target"] for row in rows])
            stories = np.asarray([row["validation_row"] for row in rows])
            unique = np.unique(stories)
            assert len(rows) == 1600 and len(unique) == 80
            correct = {"trigram": np.asarray([
                row["trigram_backoff_prediction"] == str(row["target"]) for row in rows])}
            for name, (summary, guesses) in predictions.items():
                correct[name] = np.asarray(guesses[split]) == targets
                assert int(correct[name].sum()) == summary["results"][split]["correct"]
            pairs = [("energy_topk16", "softmax"), ("energy_topk16", "trigram")]
            if seed == 20261109:
                pairs += [("energy_hard", "softmax"), ("energy_topk16", "energy_hard")]
            comparisons = {}
            sampled = rng.integers(0, 80, (10000, 80))
            for first, second in pairs:
                differences = np.asarray([
                    correct[first][stories == row].mean() - correct[second][stories == row].mean()
                    for row in unique])
                bootstrap = differences[sampled].mean(axis=1) * 100
                comparisons[f"{first}_minus_{second}"] = {
                    "percentage_points": round(float(differences.mean() * 100), 3),
                    "ci95": [round(float(v), 3) for v in np.quantile(bootstrap, [.025, .975])]}
            output["seeds"][str(seed)][split] = {
                "correct_out_of_1600": {name: int(flags.sum()) for name, flags in correct.items()},
                "comparisons": comparisons}
    path = HERE / "tinystories_energy_comparison.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
