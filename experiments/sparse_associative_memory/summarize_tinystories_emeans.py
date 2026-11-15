#!/usr/bin/env python3
"""Paired story-bootstrap comparison of classwise prototype readers."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def predictions(result_file):
    summary = json.loads((HERE / result_file).read_text())
    with gzip.open(HERE / summary["predictions_file"], "rt") as f:
        guesses = json.load(f)
    return summary, guesses


def main():
    rng = np.random.default_rng(20261115)
    output = {"training_stories": 3072, "bootstrap_seed": 20261115,
              "bootstrap_replicates": 10000, "sampling_unit": "story (20 queries)",
              "seeds": {}}
    for seed, suffix in ((20261109, ""), (20261110, "_seed20261110")):
        proto, guesses = predictions(f"tinystories_emeans_learned_unit{suffix}_results.json")
        softmax, soft_guesses = predictions(
            f"tinystories_learned_state_3072_r2{suffix}_results.json")
        output["seeds"][str(seed)] = {}
        for split, prior_suffix in (("near", ""), ("far", "_external")):
            with gzip.open(HERE / f"tinystories_error_trained_3072{prior_suffix}_queries.json.gz", "rt") as f:
                prior = json.load(f)
            targets = np.asarray([r["target"] for r in prior])
            story = np.asarray([r["validation_row"] for r in prior])
            unique = np.unique(story)
            assert len(targets) == 1600 and len(unique) == 80
            correct = {name: np.asarray(guesses[name][split]) == targets
                       for name in ("class_mean", "lloyd", "e_means")}
            correct["softmax"] = np.asarray(soft_guesses[split]) == targets
            correct["trigram"] = np.asarray([
                r["trigram_backoff_prediction"] == str(r["target"]) for r in prior])
            for name in ("class_mean", "lloyd", "e_means"):
                assert int(correct[name].sum()) == proto["results"][name][split]["correct"]
            assert int(correct["softmax"].sum()) == softmax["results"][split]["correct"]
            sampled = rng.integers(0, 80, (10000, 80))
            comparisons = {}
            for first, second in (("e_means", "lloyd"), ("e_means", "softmax"),
                                  ("e_means", "trigram")):
                per_story = np.asarray([
                    correct[first][story == row].mean() - correct[second][story == row].mean()
                    for row in unique])
                bootstrap = per_story[sampled].mean(axis=1) * 100
                comparisons[first + "_minus_" + second] = {
                    "percentage_points": round(float(per_story.mean() * 100), 3),
                    "ci95": [round(float(v), 3) for v in np.quantile(bootstrap, [.025, .975])]}
            output["seeds"][str(seed)][split] = {
                "correct_out_of_1600": {name: int(flags.sum()) for name, flags in correct.items()},
                "comparisons": comparisons}
    path = HERE / "tinystories_emeans_comparison.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
