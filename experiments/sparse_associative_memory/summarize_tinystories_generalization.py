#!/usr/bin/env python3
"""Compute story-resampled paired intervals from held-out query records."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LOADS = (48, 192, 768, 3072)
PAIRS = (("trigram_backoff", "combined"),
         ("trigram_backoff", "exact_combined"))


def one_file(path, resamples, seed):
    with gzip.open(path, "rt") as source:
        records = json.load(source)["test"]
    by_story = defaultdict(list)
    for record in records:
        by_story[record["validation_row"]].append(record)
    if len(by_story) != 80:
        raise ValueError(f"Expected 80 held-out stories in {path}")
    stories = [by_story[key] for key in sorted(by_story)]
    sizes = np.asarray([len(rows) for rows in stories], dtype=np.int32)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(stories), size=(resamples, len(stories)))
    denominator = sizes[sampled].sum(axis=1)
    comparisons = {}
    for first, second in PAIRS:
        differences = np.asarray([
            sum(row[first + "_prediction"] == str(row["target"]) for row in rows) -
            sum(row[second + "_prediction"] == str(row["target"]) for row in rows)
            for rows in stories], dtype=np.int32)
        draws = 100 * differences[sampled].sum(axis=1) / denominator
        comparisons[first + "_minus_" + second] = {
            "percentage_points": round(float(100 * differences.sum() / sizes.sum()), 2),
            "story_bootstrap_95_percent": [round(float(x), 2) for x in
                                           np.quantile(draws, [0.025, 0.975])]}
    full_positions = [row["position"] for row in records
                      if row["seen_full_259way_key"]]
    late = [row for row in records if row["position"] >= 33]
    late_correct = {model: sum(row[model + "_prediction"] == str(row["target"])
                               for row in late)
                    for model in ("trigram_backoff", "combined", "exact_combined")}
    return {"queries": len(records), "stories": len(stories),
            "exact_full_key_matches": len(full_positions),
            "latest_full_key_match_position": max(full_positions) if full_positions else None,
            "full_key_matches_at_or_after_16": sum(p >= 16 for p in full_positions),
            "late_positions_33_to_63": {"queries": len(late),
                                         "full_key_matches": sum(row["seen_full_259way_key"]
                                                                 for row in late),
                                         "correct": late_correct},
            "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path,
                        default=Path("tinystories_generalization_bootstrap.json"))
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261109)
    args = parser.parse_args()
    results = {}
    for load in LOADS:
        for label, filename in (("near", f"tinystories_generalization_{load}_seed20261109_queries.json.gz"),
                                ("distant", f"tinystories_generalization_{load}_external_queries.json.gz")):
            results[f"{load}_{label}"] = one_file(args.directory / filename,
                                                   args.resamples, args.seed)
    output = {"method": "Paired percentile bootstrap resampling 80 stories; "
                        "all sampled token positions in each story move together",
              "seed": args.seed, "resamples": args.resamples, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for name, result in results.items():
        print(name, result["comparisons"])


if __name__ == "__main__":
    main()
