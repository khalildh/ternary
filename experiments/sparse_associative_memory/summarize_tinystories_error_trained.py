#!/usr/bin/env python3
"""Compare ridge-trained memory with correlation memory on paired stories."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LOADS = (48, 192, 768, 3072)


def read_records(path, split=None):
    with gzip.open(path, "rt") as source:
        rows = json.load(source)
    return rows[split] if split else rows


def paired_interval(rows, left, right, resamples, seed):
    by_story = defaultdict(list)
    for old, new in rows:
        by_story[new["validation_row"]].append((old, new))
    groups = [by_story[key] for key in sorted(by_story)]
    if len(groups) != 80:
        raise ValueError("Expected 80 held-out stories")
    sizes = np.asarray([len(group) for group in groups])
    deltas = np.asarray([
        sum(int(left(old, new)) - int(right(old, new)) for old, new in group)
        for group in groups])
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(groups), size=(resamples, len(groups)))
    draws = 100 * deltas[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)
    return {"percentage_points": round(float(100 * deltas.sum() / sizes.sum()), 2),
            "story_bootstrap_95_percent": [round(float(value), 2)
                                           for value in np.quantile(draws, [0.025, 0.975])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path,
                        default=Path("tinystories_error_trained_comparison.json"))
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()
    results = {}
    for load in LOADS:
        for suffix, label in (("", "near"), ("_external", "distant")):
            old_stem = (f"tinystories_generalization_{load}_seed20261109"
                        if not suffix else f"tinystories_generalization_{load}_external")
            new_stem = f"tinystories_error_trained_{load}{suffix}"
            old_summary = json.loads((args.directory / (old_stem + "_summary.json")).read_text())
            new_summary = json.loads((args.directory / (new_stem + "_summary.json")).read_text())
            old_rows = read_records(args.directory / (old_stem + "_queries.json.gz"), "test")
            new_rows = read_records(args.directory / (new_stem + "_queries.json.gz"))
            if (len(old_rows) != len(new_rows) or any(
                    (old["validation_row"], old["position"], old["target"]) !=
                    (new["validation_row"], new["position"], new["target"])
                    for old, new in zip(old_rows, new_rows))):
                raise ValueError(f"Unmatched query positions for {load} {label}")
            code = "code_" + new_summary["code_output_selection"]["feature"]
            exact = "exact_" + new_summary["exact_output_selection"]["feature"]
            pairs = list(zip(old_rows, new_rows))
            def hit(model, old=False):
                return lambda a, b: (a if old else b)[model + "_prediction"] == str(b["target"])
            comparisons = {
                "ridge_code_minus_correlation_code": paired_interval(
                    pairs, hit(code), hit("combined", old=True), args.resamples, args.seed),
                "ridge_exact_minus_correlation_exact": paired_interval(
                    pairs, hit(exact), hit("exact_combined", old=True), args.resamples, args.seed),
                "trigram_minus_ridge_exact": paired_interval(
                    pairs, hit("trigram_backoff"), hit(exact), args.resamples, args.seed)}
            results[f"{load}_{label}"] = {
                "queries": len(new_rows),
                "late_queries": new_summary["models"][code]["late_queries"],
                "selected_code_feature": code,
                "selected_exact_feature": exact,
                "correct": {"trigram": new_summary["models"]["trigram_backoff"]["correct"],
                            "correlation_code": old_summary["test"]["models"]["combined"]["correct"],
                            "ridge_code": new_summary["models"][code]["correct"],
                            "correlation_exact": old_summary["test"]["models"]["exact_combined"]["correct"],
                            "ridge_exact": new_summary["models"][exact]["correct"]},
                "late_correct": {"trigram": new_summary["models"]["trigram_backoff"]["late_correct"],
                                 "ridge_code": new_summary["models"][code]["late_correct"],
                                 "ridge_exact": new_summary["models"][exact]["late_correct"]},
                "comparisons": comparisons}
    output = {"method": "Paired story bootstrap, keeping all 20 positions "
                        "within each of 80 stories together",
              "seed": args.seed, "resamples": args.resamples, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for key, value in results.items():
        print(key, value["correct"], value["comparisons"])


if __name__ == "__main__":
    main()
