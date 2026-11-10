#!/usr/bin/env python3
"""Evaluate exact three-cue multi-answer retrieval on 76,800 stored 5-way relations."""
import argparse
import json
from pathlib import Path

import numpy as np

from multi_answer_retrieval import (build_exact_index, retrieve_all_exact_indexed,
                                    retrieve_all_stored)
from tetradic_experiment import patterns


def count_index(index, total):
    ambiguous = [values for values in index.values() if len(values) > 1]
    return {
        "associations_queried": total,
        "distinct_three_cue_keys": len(index),
        "keys_with_multiple_fifth_answers": len(ambiguous),
        "queries_with_multiple_fifth_answers": sum(
            len(item["supporting_rows"]) for values in ambiguous for item in values
        ),
        "max_distinct_answers_for_one_key": max(map(len, index.values())),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("large_multi_answer_results.json"))
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--load", type=int, default=76800)
    p.add_argument("--injected_collisions", type=int, default=100)
    args = p.parse_args()
    if args.injected_collisions * 2 > args.load:
        p.error("Need at least twice as many associations as injected collisions")
    results = []
    injected = None
    for rep in range(args.reps):
        rng = np.random.default_rng(args.seed + 500000 + rep)
        x = patterns(rng, args.load, 5, 64, 5)
        index = build_exact_index(x)
        cues = [x[0, r] for r in (0, 1, 2)]
        fast = retrieve_all_exact_indexed(index, cues)
        slow = retrieve_all_stored(x, cues)
        assert fast == slow, "indexed retrieval disagrees with full scan"
        counts = count_index(index, len(x))
        counts["rep"] = rep
        results.append(counts)
        if rep == 0:
            # Keep association count constant; replace three cues in the last
            # 100 records with those of the first 100. Targets stay distinct.
            modified = x.copy()
            n = args.injected_collisions
            modified[-n:, :3] = x[:n, :3]
            injected_index = build_exact_index(modified)
            retrieved = [retrieve_all_exact_indexed(injected_index,
                         [modified[row, r] for r in (0, 1, 2)]) for row in range(n)]
            if any(len(answer_set) != 2 for answer_set in retrieved):
                raise AssertionError("injected cue collisions did not yield two answers")
            injected = {**count_index(injected_index, len(modified)),
                        "injected_key_count": n,
                        "first_query_cues": [modified[0, r].tolist() for r in (0, 1, 2)],
                        "first_query_answers": retrieved[0]}
        print(f"rep {rep}: {counts['keys_with_multiple_fifth_answers']} ambiguous keys "
              f"among {counts['distinct_three_cue_keys']} exact keys")
    result = {
        "configuration": {"width": 64, "sparsity": 5, "roles": 5,
                          "cue_roles": [0, 1, 2], "target_role": 4,
                          "load": args.load, "reps": args.reps,
                          "base_seed": args.seed},
        "original_random_datasets": results,
        "one_modified_dataset": injected,
        "note": "The modified dataset replaces cues in existing records; "
                "the original random datasets are measured separately."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"injected test: {injected['keys_with_multiple_fifth_answers']} ambiguous keys")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
