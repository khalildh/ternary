#!/usr/bin/env python3
"""Memory/recall sweep for the all-spans sparse tensor, varying repetitions."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from concept_space_memory import learned_trit_codes
from letter_concept_memory import letters
from relative_letter_memory import learned_profiles
from span5_memory import EDGE, SpanMemory, enumerate_spans, query_gap, span_statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--repetitions", type=int, nargs="+", default=[1, 5, 20, 100])
    parser.add_argument("--sample-per-span-length", type=int, default=25)
    args = parser.parse_args()
    sentences = [letters(line) for line in args.corpus.read_text().splitlines() if line.strip()]
    spans = enumerate_spans(sentences, 5)
    stats = span_statistics(spans)
    profiles = learned_profiles(sentences, 5)
    profiles[EDGE] = Counter({"sentence_boundary": 1})
    codes, _ = learned_trit_codes(profiles, args.seed)
    rng = np.random.default_rng(args.seed + 2)
    probes = []
    for length, records in spans.items():
        chosen = rng.choice(len(records), min(args.sample_per_span_length, len(records)), replace=False)
        for index in chosen:
            _sid, _start, left, phrase, right = records[int(index)]
            association = (left,) + phrase + (right,)
            target = int(rng.integers(1, length + 1))
            probes.append((length, association, target))
    results = []
    for repetitions in args.repetitions:
        memory = SpanMemory(spans, codes, args.seed, repetitions)
        in_answer_set = exact_target = 0
        by_length = {str(length): {"queries": 0, "tensor_in_answers": 0}
                     for length in spans}
        for length, association, target in probes:
            retrieved = memory.query(association, target)
            valid = {answer["letter"] for answer in retrieved["all_stored_answers"]}
            hit = retrieved["tensor_letter"] in valid
            in_answer_set += hit
            exact_target += retrieved["tensor_letter"] == association[target]
            by_length[str(length)]["queries"] += 1
            by_length[str(length)]["tensor_in_answers"] += hit
        example = query_gap("he quick f_x runs", memory, stats, 5)
        fox_evidence = next((item for item in example["top_span_evidence"]
                             if item["span"] == "fox"), None)
        # The exact-index candidate set is independent of repetition count; the
        # tensor score is the measured quantity in this sweep.
        results.append({"repetitions": repetitions,
                        "attempted_writes": sum(len(records) for records in spans.values()) * 5 * repetitions,
                        "occupied_cells": sum(len(coordinates) for coordinates, _, _ in memory.cells.values()),
                        "counter_payload_bytes": sum(coordinates.nbytes + counters.nbytes
                                                     for coordinates, counters, _ in memory.cells.values()),
                        "sampled_queries": len(probes),
                        "tensor_in_stored_answer_set": in_answer_set,
                        "tensor_exact_original_letter": exact_target,
                        "fox_gap_tensor_letter": fox_evidence["tensor_letter"] if fox_evidence else None,
                        "by_span_length": by_length})
    output = {"corpus": str(args.corpus), "seed": args.seed,
              "sample_per_span_length": args.sample_per_span_length,
              "same_queries_for_every_setting": True,
              "results": results,
              "note": "Exact answer sets come from stored occurrences and do not depend on matchings. "
                      "Only tensor single-answer accuracy is tested here. Payload omits Python and index overhead."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
