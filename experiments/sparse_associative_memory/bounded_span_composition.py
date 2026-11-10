#!/usr/bin/env python3
"""Test bounded span-token tensor on systematically unseen text combinations.

No complete-sentence nodes, sentence IDs, or substring archive are stored in
the model. The output phrase is assembled from a query's observed outer text
and a center span proposed by the sparse ternary tensor.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from all_span_sparse_tensor import add_edge_code, learn_codes, materialize, rank_query
from all_span_token_context import build_lattice, chars, composed_candidates
from letter_concept_memory import letters
from span5_memory import display

ADJECTIVES = ("red", "gray", "quick", "clever")
VERBS = ("runs", "jumps", "hides")
TARGET_SPANS = {"fox", "wolf"}
UNSUPPORTED_PAIRS = (("bright", "runs"), ("red", "shines"),
                     ("white", "jumps"), ("quick", "glows"))


def heldout_contexts(sentences, triples):
    observed = {display(sentence) for sentence in sentences}
    cases = []
    for adjective in ADJECTIVES:
        for verb in VERBS:
            left = chars((adjective + " ")[-5:])
            right = chars((" " + verb)[:5])
            phrase = f"the {adjective} ___ {verb}"
            complete = [phrase.replace("___", target) for target in sorted(TARGET_SPANS)]
            if any(text in observed for text in complete):
                continue
            if any((l == left and r == right) for l, _center, r in triples):
                raise AssertionError(f"The supposedly unseen cue was stored: {phrase}")
            cases.append({"pattern": phrase, "adjective": adjective,
                          "verb": verb, "left": left, "right": right,
                          "unseen_complete_sentences": complete})
    return cases


def damaged_cues(left_code, right_code, rng, condition):
    left, right = left_code.copy(), right_code.copy()
    if condition != "clean":
        for vector in (left, right):
            position = rng.choice(np.flatnonzero(vector))
            if condition == "one_erasure_each":
                vector[position] = 0
            elif condition == "one_sign_flip_each":
                vector[position] *= -1
            else:
                raise ValueError(condition)
    return left, right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261109, 20261110, 20261111])
    parser.add_argument("--width", type=int, choices=[64, 128, 256], default=256)
    parser.add_argument("--matchings", type=int, default=5)
    args = parser.parse_args()
    sentences = [letters(line) for line in args.corpus.read_text().splitlines() if line.strip()]
    _occurrences, counts, profiles, triples, left_pairs, right_pairs = build_lattice(sentences, 5)
    complete_nodes = sum(sentence in profiles for sentence in sentences)
    if complete_nodes:
        raise AssertionError("A complete sentence entered the bounded span vocabulary")
    cases = heldout_contexts(sentences, triples)
    if len(cases) != 8:
        raise AssertionError(f"Expected eight held-out context pairs, got {len(cases)}")
    count_baseline = []
    for case in cases:
        ranked = composed_candidates(profiles, counts, case["left"], case["right"])
        top = [item["span"] for item in ranked[:5]]
        count_baseline.append({"pattern": case["pattern"], "top_five_spans": top,
                               "both_targets_top_two": set(top[:2]) == TARGET_SPANS})
    unsupported = []
    for adjective, verb in UNSUPPORTED_PAIRS:
        left = chars((adjective + " ")[-5:])
        right = chars((" " + verb)[:5])
        jointly_supported = [center for center in profiles
                             if left_pairs[(center, left)] and right_pairs[(center, right)]]
        if jointly_supported:
            raise AssertionError(f"Control has pairwise span support: {adjective}, {verb}")
        unsupported.append({"pattern": f"the {adjective} ___ {verb}",
                            "left": left, "right": right})
    candidates = sorted(profiles, key=display)
    results = []
    for seed in args.seeds:
        codes = learn_codes(profiles, seed, args.width)
        add_edge_code(codes, seed, args.width)
        candidate_codes = np.stack([codes[token] for token in candidates])
        coordinates, counters = materialize(triples, codes, args.matchings, seed)
        rng = np.random.default_rng(seed + 99)
        seed_results = []
        for case in cases:
            conditions = {}
            for condition in ("clean", "one_erasure_each", "one_sign_flip_each"):
                cue_left, cue_right = damaged_cues(codes[case["left"]],
                                                    codes[case["right"]], rng, condition)
                ranked, signal = rank_query(coordinates, counters, cue_left, cue_right,
                                             candidates, candidate_codes)
                top = [display(token) for token in ranked]
                conditions[condition] = {"top_five_spans": top, "top_score": signal,
                                         "top_one_is_target": top[0] in TARGET_SPANS,
                                         "both_targets_top_two": set(top[:2]) == TARGET_SPANS,
                                         "both_targets_top_five": TARGET_SPANS <= set(top)}
            seed_results.append({"pattern": case["pattern"],
                                 "left_span": display(case["left"]),
                                 "right_span": display(case["right"]),
                                 "unseen_complete_sentences": case["unseen_complete_sentences"],
                                 "conditions": conditions})
        negative_results = []
        for case in unsupported:
            ranked, signal = rank_query(coordinates, counters, codes[case["left"]],
                                         codes[case["right"]], candidates, candidate_codes)
            negative_results.append({"pattern": case["pattern"],
                                     "top_five_spans": [display(token) for token in ranked],
                                     "top_score": signal})
        summary = {}
        for condition in ("clean", "one_erasure_each", "one_sign_flip_each"):
            summary[condition] = {metric: sum(row["conditions"][condition][metric]
                                               for row in seed_results)
                                  for metric in ("top_one_is_target", "both_targets_top_two",
                                                 "both_targets_top_five")}
        results.append({"seed": seed, "occupied_cells": len(coordinates),
                        "counter_payload_bytes": coordinates.nbytes + counters.nbytes,
                        "summary": summary, "queries": seed_results,
                        "unsupported_controls": negative_results})
    aggregate = {}
    for condition in ("clean", "one_erasure_each", "one_sign_flip_each"):
        aggregate[condition] = {metric: sum(item["summary"][condition][metric]
                                            for item in results)
                                for metric in ("top_one_is_target", "both_targets_top_two",
                                               "both_targets_top_five")}
    output = {"corpus": str(args.corpus), "seeds": args.seeds, "width": args.width,
              "active_trits": 5, "matchings": args.matchings,
              "training_sentences": len(sentences), "span_length_limit": 5,
              "stored_span_types": len(profiles), "stored_relationships": len(triples),
              "stored_complete_sentence_nodes": complete_nodes,
              "heldout_context_pairs": len(cases),
              "unsupported_context_pairs": len(unsupported),
              "count_baseline": count_baseline,
              "count_baseline_both_targets_top_two": sum(item["both_targets_top_two"]
                                                         for item in count_baseline),
              "queries_per_condition": len(cases) * len(args.seeds),
              "aggregate": aggregate, "repetitions": results,
              "interpretation": "A new phrase is formed by inserting a tensor-ranked known span into outer query text. "
                                "The full phrase was absent from training. This does not create a learned code "
                                "for the new full phrase, and synthetic plausibility is not linguistic truth."
              }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"heldout_context_pairs": len(cases),
                      "queries_per_condition": output["queries_per_condition"],
                      "aggregate": aggregate,
                      "memory_bytes_by_seed": [item["counter_payload_bytes"] for item in results],
                      "first_seed_clean_examples": [
                          {"pattern": row["pattern"],
                           "top_five_spans": row["conditions"]["clean"]["top_five_spans"]}
                          for row in results[0]["queries"]],
                      "first_seed_unsupported_controls": results[0]["unsupported_controls"]},
                     indent=2))


if __name__ == "__main__":
    main()
