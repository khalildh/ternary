#!/usr/bin/env python3
"""Run the same incidence/prefix sparse tensor experiment with letter tokens."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from concept_space_memory import (build_prefix_memory, concept_candidates,
                                  gap_query, learned_trit_codes, make_profiles)

SPACE = "<space>"


def letters(line):
    """Keep letters and an explicit word-boundary token; ignore punctuation."""
    return tuple(SPACE if ch == " " else ch.lower()
                 for ch in line.strip() if ch.isalpha() or ch == " ")


def gap_pattern(sentence, target):
    return "".join("_" if i == target else " " if token == SPACE else token
                   for i, token in enumerate(sentence))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--matchings", type=int, default=100)
    args = parser.parse_args()
    sentences = [letters(line) for line in args.corpus.read_text().splitlines() if line.strip()]
    occurrences, profiles, positions = make_profiles(sentences)
    codes, feature_count = learned_trit_codes(profiles, args.seed)
    cells, exact, supporters = build_prefix_memory(sentences, codes, args.seed, args.matchings)
    # Test each observed full sentence with one omitted position at a time.
    tested, valid, exact_token = 0, 0, 0
    per_length = {}
    for sentence in sentences:
        arity = len(sentence)
        row = per_length.setdefault(str(arity), {"queries": 0, "tensor_in_stored_answers": 0})
        for target in range(arity):
            cue = sentence[:target] + sentence[target + 1:]
            retrieved = gap_query(cue, target, codes, cells, exact, supporters, args.seed)
            answers = {answer["token"] for answer in retrieved["all_stored_answers"]}
            tested += 1
            valid += retrieved["tensor_token"] in answers
            exact_token += retrieved["tensor_token"] == sentence[target]
            row["queries"] += 1
            row["tensor_in_stored_answers"] += retrieved["tensor_token"] in answers
    # Sample short and medium prefixes, varying the missing role.
    rng = np.random.default_rng(args.seed + 1)
    sampled_prefix_recall = {}
    for arity in [2, 3, 4, 5, 8, 12, 16, 20]:
        prefixes = [sentence[:arity] for sentence in sentences if len(sentence) >= arity]
        if not prefixes:
            continue
        correct = 0
        attempted = 0
        for prefix in prefixes:
            target = int(rng.integers(arity))
            cue = prefix[:target] + prefix[target + 1:]
            retrieved = gap_query(cue, target, codes, cells, exact, supporters, args.seed)
            valid_answers = {answer["token"] for answer in retrieved["all_stored_answers"]}
            correct += retrieved["tensor_token"] in valid_answers
            attempted += 1
        sampled_prefix_recall[str(arity)] = {"queries": attempted,
                                             "tensor_answer_in_stored_answers": correct}
    observed = letters("the red fox runs")
    target = "the red fox runs".find("fox") + 1
    observed_cue = observed[:target] + observed[target + 1:]
    observed_result = gap_query(observed_cue, target, codes, cells, exact, supporters, args.seed)
    unseen = letters("the quick fox runs")
    unseen_target = "the quick fox runs".find("fox") + 1
    unseen_cue = unseen[:unseen_target] + unseen[unseen_target + 1:]
    unseen_result = gap_query(unseen_cue, unseen_target, codes, cells, exact, supporters, args.seed)
    candidates = concept_candidates(unseen_cue, unseen_target, profiles, positions)
    payload = sum(coordinates.nbytes + counters.nbytes for coordinates, counters, _ in cells.values())
    result = {
        "corpus": str(args.corpus), "seed": args.seed, "tokenizer": "letters plus <space> word-boundary token",
        "sentences": len(sentences), "character_tokens": sum(map(len, sentences)),
        "vocabulary": len(codes), "context_features": feature_count,
        "code_width": 64, "active_trits": 5, "matchings": args.matchings,
        "arities": {str(arity): {"prefix_associations": count,
                                  "occupied_cells": len(coordinates),
                                  "counter_payload_bytes": coordinates.nbytes + counters.nbytes}
                    for arity, (coordinates, counters, count) in cells.items()},
        "total_prefix_associations": sum(count for _, _, count in cells.values()),
        "total_occupied_cells": sum(len(coordinates) for coordinates, _, _ in cells.values()),
        "tensor_counter_payload_bytes": payload,
        "observed_full_sentence_gap_recall": {
            "queries": tested, "tensor_in_stored_answers": valid,
            "tensor_exact_token": exact_token, "by_arity": per_length},
        "sampled_prefix_gap_recall": sampled_prefix_recall,
        "observed_example": {"pattern": gap_pattern(observed, target), "target": observed[target],
                             **observed_result},
        "unseen_example": {"pattern": gap_pattern(unseen, unseen_target),
                           "intended_letter": unseen[unseen_target],
                           "complete_sentence_seen": unseen in sentences,
                           **unseen_result, "context_candidates_top_five": candidates[:5]},
        "limitations": "Small designed corpus. Letter context profiles reflect spelling and position, "
                       "not necessarily word meanings. Exact return-all uses the incidence index; "
                       "the tensor returns one decoded letter. Payload excludes Python/index overhead."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ["character_tokens", "vocabulary",
                                                "total_prefix_associations", "total_occupied_cells",
                                                "tensor_counter_payload_bytes",
                                                "observed_full_sentence_gap_recall",
                                                "sampled_prefix_gap_recall",
                                                "observed_example", "unseen_example"]}, indent=2))


if __name__ == "__main__":
    main()
