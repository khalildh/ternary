#!/usr/bin/env python3
"""Sparse ternary letter memory using local offsets around a missing character."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from concept_space_memory import learned_trit_codes, profile_cosine
from letter_concept_memory import SPACE, letters
from n12_sparse_tensor import aggregate_byte_coordinates
from sparse_tensor_cells import read_scores, topk
from sparse_write_load_probe import build_edges

WIDTH = 64
ACTIVE = 5


def relative_features(sentence, position, radius):
    features = Counter()
    for offset in range(-radius, radius + 1):
        other = position + offset
        if offset and 0 <= other < len(sentence):
            features[f"offset:{offset}:token:{sentence[other]}"] += 1
    return features


def learned_profiles(sentences, radius):
    profiles = defaultdict(Counter)
    for sentence in sentences:
        for position, token in enumerate(sentence):
            profiles[token].update(relative_features(sentence, position, radius))
    return profiles


def parse_gap(pattern):
    tokens = tuple("<gap>" if char == "_" else SPACE if char == " " else char.lower()
                   for char in pattern if char.isalpha() or char in " _")
    if tokens.count("<gap>") != 1:
        raise ValueError("Pattern must contain exactly one underscore")
    return tokens, tokens.index("<gap>")


class RelativeLetterMemory:
    def __init__(self, sentences, radii, seed, matchings):
        self.sentences = sentences
        self.radii = radii
        self.seed = seed
        self.profiles = learned_profiles(sentences, max(radii))
        self.codes, self.feature_count = learned_trit_codes(self.profiles, seed)
        self.exact = defaultdict(Counter)
        self.support = defaultdict(lambda: defaultdict(set))
        self.cells = {}
        for radius in radii:
            arity = 2 * radius + 1
            windows = []
            for sentence_id, sentence in enumerate(sentences):
                for center in range(radius, len(sentence) - radius):
                    window = sentence[center - radius:center + radius + 1]
                    cue = window[:radius] + window[radius + 1:]
                    self.exact[(radius, cue)][window[radius]] += 1
                    self.support[(radius, cue)][window[radius]].add(sentence_id)
                    windows.append(window)
            pos = np.array([[[i for i in np.flatnonzero(self.codes[token])]
                             for token in window] for window in windows], dtype=np.uint8)
            sign = np.array([[self.codes[token][pos[row, role]] for role, token in enumerate(window)]
                             for row, window in enumerate(windows)], dtype=np.int8)
            rng = np.random.default_rng(seed + radius)
            edges, values = build_edges(pos, sign, matchings, rng, 0)
            coordinates, counters, _ = aggregate_byte_coordinates(edges, values)
            self.cells[radius] = (coordinates, counters, len(windows))

    def query(self, sentence_with_letter, missing_position, radius):
        if radius not in self.cells:
            raise ValueError(f"Supported radii: {self.radii}")
        if not radius <= missing_position < len(sentence_with_letter) - radius:
            return {"all_stored_answers": [], "tensor_token": None,
                    "reason": "not enough letters on both sides"}
        window = sentence_with_letter[missing_position - radius:missing_position + radius + 1]
        cue = window[:radius] + window[radius + 1:]
        key = (radius, cue)
        all_answers = [{"token": token, "count": count,
                        "sentence_ids": sorted(self.support[key][token])}
                       for token, count in sorted(self.exact[key].items())]
        vectors = np.zeros((2 * radius + 1, WIDTH), dtype=np.int8)
        roles = [role for role in range(2 * radius + 1) if role != radius]
        vectors[roles] = [self.codes[token] for token in cue]
        coordinates, counters, _ = self.cells[radius]
        scores = read_scores(coordinates, counters, vectors, radius)
        if not np.any(scores):
            return {"all_stored_answers": all_answers, "tensor_token": None,
                    "reason": "no tensor signal"}
        result = topk(scores, ACTIVE, np.random.default_rng(self.seed + radius))
        vector = np.zeros(WIDTH, dtype=np.int8)
        for position, trit in result.items():
            vector[position] = trit
        token = next((token for token, code in self.codes.items() if np.array_equal(code, vector)), None)
        return {"all_stored_answers": all_answers, "tensor_token": token,
                "reason": "exact code match" if token else "mixed vector outside codebook"}

    def context_candidates(self, sentence_with_letter, missing_position, radius):
        profile = relative_features(sentence_with_letter, missing_position, radius)
        scores = [(token, profile_cosine(profile, candidate))
                  for token, candidate in self.profiles.items()]
        return [{"token": token, "similarity": round(score, 4)}
                for token, score in sorted(scores, key=lambda pair: (-pair[1], pair[0]))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--matchings", type=int, default=100)
    parser.add_argument("--radii", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = parser.parse_args()
    sentences = [letters(line) for line in args.corpus.read_text().splitlines() if line.strip()]
    memory = RelativeLetterMemory(sentences, args.radii, args.seed, args.matchings)
    examples = {}
    for pattern in ["he quick f_x runs", "the quick f_x runs", "the red f_x runs"]:
        sequence, missing = parse_gap(pattern)
        radii = {}
        for radius in args.radii:
            radii[str(radius)] = memory.query(sequence, missing, radius)
        exact_radii = [r for r in args.radii if radii[str(r)]["all_stored_answers"]]
        fallback_radius = max(exact_radii) if exact_radii else None
        examples[pattern] = {
            "target_letter": "o", "by_radius": radii,
            "longest_exact_radius": fallback_radius,
            "longest_exact_answers": radii[str(fallback_radius)]["all_stored_answers"]
                                     if fallback_radius else [],
            "relative_profile_top_five": memory.context_candidates(sequence, missing, 2)[:5]}
    # Deleting the first character shifts all later absolute positions. Query
    # five surviving letters per sentence using the unchanged two-sided radius.
    rng = np.random.default_rng(args.seed + 1)
    deletion_trials = []
    for sentence in sentences:
        shortened = sentence[1:]
        possible = [position for position in range(2, len(shortened) - 2)
                    if shortened[position] != SPACE]
        chosen = rng.choice(possible, min(5, len(possible)), replace=False)
        for position in chosen:
            query = memory.query(shortened, int(position), 2)
            answers = {answer["token"] for answer in query["all_stored_answers"]}
            deletion_trials.append({"expected": shortened[position],
                                    "in_exact_answers": shortened[position] in answers,
                                    "tensor_exact": query["tensor_token"] == shortened[position]})
    result = {
        "corpus": str(args.corpus), "seed": args.seed,
        "tokenizer": "letters plus <space>; underscores mark query gaps",
        "code_width": WIDTH, "active_trits": ACTIVE,
        "relative_profile_features": memory.feature_count,
        "radii": args.radii, "matchings": args.matchings,
        "memory": {str(radius): {"associations": count,
                                 "occupied_cells": len(coordinates),
                                 "counter_payload_bytes": coordinates.nbytes + counters.nbytes}
                   for radius, (coordinates, counters, count) in memory.cells.items()},
        "examples": examples,
        "first_letter_deletion_radius_2": {
            "queries": len(deletion_trials),
            "expected_in_exact_answers": sum(t["in_exact_answers"] for t in deletion_trials),
            "tensor_exact": sum(t["tensor_exact"] for t in deletion_trials)},
        "limitations": "This uses local context windows and exact local matches. It is robust to edits "
                       "outside the window but not necessarily to edits inside it. The tensor emits one letter; "
                       "the exact index enumerates all stored local answers. No broad language claim."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"examples": {pattern: {"longest_exact_radius": value["longest_exact_radius"],
                                              "longest_exact_answers": value["longest_exact_answers"],
                                              "radius_2": value["by_radius"]["2"],
                                              "relative_profile_top_five": value["relative_profile_top_five"]}
                                   for pattern, value in examples.items()},
                      "first_letter_deletion_radius_2": result["first_letter_deletion_radius_2"],
                      "memory": result["memory"]}, indent=2))


if __name__ == "__main__":
    main()
