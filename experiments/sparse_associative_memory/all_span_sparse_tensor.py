#!/usr/bin/env python3
"""Write all span-token triples into an actual sparse ternary tensor."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from all_span_token_context import build_lattice, chars
from concept_space_memory import learned_trit_codes
from letter_concept_memory import letters
from n12_sparse_tensor import aggregate_byte_coordinates
from sparse_tensor_cells import read_scores
from sparse_write_load_probe import build_edges
from span5_memory import EDGE, display

ACTIVE = 5


def learn_codes(profiles, seed, width):
    if width == 64:
        return learned_trit_codes(profiles, seed)[0]
    tokens = sorted(profiles)
    features = sorted({feature for profile in profiles.values() for feature in profile})
    feature_index = {feature: i for i, feature in enumerate(features)}
    matrix = np.zeros((len(tokens), len(features)), dtype=np.float64)
    for row, token in enumerate(tokens):
        for feature, count in profiles[token].items():
            matrix[row, feature_index[feature]] = count
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1)
    projection = matrix @ np.random.default_rng(seed).standard_normal((len(features), width))
    codes, used = {}, set()
    for row, token in enumerate(tokens):
        order = np.argsort(-np.abs(projection[row]))
        selected = order[:ACTIVE].copy()
        vector = np.zeros(width, dtype=np.int8)
        vector[selected] = np.where(projection[row, selected] >= 0, 1, -1)
        for alternative in order[ACTIVE:]:
            if tuple(vector.tolist()) not in used:
                break
            vector[selected[-1]] = 0
            selected[-1] = alternative
            vector[alternative] = 1 if projection[row, alternative] >= 0 else -1
        key = tuple(vector.tolist())
        if key in used:
            raise RuntimeError("Could not disambiguate codebook")
        used.add(key)
        codes[token] = vector
    return codes


def add_edge_code(codes, seed, width):
    rng = np.random.default_rng(seed + 991)
    occupied = {tuple(code.tolist()) for code in codes.values()}
    while True:
        vector = np.zeros(width, dtype=np.int8)
        positions = rng.choice(width, ACTIVE, replace=False)
        vector[positions] = rng.choice(np.array([-1, 1], dtype=np.int8), ACTIVE)
        if tuple(vector.tolist()) not in occupied:
            codes[(EDGE,)] = vector
            return


def materialize(triples, codes, repetitions, seed):
    keys = list(triples)
    weights = np.array([triples[key] for key in keys], dtype=np.int32)
    pos = np.array([[[i for i in np.flatnonzero(codes[token])]
                     for token in key] for key in keys], dtype=np.uint8)
    sign = np.array([[codes[token][pos[row, role]] for role, token in enumerate(key)]
                     for row, key in enumerate(keys)], dtype=np.int8)
    rng = np.random.default_rng(seed + repetitions * 1000)
    edges, values = build_edges(pos, sign, repetitions, rng, 0)
    per_edge_weights = np.tile(np.repeat(weights, ACTIVE), repetitions)
    weighted_values = values.astype(np.int32) * per_edge_weights
    coordinates, counters, _ = aggregate_byte_coordinates(edges, weighted_values)
    return coordinates, counters


def rank_query(coordinates, counters, cue_left, cue_right, candidates, candidate_codes):
    cue = np.zeros((3, candidate_codes.shape[1]), dtype=np.int8)
    cue[0], cue[2] = cue_left, cue_right
    scores = read_scores(coordinates, counters, cue, 1)
    similarities = candidate_codes.astype(np.int64) @ scores
    ranked = np.argsort(-similarities, kind="stable")
    return [candidates[int(i)] for i in ranked[:5]], int(np.max(similarities))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory-file", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--width", type=int, choices=[64, 128, 256], default=64)
    parser.add_argument("--repetitions", type=int, nargs="+", default=[1, 5, 20])
    parser.add_argument("--queries", type=int, default=120)
    parser.add_argument("--save-repetitions", type=int, default=5)
    args = parser.parse_args()
    sentences = [letters(line) for line in args.corpus.read_text().splitlines() if line.strip()]
    _occurrences, _counts, profiles, triples, _left, _right = build_lattice(sentences, 5)
    codes = learn_codes(profiles, args.seed, args.width)
    add_edge_code(codes, args.seed, args.width)
    candidates = sorted(profiles, key=display)  # center spans, excluding edge marker
    candidate_codes = np.stack([codes[token] for token in candidates])
    valid_by_pair = defaultdict(set)
    for left, center, right in triples:
        valid_by_pair[(left, right)].add(center)
    keys = list(triples)
    rng = np.random.default_rng(args.seed + 7)
    selected = rng.choice(len(keys), min(args.queries, len(keys)), replace=False)
    probes = []
    for i in selected:
        left, center, right = keys[int(i)]
        cue_options = {}
        for condition in ("clean", "one_erasure_each", "one_sign_flip_each"):
            left_code, right_code = codes[left].copy(), codes[right].copy()
            if condition != "clean":
                for vector in (left_code, right_code):
                    position = rng.choice(np.flatnonzero(vector))
                    if condition == "one_erasure_each":
                        vector[position] = 0
                    else:
                        vector[position] *= -1
            cue_options[condition] = (left_code, right_code)
        probes.append((left, center, right, cue_options))
    results = []
    for repetitions in args.repetitions:
        coordinates, counters = materialize(triples, codes, repetitions, args.seed)
        per_condition = {}
        examples = []
        for condition in ("clean", "one_erasure_each", "one_sign_flip_each"):
            valid_top1 = true_top5 = valid_top5 = zero_signal = 0
            for row, (left, center, right, cue_options) in enumerate(probes):
                top5, signal = rank_query(coordinates, counters, *cue_options[condition],
                                           candidates, candidate_codes)
                valid = valid_by_pair[(left, right)]
                valid_top1 += top5[0] in valid
                valid_top5 += any(token in valid for token in top5)
                true_top5 += center in top5
                zero_signal += signal == 0
                if condition == "clean" and row < 3:
                    examples.append({"left": display(left), "true_center": display(center),
                                     "right": display(right),
                                     "top_five": [display(token) for token in top5],
                                     "valid_centers": [display(token) for token in sorted(valid)]})
            per_condition[condition] = {"queries": len(probes), "valid_top1": valid_top1,
                                        "valid_top5": valid_top5, "true_center_top5": true_top5,
                                        "zero_signal": zero_signal}
        illustrative_queries = []
        for left_text, right_text in [("red ", " run"), ("uick ", " run")]:
            top5, _ = rank_query(coordinates, counters, codes[chars(left_text)],
                                  codes[chars(right_text)], candidates, candidate_codes)
            illustrative_queries.append({"left_span": left_text, "right_span": right_text,
                                         "exact_triple_seen": bool(valid_by_pair.get((chars(left_text),
                                                                                      chars(right_text)))),
                                         "tensor_top_five": [display(token) for token in top5]})
        results.append({"repetitions": repetitions,
                        "attempted_writes": len(triples) * repetitions * ACTIVE,
                        "occupied_cells": len(coordinates),
                        "counter_payload_bytes": coordinates.nbytes + counters.nbytes,
                        "conditions": per_condition, "examples": examples,
                        "illustrative_queries": illustrative_queries})
        if repetitions == args.save_repetitions:
            vocabulary = sorted(codes, key=display)
            names = [display(token) for token in vocabulary]
            args.memory_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.memory_file, coordinates=coordinates, counters=counters,
                                vocabulary=np.array(names, dtype=f"U{max(map(len, names))}"),
                                code_vectors=np.stack([codes[token] for token in vocabulary]))
    output = {"corpus": str(args.corpus), "seed": args.seed,
              "span_types": len(profiles), "observed_triples": len(triples),
              "code_width": args.width, "active_trits": ACTIVE,
              "same_seeded_queries_for_all_settings": True,
              "results": results,
              "memory_file": str(args.memory_file),
              "memory_file_bytes": args.memory_file.stat().st_size if args.memory_file.exists() else None,
              "limitations": "The tensor is actual sparse signed additive cell storage. Exact triples are used only "
                             "to score retrieval, not to form tensor answers. Heavy overlap among all spans "
                             "may overload the chosen width. Payload excludes Python and index overhead."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"observed_triples": len(triples), "results": [
        {"repetitions": item["repetitions"], "occupied_cells": item["occupied_cells"],
         "counter_payload_bytes": item["counter_payload_bytes"],
         "conditions": item["conditions"]} for item in results]}, indent=2))


if __name__ == "__main__":
    main()
