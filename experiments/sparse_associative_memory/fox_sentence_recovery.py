#!/usr/bin/env python3
"""Attempt to reconstruct complete text from only a 'fox' span cue.

The decoder reads bounded span codes and coordinate-sparse tensor cells. It
never consults training sentences or exact triples while proposing paths.
Training lines are used afterward only to measure exact recovery.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from all_span_sparse_tensor import add_edge_code, learn_codes, materialize
from all_span_token_context import build_lattice, chars
from letter_concept_memory import letters
from sparse_tensor_cells import read_scores
from span5_memory import EDGE, display


def top_indices(scores, limit):
    return np.argsort(-scores, kind="stable")[:limit]


def decode(coordinates, counters, codes, width, initial_pairs, beam_width,
           branch_width, steps_per_side, max_chars):
    tokens = sorted(codes, key=display)
    token_index = {token: i for i, token in enumerate(tokens)}
    vectors = np.stack([codes[token] for token in tokens]).astype(np.int32)
    fox_id, edge_id = token_index[chars("fox")], token_index[(EDGE,)]
    fox_vector = vectors[fox_id]

    # Contract only the known center role. This ranks possible left/right
    # neighbors without a second cue or a corpus lookup.
    pair_matrix = np.zeros((width, width), dtype=np.int64)
    np.add.at(pair_matrix, (coordinates[:, 0], coordinates[:, 2]),
              counters.astype(np.int64) * fox_vector[coordinates[:, 1]])
    pair_scores = vectors.astype(np.int64) @ pair_matrix @ vectors.T
    first = top_indices(pair_scores.ravel(), initial_pairs)
    n = len(tokens)
    beam = [(-math.log(rank + 1), (int(i // n), fox_id, int(i % n)))
            for rank, i in enumerate(first)]
    complete = {}
    cache = {}

    def visible_length(path):
        return sum(len(tokens[i]) for i in path if i != edge_id)

    def expand(path, side):
        if side == "left":
            if path[0] == edge_id:
                return [(0.0, path)]
            cue = np.zeros((3, width), dtype=np.int8)
            cue[1] = vectors[path[0]]
            cue[2] = vectors[path[1]]
            target = 0
            key = (side, path[0], path[1])
        else:
            if path[-1] == edge_id:
                return [(0.0, path)]
            cue = np.zeros((3, width), dtype=np.int8)
            cue[0] = vectors[path[-2]]
            cue[1] = vectors[path[-1]]
            target = 2
            key = (side, path[-2], path[-1])
        if key not in cache:
            role_scores = read_scores(coordinates, counters, cue, target)
            candidate_scores = vectors.astype(np.int64) @ role_scores
            cache[key] = top_indices(candidate_scores, branch_width)
        options = []
        for rank, candidate in enumerate(cache[key]):
            candidate = int(candidate)
            next_path = ((candidate,) + path) if side == "left" else (path + (candidate,))
            if visible_length(next_path) <= max_chars:
                options.append((-math.log(rank + 1), next_path))
        return options

    for _ in range(steps_per_side):
        for side in ("left", "right"):
            proposed = {}
            for score, path in beam:
                for step_score, next_path in expand(path, side):
                    next_score = score + step_score
                    if next_score > proposed.get(next_path, -float("inf")):
                        proposed[next_path] = next_score
                    if next_path[0] == edge_id and next_path[-1] == edge_id:
                        complete[next_path] = max(next_score,
                                                  complete.get(next_path, -float("inf")))
            beam = sorted(((score, path) for path, score in proposed.items()),
                          key=lambda item: (-item[0], item[1]))[:beam_width]
            if not beam:
                break
        if not beam:
            break

    phrases = {}
    for path, score in complete.items():
        phrase = "".join(display(tokens[i]) for i in path if i != edge_id)
        record = phrases.get(phrase)
        if record is None or score > record["score"]:
            phrases[phrase] = {"text": phrase, "score": round(score, 4),
                               "spans": [display(tokens[i]) for i in path]}
    ranked = sorted(phrases.values(), key=lambda item: (-item["score"], item["text"]))
    return ranked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261109, 20261110, 20261111])
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--matchings", type=int, default=5)
    parser.add_argument("--initial-pairs", type=int, default=150)
    parser.add_argument("--beam-width", type=int, default=300)
    parser.add_argument("--branch-width", type=int, default=15)
    parser.add_argument("--steps-per-side", type=int, default=5)
    parser.add_argument("--max-chars", type=int, default=30)
    args = parser.parse_args()
    sentences = [letters(line) for line in args.corpus.read_text().splitlines() if line.strip()]
    _occurrences, _counts, profiles, triples, _left, _right = build_lattice(sentences, 5)
    if any(sentence in profiles for sentence in sentences):
        raise AssertionError("Complete sentence in bounded span vocabulary")
    truth = sorted(line for line in args.corpus.read_text().splitlines() if "fox" in line)
    results = []
    for seed in args.seeds:
        codes = learn_codes(profiles, seed, args.width)
        add_edge_code(codes, seed, args.width)
        coordinates, counters = materialize(triples, codes, args.matchings, seed)
        ranked = decode(coordinates, counters, codes, args.width, args.initial_pairs,
                        args.beam_width, args.branch_width, args.steps_per_side, args.max_chars)
        recovered = [text for text in truth if any(row["text"] == text for row in ranked)]
        top_text = [row["text"] for row in ranked[:20]]
        results.append({"seed": seed, "completed_paths": len(ranked),
                        "exact_originals_recovered_anywhere": recovered,
                        "exact_originals_in_top_20": [text for text in truth if text in top_text],
                        "top_20": ranked[:20]})
    output = {"cue": "fox", "ground_truth_original_sentences_with_fox": truth,
              "span_length_limit": 5,
              "decoder": {"initial_pairs": args.initial_pairs, "beam_width": args.beam_width,
                          "branch_width": args.branch_width,
                          "steps_per_side": args.steps_per_side,
                          "max_chars": args.max_chars,
                          "score": "sum of negative log local candidate ranks"},
              "results": results,
              "warning": "Beam search is approximate. A completed path only means the tensor chose "
                         "boundary tokens at both ends; it is not proof of a genuine original sentence. "
                         "The corpus is used only after decoding to measure exact recovery."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"ground_truth": truth,
                      "results": [{key: value for key, value in result.items() if key != "top_20"}
                                  | {"top_5": result["top_20"][:5]}
                                  for result in results]}, indent=2))


if __name__ == "__main__":
    main()
