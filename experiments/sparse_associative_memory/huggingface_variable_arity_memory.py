#!/usr/bin/env python3
"""Variable-arity sparse ternary token memory without full-sentence windows.

Stores proper contiguous windows at arities 2..max_arity, including partial
windows that touch a sentence boundary. Queries supply all but one role.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from all_span_sparse_tensor import add_edge_code, learn_codes, materialize
from huggingface_token_memory import BOUNDARY, build_memory_inputs
from sparse_tensor_cells import read_scores


def windows_by_arity(tokenized, max_arity):
    grouped = defaultdict(Counter)
    for sentence in tokenized:
        padded = [BOUNDARY] + sentence + [BOUNDARY]
        for arity in range(2, min(max_arity, len(padded)) + 1):
            for start in range(len(padded) - arity + 1):
                end = start + arity
                # Original content occupies padded positions 1..len(sentence).
                # Exclude windows containing *every* original token, regardless
                # of whether they also include a boundary marker.
                if start <= 1 and end >= len(sentence) + 1:
                    continue
                grouped[arity][tuple(padded[start:end])] += 1
    return grouped


def name(token, tokenizer):
    return "<edge>" if token == BOUNDARY else tokenizer.decode([token])


def query(cells, codes, candidates, candidate_codes, known, target):
    arity = len(known) + 1
    if arity not in cells or any(token not in codes for token in known):
        return []
    coordinates, counters = cells[arity]
    cue = np.zeros((arity, candidate_codes.shape[1]), dtype=np.int8)
    positions = [position for position in range(arity) if position != target]
    cue[positions] = [codes[token] for token in known]
    scores = read_scores(coordinates, counters, cue, target)
    similarities = candidate_codes.astype(np.int64) @ scores
    ordered = np.argsort(-similarities, kind="stable")[:5]
    return [(candidates[int(i)], int(similarities[int(i)])) for i in ordered]


def generate_from_cue(cue_tokens, cells, codes, tokenizer, candidates, candidate_codes,
                      beam_width=300, branch_width=15, steps_per_side=4, max_chars=35):
    """Extend a fixed contiguous cue using the longest arity with tensor signal."""
    if len(cue_tokens) < 2:
        raise ValueError("Generation here starts from at least two cue tokens")
    vocabulary = candidates
    index = {token: i for i, token in enumerate(vocabulary)}
    edge_index = index[BOUNDARY]
    pieces = ["" if token == BOUNDARY else tokenizer.decode([token])
              for token in vocabulary]
    beam = [(0.0, tuple(index[token] for token in cue_tokens))]
    complete = {}
    cache = {}
    used_arities = Counter()
    max_arity = max(cells)

    def options(path, side):
        if side == "left" and path[0] == edge_index:
            return [(0.0, path)]
        if side == "right" and path[-1] == edge_index:
            return [(0.0, path)]
        for known_count in range(min(len(path), max_arity - 1), 0, -1):
            known_indices = path[:known_count] if side == "left" else path[-known_count:]
            cache_key = (side, known_indices)
            if cache_key not in cache:
                arity = known_count + 1
                if arity not in cells:
                    continue
                known = tuple(vocabulary[i] for i in known_indices)
                target = 0 if side == "left" else known_count
                coordinates, counters = cells[arity]
                cue = np.zeros((arity, candidate_codes.shape[1]), dtype=np.int8)
                roles = [role for role in range(arity) if role != target]
                cue[roles] = [codes[token] for token in known]
                signal = read_scores(coordinates, counters, cue, target)
                similarities = candidate_codes.astype(np.int64) @ signal
                if np.any(similarities):
                    cache[cache_key] = np.argsort(-similarities, kind="stable")[:branch_width]
                    used_arities[arity] += 1
                else:
                    cache[cache_key] = None
            ranked = cache[cache_key]
            if ranked is None:
                continue
            out = []
            for rank, candidate in enumerate(ranked):
                candidate = int(candidate)
                next_path = ((candidate,) + path) if side == "left" else path + (candidate,)
                if sum(len(pieces[i]) for i in next_path) <= max_chars:
                    out.append((-math.log(rank + 1), next_path))
            return out
        return []

    for _ in range(steps_per_side):
        for side in ("left", "right"):
            proposed = {}
            for score, path in beam:
                for step_score, next_path in options(path, side):
                    value = score + step_score
                    proposed[next_path] = max(value, proposed.get(next_path, -float("inf")))
                    if next_path[0] == edge_index and next_path[-1] == edge_index:
                        complete[next_path] = max(value, complete.get(next_path, -float("inf")))
            beam = sorted(((value, path) for path, value in proposed.items()),
                          key=lambda item: (-item[0], item[1]))[:beam_width]
            if not beam:
                break
        if not beam:
            break
    phrases = {}
    for path, score in complete.items():
        text = "".join(pieces[i] for i in path)
        row = phrases.get(text)
        if row is None or score > row["score"]:
            phrases[text] = {"text": text, "score": round(score, 4),
                             "pieces": ["<edge>" if i == edge_index else pieces[i]
                                        for i in path]}
    ranked = sorted(phrases.values(), key=lambda row: (-row["score"], row["text"]))
    return ranked, dict(sorted(used_arities.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--revision", default="607a30d783dfa663caf39e06633721c8d4cfcd7e")
    parser.add_argument("--max-arity", type=int, default=5)
    parser.add_argument("--matchings", type=int, default=20)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261109, 20261110, 20261111])
    args = parser.parse_args()
    if args.max_arity < 2:
        parser.error("max-arity must be at least 2")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                                cache_dir=args.cache_dir, use_fast=True,
                                                trust_remote_code=False)
    lines = [line for line in args.corpus.read_text().splitlines() if line]
    tokenized = [tokenizer.encode(line, add_special_tokens=False) for line in lines]
    profiles, _adjacent_triples = build_memory_inputs(tokenized)
    grouped = windows_by_arity(tokenized, args.max_arity)
    if any(tuple(sentence) in grouped.get(len(sentence), {}) for sentence in tokenized):
        raise AssertionError("A complete training sentence entered the window store")
    candidates = sorted(profiles) + [BOUNDARY]
    exact_for_scoring = defaultdict(set)
    for arity, windows in grouped.items():
        for window in windows:
            for target in range(arity):
                known = window[:target] + window[target + 1:]
                exact_for_scoring[(arity, target, known)].add(window[target])
    runs = []
    for seed in args.seeds:
        codes = learn_codes(profiles, seed, args.width)
        add_edge_code(codes, seed, args.width)
        candidate_codes = np.stack([codes[token] for token in candidates])
        cells = {arity: materialize(windows, codes, args.matchings, seed + arity * 1000)
                 for arity, windows in grouped.items() if windows}
        arity_results = {}
        for arity, windows in grouped.items():
            correct_top1 = 0
            correct_top5 = 0
            queries = 0
            sample = None
            for window in windows:
                for target in range(arity):
                    known = window[:target] + window[target + 1:]
                    ranked = query(cells, codes, candidates, candidate_codes, known, target)
                    valid = exact_for_scoring[(arity, target, known)]
                    correct_top1 += bool(ranked and ranked[0][0] in valid)
                    correct_top5 += any(token in valid for token, _ in ranked)
                    queries += 1
                    if sample is None:
                        sample = {"known_roles": [name(token, tokenizer) for token in known],
                                  "missing_role": target,
                                  "valid_answers": [name(token, tokenizer) for token in sorted(valid)],
                                  "tensor_top_five": [{"token": name(token, tokenizer), "score": score}
                                                      for token, score in ranked]}
            coordinates, counters = cells[arity]
            arity_results[str(arity)] = {
                "unique_windows": len(windows), "queries": queries,
                "valid_top1": correct_top1, "valid_top5": correct_top5,
                "occupied_cells": len(coordinates),
                "packed_tensor_bytes": coordinates.nbytes + counters.nbytes,
                "example": sample}
        def one_piece(text):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) != 1 or tokenizer.decode(ids) != text:
                raise AssertionError(f"Expected one tokenizer piece: {text!r}")
            return ids[0]
        direct_examples = []
        for known, missing_role in (
            ([BOUNDARY, one_piece("the"), one_piece(" red")], 3),
            ([one_piece("the"), one_piece(" small"), one_piece(" ha")], 3),
            ([BOUNDARY, one_piece("the"), one_piece(" small"), one_piece(" ha")], 4),
        ):
            ranked = query(cells, codes, candidates, candidate_codes, known, missing_role)
            direct_examples.append({"arity": len(known) + 1,
                                    "known_roles": [name(token, tokenizer) for token in known],
                                    "missing_role": missing_role,
                                    "tensor_top_five": [{"token": name(token, tokenizer),
                                                         "score": score}
                                                        for token, score in ranked]})
        generation = []
        for cue_text in (" red fox", " quick fox", " fox runs"):
            cue_tokens = tokenizer.encode(cue_text, add_special_tokens=False)
            if len(cue_tokens) != 2 or tokenizer.decode(cue_tokens) != cue_text:
                raise AssertionError(f"Expected two cue pieces: {cue_text!r}")
            generated, used_arities = generate_from_cue(
                cue_tokens, cells, codes, tokenizer, candidates, candidate_codes)
            ranks = {row["text"]: rank for rank, row in enumerate(generated, 1)}
            originals = sorted(line for line in lines if cue_text in line)
            generation.append({"cue": cue_text.strip(), "tensor_arities_used": used_arities,
                               "completed_strings": len(generated),
                               "original_sentence_ranks": {line: ranks.get(line)
                                                           for line in originals},
                               "top_20": generated[:20], "all_generated": generated})
        runs.append({"seed": seed, "by_arity": arity_results,
                     "codebook_bytes": sum(vector.nbytes for vector in codes.values()),
                     "direct_examples": direct_examples,
                     "generation": generation})
    output = {"tokenizer": args.model, "tokenizer_revision": args.revision,
              "training_sentences": len(lines), "max_arity_requested": args.max_arity,
              "arities_stored": sorted(grouped), "matchings": args.matchings,
              "width": args.width, "active_trits": 5,
              "full_sentence_windows_stored": 0,
              "query_rule": "Given n-1 role tokens and a missing role position, contract only "
                            "the arity-n tensor and rank vocabulary codes; no exact index is used for answers.",
              "generation_rule": "Keep the multi-token cue fixed; at each open end, query the "
                                 "longest available arity tensor with a nonzero readout, "
                                 "backing off to shorter arities when needed.",
              "runs": runs,
              "limitation": "This corpus has only 4- and 5-token sentences, so proper windows reach "
                            "arity 5 at most. Storing a complete 4-token fox sentence as a 4-way "
                            "association would violate the no-full-sentence-window rule. "
                            "The exact window map is used only after retrieval to score results."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"arities_stored": output["arities_stored"],
                      "runs": [{"seed": run["seed"], "codebook_bytes": run["codebook_bytes"],
                                "by_arity": {arity: {key: value for key, value in row.items()
                                                     if key != "example"}
                                             for arity, row in run["by_arity"].items()}}
                               for run in runs]}, indent=2))


if __name__ == "__main__":
    main()
