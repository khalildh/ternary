#!/usr/bin/env python3
"""Sparse ternary associative memory over a pretrained tokenizer's pieces.

Store adjacent token triples, not sentence IDs or full-sentence nodes. Test
unseen two-sided contexts and search outward from one ` fox` token cue.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from all_span_sparse_tensor import add_edge_code, learn_codes, materialize, rank_query
from sparse_tensor_cells import read_scores
from span5_memory import EDGE


BOUNDARY = (EDGE,)
ADJECTIVES = ("red", "gray", "quick", "clever")
VERBS = ("runs", "jumps", "hides")
UNSUPPORTED_PAIRS = (("bright", "runs"), ("red", "shines"),
                     ("white", "jumps"), ("clever", "hops"))


def build_memory_inputs(tokenized):
    profiles = defaultdict(Counter)
    triples = Counter()
    for sequence in tokenized:
        padded = [BOUNDARY] + sequence + [BOUNDARY]
        for position in range(1, len(padded) - 1):
            left, center, right = padded[position - 1:position + 2]
            triples[(left, center, right)] += 1
            profiles[center][f"L:{left!r}"] += 1
            profiles[center][f"R:{right!r}"] += 1
    return profiles, triples


def token_id(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1 or tokenizer.decode(ids) != text:
        raise ValueError(f"Expected one exact tokenizer piece for {text!r}: {ids}")
    return ids[0]


def decode_cue(coordinates, counters, codes, tokenizer, cue_ids,
               initial_pairs=150, beam_width=300, branch_width=15,
               steps_per_side=4, max_chars=35):
    if not cue_ids:
        raise ValueError("At least one cue token is required")
    vocabulary = sorted(token for token in codes if token != BOUNDARY) + [BOUNDARY]
    index = {token: i for i, token in enumerate(vocabulary)}
    edge_index = index[BOUNDARY]
    vectors = np.stack([codes[token] for token in vocabulary]).astype(np.int32)
    pieces = [tokenizer.decode([token]) if token != BOUNDARY else ""
              for token in vocabulary]
    width = vectors.shape[1]
    if len(cue_ids) == 1:
        center = vectors[index[cue_ids[0]]]
        matrix = np.zeros((width, width), dtype=np.int64)
        np.add.at(matrix, (coordinates[:, 0], coordinates[:, 2]),
                  counters.astype(np.int64) * center[coordinates[:, 1]])
        pair_scores = vectors.astype(np.int64) @ matrix @ vectors.T
        pair_order = np.argsort(-pair_scores.ravel(), kind="stable")[:initial_pairs]
        count = len(vocabulary)
        beam = [(-math.log(rank + 1),
                 (int(flat // count), index[cue_ids[0]], int(flat % count)))
                for rank, flat in enumerate(pair_order)]
    else:
        beam = [(0.0, tuple(index[token] for token in cue_ids))]
    completed = {}
    cache = {}

    def expand(path, side):
        if side == "left":
            if path[0] == edge_index:
                return [(0.0, path)]
            key = (side, path[0], path[1])
            cue = np.zeros((3, width), dtype=np.int8)
            cue[1], cue[2] = vectors[path[0]], vectors[path[1]]
            target = 0
        else:
            if path[-1] == edge_index:
                return [(0.0, path)]
            key = (side, path[-2], path[-1])
            cue = np.zeros((3, width), dtype=np.int8)
            cue[0], cue[1] = vectors[path[-2]], vectors[path[-1]]
            target = 2
        if key not in cache:
            role_scores = read_scores(coordinates, counters, cue, target)
            candidate_scores = vectors.astype(np.int64) @ role_scores
            cache[key] = np.argsort(-candidate_scores, kind="stable")[:branch_width]
        options = []
        for rank, candidate in enumerate(cache[key]):
            candidate = int(candidate)
            next_path = ((candidate,) + path) if side == "left" else path + (candidate,)
            if sum(len(pieces[i]) for i in next_path) <= max_chars:
                options.append((-math.log(rank + 1), next_path))
        return options

    for _ in range(steps_per_side):
        for side in ("left", "right"):
            proposed = {}
            for score, path in beam:
                for step_score, next_path in expand(path, side):
                    value = score + step_score
                    if value > proposed.get(next_path, -float("inf")):
                        proposed[next_path] = value
                    if next_path[0] == edge_index and next_path[-1] == edge_index:
                        completed[next_path] = max(value,
                                                   completed.get(next_path, -float("inf")))
            beam = sorted(((value, path) for path, value in proposed.items()),
                          key=lambda item: (-item[0], item[1]))[:beam_width]
            if not beam:
                break
        if not beam:
            break
    phrases = {}
    for path, score in completed.items():
        phrase = "".join(pieces[i] for i in path)
        row = phrases.get(phrase)
        if row is None or score > row["score"]:
            phrases[phrase] = {"text": phrase, "score": round(score, 4),
                               "pieces": [pieces[i] if i != edge_index else "<edge>"
                                          for i in path]}
    return sorted(phrases.values(), key=lambda row: (-row["score"], row["text"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--revision", default="607a30d783dfa663caf39e06633721c8d4cfcd7e")
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261109, 20261110, 20261111])
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--matchings", type=int, default=5)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                                cache_dir=args.cache_dir,
                                                use_fast=True, trust_remote_code=False)
    lines = [line for line in args.corpus.read_text().splitlines() if line]
    tokenized = [tokenizer.encode(line, add_special_tokens=False) for line in lines]
    assert [tokenizer.decode(sequence) for sequence in tokenized] == lines
    profiles, triples = build_memory_inputs(tokenized)
    fox_id = token_id(tokenizer, " fox")
    wolf_id = token_id(tokenizer, " wolf")
    target_ids = {fox_id, wolf_id}
    heldout = []
    observed = set(lines)
    for adjective in ADJECTIVES:
        for verb in VERBS:
            phrase = f"the {adjective} ___ {verb}"
            if phrase.replace("___", "fox") in observed or phrase.replace("___", "wolf") in observed:
                continue
            left, right = token_id(tokenizer, " " + adjective), token_id(tokenizer, " " + verb)
            if any((left, center, right) in triples for center in target_ids):
                raise AssertionError("Held-out triple was stored")
            heldout.append((phrase, left, right))
    if len(heldout) != 8:
        raise AssertionError(f"Expected eight held-out combinations, got {len(heldout)}")
    unsupported = []
    for adjective, verb in UNSUPPORTED_PAIRS:
        left, right = token_id(tokenizer, " " + adjective), token_id(tokenizer, " " + verb)
        jointly_supported = [center for center in profiles
                             if any(l == left and c == center for l, c, _ in triples)
                             and any(c == center and r == right for _, c, r in triples)]
        if jointly_supported:
            raise AssertionError(f"Control has pairwise support: {adjective}, {verb}")
        unsupported.append((f"the {adjective} ___ {verb}", left, right))
    original_fox = sorted(line for line in lines if "fox" in line)
    candidates = sorted(profiles)
    runs = []
    for seed in args.seeds:
        codes = learn_codes(profiles, seed, args.width)
        add_edge_code(codes, seed, args.width)
        coordinates, counters = materialize(triples, codes, args.matchings, seed)
        candidate_codes = np.stack([codes[token] for token in candidates])
        heldout_rows = []
        for phrase, left, right in heldout:
            ranked, score = rank_query(coordinates, counters, codes[left], codes[right],
                                       candidates, candidate_codes)
            top = [tokenizer.decode([token]) for token in ranked]
            heldout_rows.append({"pattern": phrase, "top_five_pieces": top,
                                 "top_score": score,
                                 "both_targets_top_two": set(ranked[:2]) == target_ids,
                                 "both_targets_top_five": target_ids <= set(ranked)})
        control_rows = []
        for phrase, left, right in unsupported:
            ranked, score = rank_query(coordinates, counters, codes[left], codes[right],
                                       candidates, candidate_codes)
            control_rows.append({"pattern": phrase,
                                 "top_five_pieces": [tokenizer.decode([token]) for token in ranked],
                                 "top_score": score})
        generated = decode_cue(coordinates, counters, codes, tokenizer, [fox_id])
        top20 = [row["text"] for row in generated[:20]]
        ranks = {row["text"]: rank for rank, row in enumerate(generated, 1)}
        multi_cue_rows = []
        for cue_text in (" red fox", " quick fox", " fox runs"):
            cue_ids = tokenizer.encode(cue_text, add_special_tokens=False)
            if len(cue_ids) != 2 or tokenizer.decode(cue_ids) != cue_text:
                raise AssertionError(f"Expected two exact tokens for {cue_text!r}")
            completions = decode_cue(coordinates, counters, codes, tokenizer, cue_ids)
            originals = sorted(line for line in lines if cue_text in line)
            completion_ranks = {row["text"]: rank
                                for rank, row in enumerate(completions, 1)}
            multi_cue_rows.append({"cue_text": cue_text.strip(), "cue_pieces":
                                   [tokenizer.decode([token]) for token in cue_ids],
                                   "completed_strings": len(completions),
                                   "original_sentence_ranks": {line: completion_ranks.get(line)
                                                               for line in originals},
                                   "top_20_generated": completions[:20],
                                   "all_generated": completions})
        runs.append({"seed": seed, "occupied_cells": len(coordinates),
                     "packed_tensor_bytes": coordinates.nbytes + counters.nbytes,
                     "codebook_bytes": sum(vector.nbytes for vector in codes.values()),
                     "heldout": heldout_rows,
                     "unsupported_controls": control_rows,
                     "heldout_both_targets_top_two": sum(row["both_targets_top_two"]
                                                         for row in heldout_rows),
                     "completed_strings": len(generated),
                     "original_fox_sentence_ranks": {text: ranks.get(text)
                                                     for text in original_fox},
                     "original_fox_sentences_generated": [text for text in original_fox
                                                           if any(row["text"] == text for row in generated)],
                     "original_fox_sentences_in_top_20": [text for text in original_fox
                                                           if text in top20],
                     "multi_cue": multi_cue_rows,
                     "all_generated": generated,
                     "top_20_generated": generated[:20]})
    output = {"tokenizer": args.model, "tokenizer_revision": args.revision,
              "cue_text": "fox",
              "cue_token_piece": " fox", "cue_token_id": fox_id,
              "sentences": len(lines), "token_positions": sum(map(len, tokenized)),
              "observed_token_types": len(profiles), "observed_triples": len(triples),
              "full_sentence_nodes": 0, "width": args.width, "active_trits": 5,
              "matchings": args.matchings, "heldout_contexts": len(heldout),
              "original_fox_sentences": original_fox,
              "runs": runs,
              "limitations": "Only adjacent pretrained token triples are stored. The decoder uses "
                             "a heuristic beam search and can produce original, novel, or malformed text. "
                             "Using ' fox' as cue is an explicit input normalization because the "
                             "tokenizer assigns bare 'fox' a different token ID. Packed array sizes "
                             "exclude indexing, vocabulary strings, and Python overhead."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"observed_token_types": len(profiles), "observed_triples": len(triples),
                      "runs": [{key: value for key, value in run.items()
                                if key not in ("heldout", "unsupported_controls",
                                               "all_generated", "top_20_generated",
                                               "multi_cue")}
                               | {"top_5_generated": run["top_20_generated"][:5]}
                               for run in runs]}, indent=2))


if __name__ == "__main__":
    main()
