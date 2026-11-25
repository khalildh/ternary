#!/usr/bin/env python3
"""Compare top-five rolling-state trits with a full-valued state cue.

Both models write the same number of sparse 4-way edges. The full-state model
samples its state coordinate from all width positions in proportion to the
coordinate magnitude, then reads that cell with the actual continuous value.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from all_span_sparse_tensor import learn_codes
from huggingface_token_memory import build_memory_inputs
from rolling_narity_token_memory import build_tensor, sparse_state_code
from rolling_signed_context_memory import RollingContext
from sparse_tensor_cells import read_scores
from sparse_write_load_probe import build_edges
from tinystories_probe import (REVISION, TOKENIZER, TOKENIZER_REVISION,
                               get_sample)


def dense_state(state):
    vector = state.vector().astype(np.float64)
    norm = float(np.linalg.norm(vector))
    return vector * (math.sqrt(5) / norm) if norm else vector


def make_examples(sequences, codes, width):
    cue_codes = dict(codes)
    zero = np.zeros(width, dtype=np.int8)
    cue_codes.update({token: zero for story in sequences for token in story
                      if token not in codes})
    examples = []
    for story_index, sequence in enumerate(sequences):
        state = RollingContext(cue_codes, recent_window=2)
        for position in range(1, len(sequence)):
            state.push(sequence[position - 1])
            if position < 2:
                continue
            examples.append((story_index, position, dense_state(state),
                             sequence[position - 2], sequence[position - 1],
                             sequence[position]))
    return examples, cue_codes


def build_full_state_tensor(examples, codes, matchings, seed, width):
    count = len(examples)
    positions = np.zeros((count, 4, 5), dtype=np.uint8)
    signs = np.ones((count, 4, 5), dtype=np.int8)
    positions[:, 0, :] = np.arange(5, dtype=np.uint8)
    states = np.stack([example[2] for example in examples])
    for row, example in enumerate(examples):
        for role, token in enumerate(example[3:6], 1):
            code = codes[token]
            positions[row, role] = np.flatnonzero(code)
            signs[row, role] = code[positions[row, role]]
    rng = np.random.default_rng(seed + 4000)
    edges, values = build_edges(positions, signs, matchings, rng, 0)
    l1 = np.abs(states).sum(axis=1)
    distribution = np.divide(np.abs(states), l1[:, None],
                             out=np.full_like(states, 1 / width),
                             where=l1[:, None] != 0)
    sampled = np.empty((count, matchings * 5), dtype=np.uint8)
    for row in range(count):
        sampled[row] = rng.choice(width, size=matchings * 5,
                                  p=distribution[row])
    weighted = values.astype(np.float64)
    for matching in range(matchings):
        begin, end = matching * count * 5, (matching + 1) * count * 5
        chosen = sampled[:, matching * 5:(matching + 1) * 5].reshape(-1)
        edges[begin:end, 0] = chosen
        records = np.repeat(np.arange(count), 5)
        weighted[begin:end] *= np.sign(states[records, chosen]) * l1[records]
    coordinates, inverse = np.unique(edges, axis=0, return_inverse=True)
    counters = np.bincount(inverse, weights=weighted).astype(np.float32)
    return coordinates, counters, {
        "associations": count,
        "attempted_writes": len(edges),
        "occupied_cells": len(coordinates),
        "packed_bytes": coordinates.nbytes + counters.nbytes,
        "mean_distinct_state_coordinates_per_association": round(
            float(np.mean([len(np.unique(row)) for row in sampled])), 2)}


def rank_scores(coordinates, counters, cue, codebook):
    weights = counters.astype(np.float64)
    for role in range(3):
        weights *= cue[role, coordinates[:, role]]
    role_scores = np.bincount(coordinates[:, 3], weights=weights,
                              minlength=cue.shape[1])
    return codebook.astype(np.float64) @ role_scores


def evaluate(examples, selected, cue_codes, sparse_cells, full_cells,
             vocabulary, codebook, width):
    index = {token: i for i, token in enumerate(vocabulary)}
    summaries = {name: {"top1": 0, "top5": 0, "zero_scores": 0, "mrr": 0.0}
                 for name in ("top5_trits", "full_read_sparse_write", "all_values")}
    energy = []
    oov_targets = 0
    rows = []
    for story_index, position, state_vector, left, right, target in examples:
        if (story_index, position) not in selected:
            continue
        target_index = index.get(target)
        oov_targets += target_index is None
        sparse_cue = np.zeros((4, width), dtype=np.int8)
        sparse_cue[0] = sparse_state_code(state_vector)
        sparse_cue[1], sparse_cue[2] = cue_codes[left], cue_codes[right]
        full_cue = sparse_cue.astype(np.float64)
        full_cue[0] = state_vector
        sparse_coordinates, sparse_counters, _ = sparse_cells
        scores = read_scores(sparse_coordinates, sparse_counters, sparse_cue, 3)
        sparse_scores = codebook.astype(np.int64) @ scores
        read_only_scores = rank_scores(sparse_coordinates, sparse_counters,
                                       full_cue, codebook)
        full_scores = rank_scores(*full_cells, full_cue, codebook)
        top = np.argsort(-np.abs(state_vector), kind="stable")[:5]
        energy.append(float(np.sum(state_vector[top] ** 2) /
                            np.sum(state_vector ** 2)) if np.any(state_vector) else 0)
        row = {"story_index": story_index, "position": position,
               "target_oov": target_index is None}
        for name, candidate_scores in (("top5_trits", sparse_scores),
                                       ("full_read_sparse_write", read_only_scores),
                                       ("all_values", full_scores)):
            summary = summaries[name]
            summary["zero_scores"] += not np.any(candidate_scores)
            if target_index is None:
                row[name + "_rank"] = 0
                continue
            order = np.argsort(-candidate_scores, kind="stable")
            target_rank = int(np.flatnonzero(order == target_index)[0]) + 1
            row[name + "_rank"] = target_rank
            summary["top1"] += target_rank == 1
            summary["top5"] += target_rank <= 5
            summary["mrr"] += 1 / target_rank
        rows.append(row)
    for summary in summaries.values():
        summary["mrr"] = round(summary["mrr"] / len(rows), 5)
    return {"queries": len(rows), "target_oov": oov_targets,
            "mean_top5_state_energy_fraction": round(float(np.mean(energy)), 5),
            "metrics": summaries, "query_ranks": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-cache", type=Path, required=True)
    parser.add_argument("--tokenizer-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-stories", type=int, default=48)
    parser.add_argument("--validation-stories", type=int, default=12)
    parser.add_argument("--validation-offset", type=int, default=0)
    parser.add_argument("--evaluation-stories", type=int, default=12)
    parser.add_argument("--width", type=int, choices=[64, 128, 256], default=256)
    parser.add_argument("--matchings", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--query-seed", type=int, default=20261109)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    if (args.width < 5 or min(args.train_stories, args.validation_stories,
                              args.evaluation_stories, args.matchings) < 1 or
            args.validation_offset < 0 or
            args.validation_offset + args.evaluation_stories > args.validation_stories):
        parser.error("invalid width or count")
    sample, sample_hash = get_sample(args.sample_cache, args.train_stories,
                                     args.validation_stories, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER, revision=TOKENIZER_REVISION, cache_dir=args.tokenizer_cache,
        use_fast=True, trust_remote_code=False)
    train = [tokenizer.encode(row["text"], add_special_tokens=False)[:64]
             for row in sample["train"]]
    validation_rows = sample["validation"][args.validation_offset:
                                           args.validation_offset + args.evaluation_stories]
    validation = [tokenizer.encode(row["text"], add_special_tokens=False)[:64]
                  for row in validation_rows]
    profiles, _ = build_memory_inputs(train)
    codes = learn_codes(profiles, args.seed, args.width)
    sparse_memory, _ = build_tensor(train, codes, max_local=2, recent_window=2,
                                    matchings=args.matchings, seed=args.seed)
    train_examples, _ = make_examples(train, codes, args.width)
    validation_examples, validation_codes = make_examples(validation, codes,
                                                          args.width)
    full_coordinates, full_counters, full_stats = build_full_state_tensor(
        train_examples, codes, args.matchings, args.seed, args.width)
    vocabulary = sorted(codes)
    codebook = np.stack([codes[token] for token in vocabulary])
    possible_validation = [(story, pos) for story, seq in enumerate(validation)
                           for pos in range(4, len(seq))]
    rng = np.random.default_rng(args.query_seed)
    chosen_val = rng.choice(len(possible_validation), size=120, replace=False)
    selected_val = {possible_validation[int(i)] for i in chosen_val}
    possible_train = [(story, pos) for story, seq in enumerate(train[:48])
                      for pos in range(4, len(seq))]
    rng = np.random.default_rng(args.query_seed)
    chosen_train = rng.choice(len(possible_train), size=120, replace=False)
    selected_train = {possible_train[int(i)] for i in chosen_train}
    heldout = evaluate(validation_examples, selected_val, validation_codes,
                       sparse_memory[4], (full_coordinates, full_counters),
                       vocabulary, codebook, args.width)
    stored = evaluate(train_examples, selected_train, codes, sparse_memory[4],
                      (full_coordinates, full_counters), vocabulary, codebook,
                      args.width)
    baseline_coordinates, baseline_counters, baseline_count = sparse_memory[4]
    output = {"method": "Full-valued rolling state as one sparse tensor role; "
                        "magnitude-weighted coordinate sampling and dense read",
              "dataset": "roneneldan/TinyStories",
              "dataset_revision_requested": args.revision,
              "sample_sha256": sample_hash,
              "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
              "train_stories": args.train_stories,
              "validation_stories": args.validation_stories,
              "validation_offset": args.validation_offset,
              "evaluation_story_rows": [row["row_idx"] for row in validation_rows],
              "max_tokens_per_story": 64,
              "width": args.width, "seed": args.seed,
              "query_seed": args.query_seed, "matchings": args.matchings,
              "baseline_sparse_tensor": {
                  "associations": baseline_count,
                  "occupied_cells": len(baseline_coordinates),
                  "packed_bytes": baseline_coordinates.nbytes + baseline_counters.nbytes},
              "full_state_tensor": full_stats,
              "codebook_bytes": codebook.nbytes,
              "heldout": heldout, "stored": stored,
              "limitations": "All rolling coordinates can influence a write or read, but "
                             "each association still samples only matchings*5 state "
                             "coordinates. Magnitude-weighted sampling adds variance. "
                             "This does not materialize a 256-way tensor and does not "
                             "prove preservation of long-context information."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"heldout": {k: v for k, v in heldout.items()
                                   if k != "query_ranks"},
                      "stored": {k: v for k, v in stored.items()
                                 if k != "query_ranks"},
                      "full_state_tensor": full_stats}, indent=2))


if __name__ == "__main__":
    main()
