#!/usr/bin/env python3
"""Materialize sparse cells with 256 separate rolling-state roles.

The full key has 256 ternary state roles, two exact recent-token roles, and a
target-code coordinate: arity 259. Projection controls bind smaller subsets
of state roles, making partial matching possible while preserving role identity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from all_span_sparse_tensor import learn_codes
from huggingface_token_memory import build_memory_inputs
from tinystories_dense_state_probe import make_examples
from tinystories_probe import (REVISION, TOKENIZER, TOKENIZER_REVISION,
                               get_sample)


def encode_recent(tokens):
    values = np.asarray(tokens, dtype=np.uint16)
    encoded = np.empty(2 * len(values), dtype=np.uint8)
    encoded[::2] = values & 255
    encoded[1::2] = values >> 8
    return encoded


def quantize(vector):
    return (np.sign(vector).astype(np.int8) + 1).astype(np.uint8)


def build_cells(examples, codes, width, mask_size, projections, seed,
                recent_tokens=2):
    if mask_size == 0 or mask_size == width:
        projections = 1
    if projections > 255:
        raise ValueError("At most 255 projections fit the one-byte mask ID")
    rng = np.random.default_rng(seed + mask_size * 1009)
    masks = [np.sort(rng.choice(width, size=mask_size, replace=False)).astype(np.uint8)
             for _ in range(projections)]
    count = len(examples)
    states = np.stack([quantize(example[2]) for example in examples])
    recent = np.stack([encode_recent(example[6] if len(example) > 6
                                     else example[3:5]) for example in examples])
    targets = np.stack([np.flatnonzero(codes[example[5]]) for example in examples])
    signs = np.stack([codes[example[5]][targets[row]]
                      for row, example in enumerate(examples)]).astype(np.int8)
    prefix_width = 1 + mask_size + 2 * recent_tokens
    rows = np.empty((count * projections * 5, prefix_width + 1), dtype=np.uint8)
    values = np.empty(len(rows), dtype=np.int8)
    for mask_index, mask in enumerate(masks):
        prefix = np.empty((count, prefix_width), dtype=np.uint8)
        prefix[:, 0] = mask_index
        if mask_size:
            prefix[:, 1:1 + mask_size] = states[:, mask]
        prefix[:, 1 + mask_size:] = recent
        begin, end = mask_index * count * 5, (mask_index + 1) * count * 5
        rows[begin:end, :-1] = np.repeat(prefix, 5, axis=0)
        rows[begin:end, -1] = targets.reshape(-1)
        values[begin:end] = signs.reshape(-1)
    coordinates, inverse = np.unique(rows, axis=0, return_inverse=True)
    counters = np.bincount(inverse, weights=values).astype(np.int32)
    begins = np.r_[0, np.flatnonzero(np.any(
        coordinates[1:, :-1] != coordinates[:-1, :-1], axis=1)) + 1]
    ends = np.r_[begins[1:], len(coordinates)]
    lookup = {coordinates[begin, :-1].tobytes(): (int(begin), int(end))
              for begin, end in zip(begins, ends)}
    return masks, coordinates, counters, lookup, {
        "arity": mask_size + recent_tokens + 1,
        "state_roles_per_cell": mask_size,
        "recent_token_roles_per_cell": recent_tokens,
        "projections": projections,
        "associations": count,
        "attempted_writes": len(rows),
        "occupied_cells": len(coordinates),
        "distinct_cue_keys": len(lookup),
        "packed_cell_bytes": coordinates.nbytes + counters.nbytes,
        "bytes_per_cell": coordinates.shape[1] + counters.dtype.itemsize}


def read(example, masks, coordinates, counters, lookup, codebook, width):
    state = quantize(example[2])
    recent = encode_recent(example[6] if len(example) > 6 else example[3:5])
    signal = np.zeros(width, dtype=np.int64)
    matched = 0
    for mask_index, mask in enumerate(masks):
        key = bytes([mask_index]) + state[mask].tobytes() + recent.tobytes()
        extent = lookup.get(key)
        if extent is None:
            continue
        matched += 1
        begin, end = extent
        np.add.at(signal, coordinates[begin:end, -1], counters[begin:end])
    scores = codebook.astype(np.int64) @ signal
    return scores, matched


def evaluate(examples, selected, memory, vocabulary, codebook, width):
    masks, coordinates, counters, lookup, _stats = memory
    index = {token: i for i, token in enumerate(vocabulary)}
    top1 = top5 = matched_queries = scored_queries = total_matched = target_oov = 0
    reciprocal = 0.0
    ranks = []
    for example in examples:
        story, position, _state, _left, _right, target = example[:6]
        if (story, position) not in selected:
            continue
        scores, matched = read(example, masks, coordinates, counters, lookup,
                               codebook, width)
        matched_queries += matched > 0
        informative = bool(matched > 0 and np.any(scores != 0))
        scored_queries += informative
        total_matched += matched
        target_index = index.get(target)
        target_oov += target_index is None
        rank = 0
        if target_index is not None and informative:
            order = np.argsort(-scores, kind="stable")
            rank = int(np.flatnonzero(order == target_index)[0]) + 1
            top1 += rank == 1
            top5 += rank <= 5
            reciprocal += 1 / rank
        ranks.append({"story": story, "position": position,
                      "matched_projections": matched, "target_rank": rank})
    return {"queries": len(ranks), "target_oov": target_oov,
            "queries_with_matched_cell": matched_queries,
            "queries_with_nonzero_score": scored_queries,
            "mean_matched_projections": round(total_matched / len(ranks), 3),
            "top1": top1, "top5": top5,
            "mrr_all_queries": round(reciprocal / len(ranks), 5),
            "query_ranks": ranks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-cache", type=Path, required=True)
    parser.add_argument("--tokenizer-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-stories", type=int, default=48)
    parser.add_argument("--validation-stories", type=int, default=24)
    parser.add_argument("--validation-offset", type=int, default=0)
    parser.add_argument("--width", type=int, choices=[64, 128, 256], default=256)
    parser.add_argument("--mask-sizes", type=int, nargs="+",
                        default=[0, 2, 4, 8, 16, 32, 256])
    parser.add_argument("--projections", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--query-seed", type=int, default=20261109)
    parser.add_argument("--recent-tokens", type=int, default=2)
    parser.add_argument("--minimum-query-position", type=int, default=4)
    parser.add_argument("--minimum-training-position", type=int, default=2)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    if (args.validation_offset not in (0, 12) or
            args.validation_stories < args.validation_offset + 12 or
            args.projections < 1 or args.projections > 255 or
            args.recent_tokens < 2 or args.recent_tokens > 32 or
            args.minimum_query_position < args.recent_tokens or
            args.minimum_training_position < 2 or
            any(size < 0 or size > args.width for size in args.mask_sizes)):
        parser.error("Invalid validation offset, mask size, or projection count")
    sample, digest = get_sample(args.sample_cache, args.train_stories,
                                args.validation_stories, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER, revision=TOKENIZER_REVISION, cache_dir=args.tokenizer_cache,
        use_fast=True, trust_remote_code=False)
    train = [tokenizer.encode(row["text"], add_special_tokens=False)[:64]
             for row in sample["train"]]
    validation_rows = sample["validation"][args.validation_offset:
                                           args.validation_offset + 12]
    validation = [tokenizer.encode(row["text"], add_special_tokens=False)[:64]
                  for row in validation_rows]
    if any(len(story) < 64 for story in validation):
        raise ValueError("Every evaluation story needs at least 64 token pieces")
    profiles, _ = build_memory_inputs(train)
    codes = learn_codes(profiles, args.seed, args.width)
    vocabulary = sorted(codes)
    codebook = np.stack([codes[token] for token in vocabulary])
    train_examples, _ = make_examples(train, codes, args.width)
    validation_examples, _ = make_examples(validation, codes, args.width)
    minimum_training = max(args.minimum_training_position, args.recent_tokens)
    train_examples = [example + (tuple(train[example[0]][
                      example[1] - args.recent_tokens:example[1]]),)
                      for example in train_examples if example[1] >= minimum_training]
    validation_examples = [example + (tuple(validation[example[0]][
                           example[1] - args.recent_tokens:example[1]]),)
                           for example in validation_examples
                           if example[1] >= args.minimum_query_position]
    positions = [(story, position) for story in range(12)
                 for position in range(args.minimum_query_position, 64)]
    rng = np.random.default_rng(args.query_seed)
    choice = rng.choice(len(positions), size=120, replace=False)
    selected_validation = {positions[int(i)] for i in choice}
    train_positions = [(story, position) for story in range(48)
                       for position in range(max(4, minimum_training), 64)]
    rng = np.random.default_rng(args.query_seed)
    choice = rng.choice(len(train_positions), size=120, replace=False)
    selected_train = {train_positions[int(i)] for i in choice}
    results = []
    for size in args.mask_sizes:
        memory = build_cells(train_examples, codes, args.width, size,
                             args.projections, args.seed, args.recent_tokens)
        stored = evaluate(train_examples, selected_train, memory, vocabulary,
                          codebook, args.width)
        heldout = evaluate(validation_examples, selected_validation, memory,
                           vocabulary, codebook, args.width)
        results.append({"mask_size": size, "storage": memory[4],
                        "stored": stored, "heldout": heldout})
        print(json.dumps({"mask_size": size, "packed_bytes": memory[4]["packed_cell_bytes"],
                          "stored_top1": stored["top1"],
                          "heldout_top1": heldout["top1"],
                          "heldout_matched": heldout["queries_with_matched_cell"]}),
              flush=True)
    output = {"method": "Sparse materialized coordinate cells for ternary "
                        "rolling roles, exact recent-token roles, and one "
                        "sparse target-code coordinate",
              "dataset": "roneneldan/TinyStories",
              "dataset_revision_requested": args.revision,
              "sample_sha256": digest,
              "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
              "train_stories": args.train_stories,
              "validation_story_rows": [row["row_idx"] for row in validation_rows],
              "max_tokens_per_story": 64,
              "recent_tokens": args.recent_tokens,
              "minimum_query_position": args.minimum_query_position,
              "minimum_training_position": minimum_training,
              "width": args.width, "seed": args.seed,
              "query_seed": args.query_seed,
              "projections": args.projections,
              "results": results,
              "limitations": "State magnitudes are ternary-quantized. Full 256-role "
                             "cells are exact conjunctions; projection cells "
                             "bind subsets of roles. Recent token IDs match "
                             "exactly. The target is decoded from a sparse "
                             "signed code, not an exact target-count index. "
                             "Packed payload excludes Python lookup overhead."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
