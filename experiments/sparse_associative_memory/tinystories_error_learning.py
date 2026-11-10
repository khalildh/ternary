#!/usr/bin/env python3
"""Train existing sparse tensor cells with a pairwise prediction-error update.

The base memory is the same rolling 4-way TinyStories tensor. Its occupied
coordinates stay fixed. A mistake changes only counters for cells reached by
the cue and discriminating the true token from the incorrect winner.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from all_span_sparse_tensor import learn_codes
from huggingface_token_memory import build_memory_inputs
from rolling_narity_token_memory import build_tensor, sparse_state_code
from rolling_signed_context_memory import RollingContext
from sparse_tensor_cells import read_scores
from tinystories_probe import (REVISION, TOKENIZER, TOKENIZER_REVISION,
                               get_sample)


def make_rows(sequences, codes, width, positions=None):
    zero = np.zeros(width, dtype=np.int8)
    cue_codes = dict(codes)
    cue_codes.update({token: zero for story in sequences for token in story
                      if token not in codes})
    rows = []
    for story_index, story in enumerate(sequences):
        state = RollingContext(cue_codes, recent_window=2)
        for position in range(1, len(story)):
            state.push(story[position - 1])
            if position < 4 or (positions is not None and
                                (story_index, position) not in positions):
                continue
            cue = np.zeros((4, width), dtype=np.int8)
            cue[0] = sparse_state_code(state.vector())
            cue[1] = cue_codes[story[position - 2]]
            cue[2] = cue_codes[story[position - 1]]
            rows.append((story_index, position, cue, story[position]))
    return rows


def rank(cue, coordinates, counters, codebook):
    role_scores = read_scores(coordinates, counters, cue, 3)
    scores = codebook.astype(np.int64) @ role_scores
    order = np.argsort(-scores, kind="stable")
    return scores, order


def evaluate(rows, coordinates, counters, vocabulary, codebook):
    index = {token: i for i, token in enumerate(vocabulary)}
    top1 = top5 = eligible = zero_scores = 0
    reciprocal = 0.0
    for _story, _position, cue, target in rows:
        if target not in index:
            continue
        eligible += 1
        scores, order = rank(cue, coordinates, counters, codebook)
        zero_scores += not np.any(scores)
        target_rank = int(np.flatnonzero(order == index[target])[0]) + 1
        top1 += target_rank == 1
        top5 += target_rank <= 5
        reciprocal += 1 / target_rank
    return {"queries": len(rows), "eligible_targets": eligible,
            "top1": int(top1), "top5": int(top5),
            "zero_score_eligible_queries": int(zero_scores),
            "mrr_all_queries": round(reciprocal / len(rows), 5)}


def correct(cue, true_index, predicted_index, coordinates, counters, codebook,
            learning_rate):
    cue_product = np.ones(len(coordinates), dtype=np.int32)
    for role in range(3):
        cue_product *= cue[role, coordinates[:, role]]
    target_coordinates = coordinates[:, 3]
    contrast = (codebook[true_index, target_coordinates].astype(np.int32) -
                codebook[predicted_index, target_coordinates].astype(np.int32))
    gradient = cue_product * contrast
    touched = gradient != 0
    counters[touched] += learning_rate * gradient[touched]
    return int(np.count_nonzero(touched))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-cache", type=Path, required=True)
    parser.add_argument("--tokenizer-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-stories", type=int, default=48)
    parser.add_argument("--validation-stories", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--query-seed", type=int, default=20261109)
    parser.add_argument("--width", type=int, choices=[64, 128, 256], default=64)
    parser.add_argument("--matchings", type=int, default=8)
    parser.add_argument("--train-queries-per-epoch", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=int, default=1)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    if min(args.train_stories, args.validation_stories, args.matchings,
           args.train_queries_per_epoch, args.epochs, args.learning_rate) < 1:
        parser.error("counts and learning rate must be positive")
    sample, digest = get_sample(args.sample_cache, args.train_stories,
                                args.validation_stories, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER, revision=TOKENIZER_REVISION, cache_dir=args.tokenizer_cache,
        use_fast=True, trust_remote_code=False)
    train = [tokenizer.encode(row["text"], add_special_tokens=False)[:64]
             for row in sample["train"]]
    validation = [tokenizer.encode(row["text"], add_special_tokens=False)[:64]
                  for row in sample["validation"]]
    profiles, _ = build_memory_inputs(train)
    codes = learn_codes(profiles, args.seed, args.width)
    memory, _skipped = build_tensor(train, codes, max_local=2,
                                    recent_window=2, matchings=args.matchings,
                                    seed=args.seed)
    coordinates, original_counters, _count = memory[4]
    counters = original_counters.copy()
    vocabulary = sorted(codes)
    codebook = np.stack([codes[token] for token in vocabulary])
    index = {token: i for i, token in enumerate(vocabulary)}
    train_rows = make_rows(train, codes, args.width)
    validation_positions = [(story, position)
                            for story, seq in enumerate(validation)
                            for position in range(4, len(seq))]
    query_rng = np.random.default_rng(args.query_seed)
    chosen = query_rng.choice(len(validation_positions), size=120,
                              replace=False)
    selected_validation = {validation_positions[int(i)] for i in chosen}
    validation_rows = make_rows(validation, codes, args.width, selected_validation)
    stored_positions = [(story, position) for story, seq in enumerate(train[:48])
                        for position in range(4, len(seq))]
    stored_chosen = query_rng.choice(len(stored_positions), size=120,
                                     replace=False)
    selected_stored = {stored_positions[int(i)] for i in stored_chosen}
    stored_rows = [row for row in train_rows if
                   (row[0], row[1]) in selected_stored]
    history = []

    def snapshot(epoch, updates, touched):
        return {"epoch": epoch, "updates": updates,
                "mean_touched_cells_per_update": round(touched / updates, 2)
                if updates else 0,
                "heldout": evaluate(validation_rows, coordinates, counters,
                                    vocabulary, codebook),
                "stored": evaluate(stored_rows, coordinates, counters,
                                   vocabulary, codebook),
                "counter_abs_sum": int(np.abs(counters.astype(np.int64)).sum()),
                "counter_max_abs": int(np.abs(counters.astype(np.int64)).max())}

    history.append(snapshot(0, 0, 0))
    train_rng = np.random.default_rng(args.seed + 777)
    for epoch in range(1, args.epochs + 1):
        order = train_rng.choice(len(train_rows),
                                 size=min(args.train_queries_per_epoch, len(train_rows)),
                                 replace=False)
        updates = touched = 0
        for row_index in order:
            _story, _position, cue, target = train_rows[int(row_index)]
            scores, ranking = rank(cue, coordinates, counters, codebook)
            true_index = index[target]
            predicted_index = int(ranking[0])
            if predicted_index == true_index:
                continue
            touched += correct(cue, true_index, predicted_index,
                               coordinates, counters, codebook,
                               args.learning_rate)
            updates += 1
        history.append(snapshot(epoch, updates, touched))
    output = {"method": "Pairwise sparse-cell perceptron correction after additive writes",
              "dataset": "roneneldan/TinyStories",
              "dataset_revision_requested": args.revision,
              "sample_sha256": digest,
              "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
              "seed": args.seed, "query_seed": args.query_seed,
              "train_stories": args.train_stories,
              "validation_stories": args.validation_stories,
              "max_tokens_per_story": 64, "width": args.width,
              "active_trits": 5, "matchings": args.matchings,
              "train_queries_per_epoch": args.train_queries_per_epoch,
              "epochs": args.epochs, "learning_rate": args.learning_rate,
              "occupied_cells": len(coordinates),
              "packed_tensor_bytes": coordinates.nbytes + counters.nbytes,
              "codebook_bytes": codebook.nbytes,
              "history": history,
              "limitations": "Only existing cells are updated. Corrective queries use training "
                             "prefixes, and the training subset is resampled each epoch. "
                             "The held-out 120 token positions are fixed across epochs. "
                             "This is an exploratory error-rule test, not a tuned language model."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
