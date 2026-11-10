#!/usr/bin/env python3
"""Test full rolling values as a residual over local-only sparse tensor scores.

The residual strength is selected on validation stories 0..11, then evaluated
once on separate validation stories 12..23. Neither score uses exact n-gram
counts at prediction time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from all_span_sparse_tensor import learn_codes
from huggingface_token_memory import build_memory_inputs
from rolling_narity_token_memory import build_tensor, constant_state_code
from tinystories_dense_state_probe import make_examples, rank_scores
from tinystories_probe import (REVISION, TOKENIZER, TOKENIZER_REVISION,
                               get_sample)

STRENGTHS = (0.0, 0.25, 0.5, 1.0, 2.0)


def normalize(scores):
    norm = float(np.linalg.norm(scores))
    return scores / norm if norm else scores


def score_examples(examples, cue_codes, rolling, local, vocabulary, codebook,
                   width, query_seed):
    possible = [(story, position) for story in range(12)
                for position in range(4, 64)]
    rng = np.random.default_rng(query_seed)
    chosen = rng.choice(len(possible), size=120, replace=False)
    selected = {possible[int(i)] for i in chosen}
    index = {token: i for i, token in enumerate(vocabulary)}
    output = []
    for story, position, state, left, right, target in examples:
        if (story, position) not in selected:
            continue
        cue = np.zeros((4, width), dtype=np.float64)
        cue[0] = state
        cue[1] = cue_codes[left]
        cue[2] = cue_codes[right]
        rolling_scores = rank_scores(*rolling, cue, codebook)
        cue[0] = constant_state_code(width)
        local_scores = rank_scores(*local, cue, codebook)
        output.append({"story": story, "position": position,
                       "target_index": index.get(target),
                       "rolling": normalize(rolling_scores),
                       "local": normalize(local_scores)})
    if len(output) != 120:
        raise AssertionError(f"Expected 120 selected queries, got {len(output)}")
    return output


def evaluate(rows, strength):
    top1 = top5 = eligible = 0
    reciprocal = 0.0
    for row in rows:
        target = row["target_index"]
        if target is None:
            continue
        eligible += 1
        scores = row["local"] + strength * row["rolling"]
        order = np.argsort(-scores, kind="stable")
        rank = int(np.flatnonzero(order == target)[0]) + 1
        top1 += rank == 1
        top5 += rank <= 5
        reciprocal += 1 / rank
    return {"queries": len(rows), "eligible_targets": eligible,
            "top1": top1, "top5": top5,
            "mrr_all_queries": round(reciprocal / len(rows), 5)}


def evaluate_rolling(rows):
    top1 = top5 = eligible = 0
    reciprocal = 0.0
    for row in rows:
        target = row["target_index"]
        if target is None:
            continue
        eligible += 1
        order = np.argsort(-row["rolling"], kind="stable")
        rank = int(np.flatnonzero(order == target)[0]) + 1
        top1 += rank == 1
        top5 += rank <= 5
        reciprocal += 1 / rank
    return {"queries": len(rows), "eligible_targets": eligible,
            "top1": top1, "top5": top5,
            "mrr_all_queries": round(reciprocal / len(rows), 5)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-cache", type=Path, required=True)
    parser.add_argument("--tokenizer-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-stories", type=int, default=48)
    parser.add_argument("--width", type=int, choices=[64, 128, 256], default=256)
    parser.add_argument("--matchings", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--query-seed", type=int, default=20261109)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    sample, sample_hash = get_sample(args.sample_cache, args.train_stories,
                                     24, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER, revision=TOKENIZER_REVISION, cache_dir=args.tokenizer_cache,
        use_fast=True, trust_remote_code=False)
    train = [tokenizer.encode(row["text"], add_special_tokens=False)[:64]
             for row in sample["train"]]
    validation = [tokenizer.encode(row["text"], add_special_tokens=False)[:64]
                  for row in sample["validation"]]
    if any(len(story) < 64 for story in validation):
        raise ValueError("This fixed-position probe requires 64-token validation prefixes")
    profiles, _ = build_memory_inputs(train)
    codes = learn_codes(profiles, args.seed, args.width)
    rolling_memory, _ = build_tensor(train, codes, max_local=2,
                                     recent_window=2, matchings=args.matchings,
                                     seed=args.seed)
    local_memory, _ = build_tensor(train, codes, max_local=2,
                                   recent_window=2, matchings=args.matchings,
                                   seed=args.seed, context_mode="constant")
    vocabulary = sorted(codes)
    codebook = np.stack([codes[token] for token in vocabulary])
    dev_examples, dev_codes = make_examples(validation[:12], codes, args.width)
    test_examples, test_codes = make_examples(validation[12:24], codes, args.width)
    roll = rolling_memory[4][:2]
    local = local_memory[4][:2]
    dev_rows = score_examples(dev_examples, dev_codes, roll, local,
                              vocabulary, codebook, args.width, args.query_seed)
    test_rows = score_examples(test_examples, test_codes, roll, local,
                               vocabulary, codebook, args.width, args.query_seed)
    dev_grid = {str(strength): evaluate(dev_rows, strength)
                for strength in STRENGTHS}
    selected = max(STRENGTHS,
                   key=lambda strength: (dev_grid[str(strength)]["top1"],
                                         dev_grid[str(strength)]["mrr_all_queries"],
                                         -strength))
    test_grid = {str(strength): evaluate(test_rows, strength)
                 for strength in STRENGTHS}
    output = {"method": "L2-normalized local sparse tensor score plus a selected "
                        "multiple of the full-rolling-read score",
              "dataset": "roneneldan/TinyStories",
              "dataset_revision_requested": args.revision,
              "sample_sha256": sample_hash,
              "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
              "train_stories": args.train_stories, "width": args.width,
              "matchings": args.matchings, "seed": args.seed,
              "query_seed": args.query_seed,
              "dev_validation_rows": list(range(12)),
              "test_validation_rows": list(range(12, 24)),
              "strengths": list(STRENGTHS),
              "dev_grid": dev_grid,
              "selected_strength": selected,
              "test_at_selected_strength": test_grid[str(selected)],
              "test_local_only": test_grid["0.0"],
              "test_rolling_only": evaluate_rolling(test_rows),
              "test_grid_exploratory": test_grid,
              "local_tensor_bytes": local[0].nbytes + local[1].nbytes,
              "rolling_tensor_bytes": roll[0].nbytes + roll[1].nbytes,
              "codebook_bytes": codebook.nbytes,
              "limitations": "Twelve dev stories select a single mixture strength. "
                             "The next twelve stories are a held-out check. "
                             "Grid values on test are diagnostic only and must not "
                             "be used to reselect strength."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: output[key] for key in
                      ("dev_grid", "selected_strength", "test_at_selected_strength",
                       "test_local_only", "test_rolling_only")}, indent=2))


if __name__ == "__main__":
    main()
