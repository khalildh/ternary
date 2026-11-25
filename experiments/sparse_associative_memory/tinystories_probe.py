#!/usr/bin/env python3
"""Evaluate rolling N-way sparse memory on held-out TinyStories token prefixes.

The GPT-2 tokenizer supplies token IDs only. The data comes from distinct
TinyStories train and validation splits. This is a small fixed-sample probe,
not a TinyStories language-model benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import requests
from transformers import AutoTokenizer

from all_span_sparse_tensor import learn_codes
from huggingface_token_memory import build_memory_inputs
from rolling_narity_token_memory import build_tensor, tensor_rank
from rolling_signed_context_memory import RollingContext

DATASET = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
TOKENIZER = "openai-community/gpt2"
TOKENIZER_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def fetch_rows(split, length, revision):
    rows = []
    while len(rows) < length:
        response = requests.get(
            "https://datasets-server.huggingface.co/rows",
            params={"dataset": DATASET, "config": "default", "split": split,
                    "offset": len(rows), "length": min(100, length - len(rows)),
                    "revision": revision}, timeout=90)
        response.raise_for_status()
        page = response.json()["rows"]
        if not page:
            break
        rows.extend(page)
    if len(rows) != length or any("text" not in row["row"] for row in rows):
        raise ValueError(f"Incomplete {split} sample: {len(rows)}/{length}")
    return [{"row_idx": row["row_idx"], "text": row["row"]["text"]}
            for row in rows]


def get_sample(path, train_count, validation_count, revision):
    if path.exists():
        sample = json.loads(path.read_text())
        if (sample["dataset_revision"] != revision or
                len(sample["train"]) != train_count or
                len(sample["validation"]) != validation_count):
            raise ValueError("Cached sample does not match requested settings")
    else:
        sample = {"dataset": DATASET, "dataset_revision": revision,
                  "train": fetch_rows("train", train_count, revision),
                  "validation": fetch_rows("validation", validation_count, revision)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sample, ensure_ascii=False, indent=2) + "\n")
    digest = hashlib.sha256(json.dumps(sample, ensure_ascii=False,
                                    sort_keys=True).encode()).hexdigest()
    return sample, digest


def rank_by_count(counter, candidates, unigram):
    # Frequency is the shared tie breaker for both n-gram controls.
    return sorted(candidates, key=lambda token: (-counter[token], -unigram[token], token))


def metric(rows):
    return {"top1": sum(row["rank"] == 1 for row in rows),
            "top5": sum(1 <= row["rank"] <= 5 for row in rows),
            "mean_reciprocal_rank": round(sum(1 / row["rank"] for row in rows
                                              if row["rank"] > 0) / len(rows), 5)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-cache", type=Path, required=True)
    parser.add_argument("--tokenizer-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-stories", type=int, default=48)
    parser.add_argument("--validation-stories", type=int, default=12)
    parser.add_argument("--validation-offset", type=int, default=0)
    parser.add_argument("--evaluation-stories", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--queries", type=int, default=120)
    parser.add_argument("--min-query-position", type=int, default=4)
    parser.add_argument("--max-query-position", type=int,
                        help="Exclusive query-position limit; defaults to max-tokens")
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--query-seed", type=int, default=20261109)
    parser.add_argument("--width", type=int, choices=[64, 128, 256], default=64)
    parser.add_argument("--matchings", type=int, default=8)
    parser.add_argument("--no-ablation", action="store_true",
                        help="Skip the constant-context tensor control")
    parser.add_argument("--eval-split", choices=["train", "validation"],
                        default="validation")
    parser.add_argument("--eval-story-limit", type=int,
                        help="Use only the first N stories of the selected evaluation split")
    parser.add_argument("--generate-prompts", type=int, default=0)
    parser.add_argument("--generate-tokens", type=int, default=20)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    if min(args.train_stories, args.validation_stories, args.evaluation_stories,
           args.max_tokens,
           args.queries, args.matchings) < 1 or args.max_tokens < 5:
        parser.error("counts must be positive and max-tokens must be at least five")
    if (args.validation_offset < 0 or
            args.validation_offset + args.evaluation_stories > args.validation_stories):
        parser.error("validation offset and evaluation count exceed cached validation rows")
    if args.generate_prompts < 0 or args.generate_tokens < 1:
        parser.error("generation counts must be nonnegative prompts and positive tokens")
    if args.eval_story_limit is not None and args.eval_story_limit < 1:
        parser.error("eval-story-limit must be positive")
    if args.min_query_position < 2 or args.min_query_position >= args.max_tokens:
        parser.error("min-query-position must be at least two and below max-tokens")
    query_limit = args.max_query_position or args.max_tokens
    if query_limit <= args.min_query_position or query_limit > args.max_tokens:
        parser.error("max-query-position must exceed min-query-position and not exceed max-tokens")

    sample, sample_hash = get_sample(args.sample_cache, args.train_stories,
                                     args.validation_stories, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER, revision=TOKENIZER_REVISION, cache_dir=args.tokenizer_cache,
        use_fast=True, trust_remote_code=False)
    train = [tokenizer.encode(row["text"], add_special_tokens=False)[:args.max_tokens]
             for row in sample["train"]]
    selected_validation_rows = sample["validation"][args.validation_offset:
                                                    args.validation_offset + args.evaluation_stories]
    validation = [tokenizer.encode(row["text"], add_special_tokens=False)[:args.max_tokens]
                  for row in selected_validation_rows]
    profiles, _ = build_memory_inputs(train)
    codes = learn_codes(profiles, args.seed, args.width)
    vocabulary = sorted(codes)
    candidate_codes = np.stack([codes[token] for token in vocabulary])
    cells, skipped = build_tensor(train, codes, max_local=2, recent_window=2,
                                  matchings=args.matchings, seed=args.seed)
    constant_cells = None if args.no_ablation else build_tensor(
        train, codes, max_local=2, recent_window=2, matchings=args.matchings,
        seed=args.seed, context_mode="constant")[0]
    unigram = Counter(token for story in train for token in story[1:])
    bigram = defaultdict(Counter)
    trigram = defaultdict(Counter)
    for story in train:
        for position in range(2, len(story)):
            bigram[story[position - 1]][story[position]] += 1
            trigram[tuple(story[position - 2:position])][story[position]] += 1

    evaluation = train if args.eval_split == "train" else validation
    evaluation_rows = (sample["train"] if args.eval_split == "train"
                       else selected_validation_rows)
    if args.eval_story_limit is not None:
        evaluation = evaluation[:args.eval_story_limit]
        evaluation_rows = evaluation_rows[:args.eval_story_limit]
    all_positions = [(story, position) for story, tokens in enumerate(evaluation)
                     for position in range(args.min_query_position, min(len(tokens), query_limit))]
    if not all_positions:
        raise ValueError("No validation positions in the requested range")
    rng = np.random.default_rng(args.query_seed)
    selected = set(int(index) for index in rng.choice(
        len(all_positions), size=min(args.queries, len(all_positions)), replace=False))
    chosen_positions = {all_positions[index] for index in selected}
    # Validation-only IDs contribute zero to the rolling state; they are never
    # candidates or training writes. Their target positions count as misses.
    zero = np.zeros(args.width, dtype=np.int8)
    cue_codes = dict(codes)
    cue_codes.update({token: zero for story in evaluation for token in story
                      if token not in cue_codes})
    rows = []
    oov_targets = 0
    oov_recent_cues = 0
    examples = []
    for story_index, story in enumerate(evaluation):
        state = RollingContext(cue_codes, recent_window=2)
        for position in range(1, len(story)):
            state.push(story[position - 1])
            if (story_index, position) not in chosen_positions:
                continue
            target = story[position]
            oov = target not in codes
            oov_targets += oov
            oov_recent_cues += any(token not in codes for token in story[position - 2:position])
            ranks = {}
            predictions = {}
            nonzero_scores = {}
            for local, name in ((1, "tensor_3way"), (2, "tensor_4way")):
                ranking, scores = tensor_rank(state, story[:position], cells, cue_codes,
                                              vocabulary, candidate_codes, local)
                ranks[name] = 0 if oov else ranking.index(target) + 1
                predictions[name] = tokenizer.decode([ranking[0]])
                nonzero_scores[name] = int(np.count_nonzero(scores))
                if constant_cells is not None:
                    control_name = f"constant_{local + 2}way"
                    control_ranking, control_scores = tensor_rank(
                        state, story[:position], constant_cells, cue_codes,
                        vocabulary, candidate_codes, local, context_mode="constant")
                    ranks[control_name] = 0 if oov else control_ranking.index(target) + 1
                    predictions[control_name] = tokenizer.decode([control_ranking[0]])
                    nonzero_scores[control_name] = int(np.count_nonzero(control_scores))
            controls = {"unigram": unigram,
                        "bigram": bigram.get(story[position - 1], Counter()),
                        "trigram": trigram.get(tuple(story[position - 2:position]), Counter())}
            for name, counts in controls.items():
                ranking = rank_by_count(counts, vocabulary, unigram)
                ranks[name] = 0 if oov else ranking.index(target) + 1
                predictions[name] = tokenizer.decode([ranking[0]])
            rows.append({"story_idx": evaluation_rows[story_index]["row_idx"],
                         "position": position, "target_oov": oov, "ranks": ranks,
                         "nonzero_candidate_scores": nonzero_scores})
            if len(examples) < 12:
                examples.append({"context": tokenizer.decode(story[max(0, position - 12):position]),
                                 "target": tokenizer.decode([target]),
                                 "top_predictions": predictions,
                                 "ranks": ranks})

    names = ["tensor_3way", "tensor_4way", "unigram", "bigram", "trigram"]
    if constant_cells is not None:
        names += ["constant_3way", "constant_4way"]
    generations = []
    for story_index, story in enumerate(validation):
        if len(generations) >= args.generate_prompts:
            break
        prefix = story[:8]
        if len(prefix) < 8 or any(token not in codes for token in prefix[-2:]):
            continue
        entry = {"story_idx": selected_validation_rows[story_index]["row_idx"],
                 "prompt": tokenizer.decode(prefix),
                 "reference_next_tokens": tokenizer.decode(story[8:8 + args.generate_tokens]),
                 "continuations": {}}
        for name, local, memory, mode in (
                ("tensor_3way", 1, cells, "rolling"),
                ("tensor_4way", 2, cells, "rolling"),
                ("constant_4way", 2, constant_cells, "constant")):
            if memory is None:
                continue
            state = RollingContext(cue_codes, recent_window=2)
            for token in prefix:
                state.push(token)
            generated = list(prefix)
            stopped_on_zero_score = False
            for _ in range(args.generate_tokens):
                ranking, scores = tensor_rank(state, generated, memory, cue_codes,
                                              vocabulary, candidate_codes, local,
                                              context_mode=mode)
                if not np.any(scores):
                    stopped_on_zero_score = True
                    break
                chosen = ranking[0]
                generated.append(chosen)
                state.push(chosen)
            entry["continuations"][name] = {
                "text": tokenizer.decode(generated[len(prefix):]),
                "tokens_generated": len(generated) - len(prefix),
                "stopped_on_zero_score": stopped_on_zero_score}
        generations.append(entry)
    output = {
        "method": "Rolling context as role 0, one or two local token roles, next token target",
        "dataset": DATASET, "dataset_revision_requested": args.revision,
        "sample_sha256": sample_hash,
        "train_story_rows": [row["row_idx"] for row in sample["train"]],
        "validation_story_rows": [row["row_idx"] for row in selected_validation_rows],
        "validation_offset": args.validation_offset,
        "evaluation_split": args.eval_split,
        "evaluation_story_limit": args.eval_story_limit,
        "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
        "seed": args.seed, "query_seed": args.query_seed,
        "width": args.width, "active_trits": 5,
        "matchings": args.matchings, "max_tokens_per_story": args.max_tokens,
        "min_query_position": args.min_query_position,
        "max_query_position_exclusive": query_limit,
        "train_tokens": sum(len(story) for story in train),
        "validation_tokens": sum(len(story) for story in validation),
        "training_vocabulary": len(vocabulary), "evaluated_positions": len(rows),
        "target_oov_positions": oov_targets,
        "recent_cue_with_oov_positions": oov_recent_cues,
        "excluded_complete_windows": skipped,
        "tensor": {str(arity): {"associations": count,
                                "occupied_cells": len(coordinates),
                                "packed_bytes": coordinates.nbytes + counters.nbytes}
                   for arity, (coordinates, counters, count) in cells.items()},
        "constant_context_tensor": {
            str(arity): {"associations": count,
                         "occupied_cells": len(coordinates),
                         "packed_bytes": coordinates.nbytes + counters.nbytes}
            for arity, (coordinates, counters, count) in constant_cells.items()
        } if constant_cells is not None else None,
        "codebook_bytes": sum(code.nbytes for code in codes.values()),
        "metrics_all_queries": {name: metric([{"rank": row["ranks"][name]} for row in rows])
                                for name in names},
        "zero_score_queries": {
            name: sum(row["nonzero_candidate_scores"][name] == 0 for row in rows)
            for name in nonzero_scores},
        "metrics_in_vocabulary": {name: metric([{"rank": row["ranks"][name]} for row in rows
                                                if not row["target_oov"]]) for name in names}
        if oov_targets < len(rows) else {},
        "examples": examples,
        "query_ranks": rows,
        "generations": generations,
        "limitations": "A small fixed sample and selected token positions, not the full TinyStories benchmark. "
                       "Unseen target tokens are counted as misses. Unseen cue tokens have zero codes. "
                       "Only first max_tokens of each story are used. The tensor scans occupied cells, "
                       "so work is not independent of training-corpus size. Packed byte counts exclude "
                       "Python and tokenizer overhead. No model weights were trained."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"evaluated_positions": len(rows), "target_oov_positions": oov_targets,
                      "metrics_all_queries": output["metrics_all_queries"],
                      "tensor": output["tensor"]}, indent=2))


if __name__ == "__main__":
    main()
