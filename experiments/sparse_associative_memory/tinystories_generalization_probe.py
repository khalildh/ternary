#!/usr/bin/env python3
"""Test whether factorized context roles predict new TinyStories contexts.

Training associates each target's five signed code coordinates with all 256
rolling-state values and with the sparse code at each of eight recent token
positions. Reading adds evidence from those roles; it does not require an
exact joint key. A separate validation slice selects the score mixture.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import requests
from transformers import AutoTokenizer

from all_span_sparse_tensor import learn_codes
from huggingface_token_memory import build_memory_inputs
from tinystories_259way_probe import encode_recent, quantize
from tinystories_dense_state_probe import make_examples
from tinystories_probe import (REVISION, TOKENIZER, TOKENIZER_REVISION,
                               get_sample)

WIDTH = 256
WINDOW = 8
DECAYS = (0.0, 0.5, 1.0)
MIXES = (0.0, 0.25, 0.5, 1.0, 2.0)


def selected_examples(sequences, codes, seed, examples_per_story):
    all_examples, _ = make_examples(sequences, codes, WIDTH)
    chosen = set()
    rng = np.random.default_rng(seed)
    for story, sequence in enumerate(sequences):
        positions = np.arange(WINDOW, min(len(sequence), 64))
        if len(positions) == 0:
            continue
        take = rng.choice(positions, size=min(examples_per_story, len(positions)),
                          replace=False)
        chosen.update((story, int(position)) for position in take)
    return [row for row in all_examples if (row[0], row[1]) in chosen]


def context_tokens(examples, sequences):
    return np.asarray([sequences[story][position - WINDOW:position]
                       for story, position, *_ in examples], dtype=np.int32)


def full_state_key(example):
    return quantize(example[2]).tobytes() + encode_recent(example[3:5]).tobytes()


def code_array(codes, sequences):
    largest = max(token for sequence in sequences for token in sequence)
    array = np.zeros((largest + 1, WIDTH), dtype=np.int8)
    for token, code in codes.items():
        if isinstance(token, int) and 0 <= token <= largest:
            array[token] = code
    return array


def train_weights(examples, sequences, codes, code_lookup):
    recent = context_tokens(examples, sequences)
    state = np.stack([row[2] for row in examples]).astype(np.float32)
    target_codes = np.stack([codes[row[5]] for row in examples])
    target_positions = np.argsort(-np.abs(target_codes), axis=1)[:, :5]
    target_signs = np.take_along_axis(target_codes, target_positions, axis=1)
    state_weight = np.zeros((WIDTH, WIDTH), dtype=np.float32)
    for coordinate in range(WIDTH):
        rows, slots = np.where(target_positions == coordinate)
        if len(rows):
            state_weight[:, coordinate] = np.einsum(
                "i,ij->j", target_signs[rows, slots].astype(np.float32),
                state[rows], optimize=True)
    state_weight /= np.sqrt(np.sum(state * state, axis=0))[:, None].clip(min=1)
    position_weights = []
    output_coordinates = np.tile(target_positions[:, None, :], (1, 5, 1)).reshape(-1)
    for offset in range(1, WINDOW + 1):
        input_codes = code_lookup[recent[:, -offset]]
        input_positions = np.argsort(-np.abs(input_codes), axis=1)[:, :5]
        input_signs = np.take_along_axis(input_codes, input_positions, axis=1)
        rows = np.repeat(input_positions[:, :, None], 5, axis=2).reshape(-1)
        values = (input_signs[:, :, None] * target_signs[:, None, :]).reshape(-1)
        matrix = np.zeros((WIDTH, WIDTH), dtype=np.int32)
        np.add.at(matrix, (rows, output_coordinates), values.astype(np.int32))
        activity = np.bincount(input_positions.reshape(-1), minlength=WIDTH)
        position_weights.append(matrix.astype(np.float32) /
                                np.sqrt(activity[:, None].clip(min=1)).astype(np.float32))
    return state_weight, position_weights, {
        "associations": len(examples),
        "attempted_role_target_writes": len(examples) * (WIDTH * 5 + WINDOW * 25),
        "dense_weight_bytes": state_weight.nbytes + sum(w.nbytes for w in position_weights),
        "nonzero_weights": int(np.count_nonzero(state_weight) +
                               sum(np.count_nonzero(w) for w in position_weights))}


def train_exact_output_weights(examples, sequences, code_lookup, vocabulary):
    recent = context_tokens(examples, sequences)
    state = np.stack([row[2] for row in examples]).astype(np.float32)
    index = {token: i for i, token in enumerate(vocabulary)}
    targets = np.asarray([index[row[5]] for row in examples], dtype=np.int32)
    state_weight = np.zeros((WIDTH, len(vocabulary)), dtype=np.float32)
    np.add.at(state_weight.T, targets, state)
    state_weight /= np.sqrt(np.sum(state * state, axis=0))[:, None].clip(min=1)
    position_weights = []
    for offset in range(1, WINDOW + 1):
        input_codes = code_lookup[recent[:, -offset]]
        input_positions = np.argsort(-np.abs(input_codes), axis=1)[:, :5]
        input_signs = np.take_along_axis(input_codes, input_positions, axis=1)
        matrix = np.zeros((WIDTH, len(vocabulary)), dtype=np.float32)
        np.add.at(matrix, (input_positions.reshape(-1),
                           np.repeat(targets, 5)), input_signs.reshape(-1))
        activity = np.bincount(input_positions.reshape(-1), minlength=WIDTH)
        position_weights.append(matrix /
                                np.sqrt(activity[:, None].clip(min=1)).astype(np.float32))
    return state_weight, position_weights, {
        "dense_weight_bytes": state_weight.nbytes + sum(w.nbytes for w in position_weights),
        "nonzero_weights": int(np.count_nonzero(state_weight) +
                               sum(np.count_nonzero(w) for w in position_weights))}


def candidate_scores(examples, sequences, code_lookup, state_weight,
                     position_weights, codebook=None):
    recent = context_tokens(examples, sequences)
    state = np.stack([row[2] for row in examples]).astype(np.float32)
    state_signal = state @ state_weight
    target_codes = codebook.T.astype(np.float32) if codebook is not None else None
    state_scores = state_signal @ target_codes if target_codes is not None else state_signal
    role_signals = []
    for offset, weight in enumerate(position_weights, 1):
        query_codes = code_lookup[recent[:, -offset]]
        positions = np.argsort(-np.abs(query_codes), axis=1)[:, :5]
        signs = np.take_along_axis(query_codes, positions, axis=1).astype(np.float32)
        role_signals.append(np.einsum("qi,qiv->qv", signs, weight[positions],
                                      optimize=True))
    position_scores = {}
    for decay in DECAYS:
        signal = np.zeros_like(state_signal)
        for offset, role_signal in enumerate(role_signals):
            if decay == 0 and offset:
                break
            signal += (decay ** offset) * role_signal
        position_scores[decay] = (signal @ target_codes if target_codes is not None
                                  else signal)
    return state_scores, position_scores


def normalize(scores):
    scale = np.linalg.norm(scores, axis=1, keepdims=True)
    return np.divide(scores, scale, out=np.zeros_like(scores), where=scale > 0)


def predictions(scores):
    chosen = np.argmax(scores, axis=1)
    chosen[np.all(scores == 0, axis=1)] = -1
    return chosen


def accuracy(chosen, targets, mask=None):
    if mask is None:
        mask = np.ones(len(targets), dtype=bool)
    return int(np.count_nonzero((chosen == targets) & (targets >= 0) & mask))


def count_baselines(training, queries, query_sequences, vocabulary):
    unigram = Counter()
    bigram = defaultdict(Counter)
    trigram = defaultdict(Counter)
    seen_pair = set()
    seen_eight = set()
    for sequence in training:
        for position in range(WINDOW, min(len(sequence), 64)):
            target = sequence[position]
            unigram[target] += 1
            bigram[sequence[position - 1]][target] += 1
            pair = tuple(sequence[position - 2:position])
            trigram[pair][target] += 1
            seen_pair.add(pair)
            seen_eight.add(tuple(sequence[position - WINDOW:position]))
    index = {token: i for i, token in enumerate(vocabulary)}
    default = max(unigram, key=lambda token: (unigram[token], -token))
    result = {name: [] for name in ("unigram", "bigram_backoff", "trigram_backoff")}
    novelty = {name: [] for name in ("seen_pair", "seen_eight")}
    for story, position, *_ in queries:
        sequence = query_sequences[story]
        pair = tuple(sequence[position - 2:position])
        eight = tuple(sequence[position - WINDOW:position])
        novelty["seen_pair"].append(pair in seen_pair)
        novelty["seen_eight"].append(eight in seen_eight)
        b = bigram.get(sequence[position - 1])
        t = trigram.get(pair)
        def best(counter):
            return max(counter, key=lambda token: (counter[token], unigram[token], -token))
        result["unigram"].append(index[default])
        result["bigram_backoff"].append(index[best(b)] if b else index[default])
        result["trigram_backoff"].append(index[best(t)] if t else
                                          (index[best(b)] if b else index[default]))
    return {key: np.asarray(values, dtype=np.int32) for key, values in result.items()}, {
        key: np.asarray(values, dtype=bool) for key, values in novelty.items()}


def summarize(chosen, targets, novelty, full_key_seen):
    unseen_pair = ~novelty["seen_pair"]
    unseen_eight = ~novelty["seen_eight"]
    unseen_full = ~full_key_seen
    return {"correct": accuracy(chosen, targets),
            "queries": len(targets),
            "unseen_full_key_correct": accuracy(chosen, targets, unseen_full),
            "unseen_full_key_queries": int(unseen_full.sum()),
            "unseen_pair_correct": accuracy(chosen, targets, unseen_pair),
            "unseen_pair_queries": int(unseen_pair.sum()),
            "unseen_eight_correct": accuracy(chosen, targets, unseen_eight),
            "unseen_eight_queries": int(unseen_eight.sum())}


def select_mixture(data, state_key, position_key):
    best = None
    for decay in DECAYS:
        for mix in MIXES:
            score = data[position_key][decay] + mix * data[state_key]
            correct = accuracy(predictions(score), data["targets"])
            candidate = (correct, -mix, -decay, decay, mix)
            if best is None or candidate > best:
                best = candidate
    return {"chosen_decay": best[3], "chosen_state_mix": best[4],
            "dev_correct": best[0]}


def external_test_rows(path, offset, count=80):
    if path.exists():
        rows = json.loads(path.read_text())
    else:
        rows = []
        while len(rows) < count:
            response = requests.get(
                "https://datasets-server.huggingface.co/rows",
                params={"dataset": "roneneldan/TinyStories", "config": "default",
                        "split": "validation", "offset": offset + len(rows),
                        "length": min(100, count - len(rows)), "revision": REVISION},
                timeout=90)
            response.raise_for_status()
            page = response.json()["rows"]
            if not page:
                break
            rows.extend({"row_idx": row["row_idx"], "text": row["row"]["text"]}
                        for row in page)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    if len(rows) != count or [row["row_idx"] for row in rows] != list(
            range(offset, offset + count)):
        raise ValueError("External validation cache does not match requested offset")
    digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False,
                                      sort_keys=True).encode()).hexdigest()
    return rows, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-cache", type=Path, required=True)
    parser.add_argument("--tokenizer-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-stories", type=int, choices=(48, 192, 768, 3072), required=True)
    parser.add_argument("--sample-train-stories", type=int, default=768)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--query-seed", type=int, default=20261109)
    parser.add_argument("--examples-per-story", type=int, default=20)
    parser.add_argument("--test-offset", type=int, default=48)
    parser.add_argument("--external-test-cache", type=Path)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--query-records-output", type=Path)
    args = parser.parse_args()
    if args.sample_train_stories < args.train_stories:
        parser.error("The cached sample must contain all requested training stories")
    if args.test_offset != 48 and (args.test_offset < 128 or
                                   args.external_test_cache is None):
        parser.error("External test offsets need a cache path and must be at least 128")
    sample, digest = get_sample(args.sample_cache, args.sample_train_stories, 128, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER, revision=TOKENIZER_REVISION,
        cache_dir=args.tokenizer_cache, use_fast=True, trust_remote_code=False)
    training = [tokenizer.encode(row["text"], add_special_tokens=False)[:64]
                for row in sample["train"][:args.train_stories]]
    if args.test_offset == 48:
        test_rows = sample["validation"][48:128]
        external_digest = None
    else:
        test_rows, external_digest = external_test_rows(
            args.external_test_cache, args.test_offset)
    query_source_rows = sample["validation"][24:48] + test_rows
    validation = [tokenizer.encode(row["text"], add_special_tokens=False)[:64]
                  for row in query_source_rows]
    profiles, _ = build_memory_inputs(training)
    codes = learn_codes(profiles, args.seed, WIDTH)
    vocabulary = sorted(codes)
    codebook = np.stack([codes[token] for token in vocabulary])
    lookup = code_array(codes, training + validation)
    train_examples, _ = make_examples(training, codes, WIDTH)
    train_examples = [row for row in train_examples if row[1] >= WINDOW]
    full_state_keys = {full_state_key(row) for row in train_examples}
    weights = train_weights(train_examples, training, codes, lookup)
    exact_weights = train_exact_output_weights(train_examples, training, lookup,
                                               vocabulary)
    query_rows = validation
    selected = selected_examples(query_rows, codes, args.query_seed,
                                 args.examples_per_story)
    dev = [row for row in selected if row[0] < 24]
    test = [row for row in selected if row[0] >= 24]
    index = {token: i for i, token in enumerate(vocabulary)}
    summaries = {}
    query_records = {}
    for name, examples in (("dev", dev), ("test", test)):
        targets = np.asarray([index.get(row[5], -1) for row in examples], dtype=np.int32)
        raw_state, raw_position = candidate_scores(examples, query_rows, lookup,
                                                   weights[0], weights[1], codebook)
        raw_exact_state, raw_exact_position = candidate_scores(
            examples, query_rows, lookup, exact_weights[0], exact_weights[1])
        state = normalize(raw_state)
        position = {decay: normalize(value) for decay, value in raw_position.items()}
        exact_state = normalize(raw_exact_state)
        exact_position = {decay: normalize(value)
                          for decay, value in raw_exact_position.items()}
        baselines, novelty = count_baselines(training, examples, query_rows, vocabulary)
        full_key_seen = np.asarray([full_state_key(row) in full_state_keys
                                    for row in examples], dtype=bool)
        summaries[name] = {"targets": targets, "novelty": novelty,
                           "full_key_seen": full_key_seen,
                           "state": state, "position": position,
                           "exact_state": exact_state, "exact_position": exact_position,
                           "baselines": baselines, "examples": examples}
    dev_data = summaries["dev"]
    code_selection = select_mixture(dev_data, "state", "position")
    exact_selection = select_mixture(dev_data, "exact_state", "exact_position")
    decay, mix = code_selection["chosen_decay"], code_selection["chosen_state_mix"]
    exact_decay = exact_selection["chosen_decay"]
    exact_mix = exact_selection["chosen_state_mix"]
    for name, data in summaries.items():
        targets, novelty = data["targets"], data["novelty"]
        guesses = dict(data["baselines"])
        guesses["state_only"] = predictions(data["state"])
        guesses["position_only"] = predictions(data["position"][decay])
        guesses["combined"] = predictions(data["position"][decay] + mix * data["state"])
        guesses["exact_state_only"] = predictions(data["exact_state"])
        guesses["exact_position_only"] = predictions(data["exact_position"][exact_decay])
        guesses["exact_combined"] = predictions(
            data["exact_position"][exact_decay] + exact_mix * data["exact_state"])
        query_records[name] = [{"validation_row": int(query_source_rows[row[0]]["row_idx"]),
                                "position": int(row[1]), "target": int(row[5]),
                                "target_in_vocabulary": bool(targets[i] >= 0),
                                "seen_two_token_cue": bool(novelty["seen_pair"][i]),
                                "seen_eight_token_cue": bool(novelty["seen_eight"][i]),
                                "seen_full_259way_key": bool(data["full_key_seen"][i]),
                                **{model + "_prediction":
                                   (str(vocabulary[int(guess[i])]) if guess[i] >= 0 else None)
                                   for model, guess in guesses.items()}}
                               for i, row in enumerate(data["examples"])]
        summaries[name] = {"query_count": len(targets),
                           "target_oov": int(np.count_nonzero(targets < 0)),
                           "seen_pair": int(novelty["seen_pair"].sum()),
                           "seen_eight": int(novelty["seen_eight"].sum()),
                           "seen_full_259way_key": int(data["full_key_seen"].sum()),
                           "models": {model: summarize(guess, targets, novelty,
                                                       data["full_key_seen"])
                                      for model, guess in guesses.items()}}
    output = {"dataset": "roneneldan/TinyStories", "sample_sha256": digest,
              "dataset_revision": REVISION, "tokenizer": TOKENIZER,
              "tokenizer_revision": TOKENIZER_REVISION,
              "training_stories": args.train_stories,
              "cached_training_stories": args.sample_train_stories,
              "validation_dev_rows": [row["row_idx"] for row in sample["validation"][24:48]],
              "validation_test_rows": [row["row_idx"] for row in test_rows],
              "external_test_sha256": external_digest,
              "seed": args.seed, "query_seed": args.query_seed,
              "examples_per_story": args.examples_per_story,
              "maximum_tokens_per_story": 64, "minimum_query_position": WINDOW,
              "codebook_size": len(vocabulary),
              "codebook_bytes": codebook.nbytes,
              "storage": weights[2],
              "exact_output_storage": exact_weights[2],
              "selection": {"decay_grid": DECAYS, "state_mix_grid": MIXES,
                            "chosen_decay": decay, "chosen_state_mix": mix,
                            "dev_correct": code_selection["dev_correct"]},
              "exact_output_selection": exact_selection,
              "dev": summaries["dev"], "test": summaries["test"],
              "limits": "Linear additive role evidence; target codes and state depend on "
                        "training-only token profiles. Dev rows tune two score weights. "
                        "Test rows are later, disjoint TinyStories validation rows. "
                        "No sentence generation, long-context evaluation, or full-corpus claim."}
    if not args.summary_only:
        output["query_records"] = query_records
    if args.query_records_output is not None:
        args.query_records_output.parent.mkdir(parents=True, exist_ok=True)
        with args.query_records_output.open("wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
                zipped.write(json.dumps(query_records, separators=(",", ":")).encode())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"training_stories": args.train_stories, "seed": args.seed,
                      "chosen": output["selection"],
                      "test": output["test"]}), flush=True)


if __name__ == "__main__":
    main()
