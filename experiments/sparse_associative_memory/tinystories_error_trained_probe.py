#!/usr/bin/env python3
"""Fit error-trained associative role weights and test novel contexts.

Ridge regression minimizes next-token target error for fixed sparse token
codes. A circular binding of the newest token code and the rolling state
adds a conditional interaction. Dev stories choose regularization and feature
blocks; two untouched story slices check generalization.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from all_span_sparse_tensor import learn_codes
from huggingface_token_memory import build_memory_inputs
from tinystories_dense_state_probe import make_examples
from tinystories_generalization_probe import (
    WIDTH, code_array, count_baselines, external_test_rows, full_state_key,
    selected_examples)
from tinystories_probe import (REVISION, TOKENIZER, TOKENIZER_REVISION,
                               get_sample)

LAMBDAS = (0.0001, 0.001, 0.01, 0.1)
FEATURES = {"newest_token": slice(256, 512),
            "state_and_token": slice(0, 512),
            "state_token_binding": slice(0, 768)}


def feature_matrix(examples, code_lookup):
    state = np.stack([row[2] for row in examples]).astype(np.float32)
    last = code_lookup[np.asarray([row[4] for row in examples], dtype=np.int32)]
    last = last.astype(np.float32)
    state /= np.linalg.norm(state, axis=1, keepdims=True).clip(min=1)
    last /= math.sqrt(5)
    bound = np.empty_like(state)
    for begin in range(0, len(examples), 2048):
        end = min(begin + 2048, len(examples))
        bound[begin:end] = np.fft.irfft(
            np.fft.rfft(state[begin:end], axis=1) *
            np.fft.rfft(last[begin:end], axis=1), n=WIDTH, axis=1).astype(np.float32)
    bound /= np.linalg.norm(bound, axis=1, keepdims=True).clip(min=1)
    return np.concatenate((state, last, bound), axis=1)


def sufficient_statistics(features, target_indices, vocabulary_size, codebook):
    count = len(features)
    gram = (features.T @ features).astype(np.float64) / count
    cross_exact = np.zeros((features.shape[1], vocabulary_size), dtype=np.float32)
    np.add.at(cross_exact.T, target_indices, features)
    cross_exact = cross_exact.astype(np.float64) / count
    cross_code = cross_exact @ codebook.astype(np.float64)
    return gram, cross_exact, cross_code


def fit_family(gram, cross, dev_features, dev_targets,
               test_features, codebook):
    choices = []
    predictions_by_feature = {}
    for feature_name, feature_slice in FEATURES.items():
        matrix = gram[feature_slice, feature_slice]
        response = cross[feature_slice]
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        eigenvalues = eigenvalues.clip(min=0)
        projected = eigenvectors.T @ response
        dev_basis = dev_features[:, feature_slice] @ eigenvectors
        test_basis = test_features[:, feature_slice] @ eigenvectors
        feature_choices = []
        for regularization in LAMBDAS:
            coefficients = projected / (eigenvalues[:, None] + regularization)
            dev_scores = dev_basis @ coefficients
            if codebook is not None:
                dev_scores = dev_scores @ codebook.T
            dev_guesses = np.argmax(dev_scores, axis=1)
            dev_correct = int(np.count_nonzero((dev_guesses == dev_targets) &
                                               (dev_targets >= 0)))
            feature_choices.append((dev_correct, regularization, coefficients))
            choices.append((dev_correct, -feature_slice.stop + feature_slice.start,
                            regularization, feature_name))
        best_for_feature = max(feature_choices, key=lambda item: (item[0], item[1]))
        test_scores = test_basis @ best_for_feature[2]
        if codebook is not None:
            test_scores = test_scores @ codebook.T
        predictions_by_feature[feature_name] = {
            "dev_correct": best_for_feature[0],
            "regularization": best_for_feature[1],
            "test_guesses": np.argmax(test_scores, axis=1),
            "weight_bytes": int(response.shape[0] * response.shape[1] * 4)}
    best = max(choices, key=lambda item: (item[0], item[1], item[2]))
    return {"feature": best[3], "regularization": best[2],
            "dev_correct": best[0]}, predictions_by_feature


def metrics(predictions, targets, examples, full_key_seen, seen_pair):
    correct = (predictions == targets) & (targets >= 0)
    late = np.asarray([row[1] >= 33 for row in examples], dtype=bool)
    return {"correct": int(correct.sum()), "queries": len(targets),
            "late_correct": int((correct & late).sum()),
            "late_queries": int(late.sum()),
            "late_full_key_matches": int((late & full_key_seen).sum()),
            "unseen_full_key_correct": int((correct & ~full_key_seen).sum()),
            "unseen_full_key_queries": int((~full_key_seen).sum()),
            "unseen_pair_correct": int((correct & ~seen_pair).sum()),
            "unseen_pair_queries": int((~seen_pair).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-cache", type=Path, required=True)
    parser.add_argument("--sample-train-stories", type=int, default=768)
    parser.add_argument("--tokenizer-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--query-records-output", type=Path)
    parser.add_argument("--train-stories", type=int, choices=(48, 192, 768, 3072), required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--query-seed", type=int, default=20261109)
    parser.add_argument("--test-offset", type=int, default=48)
    parser.add_argument("--external-test-cache", type=Path)
    args = parser.parse_args()
    if args.sample_train_stories < args.train_stories:
        parser.error("The sample cache must include the requested training stories")
    if args.test_offset != 48 and (args.test_offset < 128 or
                                   args.external_test_cache is None):
        parser.error("External test offsets need a cache path and must be at least 128")
    sample, sample_digest = get_sample(args.sample_cache,
                                       args.sample_train_stories, 128, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER, revision=TOKENIZER_REVISION, cache_dir=args.tokenizer_cache,
        use_fast=True, trust_remote_code=False)
    training = [tokenizer.encode(row["text"], add_special_tokens=False)[:64]
                for row in sample["train"][:args.train_stories]]
    if args.test_offset == 48:
        test_rows = sample["validation"][48:128]
        external_digest = None
    else:
        test_rows, external_digest = external_test_rows(
            args.external_test_cache, args.test_offset)
    query_source_rows = sample["validation"][24:48] + test_rows
    query_sequences = [tokenizer.encode(row["text"], add_special_tokens=False)[:64]
                       for row in query_source_rows]
    profiles, _ = build_memory_inputs(training)
    codes = learn_codes(profiles, args.seed, WIDTH)
    vocabulary = sorted(codes)
    codebook = np.stack([codes[token] for token in vocabulary]).astype(np.float64)
    lookup = code_array(codes, training + query_sequences)
    train_examples, _ = make_examples(training, codes, WIDTH)
    train_examples = [row for row in train_examples if row[1] >= 8]
    selected = selected_examples(query_sequences, codes, args.query_seed, 20)
    dev_examples = [row for row in selected if row[0] < 24]
    test_examples = [row for row in selected if row[0] >= 24]
    x_train = feature_matrix(train_examples, lookup)
    x_dev = feature_matrix(dev_examples, lookup)
    x_test = feature_matrix(test_examples, lookup)
    index = {token: i for i, token in enumerate(vocabulary)}
    train_targets = np.asarray([index[row[5]] for row in train_examples], dtype=np.int32)
    dev_targets = np.asarray([index.get(row[5], -1) for row in dev_examples], dtype=np.int32)
    test_targets = np.asarray([index.get(row[5], -1) for row in test_examples], dtype=np.int32)
    gram, cross_exact, cross_code = sufficient_statistics(
        x_train, train_targets, len(vocabulary), codebook)
    code_choice, code_models = fit_family(
        gram, cross_code, x_dev, dev_targets, x_test, codebook)
    exact_choice, exact_models = fit_family(
        gram, cross_exact, x_dev, dev_targets, x_test, None)
    baseline, novelty = count_baselines(training, test_examples,
                                        query_sequences, vocabulary)
    full_keys = {full_state_key(row) for row in train_examples}
    full_seen = np.asarray([full_state_key(row) in full_keys
                            for row in test_examples], dtype=bool)
    guesses = {"trigram_backoff": baseline["trigram_backoff"]}
    guesses.update({"code_" + name: row["test_guesses"]
                    for name, row in code_models.items()})
    guesses.update({"exact_" + name: row["test_guesses"]
                    for name, row in exact_models.items()})
    output = {"dataset": "roneneldan/TinyStories", "dataset_revision": REVISION,
              "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
              "sample_sha256": sample_digest,
              "external_test_sha256": external_digest,
              "training_stories": args.train_stories,
              "cached_training_stories": args.sample_train_stories,
              "training_associations": len(train_examples),
              "seed": args.seed, "query_seed": args.query_seed,
              "validation_dev_rows": [row["row_idx"] for row in query_source_rows[:24]],
              "validation_test_rows": [row["row_idx"] for row in query_source_rows[24:]],
              "codebook_size": len(vocabulary), "feature_width": x_train.shape[1],
              "feature_blocks": list(FEATURES), "ridge_regularization_grid": LAMBDAS,
              "method": "Closed-form ridge fit of next-token target errors, with "
                        "rolling-state, newest-token, and circularly bound interaction blocks",
              "code_output_selection": code_choice,
              "exact_output_selection": exact_choice,
              "dev_queries": len(dev_examples), "test_queries": len(test_examples),
              "target_oov": int(np.count_nonzero(test_targets < 0)),
              "full_key_matches": int(full_seen.sum()),
              "models": {name: metrics(guess, test_targets, test_examples,
                                       full_seen, novelty["seen_pair"])
                         for name, guess in guesses.items()},
              "feature_selections": {"code": {name: {key: value for key, value in row.items()
                                                    if key != "test_guesses"}
                                                for name, row in code_models.items()},
                                     "exact": {name: {key: value for key, value in row.items()
                                                     if key != "test_guesses"}
                                               for name, row in exact_models.items()}},
              "limits": "Squared-error training for fixed codes and fixed features; "
                        "ridge regularization and feature family selected only on dev. "
                        "Tests contain 80 new stories each, first 64 pieces only. "
                        "No generation or 4,096-token quality claim."}
    if args.query_records_output is not None:
        records = [{"validation_row": query_source_rows[row[0]]["row_idx"],
                    "position": row[1], "target": row[5],
                    "target_in_vocabulary": bool(test_targets[i] >= 0),
                    "seen_full_259way_key": bool(full_seen[i]),
                    "seen_two_token_cue": bool(novelty["seen_pair"][i]),
                    **{name + "_prediction":
                       (str(vocabulary[int(prediction[i])]) if prediction[i] >= 0 else None)
                       for name, prediction in guesses.items()}}
                   for i, row in enumerate(test_examples)]
        args.query_records_output.parent.mkdir(parents=True, exist_ok=True)
        with args.query_records_output.open("wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
                zipped.write(json.dumps(records, separators=(",", ":")).encode())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"training_stories": args.train_stories,
                      "test_offset": args.test_offset,
                      "code_choice": code_choice, "exact_choice": exact_choice,
                      "models": {name: row["correct"] for name, row in output["models"].items()}}),
          flush=True)


if __name__ == "__main__":
    main()
