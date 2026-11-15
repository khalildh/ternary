#!/usr/bin/env python3
"""Test class-conditional e-means prototypes as a next-token memory.

For each target token, cluster only training contexts followed by that token.
At inference the single closest prototype supplies the prediction. This is a
supervised use of the official unsupervised e-means centroid algorithm, and
does not combine rankings with another model.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import time
from pathlib import Path

import faiss
import numpy as np
from faiss.contrib.e_means import NumpyEmeans
from transformers import AutoTokenizer

from tinystories_generalization_probe import code_array, external_test_rows, selected_examples
from tinystories_learned_state_probe import (
    LENGTH, MIN_POSITION, WIDTH, decay, pack_sequences, representations, states,
    token_codes,
)
from tinystories_probe import REVISION, TOKENIZER, TOKENIZER_REVISION, get_sample


def representation(codes, par, kind):
    state = states(codes, par)
    if kind in ("learned", "learned_unit"):
        z = representations(codes, state, par, 2)
        if kind == "learned_unit":
            z /= np.maximum(np.linalg.norm(z, axis=2, keepdims=True), 1e-8)
        return z
    # A fixed, label-free cue: equal unit-length contributions from the
    # rolling state and the two newest sparse token codes.
    state /= np.maximum(np.linalg.norm(state, axis=2, keepdims=True), 1e-8)
    previous = np.zeros_like(codes)
    previous[:, 1:] = codes[:, :-1]
    return np.concatenate((state, codes, previous), axis=2) / math.sqrt(3)


def extract_train(sequences, lookup, par, kind, batch_size):
    features, labels = [], []
    for start in range(0, len(sequences), batch_size):
        ids, mask, lengths = pack_sequences(sequences[start:start + batch_size], lookup)
        cues = representation(token_codes(ids, mask, lookup), par, kind)
        valid = ((np.arange(LENGTH)[None, :] >= MIN_POSITION - 1) &
                 (np.arange(LENGTH)[None, :] < lengths[:, None] - 1))
        rows, positions = np.nonzero(valid)
        features.append(cues[rows, positions])
        labels.append(ids[rows, positions + 1])
    return np.ascontiguousarray(np.concatenate(features), dtype=np.float32), np.concatenate(labels)


def extract_queries(sequences, rows, lookup, par, kind, batch_size):
    result = None
    for start in range(0, len(sequences), batch_size):
        end = min(start + batch_size, len(sequences))
        ids, mask, _ = pack_sequences(sequences[start:end], lookup)
        cues = representation(token_codes(ids, mask, lookup), par, kind)
        selected = [(i, row) for i, row in enumerate(rows) if start <= row[0] < end]
        if not selected:
            continue
        if result is None:
            result = np.empty((len(rows), cues.shape[2]), np.float32)
        for i, row in selected:
            result[i] = cues[row[0] - start, row[1] - 1]
    assert result is not None
    return np.ascontiguousarray(result)


def nearest_squared(x, centers):
    distances = ((x * x).sum(axis=1, keepdims=True) +
                 (centers * centers).sum(axis=1)[None, :] - 2 * x @ centers.T)
    return np.maximum(distances, 0)


def lloyd(x, init, epochs):
    centers = init.copy()
    for _ in range(epochs):
        assignments = nearest_squared(x, centers).argmin(axis=1)
        for j in range(len(centers)):
            members = x[assignments == j]
            if len(members):
                centers[j] = members.mean(axis=0)
    return centers


def train_prototypes(x, y, max_prototypes, rows_per_prototype, epochs, seed):
    order = np.argsort(y, kind="stable")
    classes, offsets, counts = np.unique(y[order], return_index=True, return_counts=True)
    by_method = {name: [] for name in ("class_mean", "lloyd", "e_means")}
    by_label = {name: [] for name in by_method}
    mse_sum = {name: 0.0 for name in by_method}
    multi_class_count = 0
    started = time.monotonic()
    for label, offset, count in zip(classes, offsets, counts):
        rows = x[order[offset:offset + count]]
        k = min(max_prototypes, max(1, count // rows_per_prototype))
        mean = rows.mean(axis=0, keepdims=True)
        by_method["class_mean"].append(mean)
        by_label["class_mean"].append(np.array([label], np.int32))
        mse_sum["class_mean"] += float(nearest_squared(rows, mean).min(axis=1).sum())
        if k == 1:
            trained = {"lloyd": mean, "e_means": mean}
        else:
            multi_class_count += 1
            rng = np.random.default_rng(np.random.SeedSequence([seed, int(label)]))
            init = rows[rng.choice(count, k, replace=False)].copy()
            trained = {"lloyd": lloyd(rows, init, epochs)}
            model = NumpyEmeans(rows.shape[1], k, nepochs=epochs, seed=seed + int(label),
                                capture_assignments=False, verbose=False)
            trained["e_means"], _ = model.train(rows, init_centroids=init)
        for name, centers in trained.items():
            by_method[name].append(np.asarray(centers, dtype=np.float32))
            by_label[name].append(np.full(len(centers), label, np.int32))
            mse_sum[name] += float(nearest_squared(rows, centers).min(axis=1).sum())
    output = {}
    for name in by_method:
        centers = np.ascontiguousarray(np.concatenate(by_method[name]))
        labels = np.concatenate(by_label[name])
        output[name] = (centers, labels, mse_sum[name] / len(x))
    return output, multi_class_count, time.monotonic() - started


def predict(centers, labels, cues):
    index = faiss.IndexFlatL2(centers.shape[1])
    index.add(centers)
    distance, nearest = index.search(cues, 1)
    return labels[nearest[:, 0]], distance[:, 0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-cache", type=Path, required=True)
    p.add_argument("--tokenizer-cache", type=Path, required=True)
    p.add_argument("--external-test-cache", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--representation", choices=("learned", "learned_unit", "fixed"),
                   required=True)
    p.add_argument("--train-stories", type=int, default=3072)
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-prototypes", type=int, default=4)
    p.add_argument("--rows-per-prototype", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--memory-output", type=Path)
    a = p.parse_args()
    if min(a.train_stories, a.epochs, a.max_prototypes, a.rows_per_prototype, a.batch_size) < 1:
        p.error("all size and epoch settings must be positive")
    if a.train_stories > 3072:
        p.error("training stories exceed the cached sample")
    sample, digest = get_sample(a.sample_cache, 3072, 128, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION,
                                               cache_dir=a.tokenizer_cache, use_fast=True,
                                               trust_remote_code=False)
    training = [tokenizer.encode(row["text"], add_special_tokens=False)[:LENGTH]
                for row in sample["train"][:a.train_stories]]
    distant, far_digest = external_test_rows(a.external_test_cache, 10000)
    queries = [tokenizer.encode(row["text"], add_special_tokens=False)[:LENGTH]
               for row in sample["validation"][24:128] + distant]
    with np.load(a.checkpoint) as saved:
        vocabulary = saved["vocabulary"]
        codes = {int(token): code for token, code in zip(vocabulary, saved["codebook"])}
        par = {key: saved[key] for key in saved.files if key not in ("vocabulary", "codebook")}
    if a.representation == "fixed":
        par = {"input": np.eye(WIDTH, dtype=np.float32) * .5,
               "decay_logit": np.full(WIDTH, math.log(9), np.float32)}
    lookup = code_array(codes, training + queries)
    near_selected = selected_examples(queries[:104], codes, 20261109, 20)
    far_selected = selected_examples(queries[:24] + queries[104:], codes, 20261109, 20)
    dev_rows = [row for row in near_selected if row[0] < 24]
    near_rows = [row for row in near_selected if row[0] >= 24]
    far_rows = [row for row in far_selected if row[0] >= 24]
    x, y = extract_train(training, lookup, par, a.representation, a.batch_size)
    assert len(x) == sum(max(0, len(seq) - MIN_POSITION) for seq in training)
    q_dev = extract_queries(queries[:24], dev_rows, lookup, par,
                            a.representation, a.batch_size)
    q_near = extract_queries(queries[:104], near_rows, lookup, par,
                             a.representation, a.batch_size)
    q_far = extract_queries(queries[:24] + queries[104:], far_rows, lookup, par,
                            a.representation, a.batch_size)
    methods, multi_classes, train_seconds = train_prototypes(
        x, y, a.max_prototypes, a.rows_per_prototype, a.epochs, a.seed)
    results, predictions = {}, {}
    for name, (centers, labels, mse) in methods.items():
        result = {"prototypes": len(centers), "float32_centroid_bytes": centers.nbytes,
                  "label_bytes_int32": labels.nbytes, "train_context_mse": mse}
        predictions[name] = {}
        for split, cues, rows in (("dev", q_dev, dev_rows),
                                  ("near", q_near, near_rows), ("far", q_far, far_rows)):
            guesses, _ = predict(centers, labels, cues)
            target = np.asarray([row[5] for row in rows], np.int32)
            correct = guesses == target
            late = np.asarray([row[1] >= 33 for row in rows])
            result[split] = {"correct": int(correct.sum()), "queries": len(rows),
                             "late_correct": int((correct & late).sum()),
                             "late_queries": int(late.sum())}
            predictions[name][split] = guesses.tolist()
        results[name] = result
    a.output.parent.mkdir(parents=True, exist_ok=True)
    prediction_path = a.output.with_name(a.output.stem.replace("_results", "") +
                                          "_predictions.json.gz")
    with prediction_path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
            zipped.write(json.dumps(predictions, separators=(",", ":")).encode())
    if a.memory_output:
        centers, labels, _ = methods["e_means"]
        np.savez_compressed(a.memory_output, centroids=centers, labels=labels)
    summary = {
        "dataset": "roneneldan/TinyStories", "dataset_revision": REVISION,
        "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
        "sample_sha256": digest, "external_test_sha256": far_digest,
        "checkpoint_sha256": hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        "training_stories": a.train_stories, "training_contexts": len(x),
        "representation": a.representation, "dimension": x.shape[1],
        "seed": a.seed, "e_means_epochs": a.epochs,
        "max_prototypes_per_token": a.max_prototypes,
        "rows_per_prototype": a.rows_per_prototype,
        "classes_with_multiple_prototypes": multi_classes,
        "tokens_in_training": len(np.unique(y)),
        "prototype_training_seconds": train_seconds,
        "faiss_version": faiss.__version__,
        "faiss_e_means_source_commit": "ebab8f784c1d177129602269d5ad966c525fbdcb",
        "method": "Official NumpyEmeans class-conditional clusters; one nearest centroid predicts "
                  "its token; class mean and equal-epoch Lloyd controls; no ranking fusion",
        "results": results, "predictions_file": prediction_path.name,
        "memory_file": a.memory_output.name if a.memory_output else None,
    }
    a.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(a.output), "results": {
        name: {split: row[split]["correct"] for split in ("near", "far")}
        for name, row in results.items()}}), flush=True)


if __name__ == "__main__":
    main()
