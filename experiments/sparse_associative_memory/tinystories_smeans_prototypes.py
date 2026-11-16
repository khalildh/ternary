#!/usr/bin/env python3
"""Fit official s-means classwise prototypes on the prior TinyStories cues."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from smeans import smeans
from transformers import AutoTokenizer

from tinystories_emeans_prototypes import (
    extract_queries, extract_train, nearest_squared,
)
from tinystories_generalization_probe import code_array, external_test_rows, selected_examples
from tinystories_learned_state_probe import LENGTH, MIN_POSITION
from tinystories_probe import REVISION, TOKENIZER, TOKENIZER_REVISION, get_sample

SOURCE_COMMIT = "83c20d09621bf8be2b7ca896359d17c1cca54f0c"


def predict_exact(centers, labels, cues, batch_size=128):
    """Return the label of the Euclidean nearest centroid without Faiss."""
    guesses = []
    for start in range(0, len(cues), batch_size):
        distance = nearest_squared(cues[start:start + batch_size], centers)
        guesses.append(labels[distance.argmin(axis=1)])
    return np.concatenate(guesses)


def fit_classwise(x, y, seed, epochs, max_prototypes, rows_per_prototype):
    order = np.argsort(y, kind="stable")
    classes, offsets, counts = np.unique(y[order], return_index=True, return_counts=True)
    center_parts, label_parts = [], []
    mse_sum = 0.0
    multiple = 0
    splits = 0
    started = time.monotonic()
    for label, offset, count in zip(classes, offsets, counts):
        rows = np.ascontiguousarray(x[order[offset:offset + count]], dtype=np.float32)
        k = min(max_prototypes, max(1, count // rows_per_prototype))
        if k == 1:
            centers = rows.mean(axis=0, keepdims=True)
        else:
            multiple += 1
            result = smeans(rows, n_clusters=k, nepochs=epochs,
                            seed=seed + int(label), device="cpu",
                            compute_labels=False, return_info=True)
            centers = result.centroids.detach().cpu().numpy()
            splits += result.total_splits
        assert centers.shape == (k, x.shape[1]) and np.isfinite(centers).all()
        center_parts.append(np.asarray(centers, dtype=np.float32))
        label_parts.append(np.full(k, label, np.int32))
        mse_sum += float(nearest_squared(rows, centers).min(axis=1).sum())
    centers = np.ascontiguousarray(np.concatenate(center_parts), dtype=np.float32)
    labels = np.concatenate(label_parts)
    return centers, labels, {
        "train_context_mse": mse_sum / len(x),
        "classes_with_multiple_prototypes": multiple,
        "revival_splits": splits,
        "training_seconds": time.monotonic() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-cache", type=Path, required=True)
    parser.add_argument("--tokenizer-cache", type=Path, required=True)
    parser.add_argument("--external-test-cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--train-stories", type=int, default=3072)
    parser.add_argument("--max-prototypes", type=int, default=4)
    parser.add_argument("--rows-per-prototype", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory-output", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs <= 0 or min(args.train_stories, args.max_prototypes,
                              args.rows_per_prototype, args.batch_size) < 1:
        parser.error("sizes and epoch budget must be positive")
    if args.train_stories > 3072:
        parser.error("training stories exceed the cached sample")
    torch.set_num_threads(4)
    sample, digest = get_sample(args.sample_cache, 3072, 128, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION,
                                               cache_dir=args.tokenizer_cache, use_fast=True,
                                               trust_remote_code=False)
    training = [tokenizer.encode(row["text"], add_special_tokens=False)[:LENGTH]
                for row in sample["train"][:args.train_stories]]
    distant, far_digest = external_test_rows(args.external_test_cache, 10000)
    queries = [tokenizer.encode(row["text"], add_special_tokens=False)[:LENGTH]
               for row in sample["validation"][24:128] + distant]
    with np.load(args.checkpoint) as saved:
        codes = {int(token): code for token, code in zip(saved["vocabulary"], saved["codebook"])}
        par = {key: saved[key] for key in saved.files if key not in ("vocabulary", "codebook")}
    lookup = code_array(codes, training + queries)
    near_selected = selected_examples(queries[:104], codes, 20261109, 20)
    far_selected = selected_examples(queries[:24] + queries[104:], codes, 20261109, 20)
    dev_rows = [row for row in near_selected if row[0] < 24]
    near_rows = [row for row in near_selected if row[0] >= 24]
    far_rows = [row for row in far_selected if row[0] >= 24]
    x, y = extract_train(training, lookup, par, "learned_unit", args.batch_size)
    assert len(x) == sum(max(0, len(seq) - MIN_POSITION) for seq in training)
    centers, labels, fit = fit_classwise(x, y, args.seed, args.epochs,
                                         args.max_prototypes, args.rows_per_prototype)
    predictions, results = {}, {}
    for split, seq, rows in (("dev", queries[:24], dev_rows),
                             ("near", queries[:104], near_rows),
                             ("far", queries[:24] + queries[104:], far_rows)):
        cues = extract_queries(seq, rows, lookup, par, "learned_unit", args.batch_size)
        guesses = predict_exact(centers, labels, cues)
        target = np.asarray([row[5] for row in rows], np.int32)
        correct = guesses == target
        late = np.asarray([row[1] >= 33 for row in rows])
        predictions[split] = guesses.tolist()
        results[split] = {"correct": int(correct.sum()), "queries": len(rows),
                          "late_correct": int((correct & late).sum()),
                          "late_queries": int(late.sum())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.memory_output.parent.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output.with_name(args.output.stem.replace("_results", "") +
                                            "_predictions.json.gz")
    with prediction_path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
            zipped.write(json.dumps(predictions, separators=(",", ":")).encode())
    np.savez_compressed(args.memory_output, centroids=centers, labels=labels)
    summary = {
        "dataset": "roneneldan/TinyStories", "dataset_revision": REVISION,
        "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
        "sample_sha256": digest, "external_test_sha256": far_digest,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "training_stories": args.train_stories, "training_contexts": len(x),
        "representation": "learned_unit", "dimension": x.shape[1],
        "seed": args.seed, "s_means_epochs": args.epochs,
        "max_prototypes_per_token": args.max_prototypes,
        "rows_per_prototype": args.rows_per_prototype,
        "tokens_in_training": int(len(np.unique(y))), "prototypes": len(centers),
        "float32_centroid_bytes": centers.nbytes, "label_bytes_int32": labels.nbytes,
        "source_commit": SOURCE_COMMIT, "torch_version": torch.__version__,
        "method": "Official s-means CPU class-conditional clusters; one nearest centroid "
                  "predicts its token; no ranking fusion",
        **fit, "results": results, "predictions_file": prediction_path.name,
        "memory_file": args.memory_output.name,
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "mse": fit["train_context_mse"],
                      "near": results["near"]["correct"],
                      "far": results["far"]["correct"]}), flush=True)


if __name__ == "__main__":
    main()
