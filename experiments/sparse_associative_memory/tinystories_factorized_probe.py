#!/usr/bin/env python3
"""Train a factorized N-way interaction on the sparse associative cue.

Each learned normalized factor has R coordinates. Only corresponding
coordinates are multiplied, giving R rank-one channels instead of R**N
explicit cells. A linear path and all factor projections are jointly trained
with full-vocabulary next-token cross-entropy; rankings are never fused.
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from all_span_sparse_tensor import learn_codes
from huggingface_token_memory import build_memory_inputs
from tinystories_bilinear_probe import unit
from tinystories_dense_state_probe import make_examples
from tinystories_error_trained_probe import feature_matrix
from tinystories_generalization_probe import WIDTH, code_array, external_test_rows, selected_examples
from tinystories_probe import REVISION, TOKENIZER, TOKENIZER_REVISION, get_sample


def forward(x, par, codebook, order, rank, keep=False):
    factors = []
    lengths = []
    for i in range(order):
        factor, length = unit(x @ par[f"factor_{i}"])
        factors.append(factor)
        lengths.append(length)
    scale = rank ** ((order - 1) / 2)
    channels = np.prod(np.stack(factors), axis=0) * scale
    state = x @ par["linear"] + channels @ par["readout"]
    logits = state @ codebook.T
    if keep:
        return logits, (factors, lengths, channels, scale)
    return logits


def gradients(x, y, par, codebook, order, rank):
    logits, (factors, lengths, channels, scale) = forward(
        x, par, codebook, order, rank, keep=True)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1
    dz = (probs @ codebook) / len(y)
    dchannel = dz @ par["readout"].T
    grad = {"linear": x.T @ dz, "readout": channels.T @ dz}
    for i, (factor, length) in enumerate(zip(factors, lengths)):
        others = np.ones_like(factor) * scale
        for j, other in enumerate(factors):
            if i != j:
                others *= other
        direction = dchannel * others
        direction = (direction - factor * (direction * factor).sum(axis=1, keepdims=True)) / length
        grad[f"factor_{i}"] = x.T @ direction
    return grad


def evaluate(x, y, par, codebook, order, rank, batch_size):
    guesses = np.empty(len(y), np.int32)
    total_loss = 0.0
    known = 0
    for start in range(0, len(y), batch_size):
        end = min(start + batch_size, len(y))
        logits = forward(x[start:end], par, codebook, order, rank)
        guesses[start:end] = logits.argmax(axis=1)
        logits -= logits.max(axis=1, keepdims=True)
        normalizer = np.exp(logits).sum(axis=1)
        valid = np.flatnonzero(y[start:end] >= 0)
        if len(valid):
            total_loss += float((np.log(normalizer[valid]) -
                                 logits[valid, y[start:end][valid]]).sum())
            known += len(valid)
    return int(((guesses == y) & (y >= 0)).sum()), total_loss / known, guesses


def train(x_train, y_train, x_dev, y_dev, codebook, order, rank,
          epochs, batch_size, lr, seed):
    rng = np.random.default_rng(seed)
    par = {"linear": np.zeros((x_train.shape[1], WIDTH), np.float32),
           "readout": rng.normal(0, .01, (rank, WIDTH)).astype(np.float32)}
    for i in range(order):
        par[f"factor_{i}"] = rng.normal(0, 1 / np.sqrt(x_train.shape[1]),
                                         (x_train.shape[1], rank)).astype(np.float32)
    first = {k: np.zeros_like(v) for k, v in par.items()}
    second = {k: np.zeros_like(v) for k, v in par.items()}
    best = None
    history = []
    step = 0
    for epoch in range(1, epochs + 1):
        order_indices = rng.permutation(len(y_train))
        started = time.monotonic()
        for start in range(0, len(order_indices), batch_size):
            indices = order_indices[start:start + batch_size]
            grad = gradients(x_train[indices], y_train[indices], par, codebook,
                             order, rank)
            step += 1
            factor = lr * np.sqrt(1 - .999**step) / (1 - .9**step)
            for k in par:
                first[k] *= .9
                first[k] += .1 * grad[k]
                second[k] *= .999
                second[k] += .001 * grad[k] * grad[k]
                par[k] -= factor * first[k] / (np.sqrt(second[k]) + 1e-8)
        correct, loss, _ = evaluate(x_dev, y_dev, par, codebook, order,
                                    rank, batch_size)
        item = {"epoch": epoch, "dev_correct": correct, "dev_queries": len(y_dev),
                "dev_cross_entropy": loss, "seconds": round(time.monotonic() - started, 3)}
        history.append(item)
        print(json.dumps(item), flush=True)
        if best is None or (correct, -loss) > (best[0], -best[1]):
            best = (correct, loss, epoch, {k: v.copy() for k, v in par.items()})
    return best, history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-cache", type=Path, required=True)
    p.add_argument("--tokenizer-cache", type=Path, required=True)
    p.add_argument("--external-test-cache", type=Path, required=True)
    p.add_argument("--train-stories", type=int, required=True)
    p.add_argument("--sample-train-stories", type=int, default=3072)
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--query-seed", type=int, default=20261109)
    p.add_argument("--order", type=int, required=True)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=.005)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.train_stories > a.sample_train_stories or a.order < 2 or a.rank < 2:
        p.error("need at least two factors/rank and a cache large enough for training")
    sample, digest = get_sample(a.sample_cache, a.sample_train_stories, 128, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION,
                                               cache_dir=a.tokenizer_cache, use_fast=True,
                                               trust_remote_code=False)
    training = [tokenizer.encode(r["text"], add_special_tokens=False)[:64]
                for r in sample["train"][:a.train_stories]]
    distant_rows, far_digest = external_test_rows(a.external_test_cache, 10000)
    query_sequences = [tokenizer.encode(r["text"], add_special_tokens=False)[:64]
                       for r in sample["validation"][24:128] + distant_rows]
    profiles, _ = build_memory_inputs(training)
    codes = learn_codes(profiles, a.seed, WIDTH)
    vocabulary = sorted(codes)
    codebook = np.stack([codes[t] for t in vocabulary]).astype(np.float32) / np.sqrt(5)
    lookup = code_array(codes, training + query_sequences)
    train_rows, _ = make_examples(training, codes, WIDTH)
    train_rows = [r for r in train_rows if r[1] >= 8]
    selected_near = selected_examples(query_sequences[:104], codes, a.query_seed, 20)
    selected_far = selected_examples(query_sequences[:24] + query_sequences[104:],
                                     codes, a.query_seed, 20)
    dev_rows = [r for r in selected_near if r[0] < 24]
    near_rows = [r for r in selected_near if r[0] >= 24]
    far_rows = [r for r in selected_far if r[0] >= 24]
    index = {token: i for i, token in enumerate(vocabulary)}
    x_train = feature_matrix(train_rows, lookup)
    y_train = np.asarray([index[r[5]] for r in train_rows], np.int32)
    x_dev = feature_matrix(dev_rows, lookup)
    y_dev = np.asarray([index.get(r[5], -1) for r in dev_rows], np.int32)
    x_near = feature_matrix(near_rows, lookup)
    y_near = np.asarray([index.get(r[5], -1) for r in near_rows], np.int32)
    x_far = feature_matrix(far_rows, lookup)
    y_far = np.asarray([index.get(r[5], -1) for r in far_rows], np.int32)
    best, history = train(x_train, y_train, x_dev, y_dev, codebook, a.order,
                          a.rank, a.epochs, a.batch_size, a.learning_rate, a.seed)
    linear_only = dict(best[3])
    linear_only["readout"] = np.zeros_like(best[3]["readout"])
    interaction_only = dict(best[3])
    interaction_only["linear"] = np.zeros_like(best[3]["linear"])
    results = {}
    predictions = {}
    for split, x, y, rows in (("near", x_near, y_near, near_rows),
                              ("far", x_far, y_far, far_rows)):
        correct, loss, guesses = evaluate(x, y, best[3], codebook,
                                         a.order, a.rank, a.batch_size)
        without_interaction, _, _ = evaluate(x, y, linear_only, codebook,
                                              a.order, a.rank, a.batch_size)
        without_linear, _, _ = evaluate(x, y, interaction_only, codebook,
                                        a.order, a.rank, a.batch_size)
        late = np.asarray([r[1] >= 33 for r in rows])
        results[split] = {"correct": correct, "queries": len(y),
                          "without_interaction_correct": without_interaction,
                          "without_linear_correct": without_linear,
                          "cross_entropy_known_targets": loss,
                          "target_oov": int((y < 0).sum()),
                          "late_correct": int(((guesses == y) & (y >= 0) & late).sum()),
                          "late_queries": int(late.sum())}
        predictions[split] = [int(vocabulary[g]) for g in guesses]
    prediction_file = a.output.with_name(a.output.stem.replace("_results", "") +
                                         "_predictions.json.gz")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with prediction_file.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
            zipped.write(json.dumps(predictions, separators=(",", ":")).encode())
    output = {"dataset": "roneneldan/TinyStories", "dataset_revision": REVISION,
              "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
              "sample_sha256": digest, "external_test_sha256": far_digest,
              "training_stories": a.train_stories, "training_associations": len(train_rows),
              "seed": a.seed, "query_seed": a.query_seed, "vocabulary_size": len(vocabulary),
              "feature_width": x_train.shape[1], "order": a.order, "rank": a.rank,
              "epochs": a.epochs, "batch_size": a.batch_size, "learning_rate": a.learning_rate,
              "selected_epoch": best[2], "dev_correct": best[0],
              "dev_cross_entropy": best[1], "history": history,
              "parameter_bytes_float32": int(sum(v.nbytes for v in best[3].values())),
              "parameter_shapes": {k: list(v.shape) for k, v in best[3].items()},
              "selection": "best dev top-one accuracy, cross-entropy tie break",
              "method": "CP-style product of matching coordinates from N learned unit factors, "
                        "scaled by rank**((N-1)/2), jointly trained with one linear path and "
                        "full-vocabulary softmax cross-entropy; no ranking fusion",
              "results": results, "predictions_file": prediction_file.name}
    a.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(a.output), "selected_epoch": best[2],
                      "results": {k: v["correct"] for k, v in results.items()}}), flush=True)


if __name__ == "__main__":
    main()
