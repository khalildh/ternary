#!/usr/bin/env python3
"""Train sparse-code associative retrieval with full-vocabulary softmax loss.

The optional cubic cue map changes the fixed features before the same linear
code reader. It is a polynomial feature experiment, not polynomial attention.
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
from tinystories_dense_state_probe import make_examples
from tinystories_error_trained_probe import feature_matrix
from tinystories_generalization_probe import WIDTH, code_array, external_test_rows, selected_examples
from tinystories_probe import REVISION, TOKENIZER, TOKENIZER_REVISION, get_sample


def map_features(x: np.ndarray, cubic: bool) -> np.ndarray:
    if not cubic:
        return x
    out = x.copy()
    # Each block is unit length. This signed cubic alters the dense rolling
    # state and binding but leaves the five-coordinate token code unchanged.
    for start in (0, 256, 512):
        block = out[:, start:start + 256]
        rms2 = np.mean(block * block, axis=1, keepdims=True).clip(min=1e-8)
        block += (block * block * block) / rms2
        block /= np.linalg.norm(block, axis=1, keepdims=True).clip(min=1e-8)
    return out


def scores(x: np.ndarray, weights: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    return (x @ weights) @ codebook.T


def evaluate(x: np.ndarray, y: np.ndarray, weights: np.ndarray,
             codebook: np.ndarray, batch_size: int) -> tuple[int, float, np.ndarray]:
    guesses = np.empty(len(y), dtype=np.int32)
    losses = []
    for start in range(0, len(y), batch_size):
        end = min(start + batch_size, len(y))
        logits = scores(x[start:end], weights, codebook)
        guesses[start:end] = logits.argmax(axis=1)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        normalizer = exp.sum(axis=1)
        valid = y[start:end] >= 0
        if valid.any():
            idx = np.flatnonzero(valid)
            losses.extend((np.log(normalizer[idx]) - logits[idx, y[start:end][idx]]).tolist())
    return int(np.count_nonzero((guesses == y) & (y >= 0))), float(np.mean(losses)), guesses


def train(x_train: np.ndarray, y_train: np.ndarray,
          x_dev: np.ndarray, y_dev: np.ndarray, codebook: np.ndarray,
          epochs: int, batch_size: int, lr: float, seed: int):
    rng = np.random.default_rng(seed)
    weights = np.zeros((x_train.shape[1], codebook.shape[1]), dtype=np.float32)
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    best = None
    history = []
    step = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y_train))
        started = time.monotonic()
        for begin in range(0, len(order), batch_size):
            batch = order[begin:begin + batch_size]
            xx = x_train[batch]
            logits = scores(xx, weights, codebook)
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(batch)), y_train[batch]] -= 1
            grad = xx.T @ (probs @ codebook) / len(batch)
            step += 1
            first *= 0.9
            first += 0.1 * grad
            second *= 0.999
            second += 0.001 * (grad * grad)
            weights -= (lr * np.sqrt(1 - 0.999 ** step) /
                        (1 - 0.9 ** step)) * first / (np.sqrt(second) + 1e-8)
        correct, loss, _ = evaluate(x_dev, y_dev, weights, codebook, batch_size)
        record = {"epoch": epoch, "dev_correct": correct, "dev_queries": len(y_dev),
                  "dev_cross_entropy": loss, "seconds": round(time.monotonic() - started, 3)}
        history.append(record)
        print(json.dumps(record), flush=True)
        if best is None or (correct, -loss) > (best[0], -best[1]):
            best = (correct, loss, epoch, weights.copy())
    return best, history


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-cache", type=Path, required=True)
    p.add_argument("--tokenizer-cache", type=Path, required=True)
    p.add_argument("--external-test-cache", type=Path, required=True)
    p.add_argument("--train-stories", type=int, required=True)
    p.add_argument("--sample-train-stories", type=int, default=3072)
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--query-seed", type=int, default=20261109)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=0.005)
    p.add_argument("--maps", choices=("both", "linear", "signed_cubic_cues"), default="both")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.train_stories > a.sample_train_stories:
        p.error("training stories exceed sample cache")
    sample, digest = get_sample(a.sample_cache, a.sample_train_stories, 128, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION,
                                               cache_dir=a.tokenizer_cache, use_fast=True,
                                               trust_remote_code=False)
    training = [tokenizer.encode(r["text"], add_special_tokens=False)[:64]
                for r in sample["train"][:a.train_stories]]
    far_rows, far_digest = external_test_rows(a.external_test_cache, 10000)
    query_rows = sample["validation"][24:128] + far_rows
    query_sequences = [tokenizer.encode(r["text"], add_special_tokens=False)[:64]
                       for r in query_rows]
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
    far_rows_selected = [r for r in selected_far if r[0] >= 24]
    index = {token: i for i, token in enumerate(vocabulary)}
    x_train = feature_matrix(train_rows, lookup)
    y_train = np.asarray([index[r[5]] for r in train_rows], dtype=np.int32)
    x_dev = feature_matrix(dev_rows, lookup)
    y_dev = np.asarray([index.get(r[5], -1) for r in dev_rows], dtype=np.int32)
    x_near = feature_matrix(near_rows, lookup)
    y_near = np.asarray([index.get(r[5], -1) for r in near_rows], dtype=np.int32)
    x_far = feature_matrix(far_rows_selected, lookup)
    y_far = np.asarray([index.get(r[5], -1) for r in far_rows_selected], dtype=np.int32)
    results = {}
    map_options = ((False, True) if a.maps == "both" else
                   (a.maps == "signed_cubic_cues",))
    for cubic in map_options:
        name = "linear" if not cubic else "signed_cubic_cues"
        xx_train, xx_dev = map_features(x_train, cubic), map_features(x_dev, cubic)
        best, history = train(xx_train, y_train, xx_dev, y_dev, codebook,
                              a.epochs, a.batch_size, a.learning_rate, a.seed)
        result = {"selected_epoch": best[2], "dev_correct": best[0],
                  "dev_cross_entropy": best[1], "history": history,
                  "weight_bytes_float32": int(best[3].nbytes)}
        for split, x, y, rows in (("near", x_near, y_near, near_rows),
                                  ("far", x_far, y_far, far_rows_selected)):
            correct, loss, guesses = evaluate(map_features(x, cubic), y, best[3],
                                             codebook, a.batch_size)
            late = np.asarray([r[1] >= 33 for r in rows])
            result[split] = {"correct": correct, "queries": len(y),
                             "cross_entropy_known_targets": loss,
                             "target_oov": int((y < 0).sum()),
                             "late_correct": int(((guesses == y) & (y >= 0) & late).sum()),
                             "late_queries": int(late.sum()),
                             "predictions": [int(vocabulary[g]) for g in guesses]}
        results[name] = result
    output = {"dataset": "roneneldan/TinyStories", "dataset_revision": REVISION,
              "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
              "sample_sha256": digest, "external_test_sha256": far_digest,
              "training_stories": a.train_stories, "training_associations": len(train_rows),
              "seed": a.seed, "query_seed": a.query_seed, "vocabulary_size": len(vocabulary),
              "feature_width": x_train.shape[1], "epochs": a.epochs,
              "batch_size": a.batch_size, "learning_rate": a.learning_rate,
              "selection": "best dev top-one accuracy, cross-entropy tie break",
              "methods": "full-vocabulary softmax cross-entropy on fixed sparse token codes; "
                         "signed cubic cue map is a separate feature variant; no ranking fusion",
              "results": results}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    prediction_file = a.output.with_name(a.output.stem.replace("_results", "") +
                                         "_predictions.json.gz")
    predictions = {name: {split: row[split].pop("predictions") for split in ("near", "far")}
                   for name, row in results.items()}
    with prediction_file.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
            zipped.write(json.dumps(predictions, separators=(",", ":")).encode())
    output["predictions_file"] = prediction_file.name
    a.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(a.output), "results":
                      {k: {s: v[s]["correct"] for s in ("near", "far")}
                       for k, v in results.items()}}), flush=True)


if __name__ == "__main__":
    main()
