#!/usr/bin/env python3
"""Train two- or three-factor learned interactions on sparse associative cues.

The learned code halves read the entire 768-value cue. Their normalized outer
product is projected to the 256-value target space alongside a learned linear
path, then trained together with full-vocabulary cross-entropy. The two paths
form one model; there is no combination of independently ranked predictions.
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


def unit(values: np.ndarray):
    length = np.linalg.norm(values, axis=1, keepdims=True).clip(min=1e-6)
    return values / length, length


def forward(x: np.ndarray, parameters: dict[str, np.ndarray],
            codebook: np.ndarray, pair_width: int, arity: int = 2,
            *, keep: bool = False):
    a, na = unit(x @ parameters["u"])
    b, nb = unit(x @ parameters["v"])
    if arity == 2:
        factors, lengths = (a, b), (na, nb)
        pair = (a[:, :, None] * b[:, None, :]).reshape(len(x), pair_width**2)
    else:
        c, nc = unit(x @ parameters["w"])
        factors, lengths = (a, b, c), (na, nb, nc)
        pair = (a[:, :, None, None] * b[:, None, :, None] *
                c[:, None, None, :]).reshape(len(x), pair_width**3)
    state = x @ parameters["linear"] + pair @ parameters["pair"]
    logits = state @ codebook.T
    if keep:
        return logits, (factors, lengths, pair)
    return logits


def evaluate(x, y, parameters, codebook, pair_width, batch_size, arity=2):
    guesses = np.empty(len(y), dtype=np.int32)
    total_loss = 0.0
    known = 0
    for start in range(0, len(y), batch_size):
        end = min(start + batch_size, len(y))
        logits = forward(x[start:end], parameters, codebook, pair_width, arity)
        guesses[start:end] = logits.argmax(axis=1)
        logits -= logits.max(axis=1, keepdims=True)
        normalizer = np.exp(logits).sum(axis=1)
        valid = np.flatnonzero(y[start:end] >= 0)
        if len(valid):
            total_loss += float((np.log(normalizer[valid]) -
                                 logits[valid, y[start:end][valid]]).sum())
            known += len(valid)
    return int(((guesses == y) & (y >= 0)).sum()), total_loss / known, guesses


def gradients(x, y, parameters, codebook, pair_width, arity=2):
    logits, (factors, lengths, pair) = forward(x, parameters, codebook,
                                               pair_width, arity, keep=True)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1
    dz = (probs @ codebook) / len(y)
    if arity == 2:
        a, b = factors
        dpair = (dz @ parameters["pair"].T).reshape(len(y), pair_width, pair_width)
        directions = (np.einsum("bij,bj->bi", dpair, b, optimize=True),
                      np.einsum("bij,bi->bj", dpair, a, optimize=True))
    else:
        a, b, c = factors
        dpair = (dz @ parameters["pair"].T).reshape(len(y), pair_width,
                                                     pair_width, pair_width)
        directions = (np.einsum("bijk,bj,bk->bi", dpair, b, c, optimize=True),
                      np.einsum("bijk,bi,bk->bj", dpair, a, c, optimize=True),
                      np.einsum("bijk,bi,bj->bk", dpair, a, b, optimize=True))
    result = {"linear": x.T @ dz, "pair": pair.T @ dz}
    for name, direction, factor, length in zip(("u", "v", "w"), directions,
                                                factors, lengths):
        direction = (direction - factor * (direction * factor).sum(axis=1, keepdims=True)) / length
        result[name] = x.T @ direction
    return result


def train(x_train, y_train, x_dev, y_dev, codebook, pair_width, arity,
          epochs, batch_size, lr, seed):
    rng = np.random.default_rng(seed)
    parameters = {"linear": np.zeros((x_train.shape[1], WIDTH), np.float32),
                  "pair": (rng.normal(0, 0.01, (pair_width**arity, WIDTH))).astype(np.float32),
                  "u": (rng.normal(0, 1 / np.sqrt(x_train.shape[1]),
                                    (x_train.shape[1], pair_width))).astype(np.float32),
                  "v": (rng.normal(0, 1 / np.sqrt(x_train.shape[1]),
                                    (x_train.shape[1], pair_width))).astype(np.float32)}
    if arity == 3:
        parameters["w"] = (rng.normal(0, 1 / np.sqrt(x_train.shape[1]),
                                       (x_train.shape[1], pair_width))).astype(np.float32)
    first = {name: np.zeros_like(value) for name, value in parameters.items()}
    second = {name: np.zeros_like(value) for name, value in parameters.items()}
    step = 0
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y_train))
        started = time.monotonic()
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            grad = gradients(x_train[indices], y_train[indices], parameters,
                             codebook, pair_width, arity)
            step += 1
            factor = lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for name in parameters:
                first[name] *= 0.9
                first[name] += 0.1 * grad[name]
                second[name] *= 0.999
                second[name] += 0.001 * grad[name] * grad[name]
                parameters[name] -= factor * first[name] / (np.sqrt(second[name]) + 1e-8)
        correct, loss, _ = evaluate(x_dev, y_dev, parameters, codebook,
                                    pair_width, batch_size, arity)
        record = {"epoch": epoch, "dev_correct": correct, "dev_queries": len(y_dev),
                  "dev_cross_entropy": loss, "seconds": round(time.monotonic() - started, 3)}
        history.append(record)
        print(json.dumps(record), flush=True)
        if best is None or (correct, -loss) > (best[0], -best[1]):
            best = (correct, loss, epoch, {k: v.copy() for k, v in parameters.items()})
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
    p.add_argument("--pair-width", type=int, default=16)
    p.add_argument("--arity", type=int, choices=(2, 3), default=2)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=0.005)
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
    best, history = train(x_train, y_train, x_dev, y_dev, codebook, a.pair_width,
                          a.arity,
                          a.epochs, a.batch_size, a.learning_rate, a.seed)
    results = {}
    predictions = {}
    linear_only = dict(best[3])
    linear_only["pair"] = np.zeros_like(best[3]["pair"])
    pair_only = dict(best[3])
    pair_only["linear"] = np.zeros_like(best[3]["linear"])
    for split, x, y, rows in (("near", x_near, y_near, near_rows),
                              ("far", x_far, y_far, far_rows)):
        correct, loss, guesses = evaluate(x, y, best[3], codebook,
                                         a.pair_width, a.batch_size, a.arity)
        late = np.asarray([r[1] >= 33 for r in rows])
        without_pair, _, _ = evaluate(x, y, linear_only, codebook,
                                      a.pair_width, a.batch_size, a.arity)
        without_linear, _, _ = evaluate(x, y, pair_only, codebook,
                                        a.pair_width, a.batch_size, a.arity)
        results[split] = {"correct": correct, "queries": len(y),
                          "without_pair_correct": without_pair,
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
              "feature_width": x_train.shape[1], "pair_width": a.pair_width,
              "arity": a.arity,
              "epochs": a.epochs, "batch_size": a.batch_size, "learning_rate": a.learning_rate,
              "selected_epoch": best[2], "dev_correct": best[0],
              "dev_cross_entropy": best[1], "history": history,
              "parameter_bytes_float32": int(sum(v.nbytes for v in best[3].values())),
              "parameter_shapes": {k: list(v.shape) for k, v in best[3].items()},
              "selection": "best dev top-one accuracy, cross-entropy tie break",
              "method": f"{a.arity} learned unit code halves from the full cue, their outer product, "
                        "a learned interaction-to-target map and linear path trained jointly by "
                        "full-vocabulary softmax cross-entropy; no ranking fusion",
              "results": results, "predictions_file": prediction_file.name}
    a.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(a.output), "selected_epoch": best[2],
                      "results": {k: v["correct"] for k, v in results.items()}}), flush=True)


if __name__ == "__main__":
    main()
