#!/usr/bin/env python3
"""Train a rolling state update and distinct recent-token role readers.

The sparse token codes and output codebook remain fixed. A tanh recurrence,
per-coordinate decay, state-to-output map, and one map per recent position are
trained jointly by full-vocabulary next-token cross-entropy, a pairwise
softplus energy loss, or a polynomial-margin energy loss. The fixed-state
control freezes the recurrence
parameters but still trains its readers.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from all_span_sparse_tensor import learn_codes
from huggingface_token_memory import build_memory_inputs
from tinystories_generalization_probe import WIDTH, code_array, external_test_rows, selected_examples
from tinystories_probe import REVISION, TOKENIZER, TOKENIZER_REVISION, get_sample

LENGTH = 64
MIN_POSITION = 8


def pack_sequences(sequences, lookup):
    ids = np.zeros((len(sequences), LENGTH), np.int32)
    mask = np.zeros((len(sequences), LENGTH), bool)
    lengths = np.zeros(len(sequences), np.int32)
    for i, seq in enumerate(sequences):
        length = min(len(seq), LENGTH)
        ids[i, :length] = seq[:length]
        mask[i, :length] = True
        lengths[i] = length
    return ids, mask, lengths


def token_codes(ids, mask, lookup):
    codes = lookup[ids].astype(np.float32) / math.sqrt(5)
    codes *= mask[:, :, None]
    return codes


def decay(par):
    return 1 / (1 + np.exp(-par["decay_logit"]))


def states(codes, par):
    count, length, width = codes.shape
    output = np.empty((count, length, width), np.float32)
    previous = np.zeros((count, width), np.float32)
    a = decay(par)
    for t in range(length):
        previous = np.tanh(previous * a + codes[:, t] @ par["input"])
        output[:, t] = previous
    return output


def representations(codes, state, par, recent):
    z = state @ par["state_read"]
    for offset in range(recent):
        z[:, offset:] += codes[:, :codes.shape[1] - offset] @ par[f"recent_{offset}"]
    return z


def score_gradient(logits, targets, codebook, objective, margin, negatives=16):
    """Return loss and d(loss)/d(cue) for softmax or unnormalized energies."""
    rows = np.arange(len(targets))
    if objective == "softmax":
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        normalizer = probs.sum(axis=1, keepdims=True)
        loss = float((np.log(normalizer[:, 0]) - logits[rows, targets]).mean())
        probs /= normalizer
        probs[rows, targets] -= 1
        return loss, (probs @ codebook) / len(targets)
    if objective == "energy_hard":
        # E(c,v) = -z(c)·code(v). Lower energy is preferred. The positive
        # competes only with the hardest incorrect token; no partition
        # function or probability-normalized ranking is trained.
        positive = logits[rows, targets].copy()
        logits[rows, targets] = -np.inf
        competitor = logits.argmax(axis=1)
        gap = logits[rows, competitor] - positive + margin
        loss = float(np.logaddexp(0, gap).mean())
        strength = np.exp(-np.logaddexp(0, -gap)).astype(np.float32)
        dz = (codebook[competitor] - codebook[targets]) * strength[:, None]
        return loss, dz / len(targets)
    if objective == "energy_topk":
        positive = logits[rows, targets].copy()
        logits[rows, targets] = -np.inf
        k = min(negatives, logits.shape[1] - 1)
        competing = np.argpartition(logits, -k, axis=1)[:, -k:]
        gap = np.take_along_axis(logits, competing, axis=1) - positive[:, None] + margin
        loss = float(np.logaddexp(0, gap).mean())
        strength = np.exp(-np.logaddexp(0, -gap)).astype(np.float32)
        differences = codebook[competing] - codebook[targets, None, :]
        dz = np.sum(differences * strength[:, :, None], axis=1)
        return loss, dz / (len(targets) * k)
    if objective in ("energy_poly_topk2", "energy_poly_topk3"):
        degree = 2 if objective == "energy_poly_topk2" else 3
        positive = logits[rows, targets].copy()
        logits[rows, targets] = -np.inf
        k = min(negatives, logits.shape[1] - 1)
        competing = np.argpartition(logits, -k, axis=1)[:, -k:]
        gap = np.take_along_axis(logits, competing, axis=1) - positive[:, None] + margin
        violation = np.maximum(gap, 0)
        strength = violation if degree == 2 else violation * violation
        loss = float((violation * strength).sum(dtype=np.float64) /
                     (degree * len(targets) * k))
        differences = codebook[competing] - codebook[targets, None, :]
        dz = np.sum(differences * strength[:, :, None], axis=1)
        return loss, dz / (len(targets) * k)
    if objective in ("energy_poly2", "energy_poly3"):
        # A polynomial margin loss over every wrong token. It is normalized
        # by vocabulary size for a bounded average gradient, not by softmax.
        degree = 2 if objective == "energy_poly2" else 3
        gap = logits - logits[rows, targets, None] + margin
        gap[rows, targets] = 0
        violation = np.maximum(gap, 0)
        strength = violation if degree == 2 else violation * violation
        denominator = len(targets) * (logits.shape[1] - 1)
        loss = float((violation * strength).sum(dtype=np.float64) / (degree * denominator))
        dz = strength @ codebook - strength.sum(axis=1, keepdims=True) * codebook[targets]
        return loss, dz / denominator
    raise ValueError(f"unknown objective: {objective}")


def train_step(ids, mask, lengths, lookup, target_index, par, codebook,
               recent, train_update, objective="softmax", margin=1.0, negatives=16):
    codes = token_codes(ids, mask, lookup)
    state = states(codes, par)
    z = representations(codes, state, par, recent)
    valid = (np.arange(LENGTH)[None, :] >= MIN_POSITION - 1) & (
        np.arange(LENGTH)[None, :] < lengths[:, None] - 1)
    rows, times = np.nonzero(valid)
    target_tokens = ids[rows, times + 1]
    y = target_index[target_tokens]
    assert (y >= 0).all()
    logits = z[rows, times] @ codebook.T
    loss, cue_gradient = score_gradient(logits, y, codebook, objective, margin, negatives)
    dz = np.zeros_like(z)
    dz[rows, times] = cue_gradient
    grad = {"state_read": state.reshape(-1, WIDTH).T @ dz.reshape(-1, WIDTH)}
    for offset in range(recent):
        grad[f"recent_{offset}"] = (codes[:, :LENGTH - offset].reshape(-1, WIDTH).T @
                                    dz[:, offset:].reshape(-1, WIDTH))
    if train_update:
        dstate = dz @ par["state_read"].T
        carry = np.zeros((len(ids), WIDTH), np.float32)
        grad_input = np.zeros_like(par["input"])
        grad_decay = np.zeros(WIDTH, np.float32)
        a = decay(par)
        for t in range(LENGTH - 1, -1, -1):
            derivative = (dstate[:, t] + carry) * (1 - state[:, t] * state[:, t])
            grad_input += codes[:, t].T @ derivative
            if t:
                grad_decay += (derivative * state[:, t - 1]).sum(axis=0)
            carry = derivative * a
        grad["input"] = grad_input
        grad["decay_logit"] = grad_decay * a * (1 - a)
    return grad, loss


def evaluate(sequences, query_rows, lookup, index, par, codebook,
             recent, batch_size):
    ids, mask, _ = pack_sequences(sequences, lookup)
    predictions = np.empty(len(query_rows), np.int32)
    loss_total = 0.0
    known = 0
    for start in range(0, len(sequences), batch_size):
        end = min(start + batch_size, len(sequences))
        codes = token_codes(ids[start:end], mask[start:end], lookup)
        state = states(codes, par)
        z = representations(codes, state, par, recent)
        selected = [(i, row) for i, row in enumerate(query_rows)
                    if start <= row[0] < end]
        if not selected:
            continue
        cue = np.stack([z[row[0] - start, row[1] - 1] for _, row in selected])
        logits = cue @ codebook.T
        guesses = logits.argmax(axis=1)
        for (i, _), guess in zip(selected, guesses):
            predictions[i] = guess
        targets = np.asarray([index.get(row[5], -1) for _, row in selected], np.int32)
        logits -= logits.max(axis=1, keepdims=True)
        valid = np.flatnonzero(targets >= 0)
        if len(valid):
            loss_total += float((np.log(np.exp(logits[valid]).sum(axis=1)) -
                                 logits[valid, targets[valid]]).sum())
            known += len(valid)
    targets = np.asarray([index.get(row[5], -1) for row in query_rows], np.int32)
    correct = (predictions == targets) & (targets >= 0)
    return int(correct.sum()), loss_total / known, predictions, correct


def train(sequences, dev_sequences, dev_rows, lookup, target_index, index,
          codebook, recent, train_update, epochs, batch_size, lr, seed,
          objective="softmax", margin=1.0, negatives=16):
    rng = np.random.default_rng(seed)
    par = {"input": np.eye(WIDTH, dtype=np.float32) * .5,
           "decay_logit": np.full(WIDTH, math.log(9), np.float32),
           "state_read": rng.normal(0, .01, (WIDTH, WIDTH)).astype(np.float32)}
    for offset in range(recent):
        par[f"recent_{offset}"] = np.zeros((WIDTH, WIDTH), np.float32)
    trainable = ["state_read"] + [f"recent_{offset}" for offset in range(recent)]
    if train_update:
        trainable += ["input", "decay_logit"]
    first = {key: np.zeros_like(par[key]) for key in trainable}
    second = {key: np.zeros_like(par[key]) for key in trainable}
    ids, mask, lengths = pack_sequences(sequences, lookup)
    best = None
    history = []
    step = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(sequences))
        started = time.monotonic()
        losses = []
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            grad, loss = train_step(ids[batch], mask[batch], lengths[batch], lookup,
                                    target_index, par, codebook, recent, train_update,
                                    objective, margin, negatives)
            losses.append(loss)
            step += 1
            factor = lr * np.sqrt(1 - .999**step) / (1 - .9**step)
            for key in trainable:
                first[key] *= .9
                first[key] += .1 * grad[key]
                second[key] *= .999
                second[key] += .001 * grad[key] * grad[key]
                par[key] -= factor * first[key] / (np.sqrt(second[key]) + 1e-8)
        dev_correct, dev_loss, _, _ = evaluate(dev_sequences, dev_rows, lookup,
                                               index, par, codebook, recent, batch_size)
        record = {"epoch": epoch, "train_loss_mean_batch": float(np.mean(losses)),
                  "dev_correct": dev_correct, "dev_queries": len(dev_rows),
                  "dev_cross_entropy": dev_loss,
                  "seconds": round(time.monotonic() - started, 3)}
        history.append(record)
        print(json.dumps(record), flush=True)
        if best is None or (dev_correct, -dev_loss) > (best[0], -best[1]):
            best = (dev_correct, dev_loss, epoch,
                    {key: value.copy() for key, value in par.items()})
    return best, history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-cache", type=Path, required=True)
    p.add_argument("--sample-train-stories", type=int, default=3072)
    p.add_argument("--tokenizer-cache", type=Path, required=True)
    p.add_argument("--external-test-cache", type=Path, required=True)
    p.add_argument("--train-stories", type=int, required=True)
    p.add_argument("--recent", type=int, choices=(2, 4, 8), required=True)
    p.add_argument("--update", choices=("learned", "fixed"), default="learned")
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--query-seed", type=int, default=20261109)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=.003)
    p.add_argument("--objective", choices=("softmax", "energy_hard", "energy_topk",
                                            "energy_poly2", "energy_poly3",
                                            "energy_poly_topk2", "energy_poly_topk3"),
                   default="softmax")
    p.add_argument("--margin", type=float, default=1.0,
                   help="Energy training gap required between positive and selected negatives")
    p.add_argument("--negatives", type=int, default=16,
                   help="Number of strongest incorrect tokens in top-k energy losses")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-output", type=Path)
    a = p.parse_args()
    if a.train_stories > a.sample_train_stories:
        p.error("training stories exceed the cached sample")
    if a.margin < 0:
        p.error("margin must be nonnegative")
    if a.negatives < 1:
        p.error("negatives must be positive")
    sample, digest = get_sample(a.sample_cache, a.sample_train_stories, 128, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION,
                                               cache_dir=a.tokenizer_cache, use_fast=True,
                                               trust_remote_code=False)
    training = [tokenizer.encode(row["text"], add_special_tokens=False)[:LENGTH]
                for row in sample["train"][:a.train_stories]]
    distant_rows, far_digest = external_test_rows(a.external_test_cache, 10000)
    query_sequences = [tokenizer.encode(row["text"], add_special_tokens=False)[:LENGTH]
                       for row in sample["validation"][24:128] + distant_rows]
    profiles, _ = build_memory_inputs(training)
    codes = learn_codes(profiles, a.seed, WIDTH)
    vocabulary = sorted(codes)
    index = {token: i for i, token in enumerate(vocabulary)}
    codebook = np.stack([codes[token] for token in vocabulary]).astype(np.float32) / math.sqrt(5)
    lookup = code_array(codes, training + query_sequences)
    target_index = np.full(len(lookup), -1, np.int32)
    for token, i in index.items():
        target_index[token] = i
    selected_near = selected_examples(query_sequences[:104], codes, a.query_seed, 20)
    selected_far = selected_examples(query_sequences[:24] + query_sequences[104:],
                                     codes, a.query_seed, 20)
    dev_rows = [row for row in selected_near if row[0] < 24]
    near_rows = [row for row in selected_near if row[0] >= 24]
    far_rows = [row for row in selected_far if row[0] >= 24]
    best, history = train(training, query_sequences[:24], dev_rows, lookup,
                          target_index, index, codebook, a.recent,
                          a.update == "learned", a.epochs, a.batch_size,
                          a.learning_rate, a.seed, a.objective, a.margin, a.negatives)
    results = {}
    predictions = {}
    for split, sequences, rows in (("near", query_sequences[:104], near_rows),
                                    ("far", query_sequences[:24] + query_sequences[104:], far_rows)):
        correct, loss, guesses, matches = evaluate(sequences, rows, lookup,
                                                    index, best[3], codebook,
                                                    a.recent, a.batch_size)
        targets = np.asarray([index.get(row[5], -1) for row in rows])
        late = np.asarray([row[1] >= 33 for row in rows])
        results[split] = {"correct": correct, "queries": len(rows),
                          "cross_entropy_known_targets": loss,
                          "target_oov": int((targets < 0).sum()),
                          "late_correct": int((matches & late).sum()),
                          "late_queries": int(late.sum())}
        predictions[split] = [int(vocabulary[guess]) for guess in guesses]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    prediction_file = a.output.with_name(a.output.stem.replace("_results", "") +
                                         "_predictions.json.gz")
    with prediction_file.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
            zipped.write(json.dumps(predictions, separators=(",", ":")).encode())
    if a.model_output:
        a.model_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.model_output, vocabulary=np.asarray(vocabulary, np.int32),
                            codebook=np.stack([codes[token] for token in vocabulary]),
                            **best[3])
    learned_decay = decay(best[3])
    output = {"dataset": "roneneldan/TinyStories", "dataset_revision": REVISION,
              "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
              "sample_sha256": digest, "external_test_sha256": far_digest,
              "training_stories": a.train_stories, "training_associations":
                  sum(max(0, len(row) - MIN_POSITION) for row in training),
              "seed": a.seed, "query_seed": a.query_seed,
              "vocabulary_size": len(vocabulary), "state_width": WIDTH,
              "recent_roles": a.recent, "state_update": a.update,
              "epochs": a.epochs, "batch_size_stories": a.batch_size,
              "learning_rate": a.learning_rate, "selected_epoch": best[2],
              "objective": a.objective, "energy_margin": a.margin,
              "energy_negatives": a.negatives if a.objective in (
                  "energy_topk", "energy_poly_topk2", "energy_poly_topk3") else None,
              "dev_correct": best[0], "dev_cross_entropy": best[1],
              "history": history,
              "decay_min_mean_max": [float(learned_decay.min()),
                                     float(learned_decay.mean()),
                                     float(learned_decay.max())],
              "input_change_frobenius": float(np.linalg.norm(
                  best[3]["input"] - np.eye(WIDTH, dtype=np.float32) * .5)),
              "parameter_bytes_float32": int(sum(value.nbytes for value in best[3].values())),
              "parameter_shapes": {key: list(value.shape) for key, value in best[3].items()},
              "method": "Tanh rolling state with trainable per-coordinate decay and input map "
                        "or fixed control; separate readout for each recent token position; "
                        + ("joint full-vocabulary softmax cross-entropy" if a.objective == "softmax"
                           else "joint unnormalized pairwise softplus energy training"
                           if a.objective in ("energy_hard", "energy_topk")
                           else "joint top-k polynomial-margin energy training"
                           if a.objective in ("energy_poly_topk2", "energy_poly_topk3")
                           else "joint all-vocabulary polynomial-margin energy training")
                        + "; no ranking fusion",
              "results": results, "predictions_file": prediction_file.name,
              "model_file": a.model_output.name if a.model_output else None}
    a.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"output": str(a.output), "selected_epoch": best[2],
                      "results": {split: row["correct"] for split, row in results.items()}}), flush=True)


if __name__ == "__main__":
    main()
