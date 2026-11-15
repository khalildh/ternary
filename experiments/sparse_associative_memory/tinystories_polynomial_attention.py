#!/usr/bin/env python3
"""Compare causal softmax and signed cubic attention on TinyStories.

This implements the attention activation from arXiv:2410.18613, not a
polynomial output loss. Query, key, and value projections are trained jointly
with a small residual feedforward block. Output loss can separately be
cross-entropy or a quadratic top-k energy margin.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer

from tinystories_generalization_probe import code_array, external_test_rows, selected_examples
from tinystories_learned_state_probe import LENGTH, MIN_POSITION, pack_sequences
from tinystories_probe import REVISION, TOKENIZER, TOKENIZER_REVISION, get_sample

WIDTH = 256
HEAD = 64
HIDDEN = 512


class TinyAttention(nn.Module):
    def __init__(self, attention: str, learned_scale: bool, positional: bool = False):
        super().__init__()
        self.attention = attention
        self.positional = positional
        self.position = nn.Parameter(torch.empty(LENGTH, WIDTH), requires_grad=positional)
        nn.init.normal_(self.position, std=.5)
        self.pre = nn.LayerNorm(WIDTH)
        self.q = nn.Linear(WIDTH, HEAD, bias=False)
        self.k = nn.Linear(WIDTH, HEAD, bias=False)
        self.v = nn.Linear(WIDTH, HEAD, bias=False)
        self.out = nn.Linear(HEAD, WIDTH, bias=False)
        self.ff_norm = nn.LayerNorm(WIDTH)
        self.ff1 = nn.Linear(WIDTH, HIDDEN)
        self.ff2 = nn.Linear(HIDDEN, WIDTH)
        self.read_norm = nn.LayerNorm(WIDTH)
        self.read = nn.Linear(WIDTH, WIDTH, bias=False)
        self.log_scale = nn.Parameter(torch.zeros(()), requires_grad=learned_scale)
        self.register_buffer("causal", torch.tril(torch.ones(LENGTH, LENGTH, dtype=torch.bool)))
        for projection in (self.q, self.k, self.v):
            nn.init.normal_(projection.weight, std=WIDTH**-.5)

    def forward(self, codes, return_weights=False):
        x = codes * math.sqrt(WIDTH / 5)
        if self.positional:
            x = x + self.position[None, :codes.shape[1]]
        normalized = self.pre(x)
        q, k, v = self.q(normalized), self.k(normalized), self.v(normalized)
        scores = q @ k.transpose(-1, -2) / math.sqrt(HEAD)
        causal = self.causal[:scores.shape[1], :scores.shape[2]]
        if self.attention == "softmax":
            weights = torch.softmax(scores.masked_fill(~causal, -torch.inf), dim=-1)
        else:
            cubic = scores.pow(3)
            if self.attention == "cubic":
                polynomial = cubic
            elif self.attention == "mixed23":
                polynomial = cubic + scores.square()
            elif self.attention == "mixed234":
                polynomial = cubic + scores.square() + scores.pow(4)
            elif self.attention == "mixed2345":
                polynomial = cubic + scores.square() + scores.pow(4) + scores.pow(5)
            elif self.attention == "mixed345":
                polynomial = cubic + scores.pow(4) + scores.pow(5)
            elif self.attention == "mixed45":
                polynomial = scores.pow(4) + scores.pow(5)
            elif self.attention == "mixed23_centered":
                polynomial = cubic + scores.square() - 1
            else:
                raise ValueError(f"unknown attention activation: {self.attention}")
            # Fixed 1/sqrt(N) scaling; optional positive learned multiplier.
            weights = polynomial.masked_fill(~causal, 0) * (
                self.log_scale.exp() / math.sqrt(LENGTH))
        x = x + self.out(weights @ v)
        x = x + self.ff2(F.gelu(self.ff1(self.ff_norm(x))))
        output = self.read(self.read_norm(x))
        return (output, weights) if return_weights else output


def token_codes(ids, lookup, device):
    # Lookup entries are five active +/-1 trits. Scaling in forward makes
    # their input norm comparable to dense unit-variance transformer inputs.
    return torch.as_tensor(lookup[ids], dtype=torch.float32, device=device)


def objective_loss(logits, targets, objective, negatives):
    if objective == "softmax":
        return F.cross_entropy(logits, targets)
    rows = torch.arange(len(targets), device=logits.device)
    positive = logits[rows, targets]
    competitor = logits.clone()
    competitor[rows, targets] = -torch.inf
    hard = competitor.topk(min(negatives, logits.shape[1] - 1), dim=1).values
    violation = F.relu(1 + hard - positive[:, None])
    return violation.square().mean() / 2


@torch.no_grad()
def evaluate(model, sequences, rows, lookup, vocab, codebook, device, batch_size):
    model.eval()
    ids, _, _ = pack_sequences(sequences, lookup)
    predictions = np.empty(len(rows), np.int32)
    loss_sum = 0.0
    known = 0
    frobenius = []
    negative_fraction = []
    for start in range(0, len(sequences), batch_size):
        end = min(start + batch_size, len(sequences))
        selected = [(i, row) for i, row in enumerate(rows) if start <= row[0] < end]
        if not selected:
            continue
        values, weights = model(token_codes(ids[start:end], lookup, device), True)
        cues = torch.stack([values[row[0] - start, row[1] - 1] for _, row in selected])
        logits = cues @ codebook.T
        guesses = logits.argmax(dim=1).cpu().numpy()
        for (i, _), guess in zip(selected, guesses):
            predictions[i] = guess
        target_indices = [vocab.get(row[5], -1) for _, row in selected]
        valid = [i for i, target in enumerate(target_indices) if target >= 0]
        if valid:
            loss_sum += F.cross_entropy(logits[valid],
                                        torch.tensor([target_indices[i] for i in valid],
                                                     device=device), reduction="sum").item()
            known += len(valid)
        frobenius.extend(torch.linalg.vector_norm(weights, dim=(1, 2)).cpu().tolist())
        causal = model.causal
        negative_fraction.append(float((weights[:, causal] < 0).float().mean().item()))
    target = np.asarray([vocab.get(row[5], -1) for row in rows], np.int32)
    correct = (predictions == target) & (target >= 0)
    return {"correct": int(correct.sum()), "queries": len(rows),
            "cross_entropy_known_targets": loss_sum / known,
            "late_correct": int((correct & np.asarray([r[1] >= 33 for r in rows])).sum()),
            "late_queries": int(sum(r[1] >= 33 for r in rows)),
            "mean_attention_frobenius": float(np.mean(frobenius)),
            "negative_attention_fraction": float(np.mean(negative_fraction))}, predictions


def train(model, training, dev_sequences, dev_rows, lookup, target_index, vocab,
          codebook, device, epochs, batch_size, lr, objective, negatives, seed,
          attention_norm_penalty):
    ids, _, lengths = pack_sequences(training, lookup)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        model.train()
        losses = []
        order = rng.permutation(len(ids))
        for start in range(0, len(ids), batch_size):
            selected = order[start:start + batch_size]
            batch_ids = ids[selected]
            batch_lengths = lengths[selected]
            if attention_norm_penalty:
                values, weights = model(token_codes(batch_ids, lookup, device), True)
            else:
                values = model(token_codes(batch_ids, lookup, device))
            valid = ((np.arange(LENGTH)[None, :] >= MIN_POSITION - 1) &
                     (np.arange(LENGTH)[None, :] < batch_lengths[:, None] - 1))
            rows, times = np.nonzero(valid)
            targets = target_index[batch_ids[rows, times + 1]]
            assert (targets >= 0).all()
            logits = values[rows, times] @ codebook.T
            loss = objective_loss(logits, torch.as_tensor(targets, device=device, dtype=torch.long),
                                  objective, negatives)
            if attention_norm_penalty:
                excess = F.relu(torch.linalg.vector_norm(weights, dim=(1, 2)) /
                                math.sqrt(LENGTH) - 1)
                loss = loss + attention_norm_penalty * excess.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        dev, _ = evaluate(model, dev_sequences, dev_rows, lookup, vocab,
                          codebook, device, batch_size)
        record = {"epoch": epoch, "train_loss_mean_batch": float(np.mean(losses)),
                  "dev_correct": dev["correct"], "dev_queries": dev["queries"],
                  "dev_cross_entropy": dev["cross_entropy_known_targets"],
                  "dev_attention_frobenius": dev["mean_attention_frobenius"],
                  "dev_negative_attention_fraction": dev["negative_attention_fraction"],
                  "seconds": round(time.monotonic() - started, 3)}
        history.append(record)
        print(json.dumps(record), flush=True)
        score = (dev["correct"], -dev["cross_entropy_known_targets"])
        if best is None or score > best[0]:
            best = (score, epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    return best, history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-cache", type=Path, required=True)
    p.add_argument("--tokenizer-cache", type=Path, required=True)
    p.add_argument("--external-test-cache", type=Path, required=True)
    p.add_argument("--codebook-checkpoint", type=Path, required=True)
    p.add_argument("--train-stories", type=int, default=3072)
    p.add_argument("--attention", choices=("softmax", "cubic", "mixed23", "mixed234", "mixed2345", "mixed345", "mixed45", "mixed23_centered"), required=True)
    p.add_argument("--learned-scale", action="store_true")
    p.add_argument("--positional", action="store_true",
                   help="Add learned position vectors to the causal transformer block")
    p.add_argument("--objective", choices=("softmax", "energy_poly_topk2"), default="softmax")
    p.add_argument("--negatives", type=int, default=16)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=.001)
    p.add_argument("--attention-norm-penalty", type=float, default=0.0,
                   help="Optional squared excess over sqrt(length), for energy-model ablation")
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p.add_argument("--seed", type=int, default=20261109)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-output", type=Path)
    a = p.parse_args()
    if a.train_stories < 1 or a.train_stories > 3072:
        p.error("train-stories must be between 1 and 3072")
    if a.attention == "softmax" and a.learned_scale:
        p.error("learned-scale applies only to cubic attention")
    if a.attention_norm_penalty < 0:
        p.error("attention-norm-penalty must be nonnegative")
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    device = torch.device(a.device)
    sample, digest = get_sample(a.sample_cache, 3072, 128, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION,
                                               cache_dir=a.tokenizer_cache, use_fast=True,
                                               trust_remote_code=False)
    training = [tokenizer.encode(row["text"], add_special_tokens=False)[:LENGTH]
                for row in sample["train"][:a.train_stories]]
    distant, far_digest = external_test_rows(a.external_test_cache, 10000)
    queries = [tokenizer.encode(row["text"], add_special_tokens=False)[:LENGTH]
               for row in sample["validation"][24:128] + distant]
    with np.load(a.codebook_checkpoint) as saved:
        vocabulary = saved["vocabulary"]
        codes = {int(token): code for token, code in zip(vocabulary, saved["codebook"])}
    lookup = code_array(codes, training + queries)
    vocab = {int(token): i for i, token in enumerate(vocabulary)}
    target_index = np.full(len(lookup), -1, np.int32)
    for token, index in vocab.items():
        target_index[token] = index
    codebook = torch.tensor(np.stack([codes[int(token)] for token in vocabulary]),
                            dtype=torch.float32, device=device) / math.sqrt(5)
    near_selected = selected_examples(queries[:104], codes, 20261109, 20)
    far_selected = selected_examples(queries[:24] + queries[104:], codes, 20261109, 20)
    dev_rows = [row for row in near_selected if row[0] < 24]
    near_rows = [row for row in near_selected if row[0] >= 24]
    far_rows = [row for row in far_selected if row[0] >= 24]
    model = TinyAttention(a.attention, a.learned_scale, a.positional).to(device)
    best, history = train(model, training, queries[:24], dev_rows, lookup, target_index,
                          vocab, codebook, device, a.epochs, a.batch_size,
                          a.learning_rate, a.objective, a.negatives, a.seed,
                          a.attention_norm_penalty)
    model.load_state_dict(best[2])
    results, predictions = {}, {}
    for split, seq, rows in (("near", queries[:104], near_rows),
                              ("far", queries[:24] + queries[104:], far_rows)):
        results[split], indices = evaluate(model, seq, rows, lookup, vocab,
                                            codebook, device, a.batch_size)
        predictions[split] = [int(vocabulary[i]) for i in indices]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    pred_path = a.output.with_name(a.output.stem.replace("_results", "") + "_predictions.json.gz")
    with pred_path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
            zipped.write(json.dumps(predictions, separators=(",", ":")).encode())
    if a.model_output:
        torch.save({"state_dict": best[2], "vocabulary": vocabulary,
                    "codebook": np.stack([codes[int(token)] for token in vocabulary]),
                    "attention": a.attention, "learned_scale": a.learned_scale,
                    "positional": a.positional}, a.model_output)
    summary = {"dataset": "roneneldan/TinyStories", "dataset_revision": REVISION,
               "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
               "sample_sha256": digest, "external_test_sha256": far_digest,
               "codebook_checkpoint_sha256": hashlib.sha256(a.codebook_checkpoint.read_bytes()).hexdigest(),
               "training_stories": a.train_stories,
               "training_associations": sum(max(0, len(seq) - MIN_POSITION) for seq in training),
               "seed": a.seed, "attention": a.attention, "learned_scale": a.learned_scale,
               "positional": a.positional,
               "attention_scale": float(model.log_scale.exp().item()) / math.sqrt(LENGTH),
               "objective": a.objective, "hard_negatives": a.negatives if a.objective != "softmax" else None,
               "attention_norm_penalty": a.attention_norm_penalty,
               "epochs": a.epochs, "selected_epoch": best[1], "history": history,
               "parameter_bytes_float32": sum(p.numel() * p.element_size() for p in model.parameters()),
               "results": results, "predictions_file": pred_path.name,
               "model_file": a.model_output.name if a.model_output else None,
               "torch_version": torch.__version__, "device": a.device,
               "method": "One causal QK attention head with stated polynomial / sqrt(64) or causal softmax; "
                         "same residual feedforward and sparse target-code readout; independent models"}
    a.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output": str(a.output), "selected_epoch": best[1],
                      "near": results["near"]["correct"], "far": results["far"]["correct"]}), flush=True)


if __name__ == "__main__":
    main()
