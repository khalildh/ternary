#!/usr/bin/env python3
"""Incremental signed context memory with fixed per-token work.

The full-history baseline is an integer rolling vector. A clipped cubic
residual reads only a fixed number of recent sparse Q/K token codes. A sparse
signed associative matrix maps the resulting context to next-token codes.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from all_span_sparse_tensor import learn_codes
from huggingface_token_memory import build_memory_inputs

ACTIVE = 5
ROTATION = 17


def cubic_residual(dot):
    return int(np.clip(2 * dot ** 3, -4, 4))


class RollingContext:
    def __init__(self, codes, recent_window):
        self.codes = codes
        self.recent_window = recent_window
        self.width = len(next(iter(codes.values())))
        self.base = np.zeros(self.width, dtype=np.int64)
        self.recent = deque(maxlen=recent_window + 1)  # newest first
        self.length = 0

    def push(self, token):
        self.base = np.roll(self.base, ROTATION) + self.codes[token]
        self.recent.appendleft(token)
        self.length += 1

    def vector(self):
        if self.length == 0:
            raise ValueError("Context is empty")
        signal = self.base.astype(np.float64)
        query = self.codes[self.recent[0]].astype(np.int16)
        for distance, token in enumerate(list(self.recent)[1:], 1):
            dot = int(query @ self.codes[token].astype(np.int16))
            signal += cubic_residual(dot) * np.roll(self.codes[token], ROTATION * distance)
        return signal / math.sqrt(self.length)


def slow_vector(prefix, codes, recent_window):
    """Reference implementation that rescans the whole prefix."""
    n = len(prefix)
    signal = np.zeros(len(next(iter(codes.values()))), dtype=np.float64)
    for distance, token in enumerate(reversed(prefix)):
        signal += np.roll(codes[token], ROTATION * distance)
    query = codes[prefix[-1]].astype(np.int16)
    for distance in range(1, min(recent_window, n - 1) + 1):
        token = prefix[-1 - distance]
        dot = int(query @ codes[token].astype(np.int16))
        signal += cubic_residual(dot) * np.roll(codes[token], ROTATION * distance)
    return signal / math.sqrt(n)


def train_memory(sequences, codes, recent_window):
    rows = defaultdict(lambda: defaultdict(float))
    for sequence in sequences:
        state = RollingContext(codes, recent_window)
        for position in range(1, len(sequence)):
            state.push(sequence[position - 1])
            context = state.vector()
            target = codes[sequence[position]]
            for input_position in np.flatnonzero(context):
                for output_position in np.flatnonzero(target):
                    rows[int(input_position)][int(output_position)] += (
                        float(context[input_position]) * float(target[output_position]))
    return rows


def predict(context, rows, candidates, candidate_codes):
    signal = np.zeros(context.shape[0], dtype=np.float64)
    for input_position in np.flatnonzero(context):
        for output_position, value in rows.get(int(input_position), {}).items():
            signal[output_position] += context[input_position] * value
    scores = candidate_codes.astype(np.float64) @ signal
    order = np.argsort(-scores, kind="stable")
    return candidates[int(order[0])], [candidates[int(i)] for i in order[:5]]


def cross_validate(tokenized, lines, seeds, width, recent_window, tokenizer):
    heldout = [(index, line, sequence)
               for index, (line, sequence) in enumerate(zip(lines, tokenized))
               if " fox " in line or " wolf " in line]
    if len(heldout) != 8 or any(len(sequence) != 4 for _, _, sequence in heldout):
        raise AssertionError("Expected eight four-token fox/wolf sentences")
    runs = []
    for seed in seeds:
        cases = []
        for heldout_index, line, sequence in heldout:
            training = [item for index, item in enumerate(tokenized) if index != heldout_index]
            profiles, _triples = build_memory_inputs(training)
            codes = learn_codes(profiles, seed, width)
            rows = train_memory(training, codes, recent_window)
            candidates = sorted(codes)
            candidate_codes = np.stack([codes[token] for token in candidates])
            state = RollingContext(codes, recent_window)
            for token in sequence[:3]:
                state.push(token)
            context = state.vector()
            reference = slow_vector(sequence[:3], codes, recent_window)
            if not np.allclose(context, reference, atol=1e-12):
                raise AssertionError("Incremental and full-scan contexts disagree")
            _best, top_five = predict(context, rows, candidates, candidate_codes)
            signal = np.zeros(width, dtype=np.float64)
            for input_position in np.flatnonzero(context):
                for output_position, value in rows.get(int(input_position), {}).items():
                    signal[output_position] += context[input_position] * value
            all_scores = candidate_codes.astype(np.float64) @ signal
            order = np.argsort(-all_scores, kind="stable")
            rank = [candidates[int(i)] for i in order].index(sequence[3]) + 1
            cases.append({"heldout_sentence": line,
                          "context": tokenizer.decode(sequence[:3]),
                          "target": tokenizer.decode([sequence[3]]),
                          "target_rank": rank,
                          "top_five": [tokenizer.decode([token]) for token in top_five]})
        runs.append({"seed": seed, "top_one": sum(case["target_rank"] == 1 for case in cases),
                     "top_three": sum(case["target_rank"] <= 3 for case in cases),
                     "cases": cases})
    return runs


def benchmark(tokenized, seed, width, recent_window, lengths, steps, repetitions):
    profiles, _triples = build_memory_inputs(tokenized)
    codes = learn_codes(profiles, seed, width)
    rows = train_memory(tokenized, codes, recent_window)
    candidates = sorted(codes)
    candidate_codes = np.stack([codes[token] for token in candidates])
    stream = [candidates[(index * 7) % len(candidates)] for index in range(max(lengths))]
    output = []
    for length in lengths:
        warm = stream[:length]
        state = RollingContext(codes, recent_window)
        for token in warm:
            state.push(token)
        reference = slow_vector(warm, codes, recent_window)
        maximum_error = float(np.max(np.abs(state.vector() - reference)))
        if maximum_error > 1e-10:
            raise AssertionError(f"Rolling state mismatch at length {length}: {maximum_error}")
        rolling_times = []
        for _ in range(repetitions):
            trial = RollingContext(codes, recent_window)
            for token in warm:
                trial.push(token)
            start = time.perf_counter()
            for _step in range(steps):
                next_token, _ranked = predict(trial.vector(), rows, candidates, candidate_codes)
                trial.push(next_token)
            rolling_times.append((time.perf_counter() - start) / steps)
        scan_times = []
        for _ in range(repetitions):
            start = time.perf_counter()
            predict(slow_vector(warm, codes, recent_window), rows, candidates, candidate_codes)
            scan_times.append(time.perf_counter() - start)
        output.append({"initial_context_tokens": length,
                       "rolling_prediction_ms": round(1000 * float(np.median(rolling_times)), 5),
                       "full_scan_prediction_ms": round(1000 * float(np.median(scan_times)), 5),
                       "incremental_vs_scan_max_abs_error": maximum_error,
                       "rolling_state_bytes": state.base.nbytes,
                       "nonzero_rolling_state_positions": int(np.count_nonzero(state.base)),
                       "context_vector_l2": round(float(np.linalg.norm(state.vector())), 4)})
    return {"seed": seed, "steps_per_rolling_timing": steps,
            "repetitions": repetitions, "sparse_memory_cells": sum(len(row) for row in rows.values()),
            "estimated_packed_memory_bytes": 12 * sum(len(row) for row in rows.values()),
            "token_codebook_bytes": sum(code.nbytes for code in codes.values()),
            "position_rotation_period": width // math.gcd(width, ROTATION),
            "by_context_length": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--revision", default="607a30d783dfa663caf39e06633721c8d4cfcd7e")
    parser.add_argument("--width", type=int, choices=[64, 128, 256], default=64)
    parser.add_argument("--recent-window", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261109, 20261110, 20261111])
    parser.add_argument("--lengths", type=int, nargs="+", default=[16, 64, 256, 1024, 4096])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.recent_window < 0 or args.steps < 1 or args.repetitions < 1:
        parser.error("recent-window must be nonnegative; steps/repetitions must be positive")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                                cache_dir=args.cache_dir, use_fast=True,
                                                trust_remote_code=False)
    lines = [line for line in args.corpus.read_text().splitlines() if line]
    tokenized = [tokenizer.encode(line, add_special_tokens=False) for line in lines]
    validation = cross_validate(tokenized, lines, args.seeds, args.width,
                                args.recent_window, tokenizer)
    timing = benchmark(tokenized, args.seeds[0], args.width, args.recent_window,
                       args.lengths, args.steps, args.repetitions)
    output = {"method": "one fixed-width rolling positional sum plus a fixed-window signed "
                        "clipped-cubic residual and sparse signed Hebbian next-token memory",
              "tokenizer": args.model, "tokenizer_revision": args.revision,
              "width": args.width, "active_trits_per_token": ACTIVE,
              "recent_window": args.recent_window, "rotation": ROTATION,
              "recurrence": "base_t=roll(base_(t-1),17)+code(token_t); "
                            "context=(base_t+recent_signed_residual)/sqrt(t)",
              "validation": validation, "timing": timing,
              "limitations": "Only the baseline history is maintained exactly in fixed width. "
                             "The signed cubic adjustment reads a fixed recent window. "
                             "Position rotations repeat after the reported period, and the "
                             "fixed-size state loses distinctions in long contexts. "
                             "Timing is local Python/NumPy and not a hardware-optimized benchmark. "
                             "The corpus is tiny and patterned; long-context prediction quality "
                             "was not established."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"validation": [{key: value for key, value in run.items()
                                      if key != "cases"} for run in validation],
                      "timing": timing["by_context_length"]}, indent=2))


if __name__ == "__main__":
    main()
