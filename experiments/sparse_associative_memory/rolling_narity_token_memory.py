#!/usr/bin/env python3
"""Integrate a rolling context cue into variable-arity sparse tensor memory.

For each observed next token, write (rolling_state_code, recent_token_roles,
next_token) into a sparse tensor partition. Complete literal sentence windows
are excluded. Query work is bounded by state width and maximum local arity.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from all_span_sparse_tensor import learn_codes
from huggingface_token_memory import build_memory_inputs
from n12_sparse_tensor import aggregate_byte_coordinates
from rolling_signed_context_memory import RollingContext
from sparse_tensor_cells import read_scores
from sparse_write_load_probe import build_edges


def sparse_state_code(vector, active=5):
    positions = np.argsort(-np.abs(vector), kind="stable")[:active]
    code = np.zeros(vector.shape[0], dtype=np.int8)
    code[positions] = np.where(vector[positions] >= 0, 1, -1)
    return code


def constant_state_code(width):
    code = np.zeros(width, dtype=np.int8)
    code[:5] = 1
    return code


def build_tensor(sequences, codes, max_local, recent_window, matchings, seed,
                 context_mode="rolling"):
    if context_mode not in ("rolling", "constant"):
        raise ValueError(f"Unknown context mode: {context_mode}")
    vectors_by_arity = defaultdict(list)
    skipped_complete_windows = 0
    fixed_code = constant_state_code(len(next(iter(codes.values()))))
    for sequence in sequences:
        state = RollingContext(codes, recent_window)
        for target_position in range(1, len(sequence)):
            state.push(sequence[target_position - 1])
            state_code = (sparse_state_code(state.vector()) if context_mode == "rolling"
                          else fixed_code)
            target_code = codes[sequence[target_position]]
            for local in range(1, min(max_local, target_position) + 1):
                if target_position - local == 0 and target_position == len(sequence) - 1:
                    skipped_complete_windows += 1
                    continue
                cues = [codes[token] for token in sequence[target_position - local:target_position]]
                vectors_by_arity[local + 2].append([state_code] + cues + [target_code])
    cells = {}
    for arity, vectors in vectors_by_arity.items():
        dense = np.stack(vectors)
        positions = np.stack([np.flatnonzero(vector) for record in dense for vector in record])
        positions = positions.reshape(len(dense), arity, 5).astype(np.uint8)
        signs = np.take_along_axis(dense, positions, axis=2).astype(np.int8)
        rng = np.random.default_rng(seed + 1000 * arity)
        edges, values = build_edges(positions, signs, matchings, rng, 0)
        coordinates, counters, _flags = aggregate_byte_coordinates(edges, values)
        cells[arity] = (coordinates, counters, len(vectors))
    return cells, skipped_complete_windows


def tensor_rank(state, recent_tokens, cells, codes, candidates, candidate_codes, local,
                context_mode="rolling"):
    arity = local + 2
    if arity not in cells or len(recent_tokens) < local:
        return None
    coordinates, counters, _associations = cells[arity]
    cue = np.zeros((arity, candidate_codes.shape[1]), dtype=np.int8)
    cue[0] = (sparse_state_code(state.vector()) if context_mode == "rolling"
              else constant_state_code(candidate_codes.shape[1]))
    cue[1:-1] = [codes[token] for token in recent_tokens[-local:]]
    scores = read_scores(coordinates, counters, cue, arity - 1)
    similarity = candidate_codes.astype(np.int64) @ scores
    order = np.argsort(-similarity, kind="stable")
    return [candidates[int(i)] for i in order], similarity


def evaluate(tokenized, lines, seeds, width, max_local, recent_window, matchings, tokenizer):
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
            cells, skipped = build_tensor(training, codes, max_local, recent_window,
                                          matchings, seed)
            state = RollingContext(codes, recent_window)
            for token in sequence[:3]:
                state.push(token)
            candidates = sorted(codes)
            candidate_codes = np.stack([codes[token] for token in candidates])
            by_local = {}
            for local in range(1, min(max_local, 3) + 1):
                ranked_result = tensor_rank(state, sequence[:3], cells, codes,
                                            candidates, candidate_codes, local)
                if ranked_result is None:
                    continue
                ranked, scores = ranked_result
                target_rank = ranked.index(sequence[3]) + 1
                by_local[str(local)] = {"arity": local + 2,
                                        "target_rank": target_rank,
                                        "top_five": [tokenizer.decode([token]) for token in ranked[:5]],
                                        "top_score": int(np.max(scores))}
            cases.append({"heldout_sentence": line,
                          "context": tokenizer.decode(sequence[:3]),
                          "target": tokenizer.decode([sequence[3]]),
                          "by_local_cues": by_local,
                          "excluded_full_sentence_windows": skipped})
        summary = {}
        for local in range(1, max_local + 1):
            rows = [case["by_local_cues"][str(local)] for case in cases
                    if str(local) in case["by_local_cues"]]
            if rows:
                summary[str(local)] = {"queries": len(rows),
                                       "top_one": sum(row["target_rank"] == 1 for row in rows),
                                       "top_three": sum(row["target_rank"] <= 3 for row in rows)}
        runs.append({"seed": seed, "summary": summary, "cases": cases})
    return runs


def benchmark(tokenized, seed, width, max_local, recent_window, matchings,
              lengths, steps, repetitions):
    profiles, _triples = build_memory_inputs(tokenized)
    codes = learn_codes(profiles, seed, width)
    cells, skipped = build_tensor(tokenized, codes, max_local, recent_window,
                                  matchings, seed)
    candidates = sorted(codes)
    candidate_codes = np.stack([codes[token] for token in candidates])
    local = min(max_local, 2)  # the 4-way partition has fox/wolf training examples
    stream = [candidates[(i * 7) % len(candidates)] for i in range(max(lengths))]
    timing = []
    for length in lengths:
        warm = stream[:length]
        samples = []
        for _ in range(repetitions):
            state = RollingContext(codes, recent_window)
            for token in warm:
                state.push(token)
            recent = list(warm[-local:])
            start = time.perf_counter()
            for _step in range(steps):
                ranked_result = tensor_rank(state, recent, cells, codes,
                                            candidates, candidate_codes, local)
                if ranked_result is None:
                    raise AssertionError("Missing tensor partition")
                chosen = ranked_result[0][0]
                state.push(chosen)
                recent = (recent + [chosen])[-local:]
            samples.append((time.perf_counter() - start) / steps)
        timing.append({"initial_context_tokens": length,
                       "median_predict_and_append_ms": round(1000 * float(np.median(samples)), 5)})
    arities = {str(arity): {"associations": count,
                            "occupied_cells": len(coordinates),
                            "packed_tensor_bytes": coordinates.nbytes + counters.nbytes}
               for arity, (coordinates, counters, count) in cells.items()}
    return {"seed": seed, "benchmarked_local_cues": local,
            "steps_per_repetition": steps, "repetitions": repetitions,
            "excluded_full_sentence_windows": skipped,
            "by_arity": arities,
            "codebook_bytes": sum(code.nbytes for code in codes.values()),
            "timing": timing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--revision", default="607a30d783dfa663caf39e06633721c8d4cfcd7e")
    parser.add_argument("--width", type=int, choices=[64, 128, 256], default=64)
    parser.add_argument("--max-local", type=int, default=3)
    parser.add_argument("--recent-window", type=int, default=2)
    parser.add_argument("--matchings", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261109, 20261110, 20261111])
    parser.add_argument("--lengths", type=int, nargs="+", default=[16, 64, 256, 1024, 4096])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                                cache_dir=args.cache_dir, use_fast=True,
                                                trust_remote_code=False)
    lines = [line for line in args.corpus.read_text().splitlines() if line]
    tokenized = [tokenizer.encode(line, add_special_tokens=False) for line in lines]
    validation = evaluate(tokenized, lines, args.seeds, args.width, args.max_local,
                          args.recent_window, args.matchings, tokenizer)
    timing = benchmark(tokenized, args.seeds[0], args.width, args.max_local,
                       args.recent_window, args.matchings, args.lengths,
                       args.steps, args.repetitions)
    output = {"design": "rolling full-history code as role 0; 1..max_local recent token roles; "
                        "next token as final role in arity-partitioned sparse tensor",
              "tokenizer": args.model, "tokenizer_revision": args.revision,
              "width": args.width, "active_trits": 5,
              "max_local": args.max_local, "recent_window": args.recent_window,
              "matchings": args.matchings,
              "validation": validation, "timing": timing,
              "limitations": "The rolling code is compressed to five trits before tensor writing and "
                             "reading. Only local cue counts up to max_local are stored. "
                             "Full literal sentence windows are excluded, but the rolling "
                             "state can still encode information from a whole prefix. "
                             "The 4k timing uses synthetic repeated token IDs; long-context "
                             "prediction quality was not tested. The output is a next-token "
                             "ranking, not a calibrated probability or full sentence generator."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"validation": [{"seed": run["seed"], "summary": run["summary"]}
                                     for run in validation],
                      "timing": timing}, indent=2))


if __name__ == "__main__":
    main()
