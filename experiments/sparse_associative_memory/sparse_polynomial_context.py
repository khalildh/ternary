#!/usr/bin/env python3
"""Test signed cubic context weights directly on five-active-trit codes.

No dense query/key projection or exact context lookup is used. A sparse
signed associative matrix learns context-code -> next-token-code updates.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from all_span_sparse_tensor import learn_codes
from huggingface_token_memory import build_memory_inputs

WIDTH = 256
ACTIVE = 5
MODES = ("integer_softmax", "signed_baseline_cubic", "sparse_cubic",
         "separate_sparse_qk", "uniform")
ISOFTMAX = None


def context_state(prefix, codes, mode):
    n = len(prefix)
    state = np.zeros(WIDTH, dtype=np.float64)
    last = codes[prefix[-1]]
    if mode in ("sparse_cubic", "integer_softmax", "signed_baseline_cubic"):
        query = last
    elif mode == "separate_sparse_qk":
        query = np.roll(last, 11)
    elif mode == "uniform":
        query = None
    else:
        raise ValueError(mode)
    ordered = list(reversed(prefix))
    dots = []
    if mode != "uniform":
        for token in ordered:
            key = codes[token] if mode != "separate_sparse_qk" else np.roll(codes[token], 29)
            dots.append(int(query.astype(np.int16) @ key.astype(np.int16)))
    if mode == "integer_softmax":
        # Use the repository's exact Q16 -> Q15 integer softmax. Multiplying
        # by sqrt(N) makes equal scores match the uniform 1/sqrt(N) control.
        q16 = np.rint(np.array(dots, dtype=np.float64) * (1 << 16) / ACTIVE).astype(np.int64)
        weights = (ISOFTMAX(q16).astype(np.float64) / (1 << 15) * np.sqrt(n)).tolist()
    elif mode == "signed_baseline_cubic":
        # Keep an unconditional route for every token. Exclude the trivial
        # self-match from the cubic residual. A single signed overlap changes
        # the weight: dot=-1 gives -1, dot=+1 gives +3 before 1/sqrt(N).
        # Clip larger overlaps so the signed branch remains bounded.
        weights = [(1 + (0 if distance == 0 else np.clip(2 * dot ** 3, -4, 4))) / np.sqrt(n)
                   for distance, dot in enumerate(dots)]
    elif mode == "uniform":
        weights = [1.0 / np.sqrt(n)] * n
    else:
        weights = [(dot / ACTIVE) ** 3 / np.sqrt(n) for dot in dots]
    for distance, token in enumerate(ordered):
        weight = weights[distance]
        state += weight * np.roll(codes[token], 17 * distance)
    return state, weights  # weights go newest to oldest


def train_memory(sequences, codes, mode):
    rows = defaultdict(lambda: defaultdict(float))
    updates = 0
    for sequence in sequences:
        for target_position in range(1, len(sequence)):
            state, _weights = context_state(sequence[:target_position], codes, mode)
            target = codes[sequence[target_position]]
            for input_position in np.flatnonzero(state):
                for output_position in np.flatnonzero(target):
                    rows[int(input_position)][int(output_position)] += (
                        float(state[input_position]) * float(target[output_position]))
            updates += 1
    return rows, updates


def rank_next(prefix, codes, rows, mode):
    state, weights = context_state(prefix, codes, mode)
    signal = np.zeros(WIDTH, dtype=np.float64)
    for input_position in np.flatnonzero(state):
        for output_position, value in rows.get(int(input_position), {}).items():
            signal[output_position] += state[input_position] * value
    candidates = sorted(codes)
    codebook = np.stack([codes[token] for token in candidates])
    scores = codebook.astype(np.float64) @ signal
    order = np.argsort(-scores, kind="stable")
    return [candidates[int(i)] for i in order], scores, weights


def main():
    global WIDTH, ISOFTMAX
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--revision", default="607a30d783dfa663caf39e06633721c8d4cfcd7e")
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261109, 20261110, 20261111])
    parser.add_argument("--width", type=int, choices=[64, 128, 256], default=64)
    parser.add_argument("--ternary-root", type=Path,
                        default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    WIDTH = args.width
    sys.path.insert(0, str(args.ternary_root))
    from tern.intref import isoftmax
    ISOFTMAX = isoftmax
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                                cache_dir=args.cache_dir, use_fast=True,
                                                trust_remote_code=False)
    lines = [line for line in args.corpus.read_text().splitlines() if line]
    tokenized = [tokenizer.encode(line, add_special_tokens=False) for line in lines]
    test_rows = [(index, line, sequence)
                 for index, (line, sequence) in enumerate(zip(lines, tokenized))
                 if " fox " in line or " wolf " in line]
    if len(test_rows) != 8 or any(len(sequence) != 4 for _, _, sequence in test_rows):
        raise AssertionError("Expected eight four-token fox/wolf sentences")
    results = []
    for seed in args.seeds:
        for mode in MODES:
            cases = []
            for heldout_index, heldout_line, heldout_sequence in test_rows:
                train_sequences = [sequence for index, sequence in enumerate(tokenized)
                                   if index != heldout_index]
                profiles, _triples = build_memory_inputs(train_sequences)
                codes = learn_codes(profiles, seed, WIDTH)
                if any(token not in codes for token in heldout_sequence):
                    raise AssertionError("Held-out sequence contains unseen token")
                rows, updates = train_memory(train_sequences, codes, mode)
                prefix, target = heldout_sequence[:3], heldout_sequence[3]
                ranked, _scores, weights = rank_next(prefix, codes, rows, mode)
                target_rank = ranked.index(target) + 1
                prior_nonzero = sum(weight != 0 for weight in weights[1:])
                cases.append({"heldout_sentence": heldout_line,
                              "context": tokenizer.decode(prefix),
                              "target": tokenizer.decode([target]),
                              "target_rank": target_rank,
                              "top_five": [tokenizer.decode([token]) for token in ranked[:5]],
                              "attention_weights_newest_first": [round(weight, 6)
                                                                  for weight in weights],
                              "earlier_tokens_with_nonzero_weight": prior_nonzero,
                              "earlier_tokens": len(weights) - 1,
                              "negative_weights": sum(weight < 0 for weight in weights),
                              "nonzero_memory_cells": sum(len(row) for row in rows.values()),
                              "training_updates": updates})
            results.append({"seed": seed, "mode": mode, "cases": cases,
                            "heldout_verb_top_one": sum(case["target_rank"] == 1
                                                        for case in cases),
                            "heldout_verb_top_three": sum(case["target_rank"] <= 3
                                                          for case in cases),
                            "earlier_nonzero_fraction": round(
                                sum(case["earlier_tokens_with_nonzero_weight"] for case in cases)
                                / sum(case["earlier_tokens"] for case in cases), 4),
                            "negative_weight_count": sum(case["negative_weights"]
                                                         for case in cases),
                            "median_memory_cells": int(np.median(
                                [case["nonzero_memory_cells"] for case in cases]))})
    output = {"tokenizer": args.model, "tokenizer_revision": args.revision,
              "corpus_sentences": len(lines), "heldout_folds": len(test_rows),
              "width": WIDTH, "active_trits": ACTIVE,
              "formula": "s_i=(q dot k_i)/5. Sparse cubic: a_i=s_i^3/sqrt(N). "
                         "Integer softmax: a_i=sqrt(N)*isoftmax(Q16(s_i))/32768. "
                         "Signed baseline: a_i=(1+clip(2*dot_i^3,-4,4))/sqrt(N) "
                         "for earlier tokens, "
                         "a_last=1/sqrt(N). "
                         "h=sum_i a_i roll(code(token_i),17*distance_from_end); "
                         "s_y=code(y) dot W^T h; W receives signed Hebbian updates",
              "modes": {"integer_softmax": "repository isoftmax on raw sparse Q/K dot scores",
                        "signed_baseline_cubic": "nonzero uniform path plus signed cubic residual",
                        "sparse_cubic": "q=code(last), k_i=code(token_i)",
                        "separate_sparse_qk": "q=roll(code(last),11), k_i=roll(code(token_i),29)",
                        "uniform": "all a_i=1/sqrt(N), no q/k dot product"},
              "evaluation": "Leave one of eight fox/wolf sentences out; train codes and "
                            "memory on the other 17; predict its verb from first three tokens. "
                            "The tokenizer alone was pretrained externally.",
              "results": results,
              "limitations": "Tiny patterned corpus; raw and permuted sparse Q/K are fixed, "
                             "not learned as in polynomial attention. Sparse signed Hebbian memory "
                             "has no prediction-error correction or calibrated probabilities. "
                             "The unweighted context sum is a control, not a transformer."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2,
                                      default=lambda value: value.item()
                                      if isinstance(value, np.generic) else str(value)) + "\n")
    print(json.dumps([{key: value for key, value in row.items() if key != "cases"}
                      for row in results], indent=2,
                     default=lambda value: value.item()
                     if isinstance(value, np.generic) else str(value)))


if __name__ == "__main__":
    main()
