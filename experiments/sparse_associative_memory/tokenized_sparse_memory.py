#!/usr/bin/env python3
"""Put a word/punctuation tokenizer in front of the 12-way sparse tensor.

Each training example is eleven consecutive tokens followed by a twelfth.
The tensor retrieves a sparse ternary vector; an exact codebook lookup turns
that vector back into a token. Only stored contexts are expected to work.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from n12_sparse_tensor import aggregate_byte_coordinates
from sparse_tensor_cells import read_scores, topk
from sparse_write_load_probe import build_edges

TOKEN_RE = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
WIDTH = 64
ACTIVE = 5
ROLES = 12


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def make_codebook(tokens: list[str], seed: int):
    rng = np.random.default_rng(seed)
    pos, sign, dense = {}, {}, {}
    for token in sorted(set(tokens)):
        while True:
            p = np.sort(rng.choice(WIDTH, ACTIVE, replace=False)).astype(np.uint8)
            s = rng.choice(np.array([-1, 1], dtype=np.int8), ACTIVE)
            code = (tuple(p.tolist()), tuple(s.tolist()))
            if code not in {(tuple(pos[t].tolist()), tuple(sign[t].tolist())) for t in pos}:
                break
        v = np.zeros(WIDTH, dtype=np.int8)
        v[p] = s
        pos[token], sign[token], dense[token] = p, s, v
    return pos, sign, dense


def build_memory(tokens, seed, matchings, cell_loss):
    if len(tokens) < ROLES:
        raise ValueError("Need at least 12 tokens")
    pos, sign, dense = make_codebook(tokens, seed)
    windows = [tuple(tokens[i:i + ROLES]) for i in range(len(tokens) - ROLES + 1)]
    p = np.array([[pos[t] for t in window] for window in windows], dtype=np.uint8)
    s = np.array([[sign[t] for t in window] for window in windows], dtype=np.int8)
    rng = np.random.default_rng(seed + 1)
    edges, values = build_edges(p, s, matchings, rng, 0)
    coordinates, counters, _ = aggregate_byte_coordinates(edges, values)
    occupied = len(coordinates)
    keep = rng.random(occupied) >= cell_loss
    coordinates, counters = coordinates[keep], counters[keep]
    return windows, pos, dense, coordinates, counters, occupied


def retrieve(cue_tokens, dense, coordinates, counters, seed=0, erase_one=False):
    if len(cue_tokens) != ROLES - 1:
        raise ValueError("Query must contain exactly 11 tokens")
    unknown = [t for t in cue_tokens if t not in dense]
    if unknown:
        return {"token": None, "reason": f"unknown token: {unknown[0]}"}
    cue = np.zeros((ROLES, WIDTH), dtype=np.int8)
    cue[:ROLES - 1] = [dense[t] for t in cue_tokens]
    rng = np.random.default_rng(seed)
    if erase_one:
        for role in range(ROLES - 1):
            active = np.flatnonzero(cue[role])
            cue[role, rng.choice(active)] = 0
    scores = read_scores(coordinates, counters, cue, ROLES - 1)
    if not np.any(scores):
        return {"token": None, "reason": "no tensor signal"}
    result = topk(scores, ACTIVE, rng)
    vector = np.zeros(WIDTH, dtype=np.int8)
    for position, trit in result.items():
        vector[position] = trit
    exact = [token for token, code in dense.items() if np.array_equal(code, vector)]
    return {"token": exact[0] if exact else None,
            "reason": "exact vector match" if exact else "retrieved vector outside vocabulary",
            "nonzero_scores": int(np.count_nonzero(scores)),
            "max_abs_score": int(np.max(np.abs(scores)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True, help="UTF-8 training text")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--matchings", type=int, default=100)
    parser.add_argument("--cell-loss", type=float, default=0.2)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--query", type=str, help="Eleven-token query from the text")
    args = parser.parse_args()
    tokens = tokenize(args.text.read_text(encoding="utf-8"))
    windows, pos, dense, coordinates, counters, occupied = build_memory(
        tokens, args.seed, args.matchings, args.cell_loss)
    context_answers = defaultdict(set)
    for window in windows:
        context_answers[window[:-1]].add(window[-1])
    rng = np.random.default_rng(args.seed + 2)
    chosen = rng.choice(len(windows), min(args.samples, len(windows)), replace=False)
    examples = []
    for i in chosen:
        window = windows[int(i)]
        cue = window[:-1]
        clean = retrieve(cue, dense, coordinates, counters, args.seed + int(i))
        noisy = retrieve(cue, dense, coordinates, counters, args.seed + int(i), erase_one=True)
        examples.append({"window": int(i), "cue": " ".join(cue), "expected": window[-1],
                         "possible_answers_in_text": sorted(context_answers[cue]),
                         "clean": clean, "one_erasure_per_cue": noisy})
    summary = {
        "method": "11 token roles predict the 12th via 12-way sparse ternary tensor",
        "tokenizer": "lowercase Unicode words, apostrophes kept, punctuation separated",
        "source": str(args.text), "seed": args.seed, "width": WIDTH, "active_trits": ACTIVE,
        "tokens": len(tokens), "vocabulary": len(pos), "stored_windows": len(windows),
        "unique_contexts": len(context_answers),
        "ambiguous_contexts": sum(len(v) > 1 for v in context_answers.values()),
        "matchings": args.matchings, "cell_loss": args.cell_loss,
        "occupied_cells_before_loss": occupied, "occupied_cells_after_loss": len(coordinates),
        "counter_payload_bytes_before_loss": occupied * (ROLES + 4),
        "sampled_windows": len(examples),
        "clean_exact_token": sum(e["clean"]["token"] == e["expected"] for e in examples),
        "erased_exact_token": sum(e["one_erasure_per_cue"]["token"] == e["expected"] for e in examples),
        "examples": examples,
    }
    if args.query:
        query = tokenize(args.query)
        summary["user_query"] = {"tokens": query,
                                 "result": retrieve(query, dense, coordinates, counters, args.seed)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "examples"}, indent=2))


if __name__ == "__main__":
    main()
