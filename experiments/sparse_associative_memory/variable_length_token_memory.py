#!/usr/bin/env python3
"""One sparse ternary associative memory for text spans of several arities.

Each span has n tokens. Cells are tagged by arity, so a single store can
contain 3-, 5-, 8-, and 12-role associations without padding. Any one token
can be queried from the other n-1. An exact association index enumerates all
stored answers when a cue is ambiguous.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from n12_sparse_tensor import aggregate_byte_coordinates
from sparse_tensor_cells import read_scores, topk
from sparse_write_load_probe import build_edges
from tokenized_sparse_memory import ACTIVE, WIDTH, make_codebook, tokenize


class VariableLengthMemory:
    def __init__(self, tokens, cue_lengths, seed, matchings, cell_loss):
        self.tokens = tokens
        self.seed = seed
        self.cue_lengths = cue_lengths
        self.matchings = matchings
        self.cell_loss = cell_loss
        self.pos, self.sign, self.codes = make_codebook(tokens, seed)
        self.cells = {}  # one logical store, partitioned by arity for efficient scans
        self.answers = defaultdict(Counter)
        self.counts = {}
        for m in cue_lengths:
            arity = m + 1
            windows = [tuple(tokens[i:i + arity]) for i in range(len(tokens) - arity + 1)]
            for window in windows:
                for target_role in range(arity):
                    cue = window[:target_role] + window[target_role + 1:]
                    self.answers[(arity, target_role, cue)][window[target_role]] += 1
            p = np.array([[self.pos[t] for t in window] for window in windows], dtype=np.uint8)
            s = np.array([[self.sign[t] for t in window] for window in windows], dtype=np.int8)
            rng = np.random.default_rng(seed + 1000 * arity)
            edges, values = build_edges(p, s, matchings, rng, 0)
            coords, counters, _ = aggregate_byte_coordinates(edges, values)
            occupied = len(coords)
            keep = rng.random(occupied) >= cell_loss
            self.cells[arity] = (coords[keep], counters[keep])
            self.counts[arity] = {"associations": len(windows),
                                  "occupied_before_loss": occupied,
                                  "occupied_after_loss": int(keep.sum()),
                                  "counter_payload_bytes_before_loss": occupied * (arity + 4)}

    def query(self, cue_tokens, target_role=None, seed=0, erase_one=False):
        cue = tuple(cue_tokens)
        arity = len(cue) + 1
        if arity not in self.cells:
            raise ValueError(f"Supported cue lengths: {self.cue_lengths}")
        if target_role is None:
            target_role = arity - 1
        if not 0 <= target_role < arity:
            raise ValueError("target_role is outside this association")
        stored = self.answers.get((arity, target_role, cue), Counter())
        all_answers = [{"token": token, "stored_count": count}
                       for token, count in sorted(stored.items())]
        unknown = [t for t in cue if t not in self.codes]
        if unknown:
            return {"all_stored_answers": all_answers, "tensor_token": None,
                    "tensor_reason": f"unknown token: {unknown[0]}"}
        cue_vectors = np.zeros((arity, WIDTH), dtype=np.int8)
        cue_roles = [r for r in range(arity) if r != target_role]
        cue_vectors[cue_roles] = [self.codes[t] for t in cue]
        rng = np.random.default_rng(seed)
        if erase_one:
            for role in cue_roles:
                active = np.flatnonzero(cue_vectors[role])
                cue_vectors[role, rng.choice(active)] = 0
        coords, counters = self.cells[arity]
        scores = read_scores(coords, counters, cue_vectors, target_role)
        if not np.any(scores):
            return {"all_stored_answers": all_answers, "tensor_token": None,
                    "tensor_reason": "no tensor signal"}
        result = topk(scores, ACTIVE, rng)
        vector = np.zeros(WIDTH, dtype=np.int8)
        for position, trit in result.items():
            vector[position] = trit
        exact = [token for token, code in self.codes.items() if np.array_equal(code, vector)]
        return {"all_stored_answers": all_answers,
                "tensor_token": exact[0] if exact else None,
                "tensor_reason": "exact vector match" if exact else "retrieved vector outside vocabulary",
                "nonzero_scores": int(np.count_nonzero(scores))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--cue-lengths", type=int, nargs="+", default=[2, 4, 7, 11])
    parser.add_argument("--matchings", type=int, default=100)
    parser.add_argument("--cell-loss", type=float, default=0.2)
    parser.add_argument("--samples-per-length", type=int, default=24)
    args = parser.parse_args()
    if len(set(args.cue_lengths)) != len(args.cue_lengths) or min(args.cue_lengths) < 1:
        parser.error("Cue lengths must be distinct positive integers")
    tokens = tokenize(args.text.read_text(encoding="utf-8"))
    if max(args.cue_lengths) >= len(tokens):
        parser.error("Text must be longer than every cue length")
    memory = VariableLengthMemory(tokens, args.cue_lengths, args.seed,
                                  args.matchings, args.cell_loss)
    rng = np.random.default_rng(args.seed + 2)
    by_length = {}
    examples = []
    for m in args.cue_lengths:
        windows = [tuple(tokens[i:i + m + 1]) for i in range(len(tokens) - m)]
        chosen = rng.choice(len(windows), min(args.samples_per_length, len(windows)), replace=False)
        samples = []
        tested_roles = sorted(set([0, m // 2, m]))
        for j, i in enumerate(chosen):
            target_role = tested_roles[j % len(tested_roles)]
            window = windows[int(i)]
            cue = window[:target_role] + window[target_role + 1:]
            expected = window[target_role]
            clean = memory.query(cue, target_role, args.seed + int(i))
            noisy = memory.query(cue, target_role, args.seed + int(i), erase_one=True)
            samples.append({"target_role": target_role, "cue": " ".join(cue), "expected": expected,
                            "all_stored_answers": clean["all_stored_answers"],
                            "tensor_clean": clean["tensor_token"],
                            "tensor_erased": noisy["tensor_token"]})
        by_length[str(m)] = {
            **memory.counts[m + 1], "sampled_queries": len(samples),
            "target_roles_tested": tested_roles,
            "ambiguous_cues_all_target_roles": sum(len(v) > 1 for (arity, _, _), v in memory.answers.items()
                                                   if arity == m + 1),
            "return_all_contains_expected": sum(any(a["token"] == e["expected"]
                                                     for a in e["all_stored_answers"]) for e in samples),
            "tensor_clean_in_answers": sum(e["tensor_clean"] in
                                           [a["token"] for a in e["all_stored_answers"]] for e in samples),
            "tensor_erased_in_answers": sum(e["tensor_erased"] in
                                            [a["token"] for a in e["all_stored_answers"]] for e in samples),
            "tensor_clean_exact_sample": sum(e["tensor_clean"] == e["expected"] for e in samples),
        }
        examples.extend({"cue_length": m, **e} for e in samples[:3])
    ambiguous_examples = []
    for (arity, target_role, cue), answers in memory.answers.items():
        if len(answers) > 1 and len(ambiguous_examples) < 8 and target_role == arity - 1:
            result = memory.query(cue, target_role, args.seed)
            ambiguous_examples.append({"cue_length": arity - 1, "target_role": target_role,
                                       "cue": " ".join(cue),
                                       "all_stored_answers": result["all_stored_answers"],
                                       "tensor_single": result["tensor_token"]})
    output = {"method": "one variable-arity sparse tensor store; each cell tagged by arity",
              "text": str(args.text), "seed": args.seed, "tokens": len(tokens),
              "vocabulary": len(memory.codes), "width": WIDTH, "active_trits": ACTIVE,
              "cue_lengths": args.cue_lengths, "matchings": args.matchings,
              "cell_loss": args.cell_loss, "by_cue_length": by_length,
              "sample_examples": examples, "ambiguous_examples": ambiguous_examples,
              "caveat": "Return-all enumerates exact stored contexts using an association index; "
                        "the tensor independently produces one candidate. This is stored recall, not unseen-text prediction."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"by_cue_length": by_length,
                      "ambiguous_examples": ambiguous_examples[:4]}, indent=2))


if __name__ == "__main__":
    main()
