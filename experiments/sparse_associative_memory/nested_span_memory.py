#!/usr/bin/env python3
"""All-length nested spans with reverse containment and sparse tensor composition."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from letter_concept_memory import letters
from n12_sparse_tensor import aggregate_byte_coordinates
from sparse_tensor_cells import read_scores
from sparse_write_load_probe import build_edges
from span5_memory import display

ACTIVE = 5


def make_graph(sentences, max_child_span):
    """Store every observed contiguous character span, of any length."""
    content = set()
    full = set()
    for sentence in sentences:
        string = display(sentence)
        full.add(string)
        for start in range(len(string)):
            for end in range(start + 1, len(string) + 1):
                content.add(string[start:end])
    nodes = sorted(content, key=lambda value: (len(value), value))
    ids = {value: i for i, value in enumerate(nodes)}
    edges = set()
    for parent in nodes:
        if len(parent) > 1:
            length = len(parent)
            splits = {1, length - 1}
            for child_length in range(2, min(max_child_span, length - 1) + 1):
                splits.add(child_length)
                splits.add(length - child_length)
            for split in splits:
                edges.add((ids[parent[:split]], ids[parent[split:]], ids[parent]))
    composition = np.array(sorted(edges, key=lambda row: (row[2], row[0], row[1])), dtype=np.uint16)
    chars = np.array([value if len(value) == 1 else "" for value in nodes], dtype="U1")
    complete = np.array([value in full for value in nodes], dtype=np.bool_)
    return nodes, composition, chars, complete


def decode_graph(composition, chars, complete):
    """Reconstruct span strings from child links in a saved graph."""
    names = list(map(str, chars))
    parents = defaultdict(set)
    for left, right, parent in composition:
        left, right, parent = int(left), int(right), int(parent)
        reconstructed = names[left] + names[right]
        if not names[parent]:
            names[parent] = reconstructed
        elif names[parent] != reconstructed:
            raise ValueError("Inconsistent span composition")
        parents[left].add(parent)
        parents[right].add(parent)
    if any(not name for name in names):
        raise ValueError("An unconnected span could not be decoded")
    return names, parents, {i for i, flag in enumerate(complete) if flag}


def contained_complete_spans(query, names, parents, complete):
    ids = {name: i for i, name in enumerate(names)}
    if query not in ids:
        return {"query": query, "sentences": [], "visited_span_nodes": 0}
    pending = deque([ids[query]])
    seen = {ids[query]}
    while pending:
        child = pending.popleft()
        for parent in parents.get(child, ()):
            if parent not in seen:
                seen.add(parent)
                pending.append(parent)
    return {"query": query, "sentences": sorted(names[i] for i in seen & complete),
            "visited_span_nodes": len(seen)}


def random_sparse_codes(count, width, seed):
    rng = np.random.default_rng(seed)
    codes = np.zeros((count, width), dtype=np.int8)
    used = set()
    for row in range(count):
        while True:
            positions = rng.choice(width, ACTIVE, replace=False)
            signs = rng.choice(np.array([-1, 1], dtype=np.int8), ACTIVE)
            candidate = tuple(sorted(zip(positions.tolist(), signs.tolist())))
            if candidate not in used:
                used.add(candidate)
                codes[row, positions] = signs
                break
    return codes


def write_tensor(composition, codes, matchings, seed):
    pos = np.array([[np.flatnonzero(codes[int(token)]) for token in triple]
                    for triple in composition], dtype=np.uint8)
    sign = np.array([[codes[int(token), pos[row, role]] for role, token in enumerate(triple)]
                     for row, triple in enumerate(composition)], dtype=np.int8)
    rng = np.random.default_rng(seed + 53)
    edges, values = build_edges(pos, sign, matchings, rng, 0)
    coordinates, counters, _ = aggregate_byte_coordinates(edges, values)
    return coordinates, counters


def tensor_parent_ranks(composition, codes, coordinates, counters, seed, sample):
    rng = np.random.default_rng(seed + 7)
    selected = rng.choice(len(composition), min(sample, len(composition)), replace=False)
    totals = {condition: {"queries": 0, "top1": 0, "top5": 0}
              for condition in ("clean", "one_erasure_each", "one_sign_flip_each")}
    example = None
    for i in selected:
        left, right, parent = map(int, composition[int(i)])
        for condition in totals:
            cue = np.zeros((3, codes.shape[1]), dtype=np.int8)
            cue[0], cue[1] = codes[left], codes[right]
            if condition != "clean":
                for role in (0, 1):
                    active = np.flatnonzero(cue[role])
                    position = rng.choice(active)
                    if condition == "one_erasure_each":
                        cue[role, position] = 0
                    else:
                        cue[role, position] *= -1
            scores = read_scores(coordinates, counters, cue, 2)
            similarities = codes.astype(np.int64) @ scores
            ranked = np.argsort(-similarities, kind="stable")[:5]
            totals[condition]["queries"] += 1
            totals[condition]["top1"] += int(ranked[0] == parent)
            totals[condition]["top5"] += int(parent in ranked)
            if example is None and condition == "clean":
                example = {"left_id": left, "right_id": right,
                           "true_parent_id": parent, "predicted_parent_id": int(ranked[0])}
    return totals, example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory-file", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--width", type=int, choices=[64, 128, 256], default=256)
    parser.add_argument("--max-child-span", type=int, default=5)
    parser.add_argument("--matchings", type=int, default=5)
    parser.add_argument("--queries", type=int, default=120)
    args = parser.parse_args()
    sentences = [letters(line) for line in args.corpus.read_text().splitlines() if line.strip()]
    nodes, composition, chars, complete = make_graph(sentences, args.max_child_span)
    if len(nodes) >= 65536:
        parser.error("This implementation needs fewer than 65,536 distinct span nodes")
    codes = random_sparse_codes(len(nodes), args.width, args.seed)
    coordinates, counters = write_tensor(composition, codes, args.matchings, args.seed)
    tensor_results, example = tensor_parent_ranks(composition, codes, coordinates, counters,
                                                   args.seed, args.queries)
    code_positions = np.stack([np.flatnonzero(vector) for vector in codes]).astype(np.uint8)
    code_signs = np.take_along_axis(codes, code_positions, axis=1)
    args.memory_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.memory_file, composition=composition, characters=chars,
                        complete=complete, code_positions=code_positions,
                        code_signs=code_signs,
                        tensor_coordinates=coordinates, tensor_counters=counters)
    # Verify the sentence query works using only the saved arrays, not the corpus.
    with np.load(args.memory_file, allow_pickle=False) as saved:
        decoded, parents, full_nodes = decode_graph(saved["composition"],
                                                     saved["characters"], saved["complete"])
        fox_query = contained_complete_spans("fox", decoded, parents, full_nodes)
        wolf_query = contained_complete_spans("wolf", decoded, parents, full_nodes)
    output = {"corpus": str(args.corpus), "seed": args.seed, "width": args.width,
              "matchings": args.matchings,
              "max_child_span": args.max_child_span,
              "distinct_content_spans": len(nodes), "composition_triples": len(composition),
              "complete_sequence_nodes": int(complete.sum()),
              "composition_payload_bytes": composition.nbytes + chars.nbytes + complete.nbytes,
              "tensor_occupied_cells": len(coordinates),
              "tensor_counter_payload_bytes": coordinates.nbytes + counters.nbytes,
              "codebook_packed_bytes": code_positions.nbytes + code_signs.nbytes,
              "codebook_working_dense_bytes": codes.nbytes,
              "compressed_memory_file_bytes": args.memory_file.stat().st_size,
              "memory_file": str(args.memory_file),
              "fox_query_from_saved_memory": fox_query,
              "wolf_query_from_saved_memory": wolf_query,
              "tensor_parent_recovery": tensor_results,
              "tensor_example_ids": example,
              "limitations": "Every character substring is stored as a content span; this grows quadratically "
                             "with sequence length. Reverse containment enumerates complete sequences exactly. "
                             "The tensor tests parent recovery from two child codes and code-level noise; "
                             "it does not replace the reverse index for one-cue all-sentence enumeration."
              }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: output[k] for k in ["distinct_content_spans", "composition_triples",
                                               "composition_payload_bytes", "tensor_occupied_cells",
                                               "tensor_counter_payload_bytes", "codebook_packed_bytes",
                                               "compressed_memory_file_bytes", "fox_query_from_saved_memory",
                                               "tensor_parent_recovery"]}, indent=2))


if __name__ == "__main__":
    main()
