#!/usr/bin/env python3
"""Enumerate all 1-5 character spans and store each with both neighbors."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from concept_space_memory import learned_trit_codes
from letter_concept_memory import SPACE, letters
from n12_sparse_tensor import aggregate_byte_coordinates
from relative_letter_memory import learned_profiles, parse_gap
from sparse_tensor_cells import read_scores, topk
from sparse_write_load_probe import build_edges

EDGE = "<edge>"
WIDTH = 64
ACTIVE = 5


def display(tokens):
    return "".join(" " if token == SPACE else token for token in tokens)


def enumerate_spans(sentences, maximum):
    spans = defaultdict(list)
    for sentence_id, sentence in enumerate(sentences):
        for start in range(len(sentence)):
            for length in range(1, min(maximum, len(sentence) - start) + 1):
                end = start + length
                left = sentence[start - 1] if start else EDGE
                right = sentence[end] if end < len(sentence) else EDGE
                phrase = tuple(sentence[start:end])
                spans[length].append((sentence_id, start, left, phrase, right))
    return spans


def span_statistics(spans):
    counts = defaultdict(Counter)
    neighbors = defaultdict(Counter)
    sentence_ids = defaultdict(set)
    for records in spans.values():
        for sentence_id, _start, left, phrase, right in records:
            counts[phrase]["occurrences"] += 1
            counts[phrase]["both_boundary"] += left in {SPACE, EDGE} and right in {SPACE, EDGE}
            neighbors[phrase][(left, right)] += 1
            sentence_ids[phrase].add(sentence_id)
    result = {}
    for phrase, data in counts.items():
        n = data["occurrences"]
        result[phrase] = {"span": display(phrase), "length": len(phrase),
                          "occurrences": n, "distinct_sentences": len(sentence_ids[phrase]),
                          "boundary_fraction": round(data["both_boundary"] / n, 4),
                          "distinct_neighbor_pairs": len(neighbors[phrase])}
    return result


class SpanMemory:
    def __init__(self, spans, codes, seed, matchings):
        self.codes = codes
        self.seed = seed
        self.exact = defaultdict(Counter)
        self.support = defaultdict(lambda: defaultdict(set))
        self.cells = {}
        for length, records in spans.items():
            associations = [(left,) + phrase + (right,)
                            for _sid, _start, left, phrase, right in records]
            for (sentence_id, _start, _left, _phrase, _right), association in zip(records, associations):
                for target in range(1, length + 1):
                    cue = association[:target] + association[target + 1:]
                    key = (length, target, cue)
                    self.exact[key][association[target]] += 1
                    self.support[key][association[target]].add(sentence_id)
            pos = np.array([[[i for i in np.flatnonzero(codes[token])]
                             for token in association] for association in associations], dtype=np.uint8)
            sign = np.array([[codes[token][pos[row, role]] for role, token in enumerate(association)]
                             for row, association in enumerate(associations)], dtype=np.int8)
            rng = np.random.default_rng(seed + length)
            edges, values = build_edges(pos, sign, matchings, rng, 0)
            coordinates, counters, _ = aggregate_byte_coordinates(edges, values)
            self.cells[length] = (coordinates, counters, len(records))

    def query(self, association_with_gap, target):
        length = len(association_with_gap) - 2
        cue = association_with_gap[:target] + association_with_gap[target + 1:]
        key = (length, target, cue)
        all_answers = [{"letter": token, "count": count,
                        "sentence_ids": sorted(self.support[key][token])}
                       for token, count in sorted(self.exact[key].items())]
        coordinates, counters, _ = self.cells[length]
        vectors = np.zeros((length + 2, WIDTH), dtype=np.int8)
        cue_roles = [role for role in range(length + 2) if role != target]
        vectors[cue_roles] = [self.codes[token] for token in cue]
        scores = read_scores(coordinates, counters, vectors, target)
        if not np.any(scores):
            return {"all_stored_answers": all_answers, "tensor_letter": None}
        result = topk(scores, ACTIVE, np.random.default_rng(self.seed + length + target))
        vector = np.zeros(WIDTH, dtype=np.int8)
        for position, trit in result.items():
            vector[position] = trit
        letter = next((token for token, code in self.codes.items() if np.array_equal(code, vector)), None)
        return {"all_stored_answers": all_answers, "tensor_letter": letter}


def query_gap(pattern, memory, stats, maximum):
    sequence, gap = parse_gap(pattern)
    evidence = []
    for length in range(1, maximum + 1):
        for start in range(max(0, gap - length + 1), min(gap, len(sequence) - length) + 1):
            end = start + length
            left = sequence[start - 1] if start else EDGE
            right = sequence[end] if end < len(sequence) else EDGE
            association = (left,) + sequence[start:end] + (right,)
            target = gap - start + 1
            retrieved = memory.query(association, target)
            if retrieved["all_stored_answers"]:
                for answer in retrieved["all_stored_answers"]:
                    completed = list(sequence[start:end])
                    completed[gap - start] = answer["letter"]
                    phrase = tuple(completed)
                    evidence.append({"letter": answer["letter"], "span": display(phrase),
                                     "start": start, "length": length,
                                     "support_count": answer["count"],
                                     "boundary_fraction": stats[phrase]["boundary_fraction"],
                                     "tensor_letter": retrieved["tensor_letter"]})
    votes = Counter()
    for item in evidence:
        votes[item["letter"]] += item["support_count"]
    promoted = sorted((item for item in evidence if item["length"] >= 2),
                      key=lambda item: (-item["boundary_fraction"], -item["length"],
                                        -item["support_count"], item["span"]))
    return {"pattern": pattern, "all_letter_votes": dict(votes),
            "exact_supported_evidence": len(evidence),
            "top_span_evidence": promoted[:10],
            "candidate_letters": [letter for letter, _ in votes.most_common()]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-span", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--matchings", type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.max_span <= 20:
        parser.error("Choose max-span between 1 and 20")
    sentences = [letters(line) for line in args.corpus.read_text().splitlines() if line.strip()]
    spans = enumerate_spans(sentences, args.max_span)
    stats = span_statistics(spans)
    profiles = learned_profiles(sentences, args.max_span)
    profiles[EDGE] = Counter({"sentence_boundary": 1})
    codes, _ = learned_trit_codes(profiles, args.seed)
    memory = SpanMemory(spans, codes, args.seed, args.matchings)
    recurring = sorted((row for row in stats.values() if row["occurrences"] >= 2 and row["length"] >= 2),
                       key=lambda row: (-row["boundary_fraction"], -row["occurrences"],
                                        -row["length"], row["span"]))
    watched = {phrase: stats[tuple(letters(phrase))] for phrase in
               ["fox", "fo", "ox", "wolf", "quick", "the", "rabbit", "hare"]
               if tuple(letters(phrase)) in stats}
    queries = [query_gap(pattern, memory, stats, args.max_span)
               for pattern in ["he quick f_x runs", "the quick f_x runs", "the red f_x runs",
                               "the red w_lf runs", "the white ra_bit hops",
                               "the bright st_r shines", "the qu_ck fox jumps"]]
    result = {
        "corpus": str(args.corpus), "seed": args.seed, "maximum_span": args.max_span,
        "tokenization": "all contiguous character spans, including spaces; no word splitting",
        "sentences": len(sentences), "character_occurrences": sum(map(len, sentences)),
        "distinct_spans": len(stats),
        "span_occurrences": sum(len(records) for records in spans.values()),
        "by_length": {str(length): {"associations": count,
                                    "occupied_cells": len(coordinates),
                                    "counter_payload_bytes": coordinates.nbytes + counters.nbytes}
                      for length, (coordinates, counters, count) in memory.cells.items()},
        "total_counter_payload_bytes": sum(coordinates.nbytes + counters.nbytes
                                           for coordinates, counters, _ in memory.cells.values()),
        "watched_spans": watched,
        "top_recurrent_boundary_supported_spans": recurring[:20],
        "gap_queries": queries,
        "limitations": "Spaces are ordinary characters in span enumeration but are used as boundary evidence "
                       "in the displayed ranking. Exact query answers come from the occurrence index. "
                       "Overlapping span votes are correlated; they are not calibrated probabilities."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"distinct_spans": result["distinct_spans"],
                      "span_occurrences": result["span_occurrences"],
                      "by_length": result["by_length"],
                      "total_counter_payload_bytes": result["total_counter_payload_bytes"],
                      "gap_queries": [{"pattern": query["pattern"],
                                       "candidate_letters": query["candidate_letters"],
                                       "top_span_evidence": query["top_span_evidence"][:2]}
                                      for query in queries]}, indent=2))


if __name__ == "__main__":
    main()
