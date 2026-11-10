#!/usr/bin/env python3
"""Keep every <=5-character span token and learn relative span-token context."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from concept_space_memory import learned_trit_codes, profile_cosine
from letter_concept_memory import SPACE, letters
from span5_memory import EDGE, display, enumerate_spans


def build_lattice(sentences, maximum):
    """All overlapping span occurrences, plus adjacency at their boundaries."""
    spans = enumerate_spans(sentences, maximum)
    starting = defaultdict(list)
    ending = defaultdict(list)
    occurrences = []
    for records in spans.values():
        for sentence_id, start, _left, phrase, _right in records:
            end = start + len(phrase)
            node = (sentence_id, start, end, phrase)
            occurrences.append(node)
            starting[(sentence_id, start)].append(phrase)
            ending[(sentence_id, end)].append(phrase)
    triple_counts = Counter()
    profiles = defaultdict(Counter)
    left_pair_counts = Counter()
    right_pair_counts = Counter()
    occurrence_counts = Counter()
    for sentence_id, start, end, center in occurrences:
        occurrence_counts[center] += 1
        left_tokens = ending[(sentence_id, start)] or [(EDGE,)]
        right_tokens = starting[(sentence_id, end)] or [(EDGE,)]
        for left in left_tokens:
            profiles[center][f"L:{left!r}"] += 1
            left_pair_counts[(center, left)] += 1
        for right in right_tokens:
            profiles[center][f"R:{right!r}"] += 1
            right_pair_counts[(center, right)] += 1
        for left in left_tokens:
            for right in right_tokens:
                triple_counts[(left, center, right)] += 1
    return (occurrences, occurrence_counts, profiles, triple_counts,
            left_pair_counts, right_pair_counts)


def exact_answers(triples, left, right):
    candidates = [(center, count) for (l, center, r), count in triples.items()
                  if l == left and r == right]
    return [{"span": display(center), "count": count}
            for center, count in sorted(candidates, key=lambda pair: (-pair[1], display(pair[0])))]


def chars(text):
    """Convert a short span while retaining leading and trailing spaces."""
    return tuple(SPACE if char == " " else char.lower() for char in text)


def composed_candidates(profiles, occurrence_counts, left, right):
    left_feature, right_feature = f"L:{left!r}", f"R:{right!r}"
    candidates = []
    for center, profile in profiles.items():
        left_count = profile[left_feature]
        right_count = profile[right_feature]
        if left_count and right_count:
            # Both pieces of context are observed separately. They need not
            # have occurred together around this span.
            score = min(left_count, right_count) / occurrence_counts[center]
            candidates.append({"span": display(center), "score": round(score, 4),
                               "left_support": left_count, "right_support": right_count})
    return sorted(candidates, key=lambda item: (-item["score"], -item["left_support"],
                                                 -item["right_support"], item["span"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory-file", type=Path, required=True)
    parser.add_argument("--max-span", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261109)
    args = parser.parse_args()
    sentences = [letters(line) for line in args.corpus.read_text().splitlines() if line.strip()]
    occurrences, counts, profiles, triples, left_pairs, right_pairs = build_lattice(
        sentences, args.max_span)
    codes, feature_count = learned_trit_codes(profiles, args.seed)
    vocabulary = sorted(set(counts) | {(EDGE,)})
    ids = {span: i for i, span in enumerate(vocabulary)}
    coordinates = np.array([[ids[left], ids[center], ids[right]]
                            for left, center, right in triples], dtype=np.uint16)
    values = np.array(list(triples.values()), dtype=np.int32)
    pair_dtype = np.dtype([("center", "<u2"), ("neighbor", "<u2"), ("count", "<u4")])
    def pair_array(pairs):
        rows = np.empty(len(pairs), dtype=pair_dtype)
        for row, ((center, neighbor), count) in enumerate(pairs.items()):
            rows[row] = (ids[center], ids[neighbor], count)
        return rows
    left_rows, right_rows = pair_array(left_pairs), pair_array(right_pairs)
    code_vectors = np.array([codes.get(span, np.zeros(64, dtype=np.int8))
                             for span in vocabulary], dtype=np.int8)
    args.memory_file.parent.mkdir(parents=True, exist_ok=True)
    names = [display(span) for span in vocabulary]
    np.savez_compressed(args.memory_file, coordinates=coordinates, counts=values,
                        left_context_counts=left_rows, right_context_counts=right_rows,
                        code_vectors=code_vectors,
                        vocabulary=np.array(names, dtype=f"U{max(map(len, names))}"))
    red = chars("red ")
    runs = chars(" run")
    observed = exact_answers(triples, red, runs)
    unseen_tests = []
    for left_text, right_text in [("uick ", " run"), ("red ", " jum"),
                                  ("hite ", " hid"), ("imid ", " hop")]:
        left, right = chars(left_text), chars(right_text)
        unseen_tests.append({"left_span": left_text, "right_span": right_text,
                             "exact_middle_spans": exact_answers(triples, left, right),
                             "composed_candidates": composed_candidates(profiles, counts,
                                                                         left, right)[:10]})
    def relation(a, b):
        return {"tokens": [display(a), display(b)],
                "context_cosine": round(profile_cosine(profiles[a], profiles[b]), 4),
                "shared_signed_trits": int(np.count_nonzero((codes[a] != 0) &
                                                            (codes[a] == codes[b])))}
    fox, wolf, fo, ox = [chars(token) for token in ["fox", "wolf", "fo", "ox"]]
    output = {
        "corpus": str(args.corpus), "seed": args.seed, "maximum_span": args.max_span,
        "representation": "all overlapping span tokens; adjacent spans share a boundary",
        "sentence_ids_used_as_memory_keys": False,
        "character_occurrences": sum(map(len, sentences)),
        "span_occurrences": len(occurrences), "span_token_types": len(counts),
        "context_features": feature_count,
        "unique_observed_triples": len(triples),
        "packed_triple_payload_bytes": coordinates.nbytes + values.nbytes,
        "packed_context_pair_bytes": left_rows.nbytes + right_rows.nbytes,
        "packed_code_bytes": code_vectors.nbytes,
        "compressed_memory_file_bytes": args.memory_file.stat().st_size,
        "memory_file": str(args.memory_file),
        "profile_relationships": [relation(fox, wolf), relation(fox, fo), relation(fox, ox)],
        "observed_query": {"left_span": "red ", "right_span": " run",
                           "all_middle_spans": observed},
        "unseen_context_combinations": unseen_tests,
        "limitations": "All spans remain in the lattice; no unique segmentation is chosen. "
                       "The composed query intersects separately observed left and right associations. "
                       "It may propose combinations never seen together and is not calibrated. "
                       "The packed array excludes profile/codebook and Python overhead."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: output[k] for k in ["span_occurrences", "span_token_types",
                                               "unique_observed_triples", "packed_triple_payload_bytes",
                                               "packed_context_pair_bytes", "packed_code_bytes",
                                               "compressed_memory_file_bytes", "profile_relationships",
                                               "observed_query", "unseen_context_combinations"]}, indent=2))


if __name__ == "__main__":
    main()
