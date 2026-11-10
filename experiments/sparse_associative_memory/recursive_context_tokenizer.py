#!/usr/bin/env python3
"""Induce reusable text tokens by recursively merging adjacent character tokens.

Only repeated pairs seen in at least two distinct outer contexts can merge.
There is no word-boundary rule, maximum span length, or sentence ID token.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


START, END = object(), object()


def merge_once(sequences):
    contexts = defaultdict(set)
    counts = defaultdict(int)
    for sequence in sequences:
        for position in range(len(sequence) - 1):
            pair = (sequence[position], sequence[position + 1])
            left = sequence[position - 1] if position else START
            right = sequence[position + 2] if position + 2 < len(sequence) else END
            counts[pair] += 1
            contexts[pair].add((left, right))
    eligible = [pair for pair, count in counts.items()
                if count >= 2 and len(contexts[pair]) >= 2]
    if not eligible:
        return None, None, sequences
    # Each nonoverlapping replacement saves one token position. The frequency
    # score is a deterministic proxy for that saving; ties favor longer pieces.
    pair = max(eligible, key=lambda item: (counts[item], len(item[0] + item[1]), item))
    replacement = pair[0] + pair[1]
    next_sequences = []
    replacements = 0
    for sequence in sequences:
        output = []
        index = 0
        while index < len(sequence):
            if index + 1 < len(sequence) and tuple(sequence[index:index + 2]) == pair:
                output.append(replacement)
                index += 2
                replacements += 1
            else:
                output.append(sequence[index])
                index += 1
        next_sequences.append(output)
    return {"pieces": list(pair), "new_token": replacement,
            "pair_occurrences": counts[pair], "distinct_outer_contexts": len(contexts[pair]),
            "actual_replacements": replacements}, pair, next_sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-merges", type=int, default=1000)
    args = parser.parse_args()
    lines = [line for line in args.corpus.read_text().splitlines() if line]
    sequences = [list(line) for line in lines]
    original_characters = sum(map(len, lines))
    merges = []
    for _ in range(args.max_merges):
        event, _pair, next_sequences = merge_once(sequences)
        if event is None:
            break
        sequences = next_sequences
        merges.append(event)
        assert ["".join(sequence) for sequence in sequences] == lines
    vocabulary = sorted({piece for sequence in sequences for piece in sequence})
    created = sorted({event["new_token"] for event in merges})
    output = {"method": "repeat-and-context-gated recursive adjacent-pair merges",
              "eligibility": "at least 2 occurrences and at least 2 distinct outer context pairs",
              "selection": "highest pair frequency; tie by merged length and lexical order",
              "original_sentences": len(lines), "original_characters": original_characters,
              "merges": len(merges), "final_token_positions": sum(map(len, sequences)),
              "compression_ratio_token_positions": round(sum(map(len, sequences)) / original_characters, 4),
              "created_token_types": len(created), "final_used_token_types": len(vocabulary),
              "full_sentence_tokens": [token for token in created if token in lines],
              "fox_is_created_token": "fox" in created,
              "created_tokens": created, "merge_events": merges,
              "tokenized_sentences": sequences,
              "limitation": "This is a lossless tokenizer demonstration, not a trained associative memory. "
                            "It uses exact frequency and context counts to choose merges; the merge rule "
                            "does not establish semantic word discovery."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: output[key] for key in ("original_sentences", "original_characters",
                      "merges", "final_token_positions", "created_token_types",
                      "final_used_token_types", "full_sentence_tokens", "fox_is_created_token")}, indent=2))
    print("Learned tokens:", [token for token in created if len(token) >= 3])


if __name__ == "__main__":
    main()
