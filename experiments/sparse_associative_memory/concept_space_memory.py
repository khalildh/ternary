#!/usr/bin/env python3
"""Toy concept-space experiment: token/position/sentence incidences and sparse n-ary prefixes."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from n12_sparse_tensor import aggregate_byte_coordinates
from sparse_tensor_cells import read_scores, topk
from sparse_write_load_probe import build_edges
from tokenized_sparse_memory import ACTIVE, WIDTH, tokenize


def context_features(sentence, position):
    features = Counter({f"position:{position}": 1})
    for other_position, token in enumerate(sentence):
        if other_position != position:
            features[f"other_position:{other_position}:token:{token}"] += 1
    return features


def make_profiles(sentences):
    occurrences = defaultdict(list)
    profiles = defaultdict(Counter)
    positions = defaultdict(set)
    for sentence_id, sentence in enumerate(sentences):
        for position, token in enumerate(sentence):
            occurrences[token].append({"sentence_id": sentence_id, "position": position})
            profiles[token].update(context_features(sentence, position))
            positions[token].add(position)
    return occurrences, profiles, positions


def profile_cosine(a, b):
    dot = sum(value * b.get(feature, 0) for feature, value in a.items())
    anorm = sum(value * value for value in a.values()) ** .5
    bnorm = sum(value * value for value in b.values()) ** .5
    return float(dot / (anorm * bnorm)) if anorm and bnorm else 0.0


def learned_trit_codes(profiles, seed):
    """Seeded random projection of observed contexts, then five signed trits.

    Exact duplicate signatures get one identity coordinate so they remain
    decodable while retaining four shared context-derived coordinates.
    """
    tokens = sorted(profiles)
    features = sorted({feature for profile in profiles.values() for feature in profile})
    feature_index = {feature: i for i, feature in enumerate(features)}
    matrix = np.zeros((len(tokens), len(features)), dtype=np.float64)
    for row, token in enumerate(tokens):
        for feature, count in profiles[token].items():
            matrix[row, feature_index[feature]] = count
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1)
    rng = np.random.default_rng(seed)
    projected = matrix @ rng.standard_normal((len(features), WIDTH))
    codes, used = {}, set()
    for row, token in enumerate(tokens):
        order = np.argsort(-np.abs(projected[row]))
        selected = order[:ACTIVE].copy()
        signs = np.sign(projected[row, selected]).astype(np.int8)
        signs[signs == 0] = 1
        vector = np.zeros(WIDTH, dtype=np.int8)
        vector[selected] = signs
        for alternative in order[ACTIVE:]:
            key = tuple(vector.tolist())
            if key not in used:
                break
            vector[selected[-1]] = 0
            selected[-1] = alternative
            vector[alternative] = np.int8(np.sign(projected[row, alternative]) or 1)
        key = tuple(vector.tolist())
        if key in used:
            raise RuntimeError("Could not disambiguate token codes")
        used.add(key)
        codes[token] = vector
    return codes, len(features)


def signed_overlap(a, b):
    return int(np.count_nonzero((a != 0) & (a == b)))


def build_prefix_memory(sentences, codes, seed, matchings):
    exact = defaultdict(Counter)
    supporting_sentences = defaultdict(lambda: defaultdict(list))
    cells = {}
    for arity in range(2, max(map(len, sentences)) + 1):
        prefixes = [(sid, tuple(sentence[:arity]))
                    for sid, sentence in enumerate(sentences) if len(sentence) >= arity]
        if not prefixes:
            continue
        for sid, prefix in prefixes:
            for target in range(arity):
                cue = prefix[:target] + prefix[target + 1:]
                key = (arity, target, cue)
                exact[key][prefix[target]] += 1
                supporting_sentences[key][prefix[target]].append(sid)
        pos = np.array([[[i for i in np.flatnonzero(codes[token])]
                         for token in prefix] for _, prefix in prefixes], dtype=np.uint8)
        sign = np.array([[codes[token][pos[row, role]] for role, token in enumerate(prefix)]
                         for row, (_, prefix) in enumerate(prefixes)], dtype=np.int8)
        rng = np.random.default_rng(seed + arity)
        edges, values = build_edges(pos, sign, matchings, rng, 0)
        coordinates, counters, _ = aggregate_byte_coordinates(edges, values)
        cells[arity] = (coordinates, counters, len(prefixes))
    return cells, exact, supporting_sentences


def gap_query(cue_tokens, target_position, codes, cells, exact, supporters, seed):
    cue = tuple(cue_tokens)
    arity = len(cue) + 1
    key = (arity, target_position, cue)
    all_answers = [{"token": token, "count": count,
                    "sentence_ids": supporters[key][token]}
                   for token, count in sorted(exact[key].items())]
    if arity not in cells or any(token not in codes for token in cue):
        return {"all_stored_answers": all_answers, "tensor_token": None}
    vectors = np.zeros((arity, WIDTH), dtype=np.int8)
    roles = [role for role in range(arity) if role != target_position]
    vectors[roles] = [codes[token] for token in cue]
    coordinates, counters, _ = cells[arity]
    scores = read_scores(coordinates, counters, vectors, target_position)
    if not np.any(scores):
        return {"all_stored_answers": all_answers, "tensor_token": None}
    result = topk(scores, ACTIVE, np.random.default_rng(seed))
    vector = np.zeros(WIDTH, dtype=np.int8)
    for position, trit in result.items():
        vector[position] = trit
    token = next((token for token, code in codes.items() if np.array_equal(code, vector)), None)
    return {"all_stored_answers": all_answers, "tensor_token": token,
            "nonzero_scores": int(np.count_nonzero(scores))}


def concept_candidates(cue_tokens, target_position, profiles, positions):
    arity = len(cue_tokens) + 1
    sentence = list(cue_tokens)
    sentence.insert(target_position, "<gap>")
    query_profile = context_features(sentence, target_position)
    ranked = [(token, profile_cosine(query_profile, profile))
              for token, profile in profiles.items() if target_position in positions[token]]
    return [{"token": token, "context_similarity": round(score, 4)}
            for token, score in sorted(ranked, key=lambda pair: (-pair[1], pair[0]))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--matchings", type=int, default=100)
    args = parser.parse_args()
    sentences = [tuple(tokenize(line)) for line in args.corpus.read_text().splitlines() if line.strip()]
    occurrences, profiles, positions = make_profiles(sentences)
    codes, feature_count = learned_trit_codes(profiles, args.seed)
    cells, exact, supporters = build_prefix_memory(sentences, codes, args.seed, args.matchings)
    stored_recall = {}
    for arity in sorted(cells):
        total = 0
        tensor_in_answers = 0
        for sentence in sentences:
            if len(sentence) < arity:
                continue
            prefix = sentence[:arity]
            for target in range(arity):
                cue = prefix[:target] + prefix[target + 1:]
                retrieved = gap_query(cue, target, codes, cells, exact, supporters, args.seed)
                valid = {answer["token"] for answer in retrieved["all_stored_answers"]}
                total += 1
                tensor_in_answers += retrieved["tensor_token"] in valid
        stored_recall[str(arity)] = {"queries": total,
                                     "tensor_answer_in_stored_answers": tensor_in_answers}
    exact_cue = ("the", "red", "runs")
    exact_result = gap_query(exact_cue, 2, codes, cells, exact, supporters, args.seed)
    unseen_tests = []
    for adjective, verb, expected_group in [
        ("quick", "runs", ["fox", "wolf"]),
        ("red", "jumps", ["fox", "wolf"]),
        ("clever", "runs", ["fox", "wolf"]),
        ("white", "hides", ["hare", "rabbit"]),
        ("timid", "hops", ["hare", "rabbit"]),
    ]:
        cue = ("the", adjective, verb)
        retrieved = gap_query(cue, 2, codes, cells, exact, supporters, args.seed)
        candidates = concept_candidates(cue, 2, profiles, positions)
        unseen_tests.append({"pattern": f"the {adjective} ___ {verb}",
                             "expected_group": expected_group,
                             "exact_complete_sentence_seen": any(
                                 sentence == ("the", adjective, token, verb)
                                 for sentence in sentences for token in expected_group),
                             **retrieved, "concept_top_two": candidates[:2],
                             "concept_top_two_match_group": sorted(x["token"] for x in candidates[:2])
                                                            == expected_group,
                             "tensor_in_group": retrieved["tensor_token"] in expected_group})
    result = {
        "corpus": str(args.corpus), "seed": args.seed, "sentences": len(sentences),
        "vocabulary": len(codes), "context_features": feature_count,
        "code_width": WIDTH, "active_trits": ACTIVE, "matchings": args.matchings,
        "prefix_arities": {str(arity): {"associations": count,
                                        "occupied_cells": len(coordinates),
                                        "counter_payload_bytes": coordinates.nbytes + counters.nbytes}
                           for arity, (coordinates, counters, count) in cells.items()},
        "stored_recall": stored_recall,
        "token_occurrences": dict(occurrences),
        "concept_relationships": [
            {"tokens": [a, b], "context_cosine": round(profile_cosine(profiles[a], profiles[b]), 4),
             "shared_signed_trits": signed_overlap(codes[a], codes[b])}
            for a, b in [("fox", "wolf"), ("rabbit", "hare"), ("fox", "rabbit"),
                         ("fox", "runs"), ("star", "moon")]],
        "observed_gap": {"pattern": "the red ___ runs", **exact_result,
                         "concept_candidates": concept_candidates(exact_cue, 2, profiles, positions)},
        "unseen_recombinations": unseen_tests,
        "limitations": "Small designed corpus. Concept codes come from observed context counts, not gradient training. "
                       "Concept ranking recombines known context features; no broad language generalization claim. "
                       "Exact return-all uses the occurrence index, while the tensor yields one candidate."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ["prefix_arities", "stored_recall", "concept_relationships",
                                                 "observed_gap", "unseen_recombinations"]}, indent=2))


if __name__ == "__main__":
    main()
