"""Evaluate sparse ternary retrieval codes from a frozen Tern transformer.

The Tern exporter supplies one hidden vector per next-token position. This
script quantizes each vector to its largest signed coordinates, indexes
coordinate-pair collisions from training contexts, and measures retrieval and
candidate-only decoding on held-out contexts. No validation targets enter the
index, code construction, or parameter selection.
"""

import argparse
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


def stories(path):
    return [[int(x) for x in line.split()] for line in path.read_text().splitlines()]


def code_rows(hidden, width):
    # Sort the selected coordinates so a collision is independent of magnitude
    # rank. Each feature is a signed dimension: 0..127 for 64 dimensions.
    ids = np.argsort(-np.abs(hidden), axis=1, kind="stable")[:, :width]
    signed = ids * 2 + (np.take_along_axis(hidden, ids, axis=1) > 0)
    return np.sort(signed, axis=1).astype(np.int16)


def pair_keys(code):
    return [int(a) * 128 + int(b) for a, b in itertools.combinations(code, 2)]


def build_index(codes, targets):
    postings = defaultdict(set)
    for code, target in zip(codes, targets):
        for key in pair_keys(code):
            postings[key].add(int(target))
    return postings


def candidates(postings, code, min_hits):
    hits = defaultdict(int)
    for key in pair_keys(code):
        for target in postings.get(key, ()):
            hits[target] += 1
    return [target for target, count in hits.items() if count >= min_hits]


def old_candidates(train, story, pos, postings):
    found = set()
    for lag in (1, 2, 3, 4, 8, 16, 32, 64, 128, 256):
        if lag <= pos:
            found.update(postings.get(lag * 2574 + story[pos-lag], ()))
    if pos >= 2:
        found.update(postings.get(15000000 + story[pos-2]*2574 + story[pos-1], ()))
    return list(found)


def original_index(train):
    postings = defaultdict(set)
    for story in train:
        for pos in range(2, len(story)):
            target = story[pos]
            for lag in (1, 2, 3, 4, 8, 16, 32, 64, 128, 256):
                if lag <= pos:
                    postings[lag*2574 + story[pos-lag]].add(target)
            postings[15000000 + story[pos-2]*2574 + story[pos-1]].add(target)
    return postings


def measure(choices, targets, scores):
    n = len(targets)
    covered = 0
    correct = 0
    total = 0
    sizes = []
    for i, row in enumerate(choices):
        truth = int(targets[i])
        total += len(row)
        sizes.append(len(row))
        if truth in row:
            covered += 1
        if row:
            best = min(row, key=lambda token: (-float(scores[i, token]), token))
            correct += best == truth
    return {"queries": n, "covered": covered, "recall": covered/n,
            "correct": correct, "accuracy": correct/n,
            "candidate_mean": total/n,
            "candidate_median": float(np.median(sizes)),
            "candidate_p95": float(np.percentile(sizes, 95)),
            "empty_queries": sum(s == 0 for s in sizes)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--widths", type=int, nargs="+", default=(4, 6, 8, 12))
    p.add_argument("--shuffled-control", action="store_true",
                   help="permute training targets relative to context codes")
    p.add_argument("--control-only", action="store_true",
                   help="skip real-association sweep when running controls")
    args = p.parse_args()
    train = stories(args.data / "train.compact.tokens")
    valid = stories(args.data / "valid.compact.tokens")
    train_h = np.load(args.data / "train_context_hidden.npy").reshape(-1, 64)
    valid_h = np.load(args.data / "valid_context_hidden.npy").reshape(-1, 64)
    train_targets = np.array([target for story in train for target in story[1:]], dtype=np.int32)
    valid_targets = np.array([target for story in valid for target in story[1:]], dtype=np.int32)
    assert len(train_h) == len(train_targets) and len(valid_h) == len(valid_targets)
    model_params = np.load(args.checkpoint)
    embeddings = model_params[:2574*64].reshape(2574, 64)
    valid_scores = valid_h @ embeddings.T
    selected = np.array([pos >= 16 for story in valid for pos in range(1, len(story))])
    target = valid_targets[selected]
    scores = valid_scores[selected]
    output = {"data": str(args.data), "checkpoint": str(args.checkpoint),
              "train_contexts": len(train_h), "valid_queries": len(target),
              "full_vocabulary_correct": int(np.count_nonzero(scores.argmax(axis=1) == target)),
              "methods": []}

    old = original_index(train)
    old_rows = [old_candidates(train, story, pos, old) for story in valid
                for pos in range(1, len(story)) if pos >= 16]
    base = measure(old_rows, target, scores)
    base.update(name="original_relative_cues", index_links=sum(map(len, old.values())))
    output["methods"].append(base)
    print("BASE", json.dumps(base, sort_keys=True), flush=True)

    for width in args.widths:
        began = time.perf_counter()
        train_codes = code_rows(train_h, width)
        valid_codes = code_rows(valid_h[selected], width)
        if not args.control_only:
            index = build_index(train_codes, train_targets)
            links = sum(map(len, index.values()))
            print(f"INDEX width={width} features={len(index)} links={links} seconds={time.perf_counter()-began:.2f}", flush=True)
            for min_hits in (1, 2, 3, 4, 6, 8):
                if min_hits > width * (width - 1) // 2:
                    continue
                began = time.perf_counter()
                rows = [candidates(index, code, min_hits) for code in valid_codes]
                result = measure(rows, target, scores)
                result.update(name="learned_trit_pairs", code_width=width,
                              min_pair_hits=min_hits, index_features=len(index),
                              index_links=links, retrieval_seconds=time.perf_counter()-began)
                output["methods"].append(result)
                print("EVAL", json.dumps(result, sort_keys=True), flush=True)
        if args.shuffled_control:
            rng = np.random.default_rng(20261124 + width)
            shuffled_index = build_index(train_codes, rng.permutation(train_targets))
            for min_hits in (1, 2, 3, 4, 6, 8):
                if min_hits > width * (width - 1) // 2:
                    continue
                rows = [candidates(shuffled_index, code, min_hits) for code in valid_codes]
                result = measure(rows, target, scores)
                result.update(name="shuffled_training_targets", code_width=width,
                              min_pair_hits=min_hits,
                              index_features=len(shuffled_index),
                              index_links=sum(map(len, shuffled_index.values())),
                              shuffle_seed=20261124 + width)
                output["methods"].append(result)
                print("CONTROL", json.dumps(result, sort_keys=True), flush=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
