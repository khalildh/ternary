"""Independently check sampled filtered global ranks of Tern path energies."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


def facts(path):
    lines = path.read_text().splitlines()
    assert len(lines) == int(lines[0]) + 1
    out = []
    for line in lines[1:]:
        row = list(map(int, line.split()))
        assert len(row) == 3 + 2 * row[2]
        out.append((row[0], row[1], tuple(zip(row[3::2], row[4::2]))))
    return out


def labeled(path):
    lines = path.read_text().splitlines()
    assert len(lines) == int(lines[0]) + 1
    return lines[1:]


def filters(path):
    lines = path.read_text().splitlines()
    assert len(lines) == int(lines[0]) + 1
    out = []
    for line in lines[1:]:
        row = list(map(int, line.split()))
        assert row[0] == len(row) - 1
        out.append(set(row[1:]))
    return out


def build_graph(train, kinds, entity_count):
    untyped = defaultdict(set)
    typed = defaultdict(set)
    for (role, target, cues), kind in zip(train, kinds):
        if kind != "t":
            continue
        fields = [(role, target), *cues]
        fields = [field for field in fields if field[1] < entity_count]
        for i, (r1, v1) in enumerate(fields):
            for r2, v2 in fields[i + 1:]:
                if v1 != v2:
                    untyped[v1].add(v2)
                    untyped[v2].add(v1)
                if (r1, v1) != (r2, v2):
                    typed[(r1, v1)].add((r2, v2))
                    typed[(r2, v2)].add((r1, v1))
    return untyped, typed


def two_hop(graph, start, target_role=None):
    scores = Counter()
    for middle in graph[start]:
        neighbors = graph[middle]
        divisor = len(neighbors) + 1
        contribution, remainder = divmod(1024, divisor)
        if 2 * remainder > divisor:  # Tern int /: nearest, ties toward zero.
            contribution += 1
        if not contribution:
            continue
        for endpoint in neighbors:
            if endpoint == start:
                continue
            if target_role is not None:
                if endpoint[0] != target_role:
                    continue
                endpoint = endpoint[1]
            scores[endpoint] += contribution
    return scores


def score_modes(role, cues, candidate, prior, counts, graph, typed):
    p = min(8, prior[(role, candidate)].bit_length())
    h = min(8, counts[(role, cues[0], candidate)].bit_length())
    q = sum(min(8, counts[(role, cue, candidate)].bit_length()) for cue in cues[1:])
    u = min(12, graph[candidate].bit_length())
    t = min(12, typed[candidate].bit_length())
    f = 8 * h + 2 * q + p
    other = 2 * q + p
    return (f, f + u, f + u - t, other, other + u, other + u - t)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--sample-per-kind", type=int, default=12)
    parser.add_argument("--extra-indices", type=int, nargs="*", default=[])
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    entity_count = manifest["entity_candidates"]
    train = facts(args.data / "train.facts.txt")
    kinds = labeled(args.data / "train.kind.txt")
    test = facts(args.data / "test.facts.txt")
    test_kinds = labeled(args.data / "test.kind.txt")
    excluded = filters(args.data / "test.filter.txt")
    assert len(train) == len(kinds) and len(test) == len(test_kinds) == len(excluded)
    prior = Counter((role, target) for role, target, _ in train)
    counts = Counter((role, cue, target) for role, target, cues in train for cue in cues)
    graph, typed = build_graph(train, kinds, entity_count)
    logs = {int(row["index"]): row for row in
            (dict(re.findall(r"(\w+)=([\w]+)", line))
             for line in args.log.read_text().splitlines() if line.startswith("QUERY "))}
    assert len(logs) == sum(kind in ("h", "t", "q") for kind in test_kinds)
    rng = random.Random(20261125)
    sample = []
    for kind in ("h", "t", "q"):
        indices = [i for i, label in enumerate(test_kinds) if label == kind]
        sample.extend(indices[:2])
        sample.extend(rng.sample(indices[2:], min(args.sample_per_kind - 2, len(indices) - 2)))
    sample = sorted(set(sample) | set(args.extra_indices))
    names = ("f0", "f1", "f1tn", "q0", "q1", "q1tn")
    negative_own = 0
    for i in sample:
        role, target, cues = test[i]
        untyped = two_hop(graph, cues[0][1])
        typed_scores = two_hop(typed, cues[0], role)
        own = score_modes(role, cues, target, prior, counts, untyped, typed_scores)
        negative_own += own[2] < 0 or own[5] < 0
        greater = [0] * 6
        tied = [0] * 6
        for candidate in range(entity_count):
            if candidate == target or candidate in excluded[i]:
                continue
            scores = score_modes(role, cues, candidate, prior, counts, untyped, typed_scores)
            for mode, score in enumerate(scores):
                greater[mode] += score > own[mode]
                tied[mode] += score == own[mode]
        for mode, name in enumerate(names):
            rank = 2 + 2 * greater[mode] + tied[mode]
            assert rank == int(logs[i][name]), (i, name, rank, logs[i][name])
        assert int(logs[i]["selected"]) == int(logs[i][names[int(logs[i]["selected_mode"])]])
    print(f"verified {len(sample)} all-entity filtered test queries across six modes; "
          f"{negative_own} sampled targets had a negative signed score")
    if args.extra_indices:
        assert negative_own > 0, "requested negative-score coverage was absent"


if __name__ == "__main__":
    main()
