"""Independently check sampled filtered global ranks of Tern path energies."""

import argparse
import gzip
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


def read_log_lines(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as source:
            return source.read().splitlines()
    return path.read_text().splitlines()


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


def build_walk_graph(train, kinds, all_roles=False):
    forward = defaultdict(set)
    reverse = defaultdict(set)
    for (role, target, cues), kind in zip(train, kinds):
        if kind in ("h", "t") or (all_roles and kind == "q"):
            other = cues[0][1]
            forward[(role, other)].add(target)
            reverse[(role, target)].add(other)
    return forward, reverse


def three_hop(role, known, forward, reverse):
    scores = Counter()
    for first in forward[(role, known)]:
        middles = reverse[(role, first)]
        if len(middles) > 128:
            continue
        for middle in middles:
            endings = forward[(role, middle)]
            if len(endings) > 128:
                continue
            divisor = (len(middles) + 1) * (len(endings) + 1)
            contribution, remainder = divmod(1024, divisor)
            if 2 * remainder > divisor:
                contribution += 1
            for candidate in endings:
                scores[candidate] += contribution
    return scores


def score_modes(role, cues, candidate, prior, counts, graph, typed,
                pair_counts=None, triple_counts=None, walk=None, pair_walk=False):
    p = min(8, prior[(role, candidate)].bit_length())
    h = min(8, counts[(role, cues[0], candidate)].bit_length())
    q = sum(min(8, counts[(role, cue, candidate)].bit_length()) for cue in cues[1:])
    u = min(12, graph[candidate].bit_length())
    t = min(12, typed[candidate].bit_length())
    f = 8 * h + 2 * q + p
    other = 2 * q + p
    base = (f, f + u, f + u - t, other, other + u, other + u - t)
    if walk is not None and not pair_walk:
        w = min(12, walk[candidate].bit_length())
        return (*base, f + w, f + 2 * w, other + w)
    if pair_counts is None:
        return base
    pair = sum(min(8, pair_counts[(role, tuple(sorted((cue_a, cue_b))), candidate)].bit_length())
               for i, cue_a in enumerate(cues) for cue_b in cues[i + 1:])
    paired = (*base, other + pair, other + 2 * pair, other + 4 * pair,
              other + u + pair, other + u + 2 * pair, other + u + 4 * pair)
    if pair_walk:
        w = min(12, walk[candidate].bit_length())
        return (*paired, f + w, f + 2 * w, other + w)
    if triple_counts is None:
        return paired
    triple = sum(min(8, triple_counts[(role, tuple(sorted((a, cues[j], cues[k]))),
                                        candidate)].bit_length())
                 for i, a in enumerate(cues) for j in range(i + 1, len(cues))
                 for k in range(j + 1, len(cues)))
    return (*paired, other + triple, other + 2 * triple, other + 4 * triple,
            other + 4 * pair + triple, other + 4 * pair + 2 * triple,
            other + 4 * pair + 4 * triple,
            other + u + 4 * pair + triple, other + u + 4 * pair + 2 * triple,
            other + u + 4 * pair + 4 * triple)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--sample-per-kind", type=int, default=12)
    parser.add_argument("--extra-indices", type=int, nargs="*", default=[])
    parser.add_argument("--pair", action="store_true", help="verify six added two-cue modes")
    parser.add_argument("--triple", action="store_true", help="verify nine added three-cue modes")
    parser.add_argument("--walk", action="store_true", help="verify relation-specific three-hop modes")
    parser.add_argument("--pair-walk", action="store_true",
                        help="verify two-cue plus relation-walk modes")
    parser.add_argument("--all-role-walk", action="store_true",
                        help="also build qualifier-role three-hop walks")
    args = parser.parse_args()
    assert sum((args.pair, args.triple, args.walk, args.pair_walk)) <= 1
    assert not args.all_role_walk or args.walk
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
    pair_counts = (Counter((role, tuple(sorted((cue_a, cue_b))), target)
                           for role, target, cues in train
                           for i, cue_a in enumerate(cues) for cue_b in cues[i + 1:])
                   if args.pair or args.triple or args.pair_walk else None)
    triple_counts = (Counter((role, tuple(sorted((a, cues[j], cues[k]))), target)
                             for role, target, cues in train
                             for i, a in enumerate(cues)
                             for j in range(i + 1, len(cues))
                             for k in range(j + 1, len(cues)))
                     if args.triple else None)
    graph, typed = build_graph(train, kinds, entity_count)
    forward, reverse = (build_walk_graph(train, kinds, args.all_role_walk)
                        if args.walk or args.pair_walk else (None, None))
    logs = {int(row["index"]): row for row in
            (dict(re.findall(r"(\w+)=([\w]+)", line))
             for line in read_log_lines(args.log) if line.startswith("QUERY "))}
    assert len(logs) == sum(kind in ("h", "t", "q") for kind in test_kinds)
    rng = random.Random(20261125)
    sample = []
    for kind in ("h", "t", "q"):
        indices = [i for i, label in enumerate(test_kinds) if label == kind]
        sample.extend(indices[:2])
        sample.extend(rng.sample(indices[2:], min(args.sample_per_kind - 2, len(indices) - 2)))
    sample = sorted(set(sample) | set(args.extra_indices))
    names = ("f0", "f1", "f1tn", "q0", "q1", "q1tn")
    if args.pair or args.triple or args.pair_walk:
        names += ("p1", "p2", "p4", "up1", "up2", "up4")
    if args.triple:
        names += ("t1", "t2", "t4", "pt1", "pt2", "pt4", "upt1", "upt2", "upt4")
    if args.walk or args.pair_walk:
        names += ("w1", "w2", "qw1")
    negative_own = 0
    for i in sample:
        role, target, cues = test[i]
        untyped = two_hop(graph, cues[0][1])
        typed_scores = two_hop(typed, cues[0], role)
        walk = (three_hop(role, cues[0][1], forward, reverse)
                if args.walk or args.pair_walk else None)
        own = score_modes(role, cues, target, prior, counts, untyped, typed_scores,
                          pair_counts, triple_counts, walk, args.pair_walk)
        negative_own += own[2] < 0 or own[5] < 0
        greater = [0] * len(names)
        tied = [0] * len(names)
        for candidate in range(entity_count):
            if candidate == target or candidate in excluded[i]:
                continue
            scores = score_modes(role, cues, candidate, prior, counts, untyped, typed_scores,
                                 pair_counts, triple_counts, walk, args.pair_walk)
            for mode, score in enumerate(scores):
                greater[mode] += score > own[mode]
                tied[mode] += score == own[mode]
        for mode, name in enumerate(names):
            rank = 2 + 2 * greater[mode] + tied[mode]
            assert rank == int(logs[i][name]), (i, name, rank, logs[i][name])
        selected_mode = int(logs[i]["selected_mode"])
        assert int(logs[i]["selected"]) == int(logs[i][names[selected_mode]])
        if "selected_best" in logs[i] and "selected_worst" in logs[i]:
            assert int(logs[i]["selected_best"]) == 1 + greater[selected_mode]
            assert int(logs[i]["selected_worst"]) == 1 + greater[selected_mode] + tied[selected_mode]
    print(f"verified {len(sample)} all-entity filtered test queries across {len(names)} modes; "
          f"{negative_own} sampled targets had a negative signed score")
    if args.extra_indices:
        assert negative_own > 0, "requested negative-score coverage was absent"


if __name__ == "__main__":
    main()
