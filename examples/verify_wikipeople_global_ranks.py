"""Independently check sampled Tern all-entity filtered ranks.

Verification only: the trained counts and reported full evaluation run in Tern.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re


def parse_facts(path):
    lines = path.read_text().splitlines()
    assert len(lines) == int(lines[0]) + 1
    facts = []
    for line in lines[1:]:
        row = list(map(int, line.split()))
        assert len(row) == 3 + 2 * row[2]
        facts.append((row[0], row[1], tuple((row[i], row[i + 1])
                                           for i in range(3, len(row), 2))))
    return facts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    train = parse_facts(args.data / "train.facts.txt")
    test = parse_facts(args.data / "test.facts.txt")
    ids = list(map(int, (args.data / "entities.txt").read_text().splitlines()))
    assert ids[0] == len(ids) - 1
    entities = ids[1:]
    filters = [list(map(int, line.split()))[1:] for line in
               (args.data / "test.filter.txt").read_text().splitlines()[1:]]
    prior = Counter((role, target) for role, target, _ in train)
    counts = Counter((role, cue, target) for role, target, cues in train for cue in cues)
    target_domain = defaultdict(set)
    for role, target, _ in train:
        target_domain[role].add(target)
    logs = {}
    for line in args.log.read_text().splitlines():
        if line.startswith("QUERY split=test "):
            row = dict(re.findall(r"(\w+)=([\w]+)", line))
            logs[int(row["index"])] = row
    assert len(logs) == len(test) == len(filters)
    sample = set(range(10))
    sample.update(i for i, values in enumerate(filters) if values)
    sample = set(sorted(sample)[:30])
    sample.update(i for i, (role, target, _) in enumerate(test)
                  if target not in target_domain[role] and i < 1000)
    sample = set(sorted(sample)[:50])
    for i in sorted(sample):
        role, target, cues = test[i]
        excluded = set(filters[i])
        scores = {}
        for candidate in target_domain[role]:
            p = min(8, prior[(role, candidate)].bit_length())
            h = min(8, counts[(role, cues[0], candidate)].bit_length())
            q = sum(min(8, counts[(role, cue, candidate)].bit_length())
                    for cue in cues[1:])
            scores[candidate] = (8 * h + p, 8 * h + 2 * q + p, 2 * q + p)
        own = scores.get(target, (0, 0, 0))
        for mode, label in enumerate(("global_head", "global_factor", "global_qualifier")):
            greater = tied = 0
            for candidate in entities:
                if candidate == target or candidate in excluded:
                    continue
                score = scores.get(candidate, (0, 0, 0))[mode]
                greater += score > own[mode]
                tied += score == own[mode]
            rank_x2 = 2 + 2 * greater + tied
            assert rank_x2 == int(logs[i][f"{label}_rank_x2"]), (i, label, rank_x2)
    print(f"verified {len(sample)} sampled all-entity filtered test ranks in all three modes")


if __name__ == "__main__":
    main()
