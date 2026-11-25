"""Verify prepared contrastive negatives never match a known training answer."""

import argparse
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("training_facts", type=Path)
    parser.add_argument("contrastive_facts", type=Path)
    args = parser.parse_args()
    known = defaultdict(set)
    with args.training_facts.open() as source:
        count = int(next(source))
        seen = 0
        for line in source:
            row = [int(value) for value in line.split()]
            assert len(row) == 3 + 2 * row[2]
            known[(row[0], tuple(row[3:]))].add(row[1])
            seen += 1
        assert seen == count
    with args.contrastive_facts.open() as source:
        count = int(next(source))
        seen = 0
        for line in source:
            row = [int(value) for value in line.split()]
            assert len(row) == 4 + 2 * row[3]
            positives = known[(row[0], tuple(row[4:]))]
            assert row[1] in positives
            assert row[2] not in positives
            seen += 1
        assert seen == count
    print(f"verified {seen} exact training negatives")


if __name__ == "__main__":
    main()
