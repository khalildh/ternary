"""Independently audit every prepared M-FB15K mask and exact filter."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def rows(path):
    return [line.split("\t") for line in path.read_text().splitlines()]


def counted_lines(path):
    with path.open() as source:
        count = int(next(source))
        lines = [line.rstrip("\n") for line in source]
    assert len(lines) == count, (path, count, len(lines))
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.prepared / "manifest.json").read_text())
    original = {split: rows(args.source / f"{split}.txt")
                for split in ("train", "valid", "test")}
    for split in original:
        assert hashlib.sha256((args.source / f"{split}.txt").read_bytes()).hexdigest() == (
            manifest["source_sha256"][split])
    entities = sorted({value for split_rows in original.values()
                       for row in split_rows for value in row[1:]})
    vid = {value: index for index, value in enumerate(entities)}
    roles = sorted({f"{row[0]}:{position}" for split_rows in original.values()
                    for row in split_rows for position in range(len(row)-1)})
    rid = {role: index for index, role in enumerate(roles)}
    assert (len(vid), len(rid)) == (manifest["values"], manifest["roles"])
    known = defaultdict(set)
    encoded = {}
    for split_rows in original.values():
        for row in split_rows:
            values = tuple(vid[value] for value in row[1:])
            for position, answer in enumerate(values):
                known[(row[0], position, values[:position] + values[position+1:])].add(answer)
    audit = {"source_commit": manifest["source_commit"],
             "source_sha256": manifest["source_sha256"],
             "entities": len(vid), "roles": len(rid),
             "splits": {}}
    row_sets = {split: {tuple(row) for row in split_rows}
                for split, split_rows in original.items()}
    audit["exact_cross_split_overlaps"] = {
        f"{left}_{right}": len(row_sets[left] & row_sets[right])
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))}
    for split, split_rows in original.items():
        fact_lines = counted_lines(args.prepared / f"{split}.facts.txt")
        kind_lines = counted_lines(args.prepared / f"{split}.kind.txt")
        filter_lines = (counted_lines(args.prepared / f"{split}.filter.txt")
                        if split != "train" else None)
        assert len(fact_lines) == len(kind_lines) == sum(len(row)-1 for row in split_rows)
        if filter_lines is not None:
            assert len(filter_lines) == len(fact_lines)
        index = 0
        alternatives = 0
        ambiguous = 0
        arity_counts = Counter()
        alternatives_by_arity = Counter()
        ambiguous_by_arity = Counter()
        for row in split_rows:
            values = tuple(vid[value] for value in row[1:])
            arity_counts[len(values)] += 1
            for position, answer in enumerate(values):
                role = rid[f"{row[0]}:{position}"]
                cues = [(rid[f"{row[0]}:{other}"], value)
                        for other, value in enumerate(values) if other != position]
                expected = [role, answer, len(cues)]
                for cue_role, cue_value in cues:
                    expected.extend((cue_role, cue_value))
                assert list(map(int, fact_lines[index].split())) == expected, (split, index)
                assert kind_lines[index] == ("h" if position == 0 else
                                             "t" if position == 1 else "q")
                if filter_lines is not None:
                    key = (row[0], position, values[:position] + values[position+1:])
                    other_answers = sorted(known[key] - {answer})
                    assert list(map(int, filter_lines[index].split())) == [
                        len(other_answers), *other_answers], (split, index)
                    alternatives += len(other_answers)
                    ambiguous += bool(other_answers)
                    alternatives_by_arity[len(values)] += len(other_answers)
                    ambiguous_by_arity[len(values)] += bool(other_answers)
                index += 1
        audit["splits"][split] = {"statements": len(split_rows),
                                   "masked_queries": index,
                                   "statement_arity": dict(sorted(arity_counts.items())),
                                   "filtered_alternatives": alternatives,
                                   "queries_with_alternatives": ambiguous,
                                   "filtered_alternatives_by_arity": dict(sorted(alternatives_by_arity.items())),
                                   "queries_with_alternatives_by_arity": dict(sorted(ambiguous_by_arity.items()))}
    args.output.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
