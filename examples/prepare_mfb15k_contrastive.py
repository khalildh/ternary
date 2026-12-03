"""Prepare ambiguity-aware training negatives for a Tern entity-code learner."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def counted_rows(path):
    with path.open() as source:
        expected = int(next(source))
        for index, line in enumerate(source):
            yield [int(value) for value in line.split()]
        assert index + 1 == expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--validation-probe", type=int, default=2048)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.prepared / "manifest.json").read_text())
    assert manifest["dataset"] == "M-FB15K"
    train_path = args.prepared / "train.facts.txt"
    train_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()
    known = defaultdict(set)
    domains = defaultdict(set)
    for row in counted_rows(train_path):
        role, answer, count = row[:3]
        assert len(row) == 3 + 2 * count
        cues = tuple(row[3:])
        known[(role, cues)].add(answer)
        domains[role].add(answer)
    domain = {role: sorted(values) for role, values in domains.items()}
    rng = random.Random(args.seed)
    output_rows = []
    skipped_complete = 0
    for row in counted_rows(train_path):
        role, answer, count = row[:3]
        excluded = known[(role, tuple(row[3:]))]
        candidates = domain[role]
        if len(excluded) >= len(candidates):
            skipped_complete += 1
            continue
        negative = None
        for _ in range(32):
            candidate = candidates[rng.randrange(len(candidates))]
            if candidate not in excluded:
                negative = candidate
                break
        if negative is None:
            start = rng.randrange(len(candidates))
            for offset in range(len(candidates)):
                candidate = candidates[(start + offset) % len(candidates)]
                if candidate not in excluded:
                    negative = candidate
                    break
        assert negative is not None and negative != answer
        output_rows.append([role, answer, negative, count, *row[3:]])
    rng.shuffle(output_rows)
    train_output = args.output / "contrastive.train.txt"
    train_output.write_text(f"{len(output_rows)}\n" +
                            "\n".join(" ".join(map(str, row)) for row in output_rows) + "\n")
    contrastive_hash = hashlib.sha256(train_output.read_bytes()).hexdigest()
    valid_rows = list(counted_rows(args.prepared / "valid.facts.txt"))
    valid_filters = list(counted_rows(args.prepared / "valid.filter.txt"))
    assert len(valid_rows) == len(valid_filters)
    probe_size = min(args.validation_probe, len(valid_rows))
    probe_indices = sorted(rng.sample(range(len(valid_rows)), probe_size))
    for suffix, original in (("facts", valid_rows), ("filter", valid_filters)):
        selected = [original[index] for index in probe_indices]
        (args.output / f"valid.probe.{suffix}.txt").write_text(
            f"{len(selected)}\n" +
            "\n".join(" ".join(map(str, row)) for row in selected) + "\n")
    (args.output / "valid.probe.indices.txt").write_text(
        f"{len(probe_indices)}\n" + "\n".join(map(str, probe_indices)) + "\n")
    result = {"source_commit": manifest["source_commit"],
              "prepared_train_sha256": train_hash,
              "contrastive_train_sha256": contrastive_hash,
              "seed": args.seed,
              "source_training_queries": manifest["counts"]["train"],
              "contrastive_training_queries": len(output_rows),
              "skipped_all_candidates_valid": skipped_complete,
              "role_domains": len(domain),
              "known_train_cues": len(known),
              "validation_probe_queries": probe_size,
              "validation_probe_selection": "seeded sample without replacement; indices retained",
              "negative_rule": "uniform over observed target-role domain, rejecting exact training-positive alternatives"}
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
