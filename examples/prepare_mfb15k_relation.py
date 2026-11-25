"""Prepare a fixed M-FB15K relation slice for masked-role Tern evaluation."""

import argparse
import hashlib
import json
from pathlib import Path


SOURCE_COMMIT = "2fecf70ecc312ded4cc3f2539e34b41436a2a5a0"
SOURCE_SHA256 = {
    "train": "89e882954c4da0366a1f05089451a2651f23a7a2be029a36ec06163b9fa7b1e7",
    "valid": "a8ed3b053c3a346cbc641f35e90a39984926472fcfe620b91ea4def0a15582c5",
    "test": "1148386d8514b39f0f73bcbd27874c37e2410046cade5de6370caaf360ffc4a9",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--relation", default="sports*sport")
    parser.add_argument("--raw", action="store_true", help="rank all entities without filtered alternatives")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source_hashes = {}
    all_rows = {}
    for split in ("train", "valid", "test"):
        path = args.source / f"{split}.txt"
        source_hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert source_hashes[split] == SOURCE_SHA256[split], split
        all_rows[split] = [line.split("\t") for line in path.read_text().splitlines()]
    entities = sorted({value for rows in all_rows.values() for row in rows for value in row[1:]})
    entity_id = {value: index for index, value in enumerate(entities)}
    rows = {split: [row for row in original if row[0] == args.relation]
            for split, original in all_rows.items()}
    assert all(rows.values()), "relation is absent from a split"
    arities = {len(row) - 1 for split_rows in rows.values() for row in split_rows}
    assert len(arities) == 1, "relation has varying arity"
    arity = arities.pop()
    assert arity >= 3
    known = {}
    for split_rows in all_rows.values():
        for row in split_rows:
            if row[0] != args.relation:
                continue
            values = tuple(entity_id[value] for value in row[1:])
            for position, value in enumerate(values):
                key = (position, values[:position] + values[position + 1:])
                known.setdefault(key, set()).add(value)
    counts = {}
    for split, split_rows in rows.items():
        facts = []
        kinds = []
        filters = []
        for row in split_rows:
            values = tuple(entity_id[value] for value in row[1:])
            for position, answer in enumerate(values):
                cues = [(other_position, value) for other_position, value in enumerate(values)
                        if other_position != position]
                fact = [position, answer, len(cues)]
                for role, value in cues:
                    fact.extend((role, value))
                facts.append(fact)
                kinds.append("h" if position == 0 else "t" if position == 1 else "q")
                alternatives = ([] if args.raw else sorted(
                    known[(position, values[:position] + values[position + 1:])] - {answer}))
                filters.append([len(alternatives), *alternatives])
        counts[split] = len(facts)
        (args.output / f"{split}.facts.txt").write_text(
            f"{len(facts)}\n" + "\n".join(" ".join(map(str, fact)) for fact in facts) + "\n")
        (args.output / f"{split}.kind.txt").write_text(
            f"{len(kinds)}\n" + "\n".join(kinds) + "\n")
        if split != "train":
            (args.output / f"{split}.filter.txt").write_text(
                f"{len(filters)}\n" + "\n".join(" ".join(map(str, entry)) for entry in filters) + "\n")
    manifest = {
        "source": "https://github.com/ServiceNow/HypE",
        "source_commit": SOURCE_COMMIT,
        "source_sha256": source_hashes,
        "dataset": "M-FB15K", "relation": args.relation,
        "statement_counts": {split: len(split_rows) for split, split_rows in rows.items()},
        "counts": counts, "roles": arity, "values": len(entities),
        "entity_candidates": len(entities), "minimum_arity": arity,
        "maximum_arity": arity, "target": "all entity positions",
        "protocol": ("relation slice; full source entity vocabulary; unfiltered" if args.raw
                     else "relation slice; full source entity vocabulary; filtered by all source splits"),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
