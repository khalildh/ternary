"""Adapt RAM relation-position facts to masked-role Tern queries."""

import argparse
import hashlib
import json
from pathlib import Path


SOURCE_COMMIT = "fb4de01ef1a8d26ce372e9c73b932b9928b6876b"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset-name", default="FB-AUTO")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    arity = {name: int(n) for name, n in
             (line.split() for line in (args.source / "relation.txt").read_text().splitlines())}
    entities = sorted(set((args.source / "entity.txt").read_text().splitlines()))
    assert entities
    vid = {name: i for i, name in enumerate(entities)}
    source = {}
    splits = {}
    for split in ("train", "valid", "test"):
        path = args.source / f"{split}.txt"
        source[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = [line.split() for line in path.read_text().splitlines()]
        assert all(row[0] in arity and len(row) - 1 == arity[row[0]]
                   and all(entity in vid for entity in row[1:]) for row in rows)
        splits[split] = rows
    roles = sorted({f"{row[0]}:{i}" for rows in splits.values() for row in rows
                    for i in range(len(row) - 1)})
    rid = {role: i for i, role in enumerate(roles)}
    encoded = {}
    for split, rows in splits.items():
        facts = []
        kinds = []
        for row in rows:
            fields = [(rid[f"{row[0]}:{i}"], vid[entity])
                      for i, entity in enumerate(row[1:])]
            for target_index, (role, value) in enumerate(fields):
                cues = [field for i, field in enumerate(fields) if i != target_index]
                out = [role, value, len(cues)]
                for cue_role, cue_value in cues:
                    out.extend((cue_role, cue_value))
                facts.append(out)
                kinds.append("h" if target_index == 0 else
                             ("t" if target_index == 1 else "q"))
        encoded[split] = facts
        (args.output / f"{split}.facts.txt").write_text(
            str(len(facts)) + "\n" + "\n".join(" ".join(map(str, row)) for row in facts) + "\n")
        (args.output / f"{split}.kind.txt").write_text(
            str(len(kinds)) + "\n" + "\n".join(kinds) + "\n")
    (args.output / "entities.txt").write_text(
        str(len(entities)) + "\n" + "\n".join(map(str, range(len(entities)))) + "\n")
    known = {}
    for facts in encoded.values():
        for row in facts:
            known.setdefault((row[0], tuple(row[3:])), set()).add(row[1])
    for split in ("valid", "test"):
        lines = [str(len(encoded[split]))]
        for row in encoded[split]:
            alternatives = sorted(known[(row[0], tuple(row[3:]))] - {row[1]})
            lines.append(" ".join(map(str, [len(alternatives), *alternatives])))
        (args.output / f"{split}.filter.txt").write_text("\n".join(lines) + "\n")
    manifest = {"source": "https://github.com/liuyuaa/RAM",
                "source_commit": SOURCE_COMMIT, "dataset": args.dataset_name,
                "source_sha256": source,
                "entity_sha256": hashlib.sha256((args.source / "entity.txt").read_bytes()).hexdigest(),
                "relation_sha256": hashlib.sha256((args.source / "relation.txt").read_bytes()).hexdigest(),
                "statement_counts": {split: len(rows) for split, rows in splits.items()},
                "counts": {split: len(rows) for split, rows in encoded.items()},
                "roles": len(roles), "values": len(entities),
                "entity_candidates": len(entities), "minimum_arity": min(arity.values()),
                "maximum_arity": max(arity.values()), "target": "all entity positions",
                "protocol": "one masked entity per relation-position occurrence"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
