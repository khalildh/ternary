"""Adapt pinned StarE WD50K_100 statements for Tern role masking.

Source lines are subject,predicate,object,qualifier-role,qualifier-value,...
The train/valid/test split is retained. Python only encodes data and emits
evaluation filters; model training and ranking run in Tern.
"""

import argparse
import hashlib
import json
from pathlib import Path


SOURCE_COMMIT = "b294b9e2cde97ab9e81d2736b7f1f0959c9fd98b"


def read(path):
    facts = []
    for line in path.read_text().splitlines():
        parts = line.strip().split(",")
        assert len(parts) >= 3 and len(parts) % 2 == 1
        assert parts[0].startswith("Q") and parts[2].startswith("Q")
        facts.append(parts)
    return facts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--all-roles", action="store_true",
                   help="emit one query per subject, object, and qualifier value")
    p.add_argument("--dataset-name", default="WD50K_100/statements",
                   help="StarE clean dataset subdirectory and format")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    splits = {name: read(args.source / f"{name}.txt")
              for name in ("train", "valid", "test")}
    roles = sorted({role for facts in splits.values() for fact in facts
                    for role in [fact[1] + "_h", fact[1] + "_t", *fact[3::2]]})
    values = sorted({value for facts in splits.values() for fact in facts
                     for value in [fact[0], fact[2], *fact[4::2]]})
    rid = {role: i for i, role in enumerate(roles)}
    vid = {value: i for i, value in enumerate(values)}
    encoded = {}
    for name, facts in splits.items():
        rows = []
        kinds = []
        for fact in facts:
            predicate = fact[1]
            full = [(rid[predicate + "_h"], vid[fact[0]]),
                    (rid[predicate + "_t"], vid[fact[2]])]
            full.extend(sorted((rid[role], vid[value]) for role, value
                               in zip(fact[3::2], fact[4::2])))
            targets = range(len(full)) if args.all_roles else (1,)
            for target_index in targets:
                cue_fields = [field for i, field in enumerate(full)
                              if i != target_index]
                kind = "h" if target_index == 0 else ("t" if target_index == 1 else "q")
                # For qualifier targets, the head is the first cue, the tail
                # second, and the remaining qualifiers retain sorted order.
                row = [full[target_index][0], full[target_index][1], len(cue_fields)]
                for role, value in cue_fields:
                    row.extend((role, value))
                rows.append(row)
                kinds.append(kind)
        encoded[name] = rows
        (args.output / f"{name}.facts.txt").write_text(
            str(len(rows)) + "\n" + "\n".join(" ".join(map(str, row)) for row in rows) + "\n")
        (args.output / f"{name}.kind.txt").write_text(
            str(len(kinds)) + "\n" + "\n".join(kinds) + "\n")
    (args.output / "entities.txt").write_text(
        str(len(values)) + "\n" + "\n".join(map(str, range(len(values)))) + "\n")
    known = {}
    for rows in encoded.values():
        for row in rows:
            known.setdefault((row[0], tuple(row[3:])), set()).add(row[1])
    for name in ("valid", "test"):
        lines = [str(len(encoded[name]))]
        for row in encoded[name]:
            alternatives = sorted(known[(row[0], tuple(row[3:]))] - {row[1]})
            lines.append(" ".join(map(str, [len(alternatives), *alternatives])))
        (args.output / f"{name}.filter.txt").write_text("\n".join(lines) + "\n")
    minimum_arity = min(len(fact[3::2]) + 2 for facts in splits.values() for fact in facts)
    manifest = {"source": "https://github.com/migalkin/StarE",
                "source_commit": SOURCE_COMMIT, "dataset": args.dataset_name,
                "source_sha256": {name: hashlib.sha256(
                    (args.source / f"{name}.txt").read_bytes()).hexdigest()
                    for name in splits},
                "statement_counts": {name: len(facts) for name, facts in splits.items()},
                "counts": {name: len(encoded[name]) for name in splits},
                "roles": len(roles), "values": len(values),
                "entity_candidates": len(values), "minimum_arity": minimum_arity,
                "target": "all entity roles" if args.all_roles else "tail entity"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
