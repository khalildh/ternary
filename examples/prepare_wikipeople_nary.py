"""Adapt official WikiPeople-n JSONL splits to integer facts for Tern.

Only facts of arity >= 3 are retained. The prediction target is the tail
entity; every other role/value pair is a cue. This is a diagnostic slice of
WikiPeople-n, not the paper's full evaluation protocol.
"""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def tail_key(fact):
    keys = [key for key in fact if key.endswith("_t")]
    assert len(keys) == 1
    return keys[0]


def head_key(fact):
    keys = [key for key in fact if key.endswith("_h")]
    assert len(keys) == 1
    return keys[0]


def pairs(fact):
    out = []
    for key, value in fact.items():
        if key == "N":
            continue
        for item in value if isinstance(value, list) else [value]:
            out.append((key, item))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path, help="official WikiPeople-n directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    all_splits = {name: read(args.dataset / f"n-ary_{name}.json")
                  for name in ("train", "valid", "test")}
    splits = {name: [fact for fact in facts if fact["N"] >= 3]
              for name, facts in all_splits.items()}
    roles = sorted({role for facts in splits.values() for fact in facts
                    for role, _ in pairs(fact)})
    values = sorted({value for facts in splits.values() for fact in facts
                     for _, value in pairs(fact)})
    rid = {role: i for i, role in enumerate(roles)}
    vid = {value: i for i, value in enumerate(values)}
    # The full candidate universe includes entities in binary source facts.
    # Extra IDs are only evaluation candidates, so the adapted training
    # IDs and feature encoding used by earlier experiments stay unchanged.
    entities = sorted({value for facts in all_splits.values() for fact in facts
                       for _, value in pairs(fact) if value.startswith("Q")})
    binary_only = [value for value in entities if value not in vid]
    extended = {value: len(vid)+i for i, value in enumerate(binary_only)}
    entity_ids = sorted([vid[value] if value in vid else extended[value]
                         for value in entities])
    (args.output / "entities.txt").write_text(
        str(len(entity_ids)) + "\n" + "\n".join(map(str, entity_ids)) + "\n")
    counts = {}
    encoded = {}
    for name, facts in splits.items():
        lines = [str(len(facts))]
        rows = []
        for fact in facts:
            target = tail_key(fact)
            head = head_key(fact)
            fields = [(rid[head], vid[fact[head]])]
            fields.extend(sorted((rid[role], vid[value]) for role, value in pairs(fact)
                                 if role != target and role != head))
            target_values = fact[target]
            assert isinstance(target_values, str)
            row = [rid[target], vid[target_values], len(fields)]
            for role, value in fields:
                row.extend((role, value))
            rows.append(row)
            lines.append(" ".join(map(str, row)))
        (args.output / f"{name}.facts.txt").write_text("\n".join(lines) + "\n")
        encoded[name] = rows
        counts[name] = len(facts)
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
    source = {name: hashlib.sha256(
        (args.dataset / f"n-ary_{name}.json").read_bytes()).hexdigest()
        for name in splits}
    manifest = {"source": "https://github.com/gsp2014/WikiPeople",
                "source_commit": "c8549734a774365000b92ed3b22a3b411572f4d1",
                "dataset": "WikiPeople-n", "source_sha256": source,
                "minimum_arity": 3, "target": "tail entity",
                "counts": counts, "roles": len(roles), "values": len(values),
                "entity_candidates": len(entity_ids),
                "extra_binary_only_entities": len(binary_only)}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
