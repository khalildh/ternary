"""Prepare all entity-valued roles of WikiPeople-n for Tern graph paths.

Keep official split and arity >=3. Non-entity qualifier values remain cues,
but only Q-prefixed values can be graph vertices or ranked targets.
"""

import argparse
import hashlib
import json
from pathlib import Path

from prepare_wikipeople_nary import head_key, pairs, read, tail_key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    full = {split: read(args.dataset / f"n-ary_{split}.json")
            for split in ("train", "valid", "test")}
    splits = {split: [fact for fact in facts if fact["N"] >= 3]
              for split, facts in full.items()}
    roles = sorted({role for facts in splits.values() for fact in facts
                    for role, _ in pairs(fact)})
    entities = sorted({value for facts in full.values() for fact in facts
                       for _, value in pairs(fact) if value.startswith("Q")})
    literals = sorted({value for facts in splits.values() for fact in facts
                       for _, value in pairs(fact) if not value.startswith("Q")})
    values = entities + literals
    rid = {role: i for i, role in enumerate(roles)}
    vid = {value: i for i, value in enumerate(values)}
    encoded = {}
    kinds = {}
    for split, facts in splits.items():
        rows = []
        labels = []
        for fact in facts:
            h = head_key(fact)
            t = tail_key(fact)
            fields = [(rid[h], vid[fact[h]]), (rid[t], vid[fact[t]])]
            fields.extend(sorted((rid[role], vid[value]) for role, value in pairs(fact)
                                 if role not in (h, t)))
            assert len(fields) >= 3
            for target_index, (role, value) in enumerate(fields):
                if value >= len(entities):
                    continue
                cues = [field for i, field in enumerate(fields) if i != target_index]
                row = [role, value, len(cues)]
                for cue_role, cue_value in cues:
                    row.extend((cue_role, cue_value))
                rows.append(row)
                labels.append("h" if target_index == 0 else
                              ("t" if target_index == 1 else "q"))
        encoded[split] = rows
        kinds[split] = labels
        (args.output / f"{split}.facts.txt").write_text(
            str(len(rows)) + "\n" + "\n".join(" ".join(map(str, row)) for row in rows) + "\n")
        (args.output / f"{split}.kind.txt").write_text(
            str(len(labels)) + "\n" + "\n".join(labels) + "\n")
    (args.output / "entities.txt").write_text(
        str(len(entities)) + "\n" + "\n".join(map(str, range(len(entities)))) + "\n")
    known = {}
    for rows in encoded.values():
        for row in rows:
            known.setdefault((row[0], tuple(row[3:])), set()).add(row[1])
    for split in ("valid", "test"):
        lines = [str(len(encoded[split]))]
        for row in encoded[split]:
            alternatives = sorted(known[(row[0], tuple(row[3:]))] - {row[1]})
            lines.append(" ".join(map(str, [len(alternatives), *alternatives])))
        (args.output / f"{split}.filter.txt").write_text("\n".join(lines) + "\n")
    manifest = {"source": "https://github.com/gsp2014/WikiPeople",
                "source_commit": "c8549734a774365000b92ed3b22a3b411572f4d1",
                "dataset": "WikiPeople-n", "minimum_arity": 3,
                "target": "all entity-valued roles",
                "source_sha256": {split: hashlib.sha256(
                    (args.dataset / f"n-ary_{split}.json").read_bytes()).hexdigest()
                    for split in splits},
                "statement_counts": {split: len(facts) for split, facts in splits.items()},
                "counts": {split: len(rows) for split, rows in encoded.items()},
                "kinds": {split: {kind: kinds[split].count(kind) for kind in ("h", "t", "q")}
                          for split in kinds},
                "roles": len(roles), "values": len(values),
                "entity_candidates": len(entities), "literal_values": len(literals)}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
