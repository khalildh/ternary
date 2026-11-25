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
    facts = []
    for line in path.read_text().splitlines():
        fact = json.loads(line)
        if fact["N"] >= 3:
            facts.append(fact)
    return facts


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
    splits = {name: read(args.dataset / f"n-ary_{name}.json")
              for name in ("train", "valid", "test")}
    roles = sorted({role for facts in splits.values() for fact in facts
                    for role, _ in pairs(fact)})
    values = sorted({value for facts in splits.values() for fact in facts
                     for _, value in pairs(fact)})
    rid = {role: i for i, role in enumerate(roles)}
    vid = {value: i for i, value in enumerate(values)}
    counts = {}
    for name, facts in splits.items():
        lines = [str(len(facts))]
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
            lines.append(" ".join(map(str, row)))
        (args.output / f"{name}.facts.txt").write_text("\n".join(lines) + "\n")
        counts[name] = len(facts)
    source = {name: hashlib.sha256(
        (args.dataset / f"n-ary_{name}.json").read_bytes()).hexdigest()
        for name in splits}
    manifest = {"source": "https://github.com/gsp2014/WikiPeople",
                "source_commit": "c8549734a774365000b92ed3b22a3b411572f4d1",
                "dataset": "WikiPeople-n", "source_sha256": source,
                "minimum_arity": 3, "target": "tail entity",
                "counts": counts, "roles": len(roles), "values": len(values)}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
