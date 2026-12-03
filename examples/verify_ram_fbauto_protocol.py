"""Compare FB-AUTO masked queries and filters with RAM's own data loader."""

import argparse
import importlib.util
import json
import tempfile
from pathlib import Path


def counted_lines(path):
    lines = path.read_text().splitlines()
    assert len(lines) == int(lines[0]) + 1
    return lines[1:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ram_loader", type=Path, help="pinned RAM load_data.py")
    parser.add_argument("source", type=Path, help="pinned RAM data/FB-AUTO")
    parser.add_argument("adapted", type=Path, help="prepared Tern directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.adapted / "manifest.json").read_text())
    assert manifest["dataset"].startswith("FB-AUTO")
    spec = importlib.util.spec_from_file_location("ram_fbauto_loader", args.ram_loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory() as temp:
        alias = Path(temp) / "FB-AUTO"
        alias.symlink_to(args.source.resolve(), target_is_directory=True)
        ram = module.Data(str(alias) + "/")
    entities = sorted((args.source / "entity.txt").read_text().splitlines())
    assert list(ram.ent2id) == entities
    assert len(entities) == manifest["entity_candidates"]
    source = {split: [line.split() for line in
                      (args.source / f"{split}.txt").read_text().splitlines()]
              for split in ("train", "valid", "test")}
    roles = sorted({f"{row[0]}:{i}" for rows in source.values()
                    for row in rows for i in range(len(row) - 1)})
    role_id = {name: i for i, name in enumerate(roles)}
    assert len(roles) == manifest["roles"]
    output = {"dataset": "FB-AUTO", "ram_entities": len(ram.ent2id),
              "ram_relations": len(ram.rel2id), "splits": {}}
    for split in ("valid", "test"):
        facts = counted_lines(args.adapted / f"{split}.facts.txt")
        filters = counted_lines(args.adapted / f"{split}.filter.txt")
        assert len(facts) == len(filters)
        index = 0
        for row in source[split]:
            relation, *entity_names = row
            arity = len(entity_names)
            values = [ram.ent2id[name] for name in entity_names]
            for position, target in enumerate(values):
                encoded = [role_id[f"{relation}:{position}"], target, arity - 1]
                for other, value in enumerate(values):
                    if other != position:
                        encoded.extend((role_id[f"{relation}:{other}"], value))
                assert list(map(int, facts[index].split())) == encoded, (split, index)
                key = [ram.rel2id[relation], *values]
                key[position + 1] = (position + 1) * 111111
                ram_answers = set(ram.all_er_vocab_list[arity - 2][position][tuple(key)])
                expected = sorted(ram_answers - {target})
                actual = list(map(int, filters[index].split()))
                assert actual == [len(expected), *expected], (split, index)
                index += 1
        assert index == len(facts) == manifest["counts"][split]
        output["splits"][split] = {"statements": len(source[split]),
                                   "masked_queries": index,
                                   "exact_query_and_filter_matches": index}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
