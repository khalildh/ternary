"""Independently audit relation-stratified FB-AUTO resplit manifests."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relation_counts(rows: set[str]) -> dict[str, int]:
    return dict(Counter(row.split("\t", 1)[0] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("split_root", type=Path)
    parser.add_argument("seeds", nargs="+", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = ("train", "valid", "test")
    original = {name: set((args.source / f"{name}.txt").read_text().splitlines())
                for name in names}
    original_union = set().union(*original.values())
    assert len(original_union) == sum(map(len, original.values()))
    result = {"source_statement_count": len(original_union), "runs": {}}
    for seed in args.seeds:
        folder = args.split_root / f"tern_fbauto_resplit_{seed}"
        manifest = json.loads((folder / "resplit_manifest.json").read_text())
        assert manifest["seed"] == seed
        rows = {name: set((folder / f"{name}.txt").read_text().splitlines())
                for name in names}
        assert len(set().union(*rows.values())) == sum(map(len, rows.values()))
        assert set().union(*rows.values()) == original_union
        for name in names:
            assert digest(folder / f"{name}.txt") == manifest["split_sha256"][name]
            assert len(rows[name]) == len(original[name])
            assert relation_counts(rows[name]) == relation_counts(original[name])
        result["runs"][str(seed)] = {
            "split_counts": {name: len(rows[name]) for name in names},
            "source_test_overlap_in_new_test": len(rows["test"] & original["test"]),
            "source_valid_overlap_in_new_test": len(rows["test"] & original["valid"]),
            "source_train_overlap_in_new_test": len(rows["test"] & original["train"]),
            "disjoint_splits": True,
            "per_relation_counts_preserved": True,
            "union_matches_source": True,
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
