"""Create a preregistered relation-stratified FB-AUTO resplit for Tern and RAM.

The official corpus is fixed by SHA-256. Within each relation, shuffle the
pooled statements, then preserve its original train/valid/test counts.
No model training or evaluation occurs here.
"""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SOURCE_COMMIT = "fb4de01ef1a8d26ce372e9c73b932b9928b6876b"
SOURCE_SHA256 = {
    "train": "8750f564c12e53c7fceabfeae6db67b86e47d42a90094b1520d4f9eb9752e5f9",
    "valid": "6609669a39e452b5558945e91b6abcb928d917e60f881e7b83ae9979a984f3fb",
    "test": "c205efba644b26f1a8834204b04ecf4e4b42f630111ecd0bf15827b31ee2c08d",
}
SPLITS = ("train", "valid", "test")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resplit(source: Path, output: Path, seed: int) -> dict:
    by_relation = defaultdict(list)
    original_counts = defaultdict(Counter)
    all_rows = []
    for split in SPLITS:
        path = source / f"{split}.txt"
        assert sha256(path) == SOURCE_SHA256[split], f"unexpected source: {path}"
        rows = path.read_text().splitlines()
        for row in rows:
            relation = row.split("\t", 1)[0]
            by_relation[relation].append(row)
            original_counts[relation][split] += 1
        all_rows.extend(rows)
    assert len(all_rows) == len(set(all_rows)), "duplicate source statements"
    output.mkdir(parents=True, exist_ok=True)
    for name in ("entity.txt", "relation.txt"):
        (output / name).write_bytes((source / name).read_bytes())
    shuffled = {split: [] for split in SPLITS}
    rng = random.Random(seed)
    for relation in sorted(by_relation):
        rows = by_relation[relation][:]
        rng.shuffle(rows)
        cursor = 0
        for split in SPLITS:
            count = original_counts[relation][split]
            shuffled[split].extend(rows[cursor:cursor + count])
            cursor += count
        assert cursor == len(rows)
    for split in SPLITS:
        rng.shuffle(shuffled[split])
        (output / f"{split}.txt").write_text("\n".join(shuffled[split]) + "\n")
    assert all(len(shuffled[s]) == sum(original_counts[r][s] for r in original_counts)
               for s in SPLITS)
    assert set(all_rows) == set().union(*(set(shuffled[s]) for s in SPLITS))
    manifest = {
        "source": "https://github.com/liuyuaa/RAM",
        "source_commit": SOURCE_COMMIT,
        "source_sha256": SOURCE_SHA256,
        "seed": seed,
        "method": "relation-stratified shuffle preserving original per-relation split counts",
        "split_counts": {s: len(shuffled[s]) for s in SPLITS},
        "split_sha256": {s: sha256(output / f"{s}.txt") for s in SPLITS},
        "entity_sha256": sha256(output / "entity.txt"),
        "relation_sha256": sha256(output / "relation.txt"),
    }
    (output / "resplit_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(resplit(args.source, args.output, args.seed), indent=2))
