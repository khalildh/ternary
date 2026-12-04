"""Pack exact sparse-candidate membership for every training target position.

The output has one row per token in train.bin, including story separators.
Each row is ceil(vocab/16) little-endian uint16 words. Early story tokens and
separators use the full vocabulary; positions >=16 use exactly the union of
the sparse index's relative-position postings. No candidate is truncated.
"""
import argparse
import hashlib
import json
import sys
from array import array
from collections import defaultdict
from pathlib import Path

LAGS = (1, 2, 3, 4, 8, 16, 32, 64, 128, 256)


def features(story, pos, vocab):
    found = [lag * vocab + story[pos - lag] for lag in LAGS if lag <= pos]
    if pos >= 2:
        found.append(15000000 + story[pos - 2] * vocab + story[pos - 1])
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    args = p.parse_args()
    meta = json.loads((args.data / "mapping.json").read_text())
    vocab = meta["vocabulary_size"]
    words = (vocab + 15) // 16
    stories = [[int(x) for x in line.split()] for line in
               (args.data / "train.compact.tokens").read_text().splitlines()]
    postings = defaultdict(set)
    for story in stories:
        for pos in range(2, len(story)):
            for feature in features(story, pos, vocab):
                postings[feature].add(story[pos])
    links = sum(map(len, postings.values()))
    full = array("H", [65535] * words)
    full[-1] = (1 << (vocab % 16)) - 1 if vocab % 16 else 65535
    packed = array("H")
    sizes = []
    for story in stories:
        for pos, target in enumerate(story):
            if pos < 16:
                packed.extend(full)
                continue
            choices = set()
            for feature in features(story, pos, vocab):
                choices.update(postings.get(feature, ()))
            if target not in choices:
                raise ValueError(f"training target omitted at story position {pos}")
            row = array("H", [0]) * words
            for token in choices:
                row[token // 16] |= 1 << (token % 16)
            packed.extend(row)
            sizes.append(len(choices))
        packed.extend(full)  # separator target, never in the sparse index
    if sys.byteorder != "little":
        packed.byteswap()
    path = args.data / "train_candidates.u16"
    path.write_bytes(packed.tobytes())
    manifest = {"vocabulary_size": vocab, "mask_words_per_row": words,
                "mask_rows": len(packed) // words, "index_links": links,
                "trained_positions": len(sizes), "candidate_min": min(sizes),
                "candidate_mean": sum(sizes) / len(sizes), "candidate_max": max(sizes),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (args.data / "candidate_masks.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
