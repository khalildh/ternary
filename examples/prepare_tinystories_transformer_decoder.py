"""Compact the fixed TinyStories probe tokens for a small Tern transformer.

Zero is unknown, one is the story separator, and observed GPT-2 IDs start at
two. The sparse index and transformer use the same injective map on train IDs.
"""
import argparse
import hashlib
import json
import sys
from array import array
from pathlib import Path


def read_stories(path):
    return [[int(token) for token in line.split()] for line in path.read_text().splitlines()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train = read_stories(args.source / "train.tokens")
    valid = read_stories(args.source / "valid.tokens")
    original_ids = sorted({token for story in train for token in story})
    remap = {token: i + 2 for i, token in enumerate(original_ids)}
    files = {}
    for name, stories in (("train", train), ("valid", valid)):
        compact = [[remap.get(token, 0) for token in story] for story in stories]
        text = "\n".join(" ".join(map(str, story)) for story in compact) + "\n"
        token_path = args.output / f"{name}.compact.tokens"
        token_path.write_text(text)
        flat = array("H")
        for story in compact:
            flat.extend(story)
            flat.append(1)
        if sys.byteorder != "little":
            flat.byteswap()
        binary_path = args.output / f"{name}.bin"
        binary_path.write_bytes(flat.tobytes())
        files[name] = {"stories": len(stories), "tokens": sum(map(len, stories)),
                       "unknown_tokens": sum(token == 0 for story in compact for token in story),
                       "token_sha256": hashlib.sha256(token_path.read_bytes()).hexdigest(),
                       "binary_sha256": hashlib.sha256(binary_path.read_bytes()).hexdigest()}
    source_manifest = json.loads((args.source / "manifest.json").read_text())
    (args.output / "mapping.json").write_text(json.dumps({
        "unknown_id": 0, "separator_id": 1, "original_ids_at_offset_2": original_ids,
        "vocabulary_size": len(original_ids) + 2, "source_manifest": source_manifest,
        "files": files}, indent=2) + "\n")
    print(f"vocab={len(original_ids)+2} train={files['train']['tokens']} valid={files['valid']['tokens']} "
          f"valid_unknown={files['valid']['unknown_tokens']}")


if __name__ == "__main__":
    main()
