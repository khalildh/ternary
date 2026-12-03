"""Pin and tokenize a small TinyStories sample for the Tern memory probe.

Only data preparation and decoding happen in Python. Training and evaluation
of the associative memory happen in Tern.
"""
import argparse
import hashlib
import json
from pathlib import Path

import requests
from transformers import AutoTokenizer

DATASET = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
TOKENIZER = "openai-community/gpt2"
TOKENIZER_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def fetch(split, count):
    # Read a bounded range from the pinned source text. The datasets-server
    # row API is sometimes unavailable; these files are the source material.
    name = "TinyStoriesV2-GPT4-" + ("train" if split == "train" else "valid") + ".txt"
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}"
    size = max(1048575, count * 2048)
    response = requests.get(url, headers={"Range": f"bytes=0-{size}"}, timeout=90)
    response.raise_for_status()
    if response.status_code != 206:
        raise ValueError("Source server ignored the bounded byte range")
    raw = response.content.rsplit(b"<|endoftext|>", 1)[0]
    rows = [part.decode("utf-8").strip() for part in raw.split(b"<|endoftext|>")]
    # The pinned valid.txt begins with the tail of a story. Ignore that
    # fragment so every evaluation prompt starts at a story boundary.
    if split == "validation":
        rows = rows[1:]
    if len(rows) < count:
        raise ValueError(f"Only {len(rows)} complete {split} stories in range")
    return rows[:count]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-stories", type=int, default=256)
    p.add_argument("--valid-stories", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=256)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION,
                                         use_fast=True, trust_remote_code=False)
    files = {}
    for split, count in (("train", args.train_stories), ("valid", args.valid_stories)):
        rows = fetch("train" if split == "train" else "validation", count)
        lines = [" ".join(str(i) for i in tok.encode(text, add_special_tokens=False)[:args.max_tokens])
                 for text in rows]
        path = args.output / f"{split}.tokens"
        path.write_text("\n".join(lines) + "\n")
        files[split] = {"stories": count, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "tokens": sum(len(line.split()) for line in lines)}
    (args.output / "manifest.json").write_text(json.dumps({
        "dataset": DATASET, "dataset_revision": REVISION,
        "tokenizer": TOKENIZER, "tokenizer_revision": TOKENIZER_REVISION,
        "source": "bounded byte range from pinned raw text files",
        "max_tokens": args.max_tokens, "files": files}, indent=2) + "\n")


if __name__ == "__main__":
    main()
