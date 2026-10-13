"""Two fine-tuning corpora on TinyStories' 8192-token vocabulary (data/tokenizer.json), for the fork-and-merge
experiment (triadic/README.md section 55): web text (FineWeb-Edu documents from the downloaded parquet shards,
data/fineweb-edu/raw) and bAbI question answering (data/chat/babi.jsonl, a question and its answer per document).
Each OUT/<name>/ gets train.bin and valid.bin (uint16, documents separated by <|endoftext|> = id 0), like data/.

  uv run --with pyarrow python -m triadic.fork_merge_data runs/fork-merge [--train 3M --valid 300K]
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from phase0 import web_data as W

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def babi_docs(split, seed=0):
    """bAbI dialogues as plain text, in lists of 1000; split 'train' = all but every 20th line (shuffled order),
    'valid' = every 20th."""
    lines = (DATA / "chat" / "babi.jsonl").read_text().splitlines()
    keep = [ln for i, ln in enumerate(lines) if (i % 20 == 0) == (split == "valid")]
    random.Random(seed).shuffle(keep)
    for i in range(0, len(keep), 1000):
        out = []
        for ln in keep[i:i + 1000]:
            m = json.loads(ln)["messages"]
            out.append(W.doc(m[0]["content"] + "\n" + m[1]["content"]))
        yield out


def web_docs(split):
    """FineWeb-Edu documents: train from shard 0, valid from shard 3 (any downloaded shard other than train's)."""
    yield from W.parquet_docs(DATA / "fineweb-edu" / "raw" / f"shard_{0 if split == 'train' else 3:05d}.parquet",
                              "text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", default="3M")
    ap.add_argument("--valid", default="300K")
    a = ap.parse_args()
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    for name, docs in (("web", web_docs), ("babi", babi_docs)):
        d = Path(a.out) / name
        d.mkdir(parents=True, exist_ok=True)
        for split, n in (("train", W.count(a.train)), ("valid", W.count(a.valid))):
            W.encode(tok, docs(split), d / f"{split}.bin", n, f"{name} {split}")


if __name__ == "__main__":
    main()
