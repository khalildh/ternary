"""A small local corpus for CPU scaling checks when TinyStories / the mix corpus are not reachable (docs/research_q5_hybrid_pretrain.md).

Python source (the interpreter's stdlib and the venv's site-packages: code plus docstring / comment English) and the
repo's Markdown docs; one document per file, files hashed into train / valid (~5%). A byte-level BPE (phase0.data's)
of --vocab tokens; writes data/<name>/{tokenizer.json,train.bin,valid.bin} in phase0.data's corpus format, so every
trainer with --corpus <name> reads it.

usage: uv run python -m triadic.q5_corpus [--name pysrc] [--vocab 4096]
"""

import argparse
import hashlib
import sys
import sysconfig
from pathlib import Path

import numpy as np

from phase0.data import bpe_tokenizer
from ternary.corpus import DATA_DIR, EOT
from ternary.paths import ROOT


def files():
    roots = [Path(sysconfig.get_paths()["stdlib"]), Path(sysconfig.get_paths()["purelib"])]
    out = []
    for r in roots:
        out += sorted(p for p in r.rglob("*.py") if p.is_file())
    out += sorted(p for p in ROOT.rglob("*.md") if ".venv" not in p.parts and "data" not in p.parts)
    seen, uniq = set(), []
    for p in out:
        try:
            t = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        h = hashlib.sha1(t.encode()).hexdigest()
        if h in seen or len(t) < 200:
            continue
        seen.add(h)
        uniq.append((h, t.replace(EOT, "")))
    return uniq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pysrc")
    ap.add_argument("--vocab", type=int, default=4096)
    a = ap.parse_args()
    docs = files()
    valid = [t for h, t in docs if int(h[:4], 16) % 20 == 0]
    train = [t for h, t in docs if int(h[:4], 16) % 20 != 0]
    print(f"{len(train)} train / {len(valid)} valid files, {sum(map(len, train)) / 1e6:.1f} / "
          f"{sum(map(len, valid)) / 1e6:.1f} MB", file=sys.stderr)
    d = DATA_DIR / a.name
    d.mkdir(parents=True, exist_ok=True)
    tok = bpe_tokenizer(train, a.vocab, d / "tokenizer.json")
    eot = tok.token_to_id(EOT)
    rng = np.random.default_rng(0)
    for split, texts in (("train", train), ("valid", valid)):
        texts = [texts[i] for i in rng.permutation(len(texts))]
        ids = [i for enc in tok.encode_batch(texts) for i in (*enc.ids, eot)]
        np.asarray(ids, dtype=np.uint16).tofile(d / f"{split}.bin")
        print(f"{split}: {len(ids) / 1e6:.2f}M tokens", file=sys.stderr)


if __name__ == "__main__":
    main()
