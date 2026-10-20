"""The combined post-training mix (one run: long context, knowledge, reasoning, chat, images, replay): a VLM data dir
for examples/hybrid_int_train.tern (train / valid .bin + .mask.bin + .img.bin, the feature store's links).

Sources (whole documents, each ending with <|endoftext|>, shuffled together; default token budgets, --scale
multiplies them):

    books      10M  Project Gutenberg books (data/mix/tokens/train.gutenberg.bin): random 16384-token spans, for 4k windows
    code        2M  Python files (data/mix/tokens/train.python.bin)
    textbooks   8M  nampdn-ai/tiny-textbooks (the `textbook` field; --textbooks PARQUET)
    cot         6M  phase0/cot_data.py problems with their traces in the think markers (assistant-masked)
    chat        6M  data/sft-mix documents (SmolTalk chat + pretraining text, their masks)
    image       4M  data/vlm/stage2 LLaVA conversations with their feature rows
    pretrain    4M  FineWeb-Edu / Wikipedia / Cosmopedia documents (data/mix/tokens)

Masks: books, code, textbooks, pretrain fully trained; cot / chat / image their assistant turns. Valid: about
--valid tokens of each source's held-out documents (the gutenberg / python / fineweb-edu valid files, the textbooks'
test split, cot problems of another seed, sft-mix valid, stage 2 valid).

    uv run --with pyarrow python -m phase0.post_mix --out data/post-v4
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TOK = DATA / "mix" / "tokens"
TB = Path.home() / ".cache/huggingface/hub/datasets--nampdn-ai--tiny-textbooks/snapshots/" \
    "1f88d0fe47109c17de0671cd8b8f2659f0a1c1ef/tiny-textbooks"
BUDGET = dict(books=10_000_000, code=2_000_000, textbooks=8_000_000, cot=6_000_000, chat=6_000_000,
              image=4_000_000, pretrain=4_000_000)


def split_docs(ids, *arrs):
    ends = np.flatnonzero(ids == 0) + 1
    starts = np.r_[0, ends[:-1]]
    return [tuple(x[a:b] for x in (ids,) + arrs) for a, b in zip(starts, ends)]


def token_docs(path, n, rng):
    """Whole documents of a token file from a random offset, about n tokens, mask 1."""
    from .sft_data import pretrain_docs
    return [(d, np.ones(len(d), np.uint8)) for d in pretrain_docs(path, n, rng)]


def spans(path, n, rng, length=16384):
    """Random contiguous spans of `length` tokens (book text: long documents, a span may cross a book's end), about n
    tokens, each closed with <|endoftext|>, mask 1."""
    ids = np.memmap(path, dtype=np.uint16, mode="r")
    out, k = [], 0
    while k < n:
        L = min(length, n - k + 1)
        o = int(rng.integers(0, len(ids) - L))
        d = np.append(np.asarray(ids[o:o + L - 1]), np.uint16(0))
        out.append((d, np.ones(len(d), np.uint8)))
        k += len(d)
    return out


def take(docs, n, rng):
    """A random subset of (ids, mask, ...) documents totalling about n tokens."""
    out, k = [], 0
    for i in rng.permutation(len(docs)):
        if k >= n:
            break
        out.append(docs[i])
        k += len(docs[i][0])
    return out


def textbook_docs(tok, parquet, n, rng):
    import pyarrow.parquet as pq
    texts = pq.read_table(parquet, columns=["textbook"]).column("textbook").to_pylist()
    out, k = [], 0
    for i in rng.permutation(len(texts)):
        if k >= n:
            break
        ids = np.array(tok.encode(texts[i], add_special_tokens=False).ids + [0], np.uint16)
        out.append((ids, np.ones(len(ids), np.uint8)))
        k += len(ids)
    return out


def cot_docs(tok, n, seed):
    from . import cot_data as CD
    from .sft_data import chat_mask
    out, k = [], 0
    for _, q, t, ans in CD.problems(10 ** 7, seed):
        if k >= n:
            break
        ids = CD.encode_conv(tok, CD.conversation(q, t, ans))
        out.append((ids, chat_mask(ids)))
        k += len(ids)
    return out


def masked_dir(d, split):
    return split_docs(np.fromfile(d / f"{split}.bin", np.uint16), np.fromfile(d / f"{split}.mask.bin", np.uint8))


def gather(tok, split, budget, rng, a):
    """{source: [(ids, mask, rows), ...]} for one split."""
    tr = split == "train"
    src = {}
    src["books"] = spans(TOK / f"{split}.gutenberg.bin", budget["books"], rng)
    src["code"] = token_docs(TOK / f"{split}.python.bin", budget["code"], rng)
    src["textbooks"] = textbook_docs(tok, Path(a.textbooks) / f"{'train' if tr else 'test'}-00000-of-00001.parquet",
                                     budget["textbooks"], rng)
    src["cot"] = cot_docs(tok, budget["cot"], a.seed + (0 if tr else 10 ** 6))
    src["chat"] = take(masked_dir(DATA / "sft-mix", split), budget["chat"], rng)
    s2 = DATA / "vlm" / "stage2"
    img = split_docs(np.fromfile(s2 / f"{split}.bin", np.uint16), np.fromfile(s2 / f"{split}.mask.bin", np.uint8),
                     np.fromfile(s2 / f"{split}.img.bin", "<i4"))
    src["image"] = take(img, budget["image"], rng)
    pre = []
    for name, frac in (("fineweb-edu", 0.5), ("wikipedia", 0.25), ("cosmopedia", 0.25)):
        pre += token_docs(TOK / f"{split}.{name}.bin", int(budget["pretrain"] * frac), rng)
    src["pretrain"] = pre
    return {k: [d if len(d) == 3 else (d[0], d[1], np.full(len(d[0]), -1, np.int32)) for d in v]
            for k, v in src.items()}


def write(out, name, src, rng):
    docs = [d for v in src.values() for d in v]
    order = rng.permutation(len(docs))
    cat = lambda k: np.concatenate([docs[i][k] for i in order])  # noqa: E731
    ids, m, r = cat(0).astype(np.uint16), cat(1).astype(np.uint8), cat(2).astype("<i4")
    ids.tofile(out / f"{name}.bin")
    m.tofile(out / f"{name}.mask.bin")
    r.tofile(out / f"{name}.img.bin")
    return dict(tokens=int(len(ids)), trained=int(m.sum()), image_tokens=int((r >= 0).sum()), docs=len(docs),
                sources={k: dict(docs=len(v), tokens=int(sum(len(d[0]) for d in v))) for k, v in src.items()})


def main(argv=None):
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(DATA / "post-v4"))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--valid", type=int, default=40_000, help="valid tokens per source")
    ap.add_argument("--textbooks", default=str(TB))
    ap.add_argument("--seed", type=int, default=4)
    a = ap.parse_args(argv)
    tok = Tokenizer.from_file(str(DATA / "mix" / "tokenizer.json"))
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(seed=a.seed, scale=a.scale, doc=__doc__.split("\n\n")[1])
    meta["train"] = write(out, "train", gather(tok, "train", {k: int(v * a.scale) for k, v in BUDGET.items()}, rng, a),
                          rng)
    meta["valid"] = write(out, "valid", gather(tok, "valid", {k: a.valid for k in BUDGET}, rng, a), rng)
    s2 = DATA / "vlm" / "stage2"
    for f in ("feats.i8", "feats.unit", "feats.npy"):
        if not (out / f).exists():
            os.symlink(os.path.relpath(os.path.realpath(s2 / f), out), out / f)
    (out / "tokenizer.json").write_bytes((DATA / "mix" / "tokenizer.json").read_bytes())
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("train", "valid")}, indent=1))


if __name__ == "__main__":
    main()
