"""The next pretraining's tokenizer (docs/next_pretraining.md, "The tokenizer: a 3^11-token BPE"): a byte-level BPE
of exactly 3^11 = 177,147 tokens with the DeepSeek-style split pre-tokenizer (single digits; tern/std/bpe.tern split
mode), nested on the current tokenizer (data/mix/tokenizer.json: its 32,768 ids and merges come first, unchanged), and
a small uint32 data dir in the trainer's format for a first real test.

Stages (each reuses the previous ones' output):

  text     the sources beyond data/mix/text as <|endoftext|>-separated text in data/next/text/<name>.{train,valid}.txt:
           wiki_es / _fr / _de / _pt / _it (Wikipedia, the pile-v5 shards in data/raw-pile/hf), europarl (the
           non-English side of the 5 Europarl pairs, 40 sentences per document), pile (pile-v5's cached sources in
           data/raw-pile/cache, decoded with the 32k tokenizer: reasoning, chat, dictionaries, translations, ...;
           tern_code left out), tern (this repository's *.tern files and docs/LANGUAGE.md, ~10 % held out by path
           as phase0/pile_v5.py does)
  sample   the tokenizer's training text data/next/tmp/tok_sample.txt: SAMPLE_MB of each source's train text from its
           start (the chat template's special tokens become newlines: they are atomic tokens)
  train    examples/train_tokenizer.tern on the sample: 177147 tokens, split1, init data/mix/tokenizer.json, the special
           tokens of data/mix at the same ids with <|reserved_2|> (id 9) renamed <|back|> -> data/next/tokenizer.json
  report   bytes per token on every source's held-out text (the new tokenizer and the 32k one), how numbers tokenize,
           the vocabulary's use (tokens seen >= N times in the build's train.bin) -> data/next/report.json
  build    data/next-small: SHARES of --tokens tokens (default 80M) from each source's train text after the tokenizer
           sample where there is enough of it, documents interleaved as phase0/mix_data.py does (train.bin, valid.bin,
           valid_<source>.bin), uint32 ids, meta.json with "dtype": "uint32"

    uv run --with pyarrow python -m phase0.next_vocab text
    uv run python -m phase0.next_vocab sample
    uv run python -m phase0.next_vocab train
    uv run python -m phase0.next_vocab build
    uv run python -m phase0.next_vocab report

Python, not tern: parquet (pyarrow), decoding the pile-v5 caches with HF tokenizers, and spawning the tern programs
(the trainer and the encoder are tern: examples/train_tokenizer.tern, examples/tokenize.tern).
"""

import argparse
import json
import os
import random
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from ternary.corpus import DATA_DIR, EOT, dtype_for_vocab, read_tokens, write_tokens
from ternary.paths import ROOT
from . import mix_data as M
from .web_data import count, tern_binary

OUT = DATA_DIR / "next"
SMALL = DATA_DIR / "next-small"
OLD_TOK = DATA_DIR / "mix" / "tokenizer.json"
RAW = DATA_DIR / "raw-pile"
VOCAB = 3 ** 11
EOT_B = EOT.encode()
# data/mix's special tokens at the same ids, <|reserved_2|> (id 9) as the backspace token
SPECIALS = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|think|>", "<|/think|>", "<|reserved_0|>",
            "<|reserved_1|>", "<|back|>", *(f"<|reserved_{i}|>" for i in range(3, 10))]
LANGS = ["es", "fr", "de", "pt", "it"]
WIKI = dict(es="20231101.es/train-00010-of-00013.parquet", fr="20231101.fr/train-00016-of-00017.parquet",
            de="20231101.de/train-00019-of-00020.parquet", pt="20231101.pt/train-00002-of-00006.parquet",
            it="20231101.it/train-00009-of-00010.parquet")
MIX = ["fineweb-edu", "python", "math", "cosmopedia", "wikipedia", "gutenberg", "tinystories", "chat"]
EXTRA = [*(f"wiki_{l}" for l in LANGS), "europarl", "pile", "tern"]
# the tokenizer's training text: MB of each source
SAMPLE_MB = {"fineweb-edu": 300, "python": 210, "math": 180, "cosmopedia": 120, "wikipedia": 120, "gutenberg": 90,
             "tinystories": 30, "chat": 90, **{f"wiki_{l}": 45 for l in LANGS}, "europarl": 45, "pile": 150,
             "tern": 4}
# the small data dir: shares of its train tokens
SHARES = {"fineweb-edu": 0.22, "python": 0.14, "math": 0.13, "cosmopedia": 0.08, "wikipedia": 0.06,
          "gutenberg": 0.05, "tinystories": 0.02, "chat": 0.06, **{f"wiki_{l}": 0.016 for l in LANGS},
          "europarl": 0.02, "pile": 0.128, "tern": 0.012}
assert abs(sum(SHARES.values()) - 1) < 1e-9 and set(SHARES) == set(SAMPLE_MB) == set(MIX + EXTRA)
NOTES = {
    **{f"wiki_{l}": f"Wikipedia ({l}) 2023-11-01, one pile-v5 shard (wikimedia/wikipedia {WIKI[l]}); the first "
                    "~1 MB of articles held out" for l in LANGS},
    "europarl": "Europarl v7 (Helsinki-NLP/europarl), the non-English side of en-es / en-fr / de-en / en-pt / en-it, "
                "40 consecutive sentences per document; the first 30 documents of each pair held out",
    "pile": "pile-v5's sources (phase0/pile_v5.py; data/raw-pile/cache/*.{train,valid}.bin) decoded with the 32k "
            "tokenizer, all but tern_code, documents shuffled together (chat items in the chat template)",
    "tern": "this repository's *.tern files and docs/LANGUAGE.md (each a document headed by its path); ~10 % of the "
            "files held out by a hash of the path (phase0/pile_v5.py held_out)",
}


def path_of(split, name):
    return M.path_of(split, name) if name in MIX else OUT / "text" / f"{name}.{split}.txt"


def write_docs(path, docs):
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            d = d.replace(EOT, " ").strip()
            if d:
                f.write(d + EOT)
                n += 1
    return n


# ---------------------------------------------------------------- text

def parquet_texts(path, column, batch=1024):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    for b in f.iter_batches(batch_size=batch, columns=[column]):
        yield from b.column(0).to_pylist()


def text_wiki(lang, max_mb=60, valid_mb=1):
    docs = (t for t in parquet_texts(RAW / "hf" / "wikimedia" / "wikipedia" / WIKI[lang], "text") if len(t) >= 500)
    valid, train, nb = [], [], 0
    for t in docs:
        if nb < valid_mb << 20:
            valid.append(t)
        else:
            train.append(t)
        nb += len(t.encode())
        if nb >= (valid_mb + max_mb) << 20:
            break
    return train, valid


def text_europarl(per_doc=40, valid_docs=30, max_mb=12):
    train, valid = [], []
    for l in LANGS:
        pair = "-".join(sorted(["en", l]))
        d = RAW / "hf" / "Helsinki-NLP" / "europarl" / pair
        sents, docs, nb = [], [], 0
        for tr in parquet_texts(next(d.glob("*.parquet")), "translation"):
            sents.append(tr[l])
            nb += len(tr[l].encode()) + 1
            if len(sents) == per_doc:
                docs.append("\n".join(sents))
                sents = []
                if nb >= max_mb << 20:
                    break
        valid += docs[:valid_docs]
        train += docs[valid_docs:]
    random.Random(1).shuffle(train)
    return train, valid


def text_pile():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(OLD_TOK))
    out = {}
    for split in ("train", "valid"):
        docs = []
        for f in sorted((RAW / "cache").glob(f"*.{split}.bin")):
            name = f.name.split(".")[0]
            if name == "tern_code":
                continue
            ids = np.fromfile(f, dtype=np.uint16)
            ends = np.flatnonzero(ids == 0)
            starts = np.concatenate([[0], ends[:-1] + 1])
            pieces = [ids[s:e].tolist() for s, e in zip(starts, ends) if e > s]
            docs += tok.decode_batch(pieces, skip_special_tokens=False)
        random.Random(2).shuffle(docs)
        out[split] = docs
    return out["train"], out["valid"]


def text_tern():
    from .pile_v5 import file_text, held_out, repo_tern_files
    files = repo_tern_files()
    train = [file_text(f) for f in files if not held_out(f) or f == "docs/LANGUAGE.md"]
    valid = [file_text(f) for f in files if held_out(f) and f != "docs/LANGUAGE.md"]
    return train, valid


def text(a):
    (OUT / "text").mkdir(parents=True, exist_ok=True)
    jobs = {**{f"wiki_{l}": (lambda l=l: text_wiki(l)) for l in LANGS}, "europarl": text_europarl, "pile": text_pile,
            "tern": text_tern}
    for name, fn in jobs.items():
        if path_of("train", name).exists() and not a.force:
            continue
        t0 = time.time()
        train, valid = fn()
        nt, nv = write_docs(path_of("train", name), train), write_docs(path_of("valid", name), valid)
        print(f"  {name}: train {path_of('train', name).stat().st_size / 1e6:.1f} MB / {nt} docs, valid "
              f"{path_of('valid', name).stat().st_size / 1e6:.2f} MB / {nv} docs, {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- sample

def take(path, n_bytes, skip=0, plain=False):
    """Documents of an <|endoftext|>-separated file from byte `skip` (whole documents) until n_bytes: (docs as bytes,
    the file offset after the last one)."""
    sp = re.compile("|".join(re.escape(t) for t in M.SPECIALS).encode())
    out, nb, pos = [], 0, 0
    for d in M.text_docs(path):
        b = d.encode()
        pos += len(b) + len(EOT_B)
        if pos <= skip or not b.strip():
            continue
        if plain:
            b = sp.sub(b"\n", b).strip()
        out.append(b)
        nb += len(b)
        if nb >= n_bytes:
            break
    return out, pos


def sample(a):
    (OUT / "tmp").mkdir(parents=True, exist_ok=True)
    taken = {}
    with open(OUT / "tmp" / "tok_sample.txt", "wb") as f:
        for name, mb in SAMPLE_MB.items():
            docs, pos = take(path_of("train", name), mb << 20, plain=True)
            for b in docs:
                f.write(b + EOT_B)
            taken[name] = dict(bytes=sum(map(len, docs)), offset=pos)
            print(f"  {name}: {taken[name]['bytes'] / 1e6:.1f} MB", flush=True)
    (OUT / "tmp" / "tok_sample.json").write_text(json.dumps(taken, indent=1))
    print(f"sample: {(OUT / 'tmp' / 'tok_sample.txt').stat().st_size / 1e6:.0f} MB")


# ---------------------------------------------------------------- train

def train(a):
    exe = tern_binary("train_tokenizer")
    OUT.mkdir(parents=True, exist_ok=True)
    txt, out = OUT / "tmp" / "tok_sample.txt", OUT / "tokenizer.json"
    t0 = time.time()
    r = subprocess.run(["/usr/bin/time", "-l", str(exe), str(txt), str(out), str(a.vocab), str(a.workers), "0",
                        ",".join(SPECIALS), a.pre, str(OLD_TOK) if a.nested else ""], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stdout[-1000:] + r.stderr[-2000:])
    m = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
    info = dict(seconds=round(time.time() - t0, 1), peak_gb=round(int(m.group(1)) / 1e9, 2) if m else None,
                vocab=a.vocab, pre=a.pre, nested="data/mix/tokenizer.json" if a.nested else None,
                sample_bytes=txt.stat().st_size, stdout=r.stdout.strip())
    (OUT / "train.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


# ---------------------------------------------------------------- build

def build(a):
    tok = OUT / "tokenizer.json"
    total = count(a.tokens)
    SMALL.mkdir(parents=True, exist_ok=True)
    tmp = SMALL / "tmp"
    tmp.mkdir(exist_ok=True)
    taken = json.loads((OUT / "tmp" / "tok_sample.json").read_text())
    fmt = dtype_for_vocab(M.vocab_size(tok))                               # trit11 for the 3^11 vocabulary
    (SMALL / "meta.json").write_text(json.dumps(dict(dtype=fmt)))          # (the token files' format, first)
    tr, va, src = {}, {}, {}
    bpt_guess = 5.0
    for name, share in SHARES.items():
        want = int(total * share * bpt_guess * 1.1) + (1 << 20)
        skip = taken[name]["offset"]
        size = path_of("train", name).stat().st_size
        if size - skip < want:
            skip = 0                     # not enough text after the tokenizer's sample: reuse it
        docs, _ = take(path_of("train", name), want, skip=skip)
        txt = tmp / f"{name}.train.txt"
        with open(txt, "wb") as f:
            for b in docs:
                f.write(b + EOT_B)
        t0 = time.time()
        tr[name] = M.tokenize(tok, txt, tmp / f"train.{name}.bin", a.workers)
        va[name] = M.tokenize(tok, path_of("valid", name), tmp / f"valid.{name}.bin", a.workers)
        src[name] = dict(text_bytes=txt.stat().st_size, from_byte=skip, tokenized_tokens=len(tr[name]),
                         note=NOTES.get(name, M.SOURCES.get(name, {}).get("note")))
        txt.unlink()
        print(f"  {name}: {len(tr[name]) / 1e6:.1f}M tokens from {src[name]['text_bytes'] / 1e6:.0f} MB "
              f"(after byte {skip}), valid {len(va[name]) / 1e6:.2f}M, {time.time() - t0:.0f}s", flush=True)
    names = list(SHARES)
    rng = np.random.default_rng(a.seed)
    parts = [M.pick(*M.doc_bounds(tr[n]), int(total * SHARES[n]), rng) for n in names]
    n_train = M.write_mix(SMALL / "train.bin", [tr[n] for n in names], M.interleave(parts, rng))
    vparts = [M.pick(*M.doc_bounds(va[n]), int(count(a.valid_tokens) * SHARES[n]), rng) for n in names]
    n_valid = M.write_mix(SMALL / "valid.bin", [va[n] for n in names], M.interleave(vparts, rng))
    for k, n in enumerate(names):
        write_tokens(SMALL / f"valid_{n}.bin", np.asarray(va[n]))
        ntr = int((parts[k][1] - parts[k][0]).sum())
        src[n].update(train_tokens=ntr, train_docs=len(parts[k][0]), share=round(ntr / n_train, 4),
                      target_share=SHARES[n], valid_tokens=len(va[n]))
    (SMALL / "tokenizer.json").write_bytes(tok.read_bytes())
    meta = dict(source="next-small", encoder="tern", dtype=fmt, vocab_size=M.vocab_size(tok),
                special_tokens={t["content"]: t["id"] for t in json.loads(tok.read_text())["added_tokens"]},
                train_tokens=n_train, valid_tokens=n_valid, seed=a.seed, sources=src,
                valid_files={n: f"valid_{n}.bin" for n in names},
                layout="train.bin / valid.bin: documents (each ending with <|endoftext|> = 0) of all sources, "
                       "stratified-shuffled as data/mix (phase0/mix_data.py); valid_<source>.bin: all of a source's "
                       f"held-out documents; {fmt} ids (the 3^11 tokenizer of data/next; ternary/corpus.py)")
    (SMALL / "meta.json").write_text(json.dumps(meta, indent=1))
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    print(f"next-small: {n_train / 1e6:.1f}M train, {n_valid / 1e6:.2f}M valid tokens")


# ---------------------------------------------------------------- report

NUMBER_TEXT = "In 1987, 3.14159 of 1,234,567 apples cost $12.50 (x2 = 0.25e-3); call 555-0199 at 10:45."


def report(a):
    from tokenizers import Tokenizer
    tok = OUT / "tokenizer.json"
    tmp = OUT / "tmp"
    rep = {}
    bpt = {}
    for name in [*MIX, *EXTRA]:
        va = path_of("valid", name)
        row = {}
        for label, p in (("next", tok), ("mix32k", OLD_TOK)):
            ids = M.tokenize(p, va, tmp / f"v_{label}_{name}.bin", a.workers)
            nt, nd = M.doc_stats(np.asarray(ids))
            row[label] = round((va.stat().st_size - nd * len(EOT_B)) / nt, 3)
            os.unlink(tmp / f"v_{label}_{name}.bin")
        row["gain"] = round(row["next"] / row["mix32k"] - 1, 3)
        bpt[name] = row
        print(f"  {name:12s} bytes/token {row['next']:.3f} vs {row['mix32k']:.3f} ({100 * row['gain']:+.1f} %)",
              flush=True)
    rep["bytes_per_token"] = bpt
    new, old = Tokenizer.from_file(str(tok)), Tokenizer.from_file(str(OLD_TOK))
    rep["numbers"] = {"text": NUMBER_TEXT, "next": [new.decode([i]) for i in new.encode(NUMBER_TEXT).ids],
                      "mix32k": [old.decode([i]) for i in old.encode(NUMBER_TEXT).ids]}
    vocab = json.loads(tok.read_text())["model"]["vocab"]
    from tokenizers import decoders
    dec = decoders.ByteLevel()
    digit_tokens = [s for s in vocab if any(c.isdigit() for c in dec.decode([s]))]
    rep["tokens_with_digits"] = dict(total=len(digit_tokens), from_32k=sum(vocab[s] < 32768 for s in digit_tokens),
                                     new=[s for s in digit_tokens if vocab[s] >= 32768][:50])
    if (SMALL / "train.bin").exists():
        ids = np.asarray(read_tokens(SMALL / "train.bin"))
        c = np.bincount(ids, minlength=VOCAB)
        rep["usage"] = dict(sample="data/next-small/train.bin", tokens=len(ids),
                            share_seen_at_least={str(n): round(float(np.mean(c >= n)), 4)
                                                 for n in (1, 10, 50, 100, 1000)},
                            old_ids_unseen=int(np.sum(c[17:32768] == 0)), new_ids_unseen=int(np.sum(c[32768:] == 0)))
        print(json.dumps(rep["usage"], indent=1))
    print("numbers:", rep["numbers"])
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["text", "sample", "train", "build", "report"])
    p.add_argument("--vocab", type=int, default=VOCAB)
    p.add_argument("--pre", default="split1", help="train: bytelevel, split1 (single digits) or split3")
    p.add_argument("--no-nested", dest="nested", action="store_false", help="train: not from data/mix's tokenizer")
    p.add_argument("--tokens", default="80M", help="build: train.bin tokens")
    p.add_argument("--valid-tokens", default="2M", help="build: mixed valid.bin tokens")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    dict(text=text, sample=sample, train=train, build=build, report=report)[a.stage](a)


if __name__ == "__main__":
    main()
