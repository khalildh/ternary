"""Web-text pretraining corpora: download, train a BPE tokenizer, encode to data/<name>/{train,valid}.bin.

TinyStories (phase0/data.py) teaches a small model grammar and simple stories, but no facts, code, reasoning or
dialogue. Small open chat models (SmolLM2/3, OLMo, nanochat) pretrain on filtered web text instead, mostly
FineWeb-Edu (Common Crawl pages a classifier rated educational), then fine-tune on conversations (SmolTalk:
phase0/chat_data.py, phase0/finetune_chat.py). Corpora:

  fineweb-edu   karpathy/fineweb-edu-100b-shuffle (the corpus of nanochat): FineWeb-Edu, shuffled, in 1823 parquet
                shards of ~95 MB (~55M tokens). Training text comes from shards 0, 1, ... until --tokens; the
                validation text from the last shard (1822), as nanochat does.

The tokenizer is trained and the text tokenized in tern by default (--encoder tern): examples/train_tokenizer.tern
(examples/bpe_train.tern: HF's BpeTrainer step for step, the same tokenizer.json) and examples/tokenize.tern
(tern/std/bpe.tern: token for token the HF encoder, ~85 MB/s on 8 workers); tests/test_web_data.py. Python only
downloads and reads the parquet shards (tern has no networking or parquet decompression) and hands tern the text as
files of <|endoftext|>-separated documents. --encoder python uses HF `tokenizers` for both (other platforms).

The result is a corpus directory like data/ for TinyStories: tokenizer.json (byte-level BPE, <|endoftext|> = id 0,
the separator between documents and the chat harness's BOS), train.bin and valid.bin (uint16 ids up to 65536 tokens,
uint32 above: meta.json's "dtype"), and meta.json (source, shards, token counts, dtype). Downloaded shards stay in
data/<name>/raw/ (--keep-raw 0 deletes each one once encoded). Reading parquet needs pyarrow, which the project does
not depend on:

    uv run --with pyarrow python -m phase0.web_data fineweb-edu --tokens 300M --vocab-size 32768
    uv run python -m phase0.train --corpus fineweb-edu --run ternary-bitnet ...
    uv run python -m triadic.train_memory --corpus fineweb-edu ...
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from ternary.corpus import DTYPES, dtype_for_vocab, file_dtype, set_dtype

from ternary.paths import ROOT
from ternary.corpus import DATA_DIR, EOT

from .data import bpe_tokenizer

SOURCES = {
    "fineweb-edu": dict(
        repo="karpathy/fineweb-edu-100b-shuffle",
        url="https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/resolve/main/shard_{:05d}.parquet",
        shards=1823, column="text"),
}
BATCH_DOCS = 1024
_LIB = [ROOT / "examples" / "tinystories.tern", ROOT / "tern" / "std" / "bpe.tern",
        ROOT / "tern" / "std" / "unicode_classes.tern", ROOT / "tern" / "std" / "json.tern"]
PROGRAMS = {   # the tern programs web_data runs, with the sources they are built from
    "tokenize": [ROOT / "examples" / "tokenize.tern", *_LIB],
    "train_tokenizer": [ROOT / "examples" / "train_tokenizer.tern", ROOT / "examples" / "bpe_train.tern", *_LIB],
}
PIECE_BYTES = 256 << 20      # text handed to tern at a time
BYTES_PER_TOKEN = 5.0        # to size the last piece (FineWeb-Edu at 32768 tokens: ~4.6)


def count(s):
    """'300M' / '2.5B' / '100000' -> an int."""
    s = str(s).strip().upper()
    mult = {"K": 10 ** 3, "M": 10 ** 6, "B": 10 ** 9}.get(s[-1:], 1)
    return int(float(s[:-1] if mult > 1 else s) * mult)


def shard(name, i, raw):
    """The local path of shard i (downloaded once, through a .part file)."""
    path = raw / f"shard_{i:05d}.parquet"
    if not path.exists():
        raw.mkdir(parents=True, exist_ok=True)
        part, t0 = path.with_suffix(".part"), time.time()
        print(f"downloading {name} shard {i} ...", end="", flush=True)
        urllib.request.urlretrieve(SOURCES[name]["url"].format(i), part)
        part.rename(path)
        print(f" {path.stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f}s")
    return path


def parquet_docs(path, column):
    """Lists of documents (strings) of one parquet file, a batch at a time (never the whole file in memory)."""
    import pyarrow.parquet as pq
    for b in pq.ParquetFile(path).iter_batches(batch_size=BATCH_DOCS, columns=[column]):
        yield [d for t in b.column(0).to_pylist() if t and (d := doc(t))]


def doc(text):
    """A document as encoded: a literal <|endoftext|> in it becomes a space (it would split the document in tern's
    text files and become the separator token in HF's encoder), and surrounding whitespace is stripped (as for
    TinyStories, phase0/data.py)."""
    return text.replace(EOT, " ").strip()


def take_bytes(batches, n_bytes):
    """Documents of batches until n_bytes of text."""
    seen = 0
    for docs in batches:
        for d in docs:
            yield d
            seen += len(d)
            if seen >= n_bytes:
                return


def encode(tok, batches, out, n_tokens, label):
    """Encode lists of documents (each followed by <|endoftext|>) to a token file (its directory's dtype: uint16, or
    uint32 above 65536 tokens; ternary/corpus.py) until n_tokens; the count."""
    eot, n, dt = tok.token_to_id(EOT), 0, file_dtype(out)
    with open(out, "wb") as f:
        for docs in batches:
            ids = [i for enc in tok.encode_batch(docs) for i in (*enc.ids, eot)]
            ids = ids[:n_tokens - n]
            np.asarray(ids, dtype=dt).tofile(f)
            n += len(ids)
            print(f"\r{label}: {n / 1e6:.1f}M tokens", end="", flush=True)
            if n >= n_tokens:
                break
    print()
    return n


def native_ok():
    """The tern compiler targets ARM64 macOS."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


def tern_binary(name):
    """build/<name>: examples/<name>.tern compiled, unless the binary is newer than its sources."""
    from tern.compiler import build
    out, sources = ROOT / "build" / name, PROGRAMS[name]
    if not out.exists() or out.stat().st_mtime < max(p.stat().st_mtime for p in sources):
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"compiling {sources[0].relative_to(ROOT)} ...", flush=True)
        tmp = out.with_name(f"{out.name}.{os.getpid()}")      # (concurrent builds: each renames its own)
        build(sources[0].read_text(), str(tmp), str(sources[0]))
        tmp.replace(out)
    return out


def run_tern(name, *args):
    exe = tern_binary(name)
    r = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise SystemExit(f"{exe} failed ({r.returncode}): {r.stdout[-500:]}{r.stderr[-500:]}")
    return r.stdout


def train_tokenizer_tern(docs, vocab_size, out, workers=None):
    """bpe_tokenizer in tern (examples/train_tokenizer.tern): the same tokenizer.json, from an iterable of documents
    written to a text file first."""
    with tempfile.TemporaryDirectory() as tmp:
        txt = Path(tmp) / "text.txt"
        with open(txt, "w", encoding="utf-8") as t:
            for d in docs:
                t.write(d + EOT)
        run_tern("train_tokenizer", txt, out, vocab_size, workers or os.cpu_count() or 8)
    return Tokenizer.from_file(str(out))


def encode_tern(tok_path, batches, out, n_tokens, label, workers=None):
    """encode() in tern: documents are written to a text file in pieces (each followed by <|endoftext|>), which the
    compiled examples/tokenize.tern encodes; the pieces' tokens are appended to out until n_tokens."""
    workers = workers or os.cpu_count() or 8
    width = DTYPES[dtype_for_vocab(Tokenizer.from_file(str(tok_path)).get_vocab_size())]   # what tokenize.tern writes
    n, it, more = 0, iter(batches), True
    with tempfile.TemporaryDirectory() as tmp, open(out, "wb") as f:
        txt, piece = Path(tmp) / "piece.txt", Path(tmp) / "piece.bin"
        while more and n < n_tokens:
            want, nb = min(PIECE_BYTES, int((n_tokens - n) * BYTES_PER_TOKEN) + 1), 0
            with open(txt, "w", encoding="utf-8") as t:
                for docs in it:
                    for d in docs:
                        t.write(d + EOT)
                        nb += len(d) + len(EOT)
                    if nb >= want:
                        break
                else:
                    more = False
            if nb == 0:
                break
            run_tern("tokenize", tok_path, txt, piece, workers)
            ids = np.fromfile(piece, dtype=width)[:n_tokens - n]
            ids.astype(file_dtype(out)).tofile(f)
            n += len(ids)
            print(f"\r{label}: {n / 1e6:.1f}M tokens (tern)", end="", flush=True)
    print()
    return n


def build(out, train_batches, valid_batches, vocab_size=32768, tokens=300_000_000, valid_tokens=4_000_000,
          tokenizer_bytes=200_000_000, tokenizer=None, encoder="python"):
    """A corpus directory from document batches. train_batches / valid_batches: functions returning fresh iterators
    over lists of documents (the training text is read twice: a prefix for the tokenizer, then all of it).
    tokenizer: an existing tokenizer.json to use instead of training one. encoder: "python" (HF tokenizers) or "tern"
    (train_tokenizer_tern and encode_tern: the same tokenizer.json and tokens). Returns (train tokens, valid tokens)."""
    if not 256 < vocab_size <= 1 << 20:
        raise SystemExit(f"--vocab-size {vocab_size}: 257..2^20 (token files are uint16 up to 65536 tokens, uint32 above)")
    if vocab_size > 1 << 18 and encoder == "tern" and not tokenizer:
        raise SystemExit("--encoder tern: examples/bpe_train.tern trains at most 2^18 tokens; use --encoder python")
    out.mkdir(parents=True, exist_ok=True)
    set_dtype(out, dtype_for_vocab(vocab_size))
    if tokenizer:
        tok = Tokenizer.from_file(str(tokenizer))
        tok.save(str(out / "tokenizer.json"))
    else:
        t0 = time.time()
        train = train_tokenizer_tern if encoder == "tern" else bpe_tokenizer
        tok = train(take_bytes(train_batches(), tokenizer_bytes), vocab_size, out / "tokenizer.json")
        print(f"tokenizer ({encoder}): {tok.get_vocab_size()} tokens from {tokenizer_bytes / 1e6:.0f} MB "
              f"in {time.time() - t0:.0f}s")
    if tok.token_to_id(EOT) != 0 or tok.get_vocab_size() > np.iinfo(file_dtype(out / "train.bin")).max + 1:
        raise SystemExit(f"tokenizer: needs {EOT} = id 0 and at most {vocab_size} tokens")
    if encoder == "tern":
        enc = lambda batches, path, n, label: encode_tern(out / "tokenizer.json", batches, path, n, label)  # noqa: E731
    else:
        enc = lambda batches, path, n, label: encode(tok, batches, path, n, label)  # noqa: E731
    n_valid = enc(valid_batches(), out / "valid.bin", valid_tokens, "valid")
    n_train = enc(train_batches(), out / "train.bin", tokens, "train")
    return n_train, n_valid


def prepare(name, tokens, valid_tokens, vocab_size, tokenizer_bytes, tokenizer=None, keep_raw=True, encoder="tern"):
    src, out = SOURCES[name], DATA_DIR / name
    raw, used = out / "raw", []
    last = src["shards"] - 1

    def train_batches():
        for i in range(last):
            used.append(i)
            path = shard(name, i, raw)
            yield from parquet_docs(path, src["column"])
            if not keep_raw:
                path.unlink()

    def valid_batches():
        return parquet_docs(shard(name, last, raw), src["column"])

    n_train, n_valid = build(out, train_batches, valid_batches, vocab_size, tokens, valid_tokens, tokenizer_bytes,
                             tokenizer, encoder)
    meta = dict(source=src["repo"], encoder=encoder, train_shards=sorted(set(used)), valid_shard=last,
                train_tokens=n_train, valid_tokens=n_valid,
                vocab_size=Tokenizer.from_file(str(out / "tokenizer.json")).get_vocab_size(),
                dtype=np.dtype(file_dtype(out / "train.bin")).name)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    if n_train < tokens:
        print(f"warning: only {n_train} training tokens (asked {tokens})")
    print(f"{name}: {n_train / 1e6:.1f}M training, {n_valid / 1e6:.1f}M validation tokens -> {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("corpus", choices=list(SOURCES))
    p.add_argument("--tokens", default="300M", help="training tokens (e.g. 100M, 2B)")
    p.add_argument("--valid-tokens", default="4M")
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--tokenizer-bytes", default="200M", help="text the tokenizer is trained on")
    p.add_argument("--tokenizer", help="use this tokenizer.json instead of training one")
    p.add_argument("--keep-raw", type=int, default=1, help="0: delete each downloaded shard once encoded")
    p.add_argument("--encoder", choices=["tern", "python"], default="tern" if native_ok() else "python",
                   help="tokenize in tern (examples/tokenize.tern, compiled; ARM64 macOS) or with HF tokenizers")
    a = p.parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    prepare(a.corpus, count(a.tokens), count(a.valid_tokens), a.vocab_size, count(a.tokenizer_bytes), a.tokenizer,
            bool(a.keep_raw), a.encoder)


if __name__ == "__main__":
    main()
