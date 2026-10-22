"""Training corpora: a corpus is a directory with tokenizer.json, train.bin and valid.bin (token ids, documents
separated by <|endoftext|> = id 0: little-endian uint16, or what the directory's meta.json "dtype" says: "trit11" for
vocabularies above 65536 up to 3^11 (ids packed as base-3 digits), "uint32" above: token_dtype, read_tokens,
write_tokens). TinyStories lives in data/ itself, the others in data/<name>/
(prepared by phase0/data.py, phase0/web_data.py, phase0/mix_data.py, ...). The trainers take --corpus NAME (default:
$TERN_CORPUS, else tinystories), which set_corpus() makes the default of TokenStream, tokenizer_path() and
vocab_size(). Moved from phase0/data.py (which keeps the TinyStories download and re-exports these); MLX is imported
only when TokenStream makes a batch, so the layout can be read without it."""

import json
import os
from pathlib import Path

import numpy as np

from ternary.paths import DATA

DATA_DIR = DATA
EOT = "<|endoftext|>"
CORPUS = os.environ.get("TERN_CORPUS") or "tinystories"
CORPUS_HELP = "training corpus: tinystories or data/<name> of phase0/web_data.py (default: $TERN_CORPUS, else tinystories)"


def corpus_dir(corpus=None):
    corpus = corpus or CORPUS
    return DATA_DIR if corpus == "tinystories" else DATA_DIR / corpus


def set_corpus(corpus):
    """Make corpus the default (TokenStream, tokenizer_path, vocab_size); an error if it is not prepared."""
    global CORPUS
    corpus = corpus or "tinystories"
    missing = [f for f in ("tokenizer.json", "train.bin", "valid.bin") if not (corpus_dir(corpus) / f).exists()]
    if missing:
        how = "uv run python -m phase0.data" if corpus == "tinystories" else \
            f"uv run --with pyarrow python -m phase0.web_data {corpus}"
        raise SystemExit(f"corpus {corpus!r}: {', '.join(missing)} missing in {corpus_dir(corpus)} (prepare it: {how})")
    CORPUS = corpus
    os.environ["TERN_CORPUS"] = corpus          # subprocesses (and spawned workers) see it too
    return corpus


def tokenizer_path(corpus=None):
    return corpus_dir(corpus) / "tokenizer.json"


def vocab_size(corpus=None):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(tokenizer_path(corpus))).get_vocab_size()


# ---------------------------------------------------------------- token files: uint16 (default), trit11 or uint32
#
# A token file DIR/X.bin (train.bin, valid.bin, ...) holds little-endian uint16 ids unless DIR/meta.json has "dtype":
# "trit11" (a vocabulary above 65536 up to 3^11 = 177,147, docs/next_pretraining.md) or "uint32" (above 3^11). The
# masks (X.mask.bin, one byte per token) and image rows (X.img.bin, int32 per token) are per token either way. The
# tern side: tern/std/tokfile.tern.
#
# trit11: an id < 3^11 is 11 base-3 digits; 5 ids (55 digits) fill 11 bytes of 5 digits each, so the file is blocks of
# 5 ids in 11 bytes (2.2 bytes per token, 45 % less than uint32). In a block, id k's digit i (least significant first)
# is digit number 11 k + i, and byte j holds digits 5 j .. 5 j + 4 as sum d · 3^m (0..242). A last block of r = 1..4
# ids has only its first 3, 5, 7 or 9 bytes (ceil(11 r / 5)), so the count follows from the file size.

DTYPES = {"uint16": np.uint16, "uint32": np.uint32, "trit11": np.uint32}   # (trit11: the dtype of decoded ids)
TRIT11_V = 3 ** 11
_TAIL = {0: 0, 3: 1, 5: 2, 7: 3, 9: 4}      # bytes of a last partial block -> its ids
_P5 = 3 ** np.arange(5, dtype=np.int64)
_P11 = 3 ** np.arange(11, dtype=np.int64)


def dtype_for_vocab(vocab):
    """The token file dtype (name) of a vocabulary of `vocab` ids: uint16 up to 65536, trit11 up to 3^11, uint32
    above."""
    if not 1 <= vocab <= 1 << 32:
        raise ValueError(f"vocabulary of {vocab} ids")
    return "uint16" if vocab <= 1 << 16 else "trit11" if vocab <= TRIT11_V else "uint32"


def format_capacity(name):
    """The most ids a token file format holds: uint16 2^16, trit11 3^11, uint32 2^32."""
    return {"uint16": 1 << 16, "trit11": TRIT11_V, "uint32": 1 << 32}[name]


def token_format(d):
    """The token file format of directory d: its meta.json's "dtype" (uint16 without one)."""
    m = Path(d) / "meta.json"
    name = "uint16"
    if m.exists():
        name = json.loads(m.read_text()).get("dtype", "uint16")
    if name not in DTYPES:
        raise ValueError(f"{m}: dtype {name!r}, want uint16, trit11 or uint32")
    return name


def token_dtype(d):
    """The numpy dtype of the ids read from directory d's token files (trit11: uint32)."""
    return DTYPES[token_format(d)]


def file_dtype(path):
    """The dtype of token file path (its directory's token_dtype)."""
    return token_dtype(Path(path).parent)


def file_format(path):
    return token_format(Path(path).parent)


def trit11_count(nbytes):
    """The number of ids in a trit11 file of nbytes bytes."""
    if nbytes % 11 not in _TAIL:
        raise ValueError(f"{nbytes} bytes is not a trit11 token file (blocks of 11, a last one of 3/5/7/9)")
    return 5 * (nbytes // 11) + _TAIL[nbytes % 11]


def trit11_pack(ids):
    """ids (each < 3^11) as trit11 bytes (uint8): whole blocks, and a last partial one if len(ids) % 5."""
    a = np.asarray(ids, dtype=np.int64).ravel()
    if a.size and (int(a.min()) < 0 or int(a.max()) >= TRIT11_V):
        raise ValueError(f"ids {a.min()}..{a.max()} do not fit trit11 (0..{TRIT11_V - 1})")
    n = a.size
    nb = -(-n // 5)
    p = np.zeros(nb * 5, np.int64)
    p[:n] = a
    d = (p[:, None] // _P11) % 3                                   # (5 nb, 11) digits
    out = (d.reshape(nb, 11, 5) * _P5).sum(-1).astype(np.uint8).ravel()
    r = n % 5
    return out if r == 0 else out[:len(out) - 11 + (11 * r + 4) // 5]


def trit11_unpack(b):
    """trit11 bytes -> ids (int64); b holds whole blocks and maybe a last partial one."""
    b = np.asarray(b, dtype=np.uint8)
    n = trit11_count(b.size)
    nb = -(-b.size // 11)
    p = np.zeros(nb * 11, np.int64)
    p[:b.size] = b
    d = (p[:, None] // _P5) % 3                                    # (11 nb, 5) digits
    return (d.reshape(nb, 5, 11) * _P11).sum(-1).ravel()[:n]


class Trit11Tokens:
    """A trit11 token file read lazily: len, t[i], t[a:b], t[index array] (decoding only the blocks touched),
    tolist(), np.asarray(t); ids come back as uint32 (dtype)."""

    dtype = np.dtype(np.uint32)

    def __init__(self, path):
        self.path = path
        self.raw = np.memmap(path, dtype=np.uint8, mode="r") if os.path.getsize(path) else np.zeros(0, np.uint8)
        self.n = trit11_count(self.raw.size)

    def __len__(self):
        return self.n

    @property
    def shape(self):
        return (self.n,)

    def _blocks(self, b0, b1):
        """The ids of blocks b0 .. b1 - 1."""
        return trit11_unpack(self.raw[11 * b0:min(11 * b1, self.raw.size)])

    def __getitem__(self, k):
        if isinstance(k, slice):
            a, b, s = k.indices(self.n)
            if s != 1:
                return self[np.arange(a, b, s)]
            if b <= a:
                return np.zeros(0, np.uint32)
            ids = self._blocks(a // 5, -(-b // 5))
            return ids[a - 5 * (a // 5):b - 5 * (a // 5)].astype(np.uint32)
        idx = np.asarray(k)
        if idx.ndim == 0:
            i = int(idx) + (self.n if int(idx) < 0 else 0)
            if not 0 <= i < self.n:
                raise IndexError(f"index {int(idx)} out of range for {self.n} tokens")
            return np.uint32(self._blocks(i // 5, i // 5 + 1)[i % 5])
        flat = idx.ravel().astype(np.int64)
        flat = np.where(flat < 0, flat + self.n, flat)
        if flat.size and (flat.min() < 0 or flat.max() >= self.n):
            raise IndexError(f"indices out of range for {self.n} tokens")
        blocks, inv = np.unique(flat // 5, return_inverse=True)
        rows = np.zeros((blocks.size, 11), np.uint8)
        for j, blk in enumerate(blocks):              # (each block's bytes; the last one may be short)
            seg = self.raw[11 * blk:min(11 * blk + 11, self.raw.size)]
            rows[j, :seg.size] = seg
        d = (rows.astype(np.int64)[:, :, None] // _P5) % 3
        ids = (d.reshape(blocks.size, 5, 11) * _P11).sum(-1)
        return ids[inv, flat % 5].astype(np.uint32).reshape(idx.shape)

    def __array__(self, dtype=None, copy=None):
        a = self[0:self.n]
        return a if dtype is None else a.astype(dtype)

    def tolist(self):
        return self[0:self.n].tolist()

    def astype(self, dtype):
        return self[0:self.n].astype(dtype)


def read_tokens(path, mode="r"):
    """A token file: a memmap of its dtype (uint16 / uint32), or a Trit11Tokens (read only); an empty file: an empty
    array."""
    if file_format(path) == "trit11":
        if mode != "r":
            raise ValueError(f"{path}: trit11 token files are read only here (write_tokens appends)")
        return Trit11Tokens(path)
    dt = file_dtype(path)
    if os.path.getsize(path) == 0:
        return np.zeros(0, dt)
    return np.memmap(path, dtype=dt, mode=mode)


def set_dtype(d, name):
    """Record the token dtype `name` of directory d in its meta.json (its other fields kept); uint16 needs no entry."""
    if name not in DTYPES:
        raise ValueError(f"dtype {name!r}, want uint16, trit11 or uint32")
    Path(d).mkdir(parents=True, exist_ok=True)
    m = Path(d) / "meta.json"
    meta = json.loads(m.read_text()) if m.exists() else {}
    if meta.get("dtype", "uint16") == name and (name == "uint16" or "dtype" in meta):
        return
    meta["dtype"] = name
    m.write_text(json.dumps(meta, indent=1) + "\n")


def write_tokens(path, ids, append=False):
    """Write (or append) ids to token file path in its directory's dtype; an id out of its range is an error. A trit11
    append completes the file's partial last block first (it is rewritten with the new ids)."""
    a = np.asarray(ids)
    if file_format(path) == "trit11":
        a = a.astype(np.int64).ravel()
        if append and os.path.exists(path):
            size = os.path.getsize(path)
            r = trit11_count(size) % 5
            if r:
                keep = size - (11 * r + 4) // 5
                with open(path, "rb") as f:
                    f.seek(keep)
                    tail = trit11_unpack(np.frombuffer(f.read(), np.uint8))
                a = np.concatenate([tail, a])
                with open(path, "r+b") as f:
                    f.truncate(keep)
        packed = trit11_pack(a)
        with open(path, "ab" if append else "wb") as f:
            packed.tofile(f)
        return
    dt = file_dtype(path)
    if a.size and (int(a.min()) < 0 or int(a.max()) > np.iinfo(dt).max):
        raise ValueError(f"{path}: ids {a.min()}..{a.max()} do not fit {np.dtype(dt).name} (set_dtype the directory)")
    with open(path, "ab" if append else "wb") as f:
        a.astype(dt).tofile(f)


class TokenStream:
    def __init__(self, split, corpus=None):
        self.tokens = read_tokens(corpus_dir(corpus) / f"{split}.bin")

    def __len__(self):
        return len(self.tokens)

    def _window(self, starts, seq_len):
        import mlx.core as mx
        idx = starts[:, None] + np.arange(seq_len + 1)
        w = self.tokens[idx].astype(np.int32)
        return mx.array(w[:, :-1]), mx.array(w[:, 1:])

    def sample(self, rng, batch_size, seq_len):
        starts = rng.integers(0, len(self.tokens) - seq_len - 1, size=batch_size)
        return self._window(starts, seq_len)

    def sequential(self, batch_size, seq_len, n_tokens):
        """Fixed, contiguous evaluation batches covering the first n_tokens."""
        per_batch = batch_size * seq_len
        for b in range(max(1, n_tokens // per_batch)):
            starts = b * per_batch + np.arange(batch_size) * seq_len
            if starts[-1] + seq_len + 1 > len(self.tokens):
                return
            yield self._window(starts, seq_len)
