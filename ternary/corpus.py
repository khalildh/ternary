"""Training corpora: a corpus is a directory with tokenizer.json, train.bin and valid.bin (token ids, documents
separated by <|endoftext|> = id 0: little-endian uint16, or uint32 when the directory's meta.json says "dtype": "uint32",
for vocabularies above 65536: token_dtype, read_tokens, write_tokens). TinyStories lives in data/ itself, the others in data/<name>/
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


# ---------------------------------------------------------------- token files: uint16 (default) or uint32
#
# A token file DIR/X.bin (train.bin, valid.bin, ...) holds little-endian uint16 ids unless DIR/meta.json has "dtype":
# "uint32" (a vocabulary above 65536, e.g. the 3^11 = 177,147 of docs/next_pretraining.md). The masks (X.mask.bin, one
# byte per token) and image rows (X.img.bin, int32 per token) are per token either way. The tern side:
# tern/std/tokfile.tern.

DTYPES = {"uint16": np.uint16, "uint32": np.uint32}


def dtype_for_vocab(vocab):
    """The token file dtype (name) of a vocabulary of `vocab` ids: uint16 up to 65536, uint32 above."""
    if not 1 <= vocab <= 1 << 32:
        raise ValueError(f"vocabulary of {vocab} ids")
    return "uint16" if vocab <= 1 << 16 else "uint32"


def token_dtype(d):
    """The numpy dtype of the token files in directory d (its meta.json's "dtype"; uint16 without one)."""
    m = Path(d) / "meta.json"
    name = "uint16"
    if m.exists():
        name = json.loads(m.read_text()).get("dtype", "uint16")
    if name not in DTYPES:
        raise ValueError(f"{m}: dtype {name!r}, want uint16 or uint32")
    return DTYPES[name]


def file_dtype(path):
    """The dtype of token file path (its directory's token_dtype)."""
    return token_dtype(Path(path).parent)


def read_tokens(path, mode="r"):
    """A token file as a memmap of its dtype (an empty file: an empty array)."""
    dt = file_dtype(path)
    if os.path.getsize(path) == 0:
        return np.zeros(0, dt)
    return np.memmap(path, dtype=dt, mode=mode)


def set_dtype(d, name):
    """Record the token dtype `name` of directory d in its meta.json (its other fields kept); uint16 needs no entry."""
    if name not in DTYPES:
        raise ValueError(f"dtype {name!r}, want uint16 or uint32")
    Path(d).mkdir(parents=True, exist_ok=True)
    m = Path(d) / "meta.json"
    meta = json.loads(m.read_text()) if m.exists() else {}
    if meta.get("dtype", "uint16") == name and (name == "uint16" or "dtype" in meta):
        return
    meta["dtype"] = name
    m.write_text(json.dumps(meta, indent=1) + "\n")


def write_tokens(path, ids, append=False):
    """Write (or append) ids to token file path in its directory's dtype; an id out of its range is an error."""
    dt = file_dtype(path)
    a = np.asarray(ids)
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
