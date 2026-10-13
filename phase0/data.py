"""TinyStories: download, train a small BPE tokenizer, encode to uint16 token files, batch.

Training corpora: a corpus is a directory with tokenizer.json, train.bin and valid.bin (uint16 token ids,
documents separated by <|endoftext|> = id 0). TinyStories (this module) lives in data/ itself; others in
data/<name>/ (phase0/web_data.py: fineweb-edu). The trainers take --corpus NAME (default: $TERN_CORPUS, else
tinystories), which set_corpus() makes the default of TokenStream, tokenizer_path() and vocab_size()."""

import argparse
import os
import urllib.request
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-{split}.txt"
EOT = "<|endoftext|>"
CHUNK_BYTES = 64 << 20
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
    return Tokenizer.from_file(str(tokenizer_path(corpus))).get_vocab_size()


def raw_path(split):
    return DATA_DIR / f"TinyStoriesV2-GPT4-{split}.txt"


def download(split):
    path = raw_path(split)
    if not path.exists():
        print(f"downloading {split} ...")
        urllib.request.urlretrieve(URL.format(split=split), path)
    return path


def iter_stories(path, max_bytes=None):
    """Yield lists of stories, reading the file in chunks split on EOT."""
    rest, read = "", 0
    with open(path, encoding="utf-8") as f:
        while chunk := f.read(CHUNK_BYTES):
            read += len(chunk)
            parts = (rest + chunk).split(EOT)
            rest = parts.pop()
            yield [s.strip() for s in parts if s.strip()]
            if max_bytes and read >= max_bytes:
                return
    if rest.strip():
        yield [rest.strip()]


def bpe_tokenizer(texts, vocab_size, out):
    """A byte-level BPE tokenizer trained on texts (an iterable of strings), <|endoftext|> = id 0, saved to out."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer=trainer)
    tok.save(str(out))
    return tok


def train_tokenizer(vocab_size=8192, sample_bytes=256 << 20):
    batches = iter_stories(raw_path("train"), max_bytes=sample_bytes)
    return bpe_tokenizer((s for b in batches for s in b), vocab_size, DATA_DIR / "tokenizer.json")


def encode_split(tok, split):
    eot = tok.token_to_id(EOT)
    out, n = DATA_DIR / f"{split}.bin", 0
    with open(out, "wb") as f:
        for stories in iter_stories(raw_path(split)):
            ids = [i for enc in tok.encode_batch(stories) for i in (*enc.ids, eot)]
            np.asarray(ids, dtype=np.uint16).tofile(f)
            n += len(ids)
            print(f"\r{split}: {n / 1e6:.1f}M tokens", end="", flush=True)
    print()


def prepare(vocab_size=8192):
    DATA_DIR.mkdir(exist_ok=True)
    for split in ("valid", "train"):
        download(split)
    tok = train_tokenizer(vocab_size)
    for split in ("valid", "train"):
        encode_split(tok, split)


class TokenStream:
    def __init__(self, split, corpus=None):
        self.tokens = np.memmap(corpus_dir(corpus) / f"{split}.bin", dtype=np.uint16, mode="r")

    def __len__(self):
        return len(self.tokens)

    def _window(self, starts, seq_len):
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vocab-size", type=int, default=8192)
    prepare(p.parse_args().vocab_size)
