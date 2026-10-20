"""TinyStories: download, train a small BPE tokenizer, encode to uint16 token files.

The corpus layout and its readers (corpus_dir, set_corpus, tokenizer_path, vocab_size, TokenStream; DATA_DIR,
EOT, CORPUS, CORPUS_HELP) are in ternary/corpus.py. They are re-exported here so `from phase0.data import ...` keeps
working until the open branches using it have merged (docs/organization.md, step 8); new code imports ternary.corpus."""

import argparse
import urllib.request

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from ternary import corpus as _corpus
from ternary.corpus import (CORPUS_HELP, DATA_DIR, EOT, TokenStream, corpus_dir, set_corpus,  # noqa: F401
                            tokenizer_path, vocab_size)

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-{split}.txt"
CHUNK_BYTES = 64 << 20


def __getattr__(name):
    """CORPUS is read from ternary.corpus each time: set_corpus() changes it there."""
    if name == "CORPUS":
        return _corpus.CORPUS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vocab-size", type=int, default=8192)
    prepare(p.parse_args().vocab_size)
