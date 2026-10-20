"""Training corpora: a corpus is a directory with tokenizer.json, train.bin and valid.bin (uint16 token ids,
documents separated by <|endoftext|> = id 0). TinyStories lives in data/ itself, the others in data/<name>/
(prepared by phase0/data.py, phase0/web_data.py, phase0/mix_data.py, ...). The trainers take --corpus NAME (default:
$TERN_CORPUS, else tinystories), which set_corpus() makes the default of TokenStream, tokenizer_path() and
vocab_size(). Moved from phase0/data.py (which keeps the TinyStories download and re-exports these); MLX is imported
only when TokenStream makes a batch, so the layout can be read without it."""

import os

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


class TokenStream:
    def __init__(self, split, corpus=None):
        self.tokens = np.memmap(corpus_dir(corpus) / f"{split}.bin", dtype=np.uint16, mode="r")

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
