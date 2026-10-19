"""A small story corpus from public-domain books (Project Gutenberg plain-text files), in phase0/data.py's format.

For machines without TinyStories (or MLX: this file imports neither): every .txt under the source directory
(e.g. GITenberg clones, `git clone https://github.com/GITenberg/Peter-Pan_16`) is cut to the text between
Gutenberg's "*** START OF" and "*** END OF" lines, split into paragraphs, and grouped into documents of about
`--doc-chars` characters. Every `--valid-every`-th document goes to the validation split. A byte-level BPE
tokenizer (<|endoftext|> = id 0, as phase0/data.py's) is trained on the training split, and both splits are
written as uint16 token ids with id 0 after every document: data/<name>/train.bin, valid.bin, tokenizer.json.

    uv run python -m phase0.books_data SRC_DIR --name books --vocab 4096
"""

import argparse
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EOT = "<|endoftext|>"


def book_text(path):
    """The body of a Gutenberg file (between its START and END markers, if present), newlines normalized."""
    t = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    start = re.search(r"^\*\*\* ?START OF.*$", t, re.M)
    end = re.search(r"^\*\*\* ?END OF.*$", t, re.M)
    return t[start.end() if start else 0:end.start() if end else len(t)]


def documents(text, doc_chars):
    """Paragraphs (blank-line separated, lines joined) grouped into documents of about doc_chars characters."""
    docs, cur = [], []
    for p in re.split(r"\n\s*\n", text):
        p = " ".join(p.split())
        if not p:
            continue
        cur.append(p)
        if sum(map(len, cur)) >= doc_chars:
            docs.append("\n\n".join(cur))
            cur = []
    if cur:
        docs.append("\n\n".join(cur))
    return docs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="a directory searched recursively for .txt files")
    ap.add_argument("--name", default="books")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--doc-chars", type=int, default=1500)
    ap.add_argument("--valid-every", type=int, default=20)
    a = ap.parse_args()
    files = sorted(a.src.rglob("*.txt"))
    # one file per book (the top directory under src): GITenberg repositories hold the same book as N.txt
    # (ASCII), N-0.txt (UTF-8) and sometimes older copies in subdirectories; prefer N-0.txt, then the shallowest
    books = {}
    rank = lambda f: (not f.name.endswith("-0.txt"), len(f.parts))  # noqa: E731
    for f in files:
        key = f.relative_to(a.src).parts[0]
        if key not in books or rank(f) < rank(books[key]):
            books[key] = f
    train, valid = [], []
    for f in sorted(books.values()):
        for i, d in enumerate(documents(book_text(f), a.doc_chars)):
            (valid if i % a.valid_every == a.valid_every - 1 else train).append(d)
    out = DATA_DIR / a.name
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(train, trainer=trainers.BpeTrainer(vocab_size=a.vocab, special_tokens=[EOT],
                                                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(out / "tokenizer.json"))
    eot = tok.token_to_id(EOT)
    for split, docs in (("train", train), ("valid", valid)):
        ids = np.asarray([i for enc in tok.encode_batch(docs) for i in (*enc.ids, eot)], dtype=np.uint16)
        ids.tofile(out / f"{split}.bin")
        print(f"{split}: {len(docs)} documents, {len(ids)} tokens")
    print(f"{len(books)} books -> {out}")


if __name__ == "__main__":
    main()
