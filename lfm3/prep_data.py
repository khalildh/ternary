"""data/lfm3_books for lfm3/lm.py: long documents for length-generalization tests. Books of one Project Gutenberg
English shard (manu/project_gutenberg, as phase0/mix_data.py's gutenberg source, cleaned the same way), a 4096-token
byte-level BPE trained on the train books, and train.bin / valid.bin (uint16, <|endoftext|> = 0 between books).
The last VALID_BOOKS books (of at least 40k tokens) are held out.
usage: python -m lfm3.prep_data [--train-mb 60]
"""

import argparse
import urllib.request

import numpy as np
import pyarrow.parquet as pq

from phase0.data import bpe_tokenizer
from phase0.mix_data import clean_gutenberg
from ternary.paths import DATA

URL = ("https://huggingface.co/datasets/manu/project_gutenberg/resolve/main/data/"
       "en-00000-of-00052-7cda8f63c262acf8.parquet")
VALID_BOOKS = 24


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-mb", type=float, default=60)
    a = ap.parse_args()
    d = DATA / "lfm3_books"
    d.mkdir(parents=True, exist_ok=True)
    raw = d / "shard0.parquet"
    if not raw.exists():
        urllib.request.urlretrieve(URL, raw)
    books = [b for b in (clean_gutenberg(t) for t in pq.read_table(raw, columns=["text"]).column("text").to_pylist())
             if b and len(b) > 200_000]
    print(f"{len(books)} books over 200k chars")
    valid, train, n = books[-VALID_BOOKS:], [], 0
    for b in books[:-VALID_BOOKS]:
        if n > a.train_mb * 1e6:
            break
        train.append(b)
        n += len(b)
    tok = bpe_tokenizer(train, 4096, d / "tokenizer.json")
    for split, docs in (("train", train), ("valid", valid)):
        ids = [i for enc in tok.encode_batch(docs) for i in (*enc.ids, 0)]
        np.asarray(ids, np.uint16).tofile(d / f"{split}.bin")
        print(f"{split}: {len(docs)} books, {len(ids)} tokens")


if __name__ == "__main__":
    main()
