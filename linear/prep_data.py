"""data/ts_small for linear/lm.py: the first 60 MB of TinyStoriesV2's train split and its whole valid split, a
4096-token byte-level BPE trained on that train slice (phase0/data.py's trainer, <|endoftext|> = 0), and
train.bin / valid.bin (uint16). usage: python -m linear.prep_data
"""

import urllib.request

import numpy as np

from phase0.data import URL, bpe_tokenizer, iter_stories
from ternary.paths import DATA

TRAIN_BYTES = 60_000_000


def main():
    d = DATA / "ts_small"
    d.mkdir(parents=True, exist_ok=True)
    for split, nbytes in (("train", TRAIN_BYTES), ("valid", None)):
        if not (d / f"{split}.txt").exists():
            req = urllib.request.Request(URL.format(split=split),
                                         headers={"Range": f"bytes=0-{nbytes - 1}"} if nbytes else {})
            with urllib.request.urlopen(req) as r:
                (d / f"{split}.txt").write_bytes(r.read())
    train = [s for b in iter_stories(d / "train.txt") for s in b][:-1]   # the last story is cut off
    tok = bpe_tokenizer(train, 4096, d / "tokenizer.json")
    for split, stories in (("train", train), ("valid", [s for b in iter_stories(d / "valid.txt") for s in b])):
        ids = [i for enc in tok.encode_batch(stories) for i in (*enc.ids, 0)]
        np.asarray(ids, np.uint16).tofile(d / f"{split}.bin")
        print(f"{split}: {len(ids)} tokens")


if __name__ == "__main__":
    main()
