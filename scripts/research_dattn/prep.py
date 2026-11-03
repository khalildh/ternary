import sys, numpy as np
from phase0.data import bpe_tokenizer, iter_stories, EOT
d = sys.argv[1]
stories = [s for b in iter_stories(f"{d}/ts_valid.txt") for s in b]
print(len(stories), "stories")
tok = bpe_tokenizer(stories, 2048, f"{d}/tok.json")
ids = []
for e in tok.encode_batch(stories):
    ids += e.ids + [0]
a = np.array(ids, np.uint16)
n = len(a); cut = n - 300_000
a[:cut].tofile(f"{d}/train.bin"); a[cut:].tofile(f"{d}/val.bin")
print(n, "tokens; train", cut, "val", n - cut)
