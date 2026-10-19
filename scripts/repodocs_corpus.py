"""docs/research_status.md: a small real-text corpus from the repo's own markdown (the only text in the container), a byte-level BPE
tokenizer (vocab 2048, <|endoftext|> = 0) and uint16 train / valid token files in the trainers' corpus format."""
import glob
import os
import sys

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1]
VALID = {"docs/chat.md", "docs/explanations.md"}  # held out (the NLA text of docs/nla.md's real2 run)

files = sorted(glob.glob(f"{ROOT}/docs/*.md")) + sorted(glob.glob(f"{ROOT}/**/README.md", recursive=True))
files = [f for f in files if "/.claude/" not in f.replace(ROOT, "") and "LANGUAGE.md" not in f]
train_docs, valid_docs = [], []
for f in files:
    rel = os.path.relpath(f, ROOT)
    text = open(f).read()
    paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 40]
    (valid_docs if rel in VALID else train_docs).extend(paras)

os.makedirs(OUT, exist_ok=True)
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(train_docs, trainers.BpeTrainer(vocab_size=2048, special_tokens=["<|endoftext|>"],
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok.save(f"{OUT}/tokenizer.json")
assert tok.token_to_id("<|endoftext|>") == 0


def encode(docs):
    ids = []
    for e in tok.encode_batch(docs):
        ids.extend(e.ids)
        ids.append(0)
    return np.array(ids, dtype=np.uint16)


tr, va = encode(train_docs), encode(valid_docs)
tr.tofile(f"{OUT}/train.bin")
va.tofile(f"{OUT}/valid.bin")
with open(f"{OUT}/valid.txt", "w") as fh:
    fh.write("\n\n".join(valid_docs))
print(f"{len(files)} files, train {len(train_docs)} paragraphs {len(tr)} tokens, valid {len(valid_docs)} / {len(va)}")
