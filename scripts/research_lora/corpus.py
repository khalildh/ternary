"""docs/lora.md's experiment data (Python: the Hugging Face tokenizers library trains the BPE): two domains of the repo's
own markdown with one tokenizer. data/lora-exp/base: docs/*.md and the READMEs without docs/LANGUAGE.md (valid: docs/chat.md,
docs/explanations.md, as scripts/repodocs_corpus.py); data/lora-exp/ft: docs/LANGUAGE.md, the language reference (prose
and tern code), every 7th paragraph held out as valid. Byte-level BPE of 2048 tokens trained on the base domain only,
<|endoftext|> = 0, uint16 token files. Usage: uv run python scripts/research_lora/corpus.py [OUT]"""
import glob
import os
import sys

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "lora-exp")
VALID = {"docs/chat.md", "docs/explanations.md"}


def paras(path):
    return [p.strip() for p in open(path).read().split("\n\n") if len(p.strip()) > 40]


files = sorted(glob.glob(f"{ROOT}/docs/*.md")) + sorted(glob.glob(f"{ROOT}/**/README.md", recursive=True))
files = [f for f in files if "/.claude/" not in f.replace(ROOT, "") and "/.venv/" not in f.replace(ROOT, "")
         and "LANGUAGE.md" not in f and "/data/" not in f.replace(ROOT, "") and "/docs/lora.md" not in f]
base_tr, base_va = [], []
for f in files:
    (base_va if os.path.relpath(f, ROOT) in VALID else base_tr).extend(paras(f))
lang = paras(f"{ROOT}/docs/LANGUAGE.md")
ft_tr = [p for i, p in enumerate(lang) if i % 7 != 3]
ft_va = [p for i, p in enumerate(lang) if i % 7 == 3]

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(base_tr, trainers.BpeTrainer(vocab_size=2048, special_tokens=["<|endoftext|>"],
                                                     initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
assert tok.token_to_id("<|endoftext|>") == 0


def encode(docs):
    ids = []
    for e in tok.encode_batch(docs):
        ids.extend(e.ids)
        ids.append(0)
    return np.array(ids, dtype=np.uint16)


for name, tr, va in (("base", base_tr, base_va), ("ft", ft_tr, ft_va)):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    tok.save(f"{d}/tokenizer.json")
    a, b = encode(tr), encode(va)
    a.tofile(f"{d}/train.bin")
    b.tofile(f"{d}/valid.bin")
    print(f"{name}: {len(a)} train / {len(b)} valid tokens")
