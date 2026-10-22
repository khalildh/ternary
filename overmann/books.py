"""The book corpus of the Overmann experiments (docs/overmann_experiments.md): Project Gutenberg novels from GITenberg's
public git repositories (Hugging Face is not reachable from the cloud containers these ran in), a byte-level BPE
of 8192 tokens trained on the training books, uint16 token files.

    git clone --depth 1 https://github.com/GITenberg/<Title_ID> <dir>/<Title_ID>     # one per book, see BOOKS
    uv run python -m overmann.books <dir>                                            # -> data/overmann/

Three whole books are held out (VALID): the filler of the recall tasks and the held-out loss.
"""

import re
import sys
from pathlib import Path

import numpy as np

from ternary.paths import DATA

OUT = DATA / "overmann"
VOCAB = 8192
BOOKS = """Moby-Dick--Or-The-Whale_2701 Pride-and-Prejudice_1342 Adventures-of-Huckleberry-Finn_76 Frankenstein_84
A-Tale-of-Two-Cities_98 The-Adventures-of-Sherlock-Holmes_1661 Alice-s-Adventures-in-Wonderland_11 Dracula_345
Great-Expectations_1400 War-and-Peace_2600 The-Count-of-Monte-Cristo_1184 Ulysses_4300 Emma_158 Jane-Eyre_1260
Wuthering-Heights_768 Middlemarch_145 The-Picture-of-Dorian-Gray_174 Treasure-Island_120 Little-Women_514
David-Copperfield_766 Anna-Karenina_1399 Crime-and-Punishment_2554 The-Brothers-Karamazov_28054 Bleak-House_1023
Sense-and-Sensibility_161 Oliver-Twist_730 Don-Quixote_996""".split()
VALID = ("Treasure-Island_120", "The-Picture-of-Dorian-Gray_174", "Frankenstein_84")


def book_text(d):
    """The book's plain text without the Gutenberg header and licence, paragraphs joined into lines."""
    n = d.name.rsplit("_", 1)[1]
    f = d / f"{n}.txt"
    t = f.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    a = re.search(r"\*\*\* ?START OF[^\n]*\n", t)
    b = re.search(r"\*\*\* ?END OF", t)
    t = t[a.end() if a else 0:b.start() if b else len(t)]
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", t)]
    return "\n".join(p for p in paras if p) + "\n"


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(OUT / "tokenizer.json"))


def load(split):
    return np.fromfile(OUT / f"{split}.bin", np.uint16).astype(np.int64)


def main(src):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    src = Path(src)
    OUT.mkdir(parents=True, exist_ok=True)
    texts = {b: book_text(src / b) for b in BOOKS}
    for split, names in (("train", [b for b in BOOKS if b not in VALID]), ("valid", list(VALID))):
        (OUT / f"{split}.txt").write_text("".join(texts[b] for b in names))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train([str(OUT / "train.txt")], trainers.BpeTrainer(vocab_size=VOCAB, min_frequency=2,
              initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["<|eot|>"]))
    tok.save(str(OUT / "tokenizer.json"))
    for split in ("train", "valid"):
        ids = np.concatenate([np.array(tok.encode(line).ids, np.uint16)
                              for line in (OUT / f"{split}.txt").read_text().splitlines(keepends=True)])
        ids.tofile(OUT / f"{split}.bin")
        print(f"{split}: {len(ids):,} tokens")


if __name__ == "__main__":
    main(sys.argv[1])
