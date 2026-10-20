"""An SFT (chat fine-tuning) data dir for the integer hybrid trainer (examples/hybrid_int_train.tern; docs/integer_hybrid.md
"Fine-tuning with a loss mask"): tokens and a loss mask, in the mixed corpus's tokenizer (data/mix/tokenizer.json).

    DIR/train.bin, DIR/valid.bin             uint16 token ids, documents each ending with <|endoftext|> = 0 (as data/mix)
    DIR/train.mask.bin, DIR/valid.mask.bin   one byte per token: 1 = the token is a trained target (the loss of
                                             predicting it from the tokens before it counts), 0 = ignored
    DIR/tokenizer.json, DIR/meta.json

Chat documents are data/mix/text/chat.train.txt's conversations in the template of phase0/mix_data.py chat_doc,
`<|system|>...<|end|><|user|>...<|end|><|assistant|>...<|end|>...`. Their mask is 1 on every assistant reply: the tokens
after `<|assistant|>` through its closing `<|end|>` inclusive (the model learns to end its turn); 0 on system and user
turns, on the `<|assistant|>` marker itself (the chat harness writes it into the prompt) and on the closing
<|endoftext|>. A fraction --pretrain (default 0.1) of the train tokens are whole documents of plain pretraining text
(data/mix/train.bin, from a seeded random offset) with mask 1 everywhere, to limit forgetting. The documents (chat and
pretraining) are shuffled with --seed and concatenated: the trainer draws random windows from the stream as in
pretraining. valid is the held-out conversations (data/mix/text/chat.sft_heldout.txt), chat only, so the trainer's val
line (and `eval`) is the masked loss on unseen replies.

    uv run python -m phase0.sft_data --out data/sft-mix                       # all conversations (~73M chat tokens)
    uv run python -m phase0.sft_data --out data/sft-small --chat-tokens 2M --valid-tokens 300k    # a small sample
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ternary.corpus import DATA_DIR, EOT
from .mix_data import SPECIALS
from .web_data import count

MIX = DATA_DIR / "mix"
EOT_ID = 0
SYSTEM, USER, ASSISTANT, END = (1 + SPECIALS.index(t) for t in ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>"))
MARKERS = (EOT_ID, SYSTEM, USER, ASSISTANT, END)


def chat_mask(ids):
    """The loss mask (uint8, 1 = trained target) of token ids in the chat template: 1 from the token after each
    <|assistant|> through the next <|end|> inclusive, 0 elsewhere (an unterminated reply runs to the next marker)."""
    ids = np.asarray(ids)
    n = len(ids)
    is_mark = np.isin(ids, MARKERS)
    last = np.maximum.accumulate(np.where(is_mark, np.arange(n), -1))       # the last marker at or before j
    prev = np.concatenate([[-1], last[:-1]])                                 # ... strictly before j
    in_reply = (prev >= 0) & (ids[np.maximum(prev, 0)] == ASSISTANT)
    return (in_reply & (~is_mark | (ids == END))).astype(np.uint8)


def text_docs(path, max_bytes=None):
    """The <|endoftext|>-separated documents of a text file (streamed; up to about max_bytes of text)."""
    rest, nb = "", 0
    with open(path, encoding="utf-8", newline="") as f:
        while chunk := f.read(16 << 20):
            parts = (rest + chunk).split(EOT)
            rest = parts.pop()
            for d in parts:
                if d:
                    yield d
                    nb += len(d)
                    if max_bytes is not None and nb >= max_bytes:
                        return
    if rest:
        yield rest


def chat_tokens(tok, path, max_tokens=None, batch=1024):
    """The conversations of a chat text file as token arrays (each ending with <|endoftext|>), up to max_tokens."""
    out, n, buf = [], 0, []

    def flush():
        nonlocal n
        for e in tok.encode_batch(buf):
            out.append(np.array(e.ids + [EOT_ID], np.uint16))
            n += len(out[-1])
        buf.clear()

    for d in text_docs(path):
        buf.append(d)
        if len(buf) >= batch:
            flush()
            if max_tokens is not None and n >= max_tokens:
                break
    if buf and (max_tokens is None or n < max_tokens):
        flush()
    while max_tokens is not None and n > max_tokens and len(out) > 1:   # (whole documents, at most max_tokens)
        n -= len(out.pop())
    return out


def pretrain_docs(path, n_tokens, rng):
    """Whole documents of a token file (each ending with 0) totalling about n_tokens, from a random offset."""
    if n_tokens <= 0:
        return []
    ids = np.memmap(path, dtype=np.uint16, mode="r")
    take = min(len(ids), int(n_tokens * 1.2) + 4096)
    lo = int(rng.integers(0, max(1, len(ids) - take)))
    w = np.asarray(ids[lo:lo + take])
    ends = np.flatnonzero(w == EOT_ID)
    docs, n = [], 0
    for a, b in zip(ends[:-1], ends[1:]):           # (after the first document boundary: whole documents)
        if n >= n_tokens:
            break
        docs.append(w[a + 1:b + 1].copy())
        n += b - a
    return docs


def write(out, name, docs, masks):
    ids = np.concatenate(docs).astype(np.uint16)
    m = np.concatenate(masks).astype(np.uint8)
    assert len(ids) == len(m)
    ids.tofile(out / f"{name}.bin")
    m.tofile(out / f"{name}.mask.bin")
    return len(ids), int(m.sum())


def build(out, chat=MIX / "text" / "chat.train.txt", heldout=MIX / "text" / "chat.sft_heldout.txt",
          pretrain=MIX / "train.bin", tokenizer=MIX / "tokenizer.json", chat_max=None, valid_max=None,
          pretrain_frac=0.1, seed=0):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    assert [tok.token_to_id(t) for t in ("<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>")] \
        == [EOT_ID, SYSTEM, USER, ASSISTANT, END], "the tokenizer's special ids differ from phase0/mix_data.py's"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cdocs = chat_tokens(tok, chat, chat_max)
    n_chat = sum(len(d) for d in cdocs)
    n_pre = int(round(n_chat * pretrain_frac / (1 - pretrain_frac))) if pretrain_frac > 0 else 0
    pdocs = pretrain_docs(pretrain, n_pre, rng)
    docs = [(d, chat_mask(d)) for d in cdocs] + [(d, np.ones(len(d), np.uint8)) for d in pdocs]
    order = rng.permutation(len(docs))
    n_train, m_train = write(out, "train", [docs[i][0] for i in order], [docs[i][1] for i in order])
    vdocs = chat_tokens(tok, heldout, valid_max)
    n_valid, m_valid = write(out, "valid", vdocs, [chat_mask(d) for d in vdocs])
    (out / "tokenizer.json").write_bytes(Path(tokenizer).read_bytes())
    meta = dict(
        tokenizer=str(tokenizer), vocab=tok.get_vocab_size(), seed=seed,
        train=dict(tokens=n_train, trained=m_train, chat_docs=len(cdocs), chat_tokens=n_chat,
                   pretrain_docs=len(pdocs), pretrain_tokens=int(sum(len(d) for d in pdocs)), source=str(chat),
                   pretrain_source=str(pretrain)),
        valid=dict(tokens=n_valid, trained=m_valid, chat_docs=len(vdocs), source=str(heldout)),
        mask="one byte per token: 1 = a trained target (assistant replies after <|assistant|> through their <|end|>; "
             "pretraining documents entirely), 0 = ignored (system / user turns, the <|assistant|> marker, "
             "<|endoftext|> after a conversation)",
        layout="documents (each ending with <|endoftext|> = 0), chat and pretraining shuffled together")
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(DATA_DIR / "sft-mix"))
    p.add_argument("--chat", default=str(MIX / "text" / "chat.train.txt"), help="conversations for train")
    p.add_argument("--heldout", default=str(MIX / "text" / "chat.sft_heldout.txt"), help="conversations for valid")
    p.add_argument("--pretrain", type=float, default=0.1, help="fraction of train tokens of plain pretraining text")
    p.add_argument("--pretrain-bin", default=str(MIX / "train.bin"))
    p.add_argument("--tokenizer", default=str(MIX / "tokenizer.json"))
    p.add_argument("--chat-tokens", default=None, help="at most this many chat tokens for train (e.g. 2M; default all)")
    p.add_argument("--valid-tokens", default=None, help="at most this many valid tokens (default all)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    meta = build(a.out, a.chat, a.heldout, a.pretrain_bin, a.tokenizer,
                 int(count(a.chat_tokens)) if a.chat_tokens else None,
                 int(count(a.valid_tokens)) if a.valid_tokens else None, a.pretrain, a.seed)
    t, v = meta["train"], meta["valid"]
    print(f"{a.out}: train {t['tokens']} tokens ({t['chat_docs']} conversations, {t['pretrain_docs']} pretraining "
          f"documents = {t['pretrain_tokens']} tokens), {t['trained']} trained targets; valid {v['tokens']} tokens "
          f"({v['chat_docs']} conversations), {v['trained']} trained targets")


if __name__ == "__main__":
    main()
