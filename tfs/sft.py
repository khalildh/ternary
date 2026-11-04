"""Tool-use fine-tuning data for the merged model (docs/tfs.md "Teaching the model to call it"): synthetic sessions in
the chat template where the assistant saves, reads and lists files through the filesystem tokens, written as an SFT
data dir of examples/hybrid_int_train.tern (phase0/sft_data.py's layout: train.bin / valid.bin uint16 ids, documents
ending with 0; train.mask.bin / valid.mask.bin one byte per token, 1 = a trained target).

A session starts with BOS, then the stubs of 0..4 mounted files (`<|fs_write|> PATH <|fs_mount|> <|fs_end|>
<|fs_new_k|>`, tfs/disk.py): their text is on disk, not in the context, so the only way to answer a question about one
is to read it. Then user / assistant turns:

    remember my color is red .          ->  <|fs_write|> color <|fs_text|> red <|fs_end|> [<|fs_new_k|>] ok , i saved your color .
    what is my color ?                  ->  <|fs_read|> color <|fs_end|> [<|fs_data|> red <|fs_done|>] your color is red .
                                            (not found: [<|fs_none|>] i do not know your color .)
    what do you know ?                  ->  <|fs_list|> <|fs_end|> [<|fs_item_0|> color ... <|fs_done|>] i know your color , ...
    forget my color .                   ->  <|fs_delete|> color <|fs_end|> [<|fs_del_k|>] ok , i forgot your color .
                                            (not found: [<|fs_none|>] i do not know your color .)
    hello .                             ->  hello ! how can i help ?

The bracketed tokens are what the net forces (tfs/ref.py Spec, run over the session as it is written): their mask is
0, since the model never has to predict them; everything else in a reply is 1, and system / user turns 0, as in
phase0/sft_data.py. The mask of a mounted stub is 0 too (the runtime writes it).

Python because it encodes with the run's Hugging Face tokenizer (the toy one of tfs/toy.py, or a real run's
tokenizer.json grown by tfs/merge.py).

    uv run python -m tfs.sft --tokenizer RUN/tokenizer.json --out data/sft-tfs --sessions 20000
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import io_ops as IO
from . import ref

ATTRS = ["color", "pet", "city", "food", "friend", "car", "book", "song", "game", "drink", "sport", "job", "school",
         "team", "movie", "flower", "street", "teacher", "boss", "planet"]
PEOPLE = ["mom", "dad", "sam", "alex", "kim"]
VALUES = ["red", "blue", "green", "black", "white", "pink", "gold", "paris", "rome", "tokyo", "lima", "oslo", "cairo",
          "pizza", "rice", "soup", "bread", "cake", "tea", "milk", "juice", "coffee", "max", "bella", "luna", "rocky",
          "tennis", "chess", "golf", "soccer", "jazz", "rock", "blues", "doctor", "nurse", "pilot", "chef", "farmer",
          "rose", "lily", "tulip", "mars", "venus", "saturn", "oak", "maple", "pine", "river", "lake", "hill"]
CHAT = [("hello .", "hello ! how can i help ?"), ("thanks .", "you are welcome ."), ("how are you ?", "i am fine ."),
        ("good night .", "good night !"), ("who are you ?", "i am a small model with a filesystem .")]


def words():
    """Every word the sessions use (for the toy tokenizer)."""
    out = set(ATTRS + PEOPLE + VALUES)
    for t in ("remember my is . ? 's what do you know and ok , i saved your updated is do not nothing "
              "the file says files have list forget forgot").split():
        out.add(t)
    for a, b in CHAT:
        out.update(a.split() + b.split())
    return sorted(out)


class Writer:
    """One session's tokens and mask, the spec run alongside to know what the net forces."""

    def __init__(self, enc, lay, tmpl, disk):
        self.enc, self.lay, self.tmpl = enc, lay, tmpl
        self.sp = ref.Spec(lay, disk)
        self.ids, self.mask = [], []

    def put(self, ids, m):
        for t in ids:
            self.ids.append(t)
            self.mask.append(m)
            self.sp.feed(t)
            while self.sp.queue:              # the net's response: written out, never a target
                q = self.sp.queue[0]
                self.ids.append(q)
                self.mask.append(0)
                self.sp.feed(q)

    def text(self, s, m):
        self.put(self.enc(" " + s), m)

    def response(self):
        """The forced tokens of the last call (after its END)."""
        out = []
        for t in reversed(self.ids):
            if t == self.lay.END:
                break
            out.append(t)
        return out[::-1]


def path_of(rng, enc):
    a = ATTRS[int(rng.integers(len(ATTRS)))]
    if rng.random() < 0.25:
        p = PEOPLE[int(rng.integers(len(PEOPLE)))]
        return f"{p} 's {a}", enc(" " + p) + enc(" " + a)
    return f"my {a}", enc(" " + a)


def session(rng, enc, lay, tmpl, max_turns=8, forget=0.0, info=None):
    """One session: (ids, mask). tmpl: the chat template's ids {user, assistant, end}. forget: the share of "forget"
    turns (deletes), taken from the reads'. info (a dict): gets "mounted", the mounted files [(path, text)] in stub
    order (the net's virtual blocks, disk.virtual_entries)."""
    U, A, E = tmpl["user"], tmpl["assistant"], tmpl["end"]
    mounted = {}
    names = {}
    for _ in range(int(rng.integers(0, 5))):
        say, p = path_of(rng, enc)
        if tuple(p) in mounted:
            continue
        val = [VALUES[int(rng.integers(len(VALUES)))] for _ in range(int(rng.integers(1, 3)))]
        mounted[tuple(p)] = tuple(enc(" " + " and ".join(val)))
        names[tuple(p)] = say
    if info is not None:
        info["mounted"] = [(list(p), list(t)) for p, t in mounted.items()]
    w = Writer(enc, lay, tmpl, mounted)
    w.put([0], 0)
    for p in mounted:
        w.put([lay.WRITE, *p, lay.MOUNT, lay.END], 0)
    known = dict(names)
    for _ in range(int(rng.integers(2, max_turns + 1))):
        r = rng.random()
        w.put([U], 0)
        if r < 0.3:                                   # remember
            say, p = path_of(rng, enc)
            if known and rng.random() < 0.3:          # overwrite a known one
                p = list(list(known)[int(rng.integers(len(known)))])
                say = known[tuple(p)]
            val = [VALUES[int(rng.integers(len(VALUES)))] for _ in range(int(rng.integers(1, 3)))]
            vs = " and ".join(val)
            w.text(f"remember {say} is {vs} .", 0)
            w.put([E, A], 0)
            w.put([lay.WRITE, *p, lay.TEXT, *enc(" " + vs), lay.END], 1)
            ack = w.response()
            if lay.kind(ack[0]) == "err":
                w.text("i could not save that .", 1)
            else:
                w.text(f"ok , i saved {say.replace('my ', 'your ')} .", 1)
                known[tuple(p)] = say
        elif r < 0.7 - forget:                        # recall: a known file most of the time
            if known and rng.random() < 0.8:
                p = list(list(known)[int(rng.integers(len(known)))])
                say = known[tuple(p)]
            else:
                say, p = path_of(rng, enc)
            w.text(f"what is {say} ?", 0)
            w.put([E, A], 0)
            w.put([lay.READ, *p, lay.END], 1)
            res = w.response()
            yours = say.replace("my ", "your ")
            if lay.kind(res[0]) == "data":
                w.put(enc(f" {yours} is"), 1)
                w.put(dec_ids(res), 1)
                w.text(".", 1)
            else:
                w.text(f"i do not know {yours} .", 1)
        elif r < 0.7:                                 # forget: a known file most of the time
            if known and rng.random() < 0.8:
                p = list(list(known)[int(rng.integers(len(known)))])
                say = known[tuple(p)]
            else:
                say, p = path_of(rng, enc)
            w.text(f"forget {say} .", 0)
            w.put([E, A], 0)
            w.put([lay.DELETE, *p, lay.END], 1)
            yours = say.replace("my ", "your ")
            if lay.kind(w.response()[0]) == "del":
                w.text(f"ok , i forgot {yours} .", 1)
            else:
                w.text(f"i do not know {yours} .", 1)
            known.pop(tuple(p), None)
        elif r < 0.85:                                # list
            w.text("what do you know ?", 0)
            w.put([E, A], 0)
            w.put([lay.LIST, lay.END], 1)
            live = [(p, t) for _, p, t in w.sp.live_files()]
            if live:
                w.text("i know", 1)
                for i, (p, _) in enumerate(live):
                    if i:
                        w.text(",", 1)
                    w.put(list(p), 1)
                w.text(".", 1)
            else:
                w.text("i know nothing .", 1)
        else:
            a, b = CHAT[int(rng.integers(len(CHAT)))]
            w.text(a, 0)
            w.put([E, A], 0)
            w.text(b, 1)
        w.put([E], 1)
    return w.ids, w.mask


def dec_ids(res):
    """The text of a <|fs_data|> ... <|fs_done|> response (the ids between)."""
    return list(res[1:-1])


def template(tok):
    ids = {k: tok.token_to_id(f"<|{k}|>") for k in ("user", "assistant", "end")}
    assert all(v is not None for v in ids.values()), "the tokenizer needs <|user|> <|assistant|> <|end|>"
    return ids


@IO.guarded  # training data: no live in-forward I/O (docs/tfs_io_ops.md)
def build(tokenizer_path, out, sessions, valid, seed=0, max_turns=8, forget=0.15):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    v0 = tok.token_to_id("<|fs_write|>")
    assert v0 is not None, "a tokenizer grown by tfs/merge.py (it has the filesystem tokens)"
    lay = ref.Layout(v0)
    assert lay.V <= 65536

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    tm = template(tok)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    stats = {}
    for split, n in (("train", sessions), ("valid", valid)):
        ids, mask = [], []
        for _ in range(n):
            a, m = session(rng, enc, lay, tm, max_turns, forget)
            ids += a
            mask += m
        np.asarray(ids, np.uint16).tofile(out / f"{split}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        stats[split] = {"sessions": n, "tokens": len(ids), "trained": int(np.sum(mask))}
    import shutil
    shutil.copyfile(tokenizer_path, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps({"kind": "tfs-sft", "v0": v0, **stats}, indent=1))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sessions", type=int, default=20000)
    ap.add_argument("--valid", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--forget", type=float, default=0.15, help="the share of forget (delete) turns")
    a = ap.parse_args()
    print(build(a.tokenizer, a.out, a.sessions, a.valid, a.seed, forget=a.forget))


if __name__ == "__main__":
    main()
