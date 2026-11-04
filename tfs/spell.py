"""The speller: exact letter counting and spelling of the model's own tokens (docs/tfs_spell.md). Its meaning (the spec
the compiled net examples/wire/spell_net.tern is checked against), its token layout, the letter table built from any
tokenizer.json, the net's token embedding and random sessions.

Tokens, ids LO .. LO + 44:

    LO + 0..4     <|spell|> <|spell_rev|> <|spell_len|> <|spell_count|> <|spell_at|>     the calls (the model writes them)
    LO + 5, 6     <|spell_in|> <|spell_eq|>                                              the model writes these
    LO + 7..32    <|spell_a|> .. <|spell_z|>                                             letters (written and forced)
    LO + 33..42   <|spell_0|> .. <|spell_9|>                                             digits (written and forced)
    LO + 43, 44   <|spell_done|> <|spell_err|>                                           reserved: only forced

    <|spell|> WORD <|spell_eq|>                      ->  the word's letters, first to last, <|spell_done|>
    <|spell_rev|> WORD <|spell_eq|>                  ->  the letters last to first, <|spell_done|>
    <|spell_len|> WORD <|spell_eq|>                  ->  the number of letters (decimal digits), <|spell_done|>
    <|spell_count|> X <|spell_in|> WORD <|spell_eq|> ->  how many times letter X is in the word (digits), <|spell_done|>
    <|spell_at|> D [D] <|spell_in|> WORD <|spell_eq|> -> the D-th letter (1-based), <|spell_done|>
                                                     ->  <|spell_err|> anything else (D out of 1..len, X not a letter, ..)

WORD is 1..M tokens (M = 8) of the base vocabulary or the tool's letters, each of whose text is 1..K letters (K: the
longest such token, at most 16) once the tokenizer's word-boundary marks (a leading space, GPT-2's "Ġ", SentencePiece's
"▁", WordPiece's "##") are stripped. Letters are a..z, case-folded (A..Z read as a..z); a token with any other character
(a digit, an apostrophe, a non-ASCII letter) is not a word token, and a word holding one is an error. X is one token
whose text is a single letter (the tool's <|spell_x|> or a base token such as "a"); D are digit tokens.

The answer's letters are the base vocabulary's single-letter tokens where it has them ("a", "i" in the toy tokenizer)
and the tool's own <|spell_x|> otherwise; its digits are the base "0".."9" if all ten exist, else the tool's. Both are
configurable (`letters=`, `digits=`). The table (every token's letters) is the net's token embedding: the net itself
does not depend on the tokenizer, only on K and M.

The spec is positional, as the calculator's (tfs/calc.py): at position p, if the latest speller marker (a call, in,
eq, done, err) is <|spell_eq|> at e, the tool forces resp(e)[p - e] while p - e < len(resp(e)), and is silent otherwise.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

S = 45
M = 8                   # word tokens at most
KMAX = 16               # letters per token at most
CALLS = ["spell", "rev", "len", "count", "at"]
ABC = "abcdefghijklmnopqrstuvwxyz"
NAMES = CALLS + ["in", "eq"] + list(ABC) + [str(v) for v in range(10)] + ["done", "err"]
EMIT = 43


def strip_marks(s):
    """A token's text without its word-boundary marks."""
    for p in ("##", "Ġ", "▁", " "):
        while s.startswith(p):
            s = s[len(p):]
    return s


def letters_of(s, kmax=KMAX):
    """A token text's letter codes 1..26 (case-folded), or None if it is not 1..kmax letters a..z."""
    if s is None:
        return None
    s = strip_marks(s)
    if not 1 <= len(s) <= kmax or not all(c.isascii() and c.isalpha() for c in s):
        return None
    return [ABC.index(c) + 1 for c in s.lower()]


def token_texts(tokenizer_json):
    """Every id's text in a tokenizer.json (None for special tokens), for the letter table. Byte-level BPE vocabularies
    (GPT-2's bytes-to-unicode alphabet) are mapped back to text; other models' vocabulary strings are taken as they
    are (letters_of strips the boundary marks)."""
    t = json.loads(Path(tokenizer_json).read_text())
    vocab = dict(t["model"]["vocab"]) if isinstance(t["model"]["vocab"], dict) else \
        {p[0]: i for i, p in enumerate(t["model"]["vocab"])}          # Unigram: [[piece, score], ...]
    special = {a["id"] for a in t.get("added_tokens", []) if a.get("special")}
    for a in t.get("added_tokens", []):
        vocab.setdefault(a["content"], a["id"])
    n = max(vocab.values()) + 1
    out = [None] * n
    bytelevel = "ByteLevel" in json.dumps(t.get("pre_tokenizer")) or "ByteLevel" in json.dumps(t.get("decoder"))
    inv = {}
    if bytelevel:
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), 256))
        cs, k = bs[:], 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + k)
                k += 1
        inv = {chr(c): b for b, c in zip(bs, cs)}
    for s, i in vocab.items():
        if i in special:
            continue
        if bytelevel and all(ch in inv for ch in s):
            try:
                s = bytes(inv[ch] for ch in s).decode("utf-8")
            except UnicodeDecodeError:
                continue
        out[i] = s
    return out


class Layout:
    """lo: the block's first id; texts: the base vocabulary's token texts (ids 0 .. len - 1; None: no letters)."""

    def __init__(self, lo, texts=(), letters=None, digits=None, M_=M, K=None):
        self.lo, self.M = lo, M_
        for i, n in enumerate(NAMES):
            if len(n) > 1:
                setattr(self, n.upper(), lo + i)
        self.calls = {lo + i: k for i, k in enumerate(CALLS)}
        self.own_letters = [lo + 7 + i for i in range(26)]
        self.own_digits = [lo + 33 + v for v in range(10)]
        texts = list(texts)
        self.texts = texts
        lt = [letters_of(s) for s in texts]
        self.K = K or max([len(x) for x in lt if x] + [1])
        self.lets = {t: x for t, x in enumerate(lt) if x and len(x) <= self.K}
        for i, t in enumerate(self.own_letters):
            self.lets[t] = [i + 1]
        if letters is None:            # a base token whose text is exactly the letter, else the tool's own
            exact = {}
            for t, s in enumerate(texts):
                if s is not None and len(s) == 1 and s in ABC:
                    exact.setdefault(s, t)
            letters = [exact.get(ch, self.own_letters[i]) for i, ch in enumerate(ABC)]
        if digits is None:
            ex = {}
            for t, s in enumerate(texts):
                if s is not None and len(s) == 1 and s.isdigit() and s.isascii():
                    ex.setdefault(s, t)
            digits = [ex[str(v)] for v in range(10)] if len(ex) == 10 else self.own_digits
        self.letters, self.digits = list(letters), list(digits)
        self.letter = {t: x[0] for t, x in self.lets.items() if len(x) == 1}      # X tokens: a single letter
        self.dval = {t: v for v, t in enumerate(self.own_digits)}
        self.dval.update({t: v for v, t in enumerate(self.digits)})
        self.markers = {*self.calls, self.IN, self.EQ, self.DONE, self.ERR}
        assert not (self.markers & set(self.lets)) and not (self.markers & set(self.dval))

    def name(self, t):
        n = NAMES[t - self.lo]
        return "<|spell|>" if n == "spell" else f"<|spell_{n}|>"

    def tokens(self):
        return [self.name(self.lo + i) for i in range(S)]

    def reserved(self):
        return range(self.lo + EMIT, self.lo + S)

    def number(self, n):
        return [self.digits[int(c)] for c in str(n)]

    def word(self, s):
        """A string of letters as the tool's own letter tokens."""
        return [self.own_letters[ABC.index(c)] for c in s]

    def call(self, kind, word, arg=None):
        """kind in CALLS; word: token ids; arg: the letter token (count) or the index (at)."""
        k = {v: t for t, v in self.calls.items()}[kind]
        if kind == "count":
            return [k, arg, self.IN, *word, self.EQ]
        if kind == "at":
            return [k, *[self.own_digits[int(c)] for c in str(arg)], self.IN, *word, self.EQ]
        return [k, *word, self.EQ]

    def config(self):
        return {"letters": self.letters, "digits": self.digits, "M": self.M, "K": self.K}


def respond(lay, toks, e):
    """The response to the <|spell_eq|> at position e of toks."""
    def last(pred, before):
        for j in range(before - 1, 0, -1):
            if pred(toks[j]):
                return j
        return None
    c = last(lambda t: t in lay.calls, e)
    x = last(lambda t: t in (lay.EQ, lay.DONE, lay.ERR), e)
    i = last(lambda t: t == lay.IN, e)
    if c is None or (x is not None and x > c):
        return [lay.ERR]
    kind = lay.calls[toks[c]]
    after = i is not None and i > c
    if kind in ("spell", "rev", "len"):
        if after:
            return [lay.ERR]
        start = c
    else:
        if not after:
            return [lay.ERR]
        start = i
    word = toks[start + 1:e]
    if not 1 <= len(word) <= lay.M or any(t not in lay.lets for t in word):
        return [lay.ERR]
    ls = [x for t in word for x in lay.lets[t]]
    L = lambda v: lay.letters[v - 1]  # noqa: E731
    if kind == "spell":
        return [L(v) for v in ls] + [lay.DONE]
    if kind == "rev":
        return [L(v) for v in reversed(ls)] + [lay.DONE]
    if kind == "len":
        return lay.number(len(ls)) + [lay.DONE]
    arg = toks[c + 1:i]
    if kind == "count":
        if len(arg) != 1 or arg[0] not in lay.letter:
            return [lay.ERR]
        return lay.number(ls.count(lay.letter[arg[0]])) + [lay.DONE]
    if not 1 <= len(arg) <= 2 or any(t not in lay.dval for t in arg):
        return [lay.ERR]
    k = int("".join(str(lay.dval[t]) for t in arg))
    if not 1 <= k <= len(ls):
        return [lay.ERR]
    return [L(ls[k - 1]), lay.DONE]


class Spec:
    """feed(t): the token at the next position; returns the token the speller forces after it, or None."""

    def __init__(self, lay):
        self.lay = lay
        self.toks = []
        self.mark = None
        self.resp = None

    def feed(self, t):
        lay, p = self.lay, len(self.toks)
        self.toks.append(t)
        if t in lay.markers:
            self.mark = p
            self.resp = respond(lay, self.toks, p) if t == lay.EQ else None
        if self.resp is None:
            return None
        o = p - self.mark
        return self.resp[o] if o < len(self.resp) else None


def forced(lay, toks):
    sp = Spec(lay)
    return [sp.feed(t) for t in toks]


def features(lay):
    """The net's token embedding (spell_net.tern's feature names): the letter table is here."""
    def table(fnames, V):
        F = np.zeros((V, len(fnames)), np.int64)
        col = {n: i for i, n in enumerate(fnames)}
        ids = np.arange(V)
        for n, i in col.items():
            if n.startswith("code"):
                F[:, i] = 2 * ((ids >> int(n[4:])) & 1) - 1
        for t in lay.markers:
            F[t, col["MARK"]] = 1
        for t, k in lay.calls.items():
            F[t, col["CALL"]] = F[t, col["K_" + k.upper()]] = 1
        F[lay.IN, col["IN"]] = 1
        F[lay.EQ, col["EQ"]] = 1
        for t in (lay.EQ, lay.DONE, lay.ERR):
            F[t, col["XM"]] = 1
        for t, x in lay.lets.items():
            if t < V:
                F[t, col["WORD"]], F[t, col["TL"]] = 1, len(x)
                for k, v in enumerate(x):
                    F[t, col[f"L{k}"]] = v
        for t, v in lay.letter.items():
            if t < V:
                F[t, col["LET"]] = v
        for t, v in lay.dval.items():
            F[t, col["DIG"]], F[t, col["DVAL"]] = 1, v
        return F
    return table


def export(out_dir, lay, V):
    """Build and export the net (runs spell_net.tern in the interpreter), and save the layout (spell.json: the
    letter table's texts and the answer tokens) next to it."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/spell_net.tern"), str(lay.lo), str(V),
                        str(lay.M), str(lay.K), ",".join(map(str, lay.letters)), ",".join(map(str, lay.digits)),
                        str(out_dir)], capture_output=True, text=True, cwd=ROOT, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-4000:])
    (out_dir / "spell.json").write_text(json.dumps({"texts": lay.texts, **lay.config()}) + "\n")
    return r.stdout


def load_layout(lo, d):
    m = json.loads((Path(d) / "spell.json").read_text())
    return Layout(lo, m["texts"], m["letters"], m["digits"], m["M"], m["K"])


def session(lay, rng, n_calls=8, vocab=range(1, 20), bad=0.2, follow=True):
    """A random transcript: ordinary tokens and calls on random words of the vocabulary's word tokens and the tool's
    letters (some malformed: too long, empty, a non-letter token in the word, an index out of range, a bad letter,
    stray markers), every forced response followed (follow=False: none followed)."""
    vocab = list(vocab)
    words = sorted(t for t in lay.lets if t < lay.lo)
    sp = Spec(lay)
    toks, nxt = [], None

    def put(ts):
        nonlocal nxt
        for t in ts:
            while follow and nxt is not None:
                toks.append(nxt)
                nxt = sp.feed(nxt)
            toks.append(t)
            nxt = sp.feed(t)

    def word():
        m = int(rng.integers(1, lay.M + 1)) if rng.random() < 0.3 else int(rng.integers(1, 4))
        return [int(rng.choice(words)) if words and rng.random() < 0.7 else int(rng.choice(lay.own_letters))
                for _ in range(m)]

    put([0])
    for _ in range(n_calls):
        put([int(x) for x in rng.choice(vocab, int(rng.integers(0, 4)))])
        kind = CALLS[int(rng.integers(5))]
        w = word()
        n = sum(len(lay.lets[t]) for t in w)
        arg = None
        if kind == "count":
            letters = sorted(lay.letter)
            arg = int(rng.choice(letters))
            if rng.random() < 0.6:          # a letter of the word
                v = lay.lets[w[int(rng.integers(len(w)))]][0]
                arg = lay.own_letters[v - 1]
        elif kind == "at":
            arg = int(rng.integers(1, min(n, 99) + 1))
        call = lay.call(kind, w, arg)
        if rng.random() < bad:
            k = int(rng.integers(7))
            if k == 0:
                call = lay.call(kind, [int(rng.choice(words or lay.own_letters))] * (lay.M + 1), arg)
            elif k == 1:
                call = call[:-1 - len(w)] + [lay.EQ]                       # empty word
            elif k == 2:
                call = call[:-1] + [int(rng.choice(vocab)), lay.EQ]        # maybe not a word token
            elif k == 3:
                call = [lay.EQ]
            elif k == 4:
                call = lay.call("at", w, n + int(rng.integers(0, 3)))      # out of range (or 0 .. n + 2)
            elif k == 5:
                call = [lay.COUNT, int(rng.choice(vocab)), lay.IN, *w, lay.EQ]          # maybe not a letter
            else:
                call = [call[0], lay.IN, *call[1:]]                        # a stray in
        put(call)
    put([int(x) for x in rng.choice(vocab, 2)])
    while follow and nxt is not None:
        toks.append(nxt)
        nxt = sp.feed(nxt)
    return toks
