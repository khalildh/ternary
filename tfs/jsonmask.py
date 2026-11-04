"""The JSON mask: a compiled tool that masks instead of forcing (docs/tfs_json.md). Its token layout, its meaning (the
positional spec the net examples/wire/json_net.tern is checked against), an independent reference grammar (a
pushdown automaton), the net's token embedding, rendering to JSON text, and random streams.

Tokens, ids LO .. LO + S - 1 (S = 10 + 4 D, D the depth limit, 4 by default: 26 tokens):

    LO + 0          <|json|>                                       the model writes it: a region starts
    LO + 1          <|json_end|>                                   the region ends (only where the value is complete)
    LO + 2, 3       <|json_colon|> <|json_comma|>                  ":" ","
    LO + 4, 5, 6    <|json_key|> <|json_str|> <|json_q|>          '"' opening a key, opening a string, closing either
    LO + 7, 8, 9    <|json_true|> <|json_false|> <|json_null|>
    then D each     <|json_obj{d}|> <|json_obj{d}_end|> <|json_arr{d}|> <|json_arr{d}_end|>     "{" "}" "[" "]" at depth d

All but <|json|> are reserved: outside a region they are B nb lower (tfs/tools.py's mask M), like any tool's reserved
tokens; in a region the tool lifts that and applies its own mask. A string's words are base tokens other than the
base specials (`specials`: the chat template's tokens, BOS).

The spec is positional, a function of the stream (as the net computes it): at position t,
    active   the latest <|json|> / <|json_end|> is <|json|>
    kind     the kind of the latest structural token (any of the block but <|json_end|>)
    d        the depth after the latest bracket or <|json|> (an open at depth i: i, a close: i - 1, <|json|>: 0)
    obj      the latest opening bracket at depth d is an object's (d >= 1)
    iskey    the latest opening quote is a key's
    word     the token at t is a word
and the allowed classes follow (`allowed`). On every prefix the mask allows, this equals the grammar's (`Grammar`), by
construction of the tags; the tests check it.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

D_DEFAULT = 4
NK = 10
FIXED = ["json", "json_end", "json_colon", "json_comma", "json_key", "json_str", "json_q", "json_true", "json_false",
         "json_null"]
KINDS = ["kB", "kCOLON", "kCOMMA", "kQK", "kQV", "kQC", "kSCAL", "kOO", "kOC", "kAO", "kAC"]
TEXT = {"json_colon": ":", "json_comma": ",", "json_key": '"', "json_str": '"', "json_q": '"', "json_true": "true",
        "json_false": "false", "json_null": "null"}


def n_tokens(D=D_DEFAULT):
    return NK + 4 * D


class Layout:
    def __init__(self, lo, D=D_DEFAULT, specials=(0, 1, 2, 3, 4), v0=None):
        self.lo, self.D, self.S = lo, D, n_tokens(D)
        self.v0 = lo if v0 is None else v0                # base tokens: 0 .. v0 - 1 (other tools' blocks after)
        self.specials = sorted(int(x) for x in specials)
        for i, n in enumerate(FIXED):
            setattr(self, n[5:].upper() if n != "json" else "BEGIN", lo + i)
        self.BEGIN, self.END = lo, lo + 1
        self.OO = [None] + [lo + NK + i - 1 for i in range(1, D + 1)]
        self.OC = [None] + [lo + NK + D + i - 1 for i in range(1, D + 1)]
        self.AO = [None] + [lo + NK + 2 * D + i - 1 for i in range(1, D + 1)]
        self.AC = [None] + [lo + NK + 3 * D + i - 1 for i in range(1, D + 1)]
        self.SCAL = (self.TRUE, self.FALSE, self.NULL)
        self.WORD_CLS, self.REST_CLS = self.S, self.S + 1
        self.NCLS = self.S + 2

    def name(self, t):
        i = t - self.lo
        if i < NK:
            return f"<|{FIXED[i]}|>"
        k, d = divmod(i - NK, self.D)
        return f"<|json_{['obj', 'obj', 'arr', 'arr'][k]}{d + 1}{['', '_end', '', '_end'][k]}|>"

    def tokens(self):
        return [self.name(self.lo + i) for i in range(self.S)]

    def reserved(self):
        return range(self.lo + 1, self.lo + self.S)

    def cls(self, t):
        """A token's mask class: its index in the block, WORD (a base token but the specials), REST."""
        if self.lo <= t < self.lo + self.S:
            return t - self.lo
        if t < self.v0 and t not in self.specials:
            return self.WORD_CLS
        return self.REST_CLS

    def kind(self, t):
        """(kind index in KINDS or None, depth after it if a bracket / <|json|> else None, open depth, is object)."""
        if not (self.lo <= t < self.lo + self.S) or t == self.END:
            return None
        i = t - self.lo
        if i < NK:
            return {0: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 6, 9: 6}[i]
        k = (i - NK) // self.D
        return [7, 8, 9, 10][k]

    def bracket(self, t):
        """(depth after, open depth or None, object) for a bracket or <|json|>, else None."""
        if t == self.BEGIN:
            return 0, None, False
        i = t - self.lo
        if not (NK <= i < self.S):
            return None
        k, d = divmod(i - NK, self.D)
        d += 1
        return (d, d, k == 0) if k in (0, 2) else (d - 1, None, False)

    def render(self, toks, words):
        """A region's tokens (without <|json|> / <|json_end|>) as JSON text; words(t) -> a base token's text."""
        out, prev_word = [], False
        for t in toks:
            i = t - self.lo
            if 0 <= i < self.S:
                n = self.name(t)[2:-2]
                s = TEXT.get(n) or ("{" if "obj" in n and "end" not in n else "}" if "obj" in n else
                                    "[" if "end" not in n else "]")
                out.append(s)
                prev_word = False
            else:
                out.append((" " if prev_word else "") + words(t))
                prev_word = True
        return "".join(out)


# ---- the positional spec (the net's meaning) ---------------------------------------------------------------------

def allowed_classes(lay, active, kind, d, obj, iskey, word):
    """The allowed classes (a set) from the reads, with the circuit's formulas."""
    if not active:
        return None                                       # inactive: no mask at all
    D = lay.D
    k = (lambda j: int(kind == j))
    top = int(d == 0)
    ob = int(not top and obj)
    ar = int(not top and not obj)
    in_str = k(3) + k(4)
    vstart = k(0) + k(1) + k(9) + (k(2) & ar)
    kstart = k(7) + (k(2) & ob)
    kdone = k(5) & int(iskey)
    vdone = (k(5) & int(not iskey)) + k(6) + k(8) + k(10)
    out = set()
    if vdone and top:
        out.add(1)
    if kdone:
        out.add(2)
    if vdone and not top:
        out.add(3)
    if kstart:
        out.add(4)
    if vstart:
        out.update((5, 7, 8, 9))
    if in_str and word:
        out.add(6)
    for i in range(1, D + 1):
        if vstart and d == i - 1:
            out.update((NK + i - 1, NK + 2 * D + i - 1))
        if d == i and ob and (k(7) or vdone):
            out.add(NK + D + i - 1)
        if d == i and ar and (k(9) or vdone):
            out.add(NK + 3 * D + i - 1)
    if in_str:
        out.add(lay.WORD_CLS)
    return out


class Spec:
    """feed(t): the token at the next position; returns the allowed classes after it (None: the tool is inactive)."""

    def __init__(self, lay):
        self.lay = lay
        self.first = None
        self.reg = self.j = self.br = self.q = None
        self.opens = {}

    def feed(self, t):
        lay = self.lay
        if self.first is None:
            self.first = t
        if t in (lay.BEGIN, lay.END):
            self.reg = t
        if lay.kind(t) is not None:
            self.j = t
        if lay.bracket(t) is not None:
            self.br = t
            od = lay.bracket(t)[1]
            if od is not None:
                self.opens[od] = t
        if t in (lay.KEY, lay.STR):
            self.q = t
        return self.state(t)

    def _or_first(self, x):
        return self.first if x is None else x

    def reads(self, t):
        """(active, kind, d, obj, iskey, word) as the net reads them (a read with no flagged position: position 0)."""
        lay = self.lay
        reg, j, br, q = (self._or_first(x) for x in (self.reg, self.j, self.br, self.q))
        active = reg == lay.BEGIN
        kind = lay.kind(j)
        b = lay.bracket(br)
        d = b[0] if b is not None else 0
        op = self.opens.get(d, self.first) if d >= 1 else None
        ob = op is not None and lay.bracket(op) is not None and lay.bracket(op)[1] is not None and lay.bracket(op)[2]
        return active, kind, d, bool(ob), q == lay.KEY, lay.cls(t) == lay.WORD_CLS

    def state(self, t):
        return allowed_classes(self.lay, *self.reads(t))


def allowed_tokens(lay, classes, V):
    """The token ids of a set of classes (vocabulary V)."""
    return {t for t in range(V) if lay.cls(t) in classes}


# ---- the reference grammar: a pushdown automaton, independent of the tags' trick ------------------------------------

class Grammar:
    """The JSON subset as a stack machine. feed(t) -> False if t is not allowed; allowed() -> the allowed classes."""

    def __init__(self, lay):
        self.lay = lay
        self.stack = []                                   # 'o' / 'a' per open container
        self.expect = "value"                             # value, value_or_close, key, key_or_close, colon, after,
        self.role = None                                  # string_first, string_more, done
        self.ok = True

    def allowed(self):
        lay, D, n = self.lay, self.lay.D, len(self.stack)
        e, out = self.expect, set()
        if e in ("value", "value_or_close"):
            out.update((5, 7, 8, 9))
            if n < D:
                out.update((NK + n, NK + 2 * D + n))
            if e == "value_or_close":
                out.add(NK + 3 * D + n - 1)
        elif e in ("key", "key_or_close"):
            out.add(4)
            if e == "key_or_close":
                out.add(NK + D + n - 1)
        elif e == "colon":
            out.add(2)
        elif e == "after":
            if n == 0:
                out.add(1)
            else:
                out.add(3)
                out.add(NK + D + n - 1 if self.stack[-1] == "o" else NK + 3 * D + n - 1)
        elif e == "string_first":
            out.add(lay.WORD_CLS)
        elif e == "string_more":
            out.update((lay.WORD_CLS, 6))
        return out

    def feed_cls(self, c):
        if not self.ok or c not in self.allowed():
            self.ok = False
            return False
        lay, D = self.lay, self.lay.D
        if c == 1:
            self.expect = "done"
        elif c == 2:
            self.expect = "value"
        elif c == 3:
            self.expect = "key" if self.stack[-1] == "o" else "value"
        elif c in (4, 5):
            self.role = "key" if c == 4 else "value"
            self.expect = "string_first"
        elif c == lay.WORD_CLS:
            self.expect = "string_more"
        elif c == 6:
            self.expect = "colon" if self.role == "key" else "after"
        elif c in (7, 8, 9):
            self.expect = "after"
        else:
            k, _ = divmod(c - NK, D)
            if k == 0:
                self.stack.append("o")
                self.expect = "key_or_close"
            elif k == 2:
                self.stack.append("a")
                self.expect = "value_or_close"
            else:
                self.stack.pop()
                self.expect = "after"
        return True


def valid_region(lay, toks):
    """toks: a region's tokens after <|json|> (up to and with <|json_end|>): a complete valid value?"""
    g = Grammar(lay)
    for t in toks:
        if not g.feed_cls(lay.cls(t)):
            return False
    return g.expect == "done"


# ---- the net's embedding, export ---------------------------------------------------------------------------------

def features(lay):
    """The net's token embedding for vocabulary V (json_net.tern's feature names)."""
    def table(fnames, V):
        F = np.zeros((V, len(fnames)), np.int64)
        col = {n: i for i, n in enumerate(fnames)}
        ids = np.arange(V)
        for n, i in col.items():
            if n.startswith("code"):
                F[:, i] = 2 * ((ids >> int(n[4:])) & 1) - 1
        for t in range(V):
            if lay.cls(t) == lay.WORD_CLS:
                F[t, col["WORD"]] = 1
        for t in (lay.BEGIN, lay.END):
            F[t, col["REG"]] = 1
        F[lay.BEGIN, col["BEGIN"]] = 1
        for t in range(lay.lo, lay.lo + lay.S):
            k = lay.kind(t)
            if k is not None:
                F[t, col["J"]] = 1
                F[t, col[KINDS[k]]] = 1
            b = lay.bracket(t)
            if b is not None:
                F[t, col["BR"]] = 1
                F[t, col["BDEP"]] = b[0]
                if b[1] is not None:
                    F[t, col[f"OPEN{b[1] - 1}"]] = 1
                    F[t, col["OBJ"]] = int(b[2])
        for t in (lay.KEY, lay.STR):
            F[t, col["QO"]] = 1
        F[lay.KEY, col["ISKEY"]] = 1
        return F
    return table


def export(out_dir, lay, V):
    """Build and export the net (runs json_net.tern in the interpreter)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/json_net.tern"), str(lay.lo), str(V),
                        str(lay.D), str(out_dir)], capture_output=True, text=True, cwd=ROOT, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-4000:])
    return r.stdout


# ---- random streams ----------------------------------------------------------------------------------------------

def follow(lay, rng, n, words, p_end=0.3, toks=None):
    """Extend a stream by n tokens drawn uniformly from what the spec allows (a random region writer), outside a region
    sometimes opening one. Returns the tokens."""
    toks = list(toks or [0])
    sp = Spec(lay)
    st = None
    for t in toks:
        st = sp.feed(t)
    for _ in range(n):
        if st is None:
            t = lay.BEGIN if rng.random() < 0.3 else int(rng.choice(words))
        else:
            cls = sorted(st)
            if 1 in cls and rng.random() < p_end:
                c = 1
            else:
                c = int(rng.choice(cls))
            t = int(rng.choice(words)) if c == lay.WORD_CLS else lay.lo + c
        toks.append(t)
        st = sp.feed(t)
    return toks


def value_tokens(lay, rng, words, depth=0, max_depth=None, p_nest=0.4):
    """A random valid value at `depth` (the tokens), for completeness checks and SFT."""
    max_depth = lay.D if max_depth is None else max_depth
    r = rng.random()
    if depth < max_depth and r < p_nest:
        n = int(rng.integers(0, 4))
        if rng.random() < 0.5:
            out = [lay.OO[depth + 1]]
            for i in range(n):
                if i:
                    out.append(lay.COMMA)
                out += [lay.KEY, *[int(x) for x in rng.choice(words, int(rng.integers(1, 3)))], lay.Q, lay.COLON]
                out += value_tokens(lay, rng, words, depth + 1, max_depth, p_nest * 0.7)
            return out + [lay.OC[depth + 1]]
        out = [lay.AO[depth + 1]]
        for i in range(n):
            if i:
                out.append(lay.COMMA)
            out += value_tokens(lay, rng, words, depth + 1, max_depth, p_nest * 0.7)
        return out + [lay.AC[depth + 1]]
    if r < 0.85:
        return [lay.STR, *[int(x) for x in rng.choice(words, int(rng.integers(1, 3)))], lay.Q]
    return [int(rng.choice(lay.SCAL))]


def to_python(text):
    return json.loads(text)
