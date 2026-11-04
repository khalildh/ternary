"""The calculator tool: its meaning (the spec the compiled net examples/wire/calc_net.tern is checked against), its
token layout, the net's token embedding, and random sessions (docs/tfs_tools.md).

Tokens, ids LO .. LO + 18:

    LO + 0..5     <|calc|> <|calc_add|> <|calc_sub|> <|calc_mul|> <|calc_div|> <|calc_eq|>      the model writes these
    LO + 6..15    <|calc_0|> .. <|calc_9|>                                                     the model writes these
    LO + 16..18   <|calc_done|> <|calc_err|> <|calc_minus|>                                    reserved: only forced

    <|calc|> A OP B <|calc_eq|>  ->  [minus] digits of (A OP B) <|calc_done|>     A, B: 1..8 digits
                                 ->  <|calc_err|>                                  anything else (division: exact only)

The digits may instead be ten base-vocabulary tokens (`digits=`, e.g. a tokenizer's "0".."9", and `minus=`): operands
take either set, the answer is written in the configured one. The spec is positional (a function of the stream, no
queue): at position p, if the latest calc marker (call, operator, eq, done, err) is <|calc_eq|> at e, the tool forces
resp(e)[p - e] while p - e < len(resp(e)), and is silent otherwise. A transcript that follows the forced tokens gets
the whole response; one that does not (another tool's answer took the position, tfs/tools.py) gets the rest of it at
the same offsets.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

S = 19
ND = 8
NAMES = ["calc", "add", "sub", "mul", "div", "eq"] + [str(v) for v in range(10)] + ["done", "err", "minus"]
EMIT = 16
OPS = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
       "div": lambda a, b: a // b if b and a % b == 0 else None}
SYM = {"add": "+", "sub": "-", "mul": "*", "div": "/"}


class Layout:
    def __init__(self, lo, digits=None, minus=None):
        self.lo = lo
        for i, n in enumerate(NAMES[:6] + NAMES[16:]):
            setattr(self, n.upper(), lo + NAMES.index(n))
        self.own = [lo + 6 + v for v in range(10)]
        self.digits = list(digits) if digits is not None else self.own      # the answer's digits
        self.minus = minus if minus is not None else self.MINUS
        self.dval = {t: v for v, t in enumerate(self.own)}
        self.dval.update({t: v for v, t in enumerate(self.digits)})
        self.ops = {self.ADD: "add", self.SUB: "sub", self.MUL: "mul", self.DIV: "div"}
        self.markers = {self.CALC, self.EQ, self.DONE, self.ERR, *self.ops}

    def name(self, t):
        i = t - self.lo
        return f"<|calc_{NAMES[i]}|>" if i else "<|calc|>"

    def tokens(self):
        return [self.name(self.lo + i) for i in range(S)]

    def reserved(self):
        return range(self.lo + EMIT, self.lo + S)

    def number(self, n):
        """The tokens of a non-negative integer in the answer's digits."""
        return [self.digits[int(c)] for c in str(n)]

    def call(self, a, op, b):
        return [self.CALC, *self.number(a), {v: k for k, v in self.ops.items()}[op], *self.number(b), self.EQ]


def respond(lay, toks, e):
    """The response to the <|calc_eq|> at position e of toks."""
    def last(pred, before):
        for j in range(before - 1, 0, -1):
            if pred(toks[j]):
                return j
        return None
    c = last(lambda t: t == lay.CALC, e)
    o = last(lambda t: t in lay.ops, e)
    x = last(lambda t: t in (lay.EQ, lay.DONE, lay.ERR), e)
    if c is None or o is None or c > o or (x is not None and x > c):
        return [lay.ERR]
    A, B = toks[c + 1:o], toks[o + 1:e]
    if not (1 <= len(A) <= ND and 1 <= len(B) <= ND) or any(t not in lay.dval for t in A + B):
        return [lay.ERR]
    a = int("".join(str(lay.dval[t]) for t in A))
    b = int("".join(str(lay.dval[t]) for t in B))
    r = OPS[lay.ops[toks[o]]](a, b)
    if r is None:
        return [lay.ERR]
    return ([lay.minus] if r < 0 else []) + lay.number(abs(r)) + [lay.DONE]


class Spec:
    """feed(t): the token at the next position; returns the token the calculator forces after it, or None."""

    def __init__(self, lay):
        self.lay = lay
        self.toks = []
        self.mark = None                 # latest calc marker's position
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
    """The net's token embedding for vocabulary V (calc_net.tern's feature names)."""
    def table(fnames, V):
        F = np.zeros((V, len(fnames)), np.int64)
        col = {n: i for i, n in enumerate(fnames)}
        ids = np.arange(V)
        for n, i in col.items():
            if n.startswith("code"):
                F[:, i] = 2 * ((ids >> int(n[4:])) & 1) - 1
        for t in lay.markers:
            F[t, col["MARK"]] = 1
        F[lay.CALC, col["CALC"]] = 1
        for t, k in lay.ops.items():
            F[t, col["OP"]] = F[t, col[k.upper()]] = 1
        F[lay.EQ, col["EQ"]] = 1
        for t in (lay.EQ, lay.DONE, lay.ERR):
            F[t, col["XM"]] = 1
        for t, v in lay.dval.items():
            F[t, col["DIG"]], F[t, col["DVAL"]] = 1, v
        return F
    return table


def export(out_dir, lay, V):
    """Build and export the net (runs calc_net.tern in the interpreter, a few seconds)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dg = "own" if lay.digits == lay.own else ",".join(map(str, lay.digits))
    mn = "own" if lay.minus == lay.MINUS else str(lay.minus)
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/calc_net.tern"), str(lay.lo), str(V),
                        dg, mn, str(out_dir)], capture_output=True, text=True, cwd=ROOT, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-4000:])
    return r.stdout


def operand(rng, nd=None):
    nd = nd or int(rng.integers(1, ND + 1))
    return int(rng.integers(10 ** (nd - 1) if nd > 1 else 0, 10 ** nd))


def session(lay, rng, n_calls=8, vocab=range(1, 20), bad=0.2, follow=True):
    """A random transcript: ordinary tokens and calls (some malformed: long or empty operands, stray markers, inexact
    or by-zero division), every forced response followed (follow=False: none followed)."""
    vocab = list(vocab)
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

    put([0])
    for _ in range(n_calls):
        put([int(x) for x in rng.choice(vocab, int(rng.integers(0, 4)))])
        op = ["add", "sub", "mul", "div"][int(rng.integers(4))]
        a, b = operand(rng), operand(rng)
        if op == "div" and rng.random() < 0.6:
            a = b * int(rng.integers(0, 10 ** int(rng.integers(1, 5))))
            if a >= 10 ** ND:
                a = b
        call = lay.call(a, op, b)
        if rng.random() < 0.5:           # the own digits in operands, the configured ones in answers
            call = [lay.own[lay.dval[t]] if t in lay.dval else t for t in call]
        if rng.random() < bad:
            k = int(rng.integers(6))
            if k == 0:
                call = [lay.CALC, *lay.number(10 ** ND + a), call[-2 - len(str(b))], *lay.number(b), lay.EQ]
            elif k == 1:
                call = [lay.CALC, call[1 + len(str(a))], *lay.number(b), lay.EQ]
            elif k == 2:
                call = call[:-1] + [int(rng.choice(vocab)), lay.EQ]
            elif k == 3:
                call = [lay.EQ]
            elif k == 4:
                call = [lay.CALC, *lay.number(a), lay.EQ]
            else:
                call = lay.call(a, "div", 0)
        put(call)
    put([int(x) for x in rng.choice(vocab, 2)])
    while follow and nxt is not None:
        toks.append(nxt)
        nxt = sp.feed(nxt)
    return toks
