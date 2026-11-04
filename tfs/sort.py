"""The list tool: exact list operations (sort, descending sort, distinct items, reverse, min, max, k-th largest, count
of an item) on a list of numbers in the context. Its meaning (the spec the compiled net examples/wire/sort_net.tern is
checked against), its token layout, the net's token embedding and random sessions (docs/tfs_sort.md).

Tokens, ids LO .. LO + 22:

    LO + 0..7     <|sort|> <|sort_desc|> <|sort_uniq|> <|sort_rev|> <|sort_min|> <|sort_max|> <|sort_kth|>
                  <|sort_count|>                                                      the calls (the model writes them)
    LO + 8..10    <|sort_sep|> <|sort_arg|> <|sort_go|>                               the model writes these
    LO + 11..20   <|sort_0|> .. <|sort_9|>                                            the model writes these
    LO + 21..22   <|sort_done|> <|sort_err|>                                          reserved: only forced

    OP ITEMS <|sort_go|>                 ->  the answer, items separated by <|sort_sep|>, then <|sort_done|>
    OP ITEMS <|sort_arg|> A <|sort_go|>  ->  (kth, count) one number, then <|sort_done|>
                                         ->  <|sort_err|>    anything malformed

ITEMS is 1..NMAX numbers of 1..ND decimal digits, <|sort_sep|> between (leading zeros allowed: 007 is 7). The digits
may instead be ten base-vocabulary tokens (`digits=`): items take either set, the answer is written in the configured
one.

The answer is token-driven, as the net computes it (RASP-style: each step looks at what was written): at position p,
if the latest marker (a call, <|sort_go|>, <|sort_done|>, <|sort_err|>) is <|sort_go|> at g and the call is valid,
the latest choice point c in [g, p] is g or a separator written after a number (1..ND digits) in the answer. At c the
next item x is chosen from the list and from what was written:

    t = the number just before c (at g: -1 ascending, 1024 descending; the argument for count)
    m = separators after a number in the answer up to c (items written), e = those of them after t,
    n = the list's length, ct = how many items equal t
    sort / desc   x = t if e < ct, else the smallest item > t (the largest < t); another follows iff m + 1 < n
    uniq          x = the smallest item > t; another follows iff some item > x
    rev           x = item n - m (1-based); another follows iff n - m >= 2
    min / max     x = the smallest / largest item (at g only)
    kth / count   x = the k-th largest (with repeats; 1 <= k <= n) / the number of items equal to the argument (at g)

then x's digits are forced at offsets 0 .. L - 1 from c while the digits after c are x's first ones, and at offset L
<|sort_sep|> if another follows, else <|sort_done|>. A transcript that follows the forced tokens gets the whole
answer; one that writes something else gets the rule applied to what it wrote (counts saturate at KMAX).
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

S = 23
OPS = ["sort", "desc", "uniq", "rev", "min", "max", "kth", "count"]
NAMES = OPS + ["sep", "arg", "go"] + [str(v) for v in range(10)] + ["done", "err"]
EMIT = 21
ND = 3
NMAX = 32
KMAX = 33
ARGOPS = ("kth", "count")


class Layout:
    def __init__(self, lo, digits=None):
        self.lo = lo
        for i, n in enumerate(NAMES):
            if not n.isdigit():
                setattr(self, n.upper(), lo + i)
        self.own = [lo + 11 + v for v in range(10)]
        self.digits = list(digits) if digits is not None else self.own      # the answer's digits
        self.dval = {t: v for v, t in enumerate(self.own)}
        self.dval.update({t: v for v, t in enumerate(self.digits)})
        self.ops = {lo + i: n for i, n in enumerate(OPS)}
        self.opid = {n: lo + i for i, n in enumerate(OPS)}
        self.markers = {*self.ops, self.GO, self.DONE, self.ERR}

    def name(self, t):
        i = t - self.lo
        return "<|sort|>" if i == 0 else f"<|sort_{NAMES[i]}|>"

    def tokens(self):
        return [self.name(self.lo + i) for i in range(S)]

    def reserved(self):
        return range(self.lo + EMIT, self.lo + S)

    def number(self, n, own=False):
        ds = self.own if own else self.digits
        return [ds[int(c)] for c in str(n)]

    def call(self, op, items, arg=None, own=False):
        out = [self.opid[op]]
        for i, x in enumerate(items):
            if i:
                out.append(self.SEP)
            out += self.number(x, own)
        if arg is not None:
            out += [self.ARG, *self.number(arg, own)]
        return out + [self.GO]

    def answer(self, xs):
        """The tokens of an answer listing xs."""
        out = []
        for i, x in enumerate(xs):
            if i:
                out.append(self.SEP)
            out += self.number(x)
        return out + [self.DONE]


def result(op, items, arg=None):
    """The list (of numbers) an op answers with; None: an error."""
    if op == "sort":
        return sorted(items)
    if op == "desc":
        return sorted(items, reverse=True)
    if op == "uniq":
        return sorted(set(items))
    if op == "rev":
        return items[::-1]
    if op == "min":
        return [min(items)]
    if op == "max":
        return [max(items)]
    if op == "kth":
        return [sorted(items, reverse=True)[arg - 1]] if 1 <= arg <= len(items) else None
    return [items.count(arg)]


def run_before(lay, toks, j):
    """(length 0 .. ND + 1, value) of the digits just before position j (ND + 1: longer than ND)."""
    k, val, p = 0, 0, 1
    while k <= ND and j - 1 - k >= 0 and toks[j - 1 - k] in lay.dval:
        if k < ND:
            val += p * lay.dval[toks[j - 1 - k]]
            p *= 10
        k += 1
    return k, val


def ok_run(r):
    return 1 <= r[0] <= ND


def call_at(lay, toks, g):
    """The call answered at the <|sort_go|> at g: (op, items, arg) or None (malformed)."""
    o = next((j for j in range(g - 1, 0, -1) if toks[j] in lay.ops), None)
    if o is None:
        return None
    body = toks[o + 1:g]
    if any(t not in lay.dval and t not in (lay.SEP, lay.ARG) for t in body):
        return None
    op = lay.ops[toks[o]]
    nargs = body.count(lay.ARG)
    if nargs != (op in ARGOPS):
        return None
    ends = [j for j in range(o + 1, g) if toks[j] in (lay.SEP, lay.ARG)] + ([g] if not nargs else [])
    runs = [run_before(lay, toks, j) for j in ends]
    if not all(ok_run(r) for r in runs) or not 1 <= len(runs) <= NMAX:
        return None
    items = [r[1] for r in runs]
    arg = None
    if nargs:
        r = run_before(lay, toks, g)
        if not ok_run(r):
            return None
        arg = r[1]
        if op == "kth" and not 1 <= arg <= len(items):
            return None
    return op, items, arg


def choose(op, items, arg, t, m, e, at_go):
    """(x, another follows) at a choice point, or None (nothing to write)."""
    n = len(items)
    ct = min(items.count(t), KMAX)
    m, e = min(m, KMAX), min(e, KMAX)
    if op in ("sort", "desc"):
        if e < ct:
            x = t
        else:
            c = [v for v in items if (v > t if op == "sort" else v < t)]
            if not c:
                return None
            x = min(c) if op == "sort" else max(c)
        return x, m + 1 < n
    if op == "uniq":
        c = [v for v in items if v > t]
        if not c:
            return None
        x = min(c)
        return x, any(v > x for v in items)
    if op == "rev":
        k = n - m
        return (items[k - 1], k >= 2) if k >= 1 else None
    if not at_go:
        return None
    return result(op, items, arg)[0], False


class Spec:
    """feed(t): the token at the next position; returns the token the tool forces after it, or None."""

    def __init__(self, lay):
        self.lay = lay
        self.toks = []
        self.go = None                   # the latest marker if it is <|sort_go|>: (g, call)
        self.cps = []                    # choice points of the current answer: (position, choice)

    def feed(self, t):
        lay, p = self.lay, len(self.toks)
        self.toks.append(t)
        if t in lay.markers:
            self.go = (p, call_at(lay, self.toks, p)) if t == lay.GO else None
            self.cps = []
        if self.go is None:
            return None
        g, call = self.go
        if call is None:
            return lay.ERR if p == g else None
        op, items, arg = call
        if p == g or (t == lay.SEP and ok_run(run_before(lay, self.toks, p))):
            if p == g:
                tq = -1 if op not in ("desc", "max", "count") else (1024 if op != "count" else arg)
                ch = choose(op, items, arg, tq, 0, 0, True)
            else:
                tq = run_before(lay, self.toks, p)[1]
                prev = [run_before(lay, self.toks, s)[1] for s, _ in self.cps if s != g] + [tq]
                ch = choose(op, items, arg, tq, len(prev), prev.count(tq), False)
            self.cps.append((p, ch))
        c, ch = self.cps[-1]
        if ch is None:
            return None
        x, more = ch
        ds = str(x)
        o = p - c
        if o > 0:
            if not all(u in lay.dval for u in self.toks[c + 1:p + 1]) or o > len(ds):
                return None
            if "".join(str(lay.dval[u]) for u in self.toks[c + 1:p + 1]) != ds[:o]:
                return None
        if o < len(ds):
            return lay.digits[int(ds[o])]
        return lay.SEP if more else lay.DONE


def forced(lay, toks):
    sp = Spec(lay)
    return [sp.feed(t) for t in toks]


def features(lay):
    """The net's token embedding for vocabulary V (sort_net.tern's feature names)."""
    def table(fnames, V):
        F = np.zeros((V, len(fnames)), np.int64)
        col = {n: i for i, n in enumerate(fnames)}
        ids = np.arange(V)
        for n, i in col.items():
            if n.startswith("code"):
                F[:, i] = 2 * ((ids >> int(n[4:])) & 1) - 1
        F[1:, col["STRAY"]] = 1          # not on BOS (id 0): a latest head's BOS bonus would beat every stray
        for t in lay.markers:
            F[t, col["MARK"]] = 1
        for t, k in lay.ops.items():
            F[t, col["OP"]] = F[t, col[f"K{OPS.index(k)}"]] = 1
        F[lay.GO, col["GO"]] = 1
        F[lay.SEP, col["SEP"]] = 1
        F[lay.ARG, col["ARG"]] = 1
        for t in (lay.SEP, lay.ARG):
            F[t, col["SA"]] = 1
            F[t, col["STRAY"]] = 0
        for t, v in lay.dval.items():
            F[t, col["DIG"]], F[t, col["DVAL"]], F[t, col["STRAY"]] = 1, v, 0
        return F
    return table


def export(out_dir, lay, V):
    """Build and export the net (runs sort_net.tern in the interpreter, a few seconds)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dg = "own" if lay.digits == lay.own else ",".join(map(str, lay.digits))
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/sort_net.tern"), str(lay.lo), str(V),
                        dg, str(out_dir)], capture_output=True, text=True, cwd=ROOT, timeout=600, check=False)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-4000:])
    return r.stdout


def items_of(rng, n=None, vmax=999, dup=0.3):
    """A random list (some repeats)."""
    n = n or int(rng.integers(1, NMAX + 1))
    out = []
    for _ in range(n):
        if out and rng.random() < dup:
            out.append(int(rng.choice(out)))
        else:
            out.append(int(rng.integers(0, vmax + 1)))
    return out


def random_call(lay, rng, bad=0.2, nmax=NMAX, vmax=999):
    op = OPS[int(rng.integers(len(OPS)))]
    items = items_of(rng, int(rng.integers(1, nmax + 1)), vmax)
    arg = None
    if op == "kth":
        arg = int(rng.integers(1, len(items) + 1))
    elif op == "count":
        arg = int(rng.choice(items)) if rng.random() < 0.7 else int(rng.integers(0, vmax + 1))
    call = lay.call(op, items, arg, own=rng.random() < 0.5)
    if rng.random() < bad:
        k = int(rng.integers(7))
        if k == 0:                       # a 4-digit item
            call = call[:1] + lay.number(1000 + int(rng.integers(9000))) + [lay.SEP] + call[1:]
        elif k == 1:                     # an empty item
            call = call[:1] + [lay.SEP] + call[1:]
        elif k == 2:                     # a stray token
            call = call[:-1] + [3] + call[-1:]
        elif k == 3:                     # an arg where none belongs / missing
            call = call[:-1] + [lay.ARG, *lay.number(1)] + call[-1:] if op not in ARGOPS else \
                [x for x in call if x != lay.ARG]
        elif k == 4:                     # too many items
            call = lay.call(op, items_of(rng, NMAX + 1 + int(rng.integers(3))), arg)
        elif k == 5:                     # kth out of range
            call = lay.call("kth", items, len(items) + 1 + int(rng.integers(3)))
        else:
            call = [lay.GO]
    return call


def session(lay, rng, n_calls=6, vocab=range(1, 20), bad=0.2, follow=True, nmax=NMAX):
    """A random transcript: ordinary tokens and calls (some malformed), every forced token followed (follow=False:
    none followed)."""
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
        put(random_call(lay, rng, bad, nmax))
        while follow and nxt is not None:
            toks.append(nxt)
            nxt = sp.feed(nxt)
        if rng.random() < 0.5:           # a restatement: digits and separators after the answer are silent
            put([lay.digits[int(rng.integers(10))], lay.SEP, lay.digits[int(rng.integers(10))]])
    put([int(x) for x in rng.choice(vocab, 2)])
    while follow and nxt is not None:
        toks.append(nxt)
        nxt = sp.feed(nxt)
    return toks
