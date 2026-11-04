"""Arithmetic on numbers of any length, a compiled tool (docs/tfs_bignum.md): its meaning (the spec the net
examples/wire/bignum_net.tern is checked against), token layout, the net's token embedding and random sessions.

Tokens, ids LO .. LO + 35:

    LO + 0..6     <|big|> <|big_add|> <|big_sub|> <|big_mul|> <|big_cmp|> <|big_div|> <|big_eq|>   the model writes
    LO + 7..16    <|big_0|> .. <|big_9|>                                                           the model writes
    LO + 17       <|big_row|>                                                    reserved from here on: only forced
    LO + 18..27   <|big_c0|> .. <|big_c9|>   carries
    LO + 28..35   <|big_ans|> <|big_done|> <|big_err|> <|big_minus|> <|big_lt|> <|big_same|> <|big_gt|> <|big_rem|>

    <|big|> A OP B <|big_eq|>  ->  rows <|big_ans|> answer <|big_done|>       A, B decimal without leading zeros
                               ->  <|big_err|>                                anything else
    <|big|> A <|big_div|> B <|big_eq|>  ->  <|big_row|> steps <|big_ans|> Q <|big_rem|> R <|big_done|>   B: 1 .. DB digits

A row is <|big_row|> C_0 .. C_{n-1} D_0 .. D_{n-1} (least significant step first; carries, then digits); the answer is
the result most significant digit first (cmp: <|big_lt|> / <|big_same|> / <|big_gt|>). bignum_net.tern's header has the
rows of each operator.

The spec is positional, a function of the token stream read the way the net reads it: at position p whose latest call
marker (call, operator, eq, done, err) is <|big_eq|> at e, the forced token at p + 1 is computed from Q = p - e, the
call, and the tokens at the positions the net reads (the operands, the previous carry, the previous row, ...). A
transcript that follows the forced tokens therefore computes the true result (checked against Python's integers);
one that does not gets what the net computes from what is there.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

S = 36
NJ = 128
DB = 6
EMIT = 17
NAMES = (["", "add", "sub", "mul", "cmp", "div", "eq"] + [str(v) for v in range(10)] + ["row"] +
         [f"c{v}" for v in range(10)] + ["ans", "done", "err", "minus", "lt", "same", "gt", "rem"])
OPS = ("add", "sub", "mul", "cmp", "div")
SYM = {"add": "+", "sub": "-", "mul": "*", "cmp": "<=>", "div": "/"}


def true_result(a, op, b):
    """The answer as text: the decimal result, lt / same / gt, or quotient r remainder."""
    if op == "div":
        return f"{a // b}r{a % b}"
    if op == "cmp":
        return "lt" if a < b else "same" if a == b else "gt"
    return str({"add": a + b, "sub": a - b, "mul": a * b}[op])


class Layout:
    def __init__(self, lo):
        self.lo = lo
        for i, n in enumerate(NAMES):
            if n and not n.isdigit():
                setattr(self, n.upper(), lo + i)
        self.CALL = lo
        self.digits = [lo + 7 + v for v in range(10)]
        self.carries = [lo + 18 + v for v in range(10)]
        self.dval = {t: v for v, t in enumerate(self.digits)}
        self.cval = {t: v for v, t in enumerate(self.carries)}
        self.ops = {self.ADD: "add", self.SUB: "sub", self.MUL: "mul", self.CMP: "cmp", self.DIV: "div"}
        self.markers = {self.CALL, self.EQ, self.DONE, self.ERR, *self.ops}

    def name(self, t):
        i = t - self.lo
        return f"<|big_{NAMES[i]}|>" if i else "<|big|>"

    def tokens(self):
        return [self.name(self.lo + i) for i in range(S)]

    def reserved(self):
        return range(self.lo + EMIT, self.lo + S)

    def number(self, n):
        return [self.digits[int(c)] for c in str(n)]

    def call(self, a, op, b):
        return [self.CALL, *self.number(a), {v: k for k, v in self.ops.items()}[op], *self.number(b), self.EQ]

    def text(self, toks):
        """The answer tokens as text ('-123', 'lt', ...)."""
        m = {self.MINUS: "-", self.LT: "lt", self.SAME: "same", self.GT: "gt", self.REM: "r"}
        return "".join(m.get(t, str(self.dval.get(t, "?"))) for t in toks)


class Call:
    """The call closed by the <|big_eq|> at e, parsed as the net parses it."""

    def __init__(self, lay, toks, e):
        def latest(pred, x):
            for j in range(x, 0, -1):
                if pred(toks[j]):
                    return j
            return None

        def lnd(x):                       # latest non-digit at or before x, else 0 (BOS)
            return latest(lambda t: t not in lay.dval, max(x, 0)) or 0

        self.e = e
        o = latest(lambda t: t in lay.ops, e)
        c = latest(lambda t: t == lay.CALL, e)
        self.valid = False
        if o is None or c is None:
            return
        la, lb = o - c - 1, e - o - 1
        if lnd(e - 1) != o or lnd(o - 1) != c or la < 1 or lb < 1:
            return
        A, B = toks[c + 1:o], toks[o + 1:e]
        if (la > 1 and lay.dval[A[0]] == 0) or (lb > 1 and lay.dval[B[0]] == 0):
            return
        op = lay.ops[toks[o]]
        if op == "mul" and lb > NJ:
            return
        if op == "div" and (lb > DB or la > NJ or all(lay.dval[t] == 0 for t in B)):
            return
        self.valid, self.op, self.o, self.c, self.la, self.lb = True, op, o, c, la, lb
        self.a, self.b = int("".join(str(lay.dval[t]) for t in A)), int("".join(str(lay.dval[t]) for t in B))
        mx = max(la, lb)
        self.P = lb + 1                   # division: a step is the quotient digit and lb remainder digits
        if op == "div":
            self.n, self.R, self.nr, self.E, self.base = 0, 1, 0, 0, 0
            return
        self.n = {"add": mx + 1, "sub": mx, "cmp": mx, "mul": la + 1}[op]
        self.R = 2 * self.n + 1
        self.nr = {"add": 1, "sub": 2, "cmp": 2, "mul": lb}[op]
        self.E = self.nr * self.R
        self.base = lb - 1 if op == "mul" else 0


def step(lay, toks, call):
    """The token forced after the last position of toks (whose latest call marker is the eq of `call`), or None."""
    p = len(toks) - 1
    Q = p - call.e
    if not call.valid:
        return lay.ERR if Q == 0 else None
    at = lambda x: toks[min(max(x, 0), p)]  # noqa: E731     the net's reads are clamped to 0 .. p
    dv = lambda x: lay.dval.get(at(x), 0)  # noqa: E731
    cv = lambda x: lay.cval.get(at(x), 0)  # noqa: E731
    e, n, R, op = call.e, call.n, call.R, call.op
    if Q >= 1 and at(e + 1) != lay.ROW:   # not taken up (a call quoted by another tool): silence
        return None
    if op == "div":
        return div_step(lay, call, Q, dv, cv)
    rs = op in ("sub", "cmp")
    w = Q - call.E
    if w < 0:                             # the rows
        j, v = Q // R, Q % R
        if v == 0:
            return lay.ROW
        isd = v >= n + 1
        i = v - 1 - (n if isd else 0)
        rj = e + 1 + j * R
        a = dv(call.o - 1 - i) if i < call.la else 0
        b = dv(e - 1 - i) if i < call.lb else 0
        xp = dv(rj - n + i + 1) if (j >= 1 and i <= n - 2) else 0
        bj = dv(e - 1 - j) if j < call.lb else 0
        t = at(rj + i)
        cin = cv(rj + i) + (1 if rs and t not in lay.cval else 0)
        if op == "add":
            s = a + b + cin
        elif rs:
            s = (a - b if j == 0 else b - a) + 9 + cin
        else:
            s = xp + a * bj + cin
        C = min(s // 10, 9) if s >= 0 else 0
        return lay.digits[s - 10 * C] if isd else lay.carries[C]
    t0 = cv(e + 1 + n) >= 1
    t1 = cv(e + 1 + R + n) >= 1
    if op == "cmp":
        return [lay.ANS, lay.GT if t0 and not t1 else lay.SAME if t0 else lay.LT, lay.DONE, None][min(w, 3)]
    neg = op == "sub" and not t0
    rjo = (R if neg else 0) + (call.E - R if op == "mul" else 0)
    dst = e + rjo + n + 2
    nzp = 0
    for x in range(min(dst + n - 1, p), 0, -1):    # the latest nonzero digit at or before the row's end, else BOS
        if lay.dval.get(toks[x], 0) != 0:
            nzp = x
            break
    L = 1 if nzp < dst else call.base + nzp - dst + 1
    if w == 0:
        return lay.ANS
    if neg and w == 1:
        return lay.MINUS
    z = w - 1 - neg
    if z < L:
        k = L - 1 - z
        kb = k - call.base
        return lay.digits[dv(dst + kb if kb >= 0 else e + 2 + n + k * R)]
    return lay.DONE if z == L else None


def div_step(lay, call, Q, dv, cv):
    """Division by a divisor of at most DB digits: one row, step i (at e + 2 + iP, P = lb + 1) holds q_i = s div B and
    the lb digits of r_i = s - q_i B (carry tokens, most significant first), s = 10 r_{i-1} + a_i; then the quotient
    (from step la - lq), <|big_rem|>, the remainder."""
    e, P, la, lb, B = call.e, call.P, call.la, call.lb, call.b
    if Q == 0:
        return lay.ROW
    i = (Q - 1) // P
    die = min(i, la)
    rprev = sum(10 ** k * cv(e + 1 + die * P - k) for k in range(lb)) if die >= 1 else 0
    dw = Q - (la * P + 1)
    if dw < 0:
        u = Q - 1 - i * P
        s = 10 * rprev + (dv(call.c + 1 + i) if i < la else 0)
        q = min(s // B, 9)
        rem, dig = s - q * B, [0] * DB
        for k in range(DB - 1, -1, -1):
            dig[k] = min(max(rem // 10 ** k, 0), 9)
            rem -= dig[k] * 10 ** k
        return lay.digits[q] if u == 0 else lay.carries[dig[lb - u]]
    qtop = dv(e + 2 + (lb - 1) * P)
    lq = max(la - lb + (qtop >= 1), 1)
    lr = 1 + sum(rprev >= 10 ** k for k in range(1, DB))
    zq, zr = dw - 1, dw - lq - 2
    if dw == 0:
        return lay.ANS
    if 0 <= zq < lq:
        return lay.digits[dv(e + 2 + (la - lq + zq) * P)]
    if zr == -1:
        return lay.REM
    if 0 <= zr < lr:
        return lay.digits[cv(e + 2 + die * P - lr + zr)]
    return lay.DONE if zr == lr else None


class Spec:
    """feed(t): the token at the next position; returns the token the tool forces after it, or None."""

    def __init__(self, lay):
        self.lay = lay
        self.toks = []
        self.call = None                  # the call of the latest marker, if it is an eq

    def feed(self, t):
        lay = self.lay
        self.toks.append(t)
        if t in lay.markers:
            self.call = Call(lay, self.toks, len(self.toks) - 1) if t == lay.EQ else None
        if self.call is None:
            return None
        return step(lay, self.toks, self.call)


def forced(lay, toks):
    sp = Spec(lay)
    return [sp.feed(t) for t in toks]


def run(lay, toks):
    """Follow the forced tokens after toks: (the transcript, the forced tokens)."""
    sp = Spec(lay)
    nxt = None
    toks = list(toks)
    for t in toks:
        nxt = sp.feed(t)
    out = []
    while nxt is not None:
        out.append(nxt)
        toks.append(nxt)
        nxt = sp.feed(nxt)
    return toks, out


def answer_of(lay, out):
    """The answer part of a forced response (between <|big_ans|> and <|big_done|>), or None (an error)."""
    if lay.ANS not in out:
        return None
    k = out.index(lay.ANS)
    return out[k + 1:out.index(lay.DONE, k)] if lay.DONE in out[k:] else out[k + 1:]


def response_len(la, op, lb):
    """Forced tokens of a well-formed call (rows, <|big_ans|>, the answer at most, <|big_done|>)."""
    mx = max(la, lb)
    if op == "div":
        return 1 + la * (lb + 1) + 2 + la + 1 + lb
    n = {"add": mx + 1, "sub": mx, "cmp": mx, "mul": la + 1}[op]
    nr = {"add": 1, "sub": 2, "cmp": 2, "mul": lb}[op]
    return nr * (2 * n + 1) + 2 + (1 if op == "cmp" else la + lb + 1)


def features(lay):
    """The net's token embedding for vocabulary V (bignum_net.tern's feature names)."""
    def table(fnames, V):
        F = np.zeros((V, len(fnames)), np.int64)
        col = {n: i for i, n in enumerate(fnames)}
        ids = np.arange(V)
        for n, i in col.items():
            if n.startswith("code"):
                F[:, i] = 2 * ((ids >> int(n[4:])) & 1) - 1
        F[:, col["NONDIG"]] = 1
        for t in lay.markers:
            F[t, col["MARK"]] = 1
        F[lay.CALL, col["CALL"]] = 1
        for t, k in lay.ops.items():
            F[t, col["OP"]] = F[t, col[k.upper()]] = 1
        F[lay.EQ, col["EQ"]] = F[lay.ROW, col["ROW"]] = 1
        for t, v in lay.dval.items():
            F[t, col["DIG"]], F[t, col["DVAL"]], F[t, col["NZ"]], F[t, col["NONDIG"]] = 1, v, int(v != 0), 0
        for t, v in lay.cval.items():
            F[t, col["CAR"]], F[t, col["CVAL"]] = 1, v
        return F
    return table


def export(out_dir, lay, V):
    """Build and export the net (runs bignum_net.tern in the interpreter)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/bignum_net.tern"), str(lay.lo),
                        str(V), str(out_dir)], capture_output=True, text=True, cwd=ROOT, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-4000:])
    return r.stdout


def fast_decoder(net):
    """An incremental decoder for a tool net (tfs/net.py's Decoder, without a mounted file's virtual keys) whose key /
    value caches are preallocated: a response of thousands of positions (a long product) costs each step one pass
    over the caches, not a copy of every cache per head."""
    from . import net as N

    class Decoder(N.Decoder):
        def __init__(self, net):
            super().__init__(net)
            self.cap = 0

        def _grow(self):
            self.cap = max(256, 2 * self.cap)
            for h in self.net.heads:
                for store, m in ((self.K, h.hd), (self.V, len(h.v))):
                    old = store[h.name]
                    new = np.zeros((self.cap, m), np.int64)
                    if len(old):
                        new[:len(old)] = old
                    store[h.name] = new

        def step(self, tok):
            net = self.net
            t = len(self.cols)
            if t >= self.cap:
                self._grow()
            v = self._col(tok, t)
            for dd in range(1, net.depth + 1):
                for h in net.by_depth[dd][3]:
                    self.K[h.name][t] = h.form(h.k, v)[0]
                    self.V[h.name][t] = v[h.v, 0]
                    o, ex = net.attend(h, h.form(h.q, v), self.K[h.name][:t + 1], self.V[h.name][:t + 1], None)
                    v[h.o, 0] = o[0]
                    if not ex[0]:
                        self.inexact.append((t, h.name))
                net.ops(dd, v)
            self.cols.append(v[:, 0])
            self.tokens.append(int(tok))
            return v[net.out_w, 0], int(v[net.fire_w, 0]), int(v[net.notfire_w, 0])

    return Decoder(net)


def net_of(d, lay, V):
    """The exported net (tfs/circuit.py), its decoder the preallocated one."""
    from . import circuit as CI
    net = CI.Circuit(d, features(lay), V)
    net.decoder = lambda: fast_decoder(net)
    return net


def operand(rng, nd):
    if nd == 1:
        return int(rng.integers(0, 10))
    return int(rng.integers(1, 10)) * 10 ** (nd - 1) + int("".join(str(int(x)) for x in rng.integers(0, 10, nd - 1)))


def session(lay, rng, n_calls=6, vocab=range(1, 20), bad=0.2, follow=True, nd=12):
    """A random transcript: ordinary tokens and calls (some malformed: leading zeros, empty operands, stray markers,
    division), every forced response followed (follow=False: none followed)."""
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
        op = OPS[int(rng.integers(len(OPS)))]
        a, b = operand(rng, int(rng.integers(1, nd + 1))), operand(rng, int(rng.integers(1, nd + 1)))
        if rng.random() < 0.15:
            b = a
        if op == "div":
            b = operand(rng, int(rng.integers(1, min(nd, DB) + 1))) or 7
        call = lay.call(a, op, b)
        if rng.random() < bad:
            k = int(rng.integers(6))
            if k == 0:
                call = [lay.CALL, lay.digits[0], *call[1:]]                       # a leading zero
            elif k == 1:
                call = [lay.CALL, call[1 + len(str(a))], *lay.number(b), lay.EQ]  # no A
            elif k == 2:
                call = call[:-1] + [int(rng.choice(vocab)), lay.EQ]
            elif k == 3:
                call = [lay.EQ]
            elif k == 4:                                                          # by 0, or by DB + 1 digits
                call = [lay.CALL, *lay.number(a), lay.DIV, *lay.number(0 if rng.random() < 0.5 else 10 ** DB), lay.EQ]
            else:
                call = [lay.CALL, *lay.number(a), lay.EQ]
        put(call)
    put([int(x) for x in rng.choice(vocab, 2)])
    while follow and nxt is not None:
        toks.append(nxt)
        nxt = sp.feed(nxt)
    return toks


class BigTool:
    """The tool in a toolset (tfs/tools.py KINDS["big"]): after the filesystem and the calculator in priority."""
    kind, priority, dirname = "big", 2, "big"
    S = S

    @staticmethod
    def size():
        return S

    def __init__(self, lo, V, **_):
        self.lo, self.V = lo, V
        self.lay = Layout(lo)
        self.net = None

    def config(self):
        return {}

    def tokens(self):
        return self.lay.tokens()

    def reserved(self):
        return self.lay.reserved()

    def export(self, d):
        return export(d, self.lay, self.V)

    def load(self, d):
        self.net = net_of(d, self.lay, self.V)
        return self.net

    def spec(self):
        return Spec(self.lay)


def mixed_session(ts, rng, n_calls=8, vocab=range(1, 12), nd=6):
    """A random transcript for a toolset with this tool (and the filesystem, if it has one): calls, file writes whose
    texts hold calls (read back, the filesystem quotes them and this tool stays silent), reads; every forced token
    (of whichever tool forces it, the arbiter's) followed."""
    big, fs = ts.get("big"), ts.get("fs")
    vocab = list(vocab)
    specs = [t.spec() for t in ts.tools]
    toks, nxt = [], None

    def emit(x):
        nonlocal nxt
        toks.append(x)
        got = [s.feed(x) for s in specs]
        nxt = next((g for g in got if g is not None), None)

    def put(xs):
        for x in xs:
            while nxt is not None:
                emit(nxt)
            emit(x)

    def call():
        lay = big.lay
        a, b = operand(rng, int(rng.integers(1, nd + 1))), operand(rng, int(rng.integers(1, nd + 1)))
        op = OPS[int(rng.integers(len(OPS)))]
        if op == "div":
            b = operand(rng, int(rng.integers(1, min(nd, DB) + 1))) or 3
        c = lay.call(a, op, b)
        return c if rng.random() > 0.15 else c[:2] + [lay.EQ]

    paths = [[int(x) for x in rng.choice(vocab, int(rng.integers(1, 3)))] for _ in range(3)]
    put([0])
    for _ in range(n_calls):
        put([int(x) for x in rng.choice(vocab, int(rng.integers(0, 3)))])
        r = rng.random()
        if fs is None or r < 0.4:
            put(call())
        else:
            lay, p = fs.lay, paths[int(rng.integers(len(paths)))]
            if r < 0.75:
                text = [int(x) for x in rng.choice(vocab, int(rng.integers(0, 3)))]
                if rng.random() < 0.6:
                    text += call() + [int(x) for x in rng.choice(vocab, int(rng.integers(0, 3)))]
                put([lay.WRITE, *p, lay.TEXT, *text, lay.END])
            else:
                put([lay.READ, *p, lay.END])
        while nxt is not None:
            emit(nxt)
    return toks
