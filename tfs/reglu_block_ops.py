"""Bound-tracked integer ops lowered to ReGLU gates, for the block training circuit (docs/reglu_learn.md, "A whole
training step").

Every value is an `IV`: an array of builder wires with one static interval [lo, hi] that holds for all of them. The
ops (`Lo`) emit gates of the one kind v = (sum +-v) * relu(sum +-v) through tfs/flat_reglu.py's Builder (via
tfs/reglu_learn.py's Ops) and propagate the intervals, so every bit decomposition, long division, variable shift
and comparison is sized from bounds computed while the circuit is built, never guessed. An interval past +-2^62
raises at build time.

Where the spec relies on a fact the intervals can't see (a value the spec itself asserts, or a bound that holds
only because the spec would raise or overflow otherwise), `assume` clips the value to the declared range and
records a violation bit; the circuit sums them into the state's `dom` counter. While dom stays 0 every value is
the spec's, exactly; a step that leaves the domain is flagged, never silently wrong.

Python, not tern: the lowering drives tfs/flat_reglu.py's Builder and its C evaluator, which tern can't load.
"""
import math

import numpy as np

from tern import intref as R
from .flat_reglu import Builder
from .reglu_learn import Ops, exp_bounds

LIM = 3 << 61            # |interval| bound (int64 holds 2^63 - 1; the evaluator checks every sum)


def bitlen(v):
    return int(v).bit_length()


class IV:
    """Wires with one interval [lo, hi] (Python ints)."""
    __slots__ = ('w', 'lo', 'hi')

    def __init__(self, w, lo, hi):
        self.w = np.asarray(w, np.int64)
        self.lo, self.hi = int(lo), int(hi)
        if self.lo > self.hi:
            raise ValueError(f'empty interval {lo} > {hi}')
        if self.lo < -LIM or self.hi > LIM:
            raise OverflowError(f'interval [{lo}, {hi}] beyond 2^62')

    @property
    def shape(self):
        return self.w.shape

    def __getitem__(self, k):
        return IV(self.w[k], self.lo, self.hi)

    def reshape(self, *s):
        return IV(self.w.reshape(*s), self.lo, self.hi)

    def transpose(self, *a):
        return IV(self.w.transpose(*a), self.lo, self.hi)

    @property
    def T(self):
        return IV(self.w.T, self.lo, self.hi)

    def bc(self, shape):
        return IV(np.broadcast_to(self.w, shape).copy(), self.lo, self.hi)

    def __repr__(self):
        return f'IV{self.shape}[{self.lo}, {self.hi}]'


def cat(xs, axis=0):
    return IV(np.concatenate([x.w for x in xs], axis), min(x.lo for x in xs), max(x.hi for x in xs))


def stack(xs, axis=0):
    return IV(np.stack([x.w for x in xs], axis), min(x.lo for x in xs), max(x.hi for x in xs))


def _prod_bounds(a, b):
    ps = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi]
    return min(ps), max(ps)


class Lo:
    def __init__(self):
        self.b = Builder()
        self.o = Ops(self.b)
        self.viol = []       # violation bits of `assume`
        self.spans = []

    def stage(self, name):
        self.spans.append((name, self.b.size))

    # ------------------------------------------------------------ basics
    def const(self, v):
        v = np.asarray(v, np.int64)
        return IV(self.b.const(v), int(v.min()) if v.size else 0, int(v.max()) if v.size else 0)

    def zeros(self, shape):
        return IV(np.broadcast_to(self.b.zero, shape).copy(), 0, 0)

    def inputs(self, n):
        return self.b.allocate(n)

    def lin(self, *terms):
        """sum c x over terms (IV, int c); coefficients other than +-1 cost one gate each."""
        L, lo, hi = [], 0, 0
        for x, c in terms:
            c = int(c)
            if c == 0 or (x.lo == 0 and x.hi == 0):
                continue
            if abs(c) != 1:
                x, c = self.mulc(x, c), 1
            L.append((x.w, c))
            lo += x.lo if c > 0 else -x.hi
            hi += x.hi if c > 0 else -x.lo
        if not L:
            return IV(np.asarray(self.b.zero), 0, 0)
        if len(L) == 1 and L[0][1] == 1:
            return IV(L[0][0], lo, hi)
        return IV(self.o.lin(*L), lo, hi)

    def add(self, a, b):
        return self.lin((a, 1), (b, 1))

    def sub(self, a, b):
        return self.lin((a, 1), (b, -1))

    def addk(self, a, k):
        return self.lin((a, 1), (self.const(k), 1)) if k else a

    def neg(self, a):
        return self.lin((a, -1))

    def mulc(self, x, c):
        c = int(c)
        if c == 0:
            return self.zeros(x.shape)
        if c == 1:
            return x
        lo, hi = sorted((c * x.lo, c * x.hi))
        return IV(self.o.mulc(x.w, c), lo, hi)

    def mul(self, a, b):
        lo, hi = _prod_bounds(a, b)
        if (a.lo == 0 and a.hi == 0) or (b.lo == 0 and b.hi == 0):
            return self.zeros(np.broadcast_shapes(a.shape, b.shape))
        g = self.o.gate
        if b.lo >= 0:
            w = g([(a.w, 1)], [(b.w, 1)])
        elif a.lo >= 0:
            w = g([(b.w, 1)], [(a.w, 1)])
        elif b.hi <= 0:
            w = g([(a.w, -1)], [(b.w, -1)])
        elif a.hi <= 0:
            w = g([(b.w, -1)], [(a.w, -1)])
        else:
            w = self.o.lin((g([(a.w, 1)], [(b.w, 1)]), 1), (g([(a.w, 1)], [(b.w, -1)]), -1))
        return IV(w, lo, hi)

    def relu(self, x):
        if x.lo >= 0:
            return x
        if x.hi <= 0:
            return self.zeros(x.shape)
        return IV(self.o.relu((x.w, 1)), 0, x.hi)

    def relu_terms(self, terms, k=0):
        """relu(sum c x + k), terms with +-1 coefficients."""
        lo = sum(x.lo if c > 0 else -x.hi for x, c in terms) + k
        hi = sum(x.hi if c > 0 else -x.lo for x, c in terms) + k
        if hi <= 0:
            return self.zeros(np.broadcast_shapes(*[x.shape for x, _ in terms]))
        G = [(x.w, c) for x, c in terms] + ([(self.b.const(k), 1)] if k else [])
        return IV(self.o.relu(*G), max(lo, 0), hi)

    def ge_terms(self, terms, thr):
        """[sum c x >= thr] as a bit (terms with +-1 coefficients)."""
        lo = sum(x.lo if c > 0 else -x.hi for x, c in terms)
        hi = sum(x.hi if c > 0 else -x.lo for x, c in terms)
        shape = np.broadcast_shapes(*[x.shape for x, _ in terms])
        if lo >= thr:
            return IV(np.broadcast_to(self.b.one, shape).copy(), 1, 1)
        if hi < thr:
            return self.zeros(shape)
        f = self.o.ge([(x.w, c) for x, c in terms], thr)
        return IV(self.o.lin(*f), 0, 1)

    def ge(self, x, thr):
        return self.ge_terms([(x, 1)], thr)

    def ge2(self, a, b):
        """[a >= b]"""
        return self.ge_terms([(a, 1), (b, -1)], 0)

    def gt2(self, a, b):
        return self.ge_terms([(a, 1), (b, -1)], 1)

    def eq(self, x, k):
        return self.fact(self.sub(self.ge(x, k), self.ge(x, k + 1)), 0, 1)

    def bnot(self, c):
        return self.lin((self.const(1), 1), (c, -1))

    def band(self, *cs):
        """AND of bits: [sum >= n]."""
        return self.ge_terms([(c, 1) for c in cs], len(cs))

    def select(self, c, a, b):
        """c ? a : b for a bit c (b + (a - b) relu(c))."""
        if c.lo == 1:
            return a.bc(np.broadcast_shapes(c.shape, a.shape, b.shape))
        if c.hi == 0:
            return b.bc(np.broadcast_shapes(c.shape, a.shape, b.shape))
        d = self.o.gate([(a.w, 1), (b.w, -1)], [(c.w, 1)])
        return IV(self.o.lin((d, 1), (b.w, 1)), min(a.lo, b.lo), max(a.hi, b.hi))

    def maximum(self, a, b):
        if a.lo >= b.hi:
            return a
        if b.lo >= a.hi:
            return b
        r = self.relu_terms([(a, 1), (b, -1)])
        return IV(self.o.lin((b.w, 1), (r.w, 1)), max(a.lo, b.lo), max(a.hi, b.hi))

    def minimum(self, a, b):
        if a.hi <= b.lo:
            return a
        if b.hi <= a.lo:
            return b
        r = self.relu_terms([(a, 1), (b, -1)])
        return IV(self.o.lin((a.w, 1), (r.w, -1)), min(a.lo, b.lo), min(a.hi, b.hi))

    def maxk(self, x, k):
        return self.maximum(x, self.const(k))

    def mink(self, x, k):
        return self.minimum(x, self.const(k))

    def clip(self, x, lo, hi):
        if x.lo < lo:
            x = self.maxk(x, lo)
        if x.hi > hi:
            x = self.mink(x, hi)
        return x

    def sat(self, x, bits):
        return self.clip(x, -(1 << (bits - 1)), (1 << (bits - 1)) - 1)

    def satc(self, x, bits=32):
        h = (1 << (bits - 1)) - 1
        return self.clip(x, -h, h)

    def absval(self, x):
        if x.lo >= 0:
            return x
        if x.hi <= 0:
            return self.neg(x)
        a, b = self.relu(x), self.relu(self.neg(x))
        return IV(self.o.lin((a.w, 1), (b.w, 1)), 0, max(-x.lo, x.hi))

    def sign(self, x):
        return self.sub(self.ge(x, 1), self.ge(self.neg(x), 1))

    def fact(self, x, lo, hi):
        """x with the interval narrowed to [lo, hi]: a bound that follows from the construction (stated where used)
        but not from intervals. No gates; the exactness tests check the values."""
        return IV(x.w, max(x.lo, lo), min(x.hi, hi))

    def assume(self, x, lo, hi):
        """x clipped to [lo, hi], recording [x outside] (the domain counter)."""
        if x.lo >= lo and x.hi <= hi:
            return x
        out = self.clip(x, lo, hi)
        terms = []
        if x.hi > hi:
            terms.append(self.ge(x, hi + 1))
        if x.lo < lo:
            terms.append(self.ge(self.neg(x), -lo + 1))
        v = terms[0] if len(terms) == 1 else self.lin(*[(t, 1) for t in terms])
        self.viol.append(v.reshape(-1))
        return out

    # ------------------------------------------------------------ reductions
    def sumax(self, x, axis=-1):
        k = x.shape[axis]
        if k == 1:
            return IV(np.take(x.w, 0, axis=axis), x.lo, x.hi)
        return IV(self.o.sumaxis([(x.w, 1)], axis=axis), k * x.lo, k * x.hi)

    def maxax(self, x, axis=-1):
        z = np.moveaxis(x.w, axis, -1)
        v = IV(z, x.lo, x.hi)
        while v.shape[-1] > 1:
            h = v.shape[-1] // 2
            m = self.maximum(v[..., :2 * h:2], v[..., 1:2 * h:2])
            v = cat([m, v[..., 2 * h:]], -1) if v.shape[-1] % 2 else m
        return v[..., 0]

    def matmul(self, a, b):
        """(..., m, k) @ (k, n)"""
        p = self.mul(IV(a.w[..., :, :, None], a.lo, a.hi), IV(b.w[None, :, :] if a.w.ndim == 2 else b.w, b.lo, b.hi))
        return self.sumax(p, axis=-2)

    # ------------------------------------------------------------ division and shifts
    def udiv_c(self, x, d):
        """(floor(x / d), x mod d) for x >= 0, a constant d >= 1."""
        assert x.lo >= 0 and d >= 1
        if d == 1:
            return x, self.zeros(x.shape)
        qb = bitlen(x.hi // d)
        if qb == 0:
            return self.zeros(x.shape), x
        q, r, _ = self.o.udivc(x.w, d, qb)
        return IV(q, x.lo // d, x.hi // d), IV(r, 0, min(d - 1, x.hi))

    def fdiv_c(self, x, d):
        """floor(x / d), any sign, a constant d >= 1."""
        if d == 1:
            return x
        if x.lo >= 0:
            return self.udiv_c(x, d)[0]
        off = -(x.lo // d) * d
        if x.hi + off > LIM:                     # by magnitude: floor(x / d) = -(qa + [ra > 0]) for x < 0
            qa, ra = self.udiv_c(self.absval(x), d)
            neg = self.ge(self.neg(x), 1)
            nq = self.neg(self.add(qa, self.ge(ra, 1)))
            return self.select(neg, nq, qa)
        q, _ = self.udiv_c(self.addk(x, off), d)
        return self.addk(q, -(off // d))

    def shr_c(self, x, s):
        return self.fdiv_c(x, 1 << s) if s else x

    def rshr_c(self, x, s):
        """intref.rshr: floor((x + 2^(s-1)) / 2^s), x for s = 0."""
        return self.shr_c(self.addk(x, 1 << (s - 1)), s) if s else x

    def udiv(self, num, den, qmax=None):
        """(floor(num / den), remainder) for num >= 0, den >= 1 (wires). qmax: a structural bound on the quotient
        (stated where used), else the intervals'."""
        assert num.lo >= 0 and den.lo >= 1, (num, den)
        if den.lo == den.hi and qmax is None:
            return self.udiv_c(num, den.lo)
        qb = bitlen(min(num.hi // den.lo, qmax if qmax is not None else num.hi))
        if qb == 0:
            return self.zeros(np.broadcast_shapes(num.shape, den.shape)), num
        dens = []
        for i in range(qb):
            d = den
            if den.hi << i >= LIM:
                d = self.mink(den, (num.hi >> i) + 1)      # larger trial divisors fail either way
            dens.append(self.mulc(d, 1 << i).w)
        q, r, _ = self.o.udiv(num.w, dens, qb)
        shape = np.broadcast_shapes(num.shape, den.shape)
        qhi = num.hi // den.lo if qmax is None else min(num.hi // den.lo, qmax)
        return IV(np.broadcast_to(q, shape), min(num.lo // den.hi, qhi), qhi), IV(np.broadcast_to(r, shape), 0, min(num.hi, den.hi - 1))

    def rdivs(self, a, b):
        """round(a / b), ties away from zero: sign(a) floor((|a| + b // 2) / b); b a constant or a wire >= 1."""
        if isinstance(b, int):
            q = self.udiv_c(self.addk(self.absval(a), b >> 1), b)[0]
        else:
            q = self.udiv(self.add(self.absval(a), self.shr_c(b, 1)), b)[0]
        if a.lo >= 0:
            return q
        neg = self.ge(self.neg(a), 1)
        return self.sub(q, self.mulc(self.mul(q, neg), 2))

    def onehot(self, s):
        """[(k, [s == k] bit) for k in s's range]."""
        if s.lo == s.hi:
            return [(s.lo, IV(np.broadcast_to(self.b.one, s.shape).copy(), 1, 1))]
        g = {k: self.ge(s, k) for k in range(s.lo + 1, s.hi + 1)}
        out = []
        for k in range(s.lo, s.hi + 1):
            if k == s.lo:
                out.append((k, self.bnot(g[k + 1])))
            elif k == s.hi:
                out.append((k, g[k]))
            else:
                out.append((k, self.fact(self.sub(g[k], g[k + 1]), 0, 1)))
        return out

    def pick(self, oh, f):
        """sum_k oh_k f(k) for constants f(k)."""
        vals = [int(f(k)) for k, _ in oh]
        if len(set(vals)) == 1:
            return self.const(np.full(oh[0][1].shape, vals[0]))
        terms = []
        for (k, c), v in zip(oh, vals):
            if v:
                terms.append((self.o.gate([(c.w, 1 if v > 0 else -1)], [(self.b.const(abs(v)), 1)]), 1))
        w = self.o.lin(*terms)
        return IV(w, min(vals), max(vals))

    def dens(self, oh, qb, cap, sv=lambda k: k):
        """trial divisors 2^(sv(k) + i), i < qb, for a one-hot oh, any value >= cap where that would pass cap (such a
        trial fails either way). Few values: one pick per bit; many: P = 2^sv(k) once, then min(P, ceil(cap / 2^i)) 2^i
        (3 gates per bit)."""
        if len(oh) <= 3:
            return [self.pick(oh, lambda k, i=i: min(1 << (sv(k) + i), cap)).w for i in range(qb)]
        Pw = self.pick(oh, lambda k: min(1 << sv(k), cap))
        out = []
        for i in range(qb):
            c = -(-cap >> i)
            d = Pw if Pw.hi <= c else self.mink(Pw, c)
            out.append(self.mulc(d, 1 << i).w)
        return out

    def pow2(self, s):
        return self.pick(self.onehot(s), lambda k: 1 << k)

    def shr_v(self, x, s, oh=None):
        """floor(x / 2^s) for a wire s >= 0."""
        assert s.lo >= 0
        if s.lo == s.hi:
            return self.shr_c(x, s.lo)
        oh = oh or self.onehot(s)
        off = 0
        if x.lo < 0:
            off = ((-x.lo >> s.hi) + 1) << s.hi
            if x.hi + off > LIM or not self._dens_fit(x.hi + off, s, oh):   # by magnitude, as fdiv_c
                ax = self.absval(x)
                qa, ra = self._ushr_v(ax, s, oh)
                nq = self.neg(self.add(qa, self.ge(ra, 1)))
                return self.select(self.ge(self.neg(x), 1), nq, qa)
        q, _ = self._ushr_v(self.addk(x, off), s, oh)
        if off:
            q = self.sub(q, self.pick(oh, lambda k: off >> k))
        return q

    def _dens_fit(self, hi, s, oh):
        """whether _ushr_v's trial divisors for a dividend up to hi stay inside the bound (near 2^62 the top trial
        2^(qb - 1) times its pick passes it; the magnitude path, one bit shorter, then fits)."""
        qb = bitlen(hi >> s.lo)
        if len(oh) <= 3 or qb == 0:
            return True
        ph = min(1 << s.hi, hi + 1)
        return all(min(ph, -(-(hi + 1) >> i)) << i <= LIM for i in range(qb))

    def _ushr_v(self, xo, s, oh):
        """(floor(xo / 2^s), xo mod 2^s) for xo >= 0."""
        qb = bitlen(xo.hi >> s.lo)
        if qb == 0:
            return self.zeros(xo.shape), xo
        qw, rw, _ = self.o.udiv(xo.w, self.dens(oh, qb, xo.hi + 1), qb)
        return IV(qw, xo.lo >> s.hi, xo.hi >> s.lo), IV(rw, 0, min(xo.hi, (1 << s.hi) - 1))

    def rshr_v(self, x, s):
        if s.lo == s.hi:
            return self.rshr_c(x, s.lo)
        oh = self.onehot(s)
        half = self.pick(oh, lambda k: (1 << (k - 1)) if k else 0)
        return self.shr_v(self.add(x, half), s, oh)

    def shl_v(self, x, s):
        return self.mul(x, self.pow2(s))

    def bitlen(self, x):
        """bit length of x >= 0."""
        assert x.lo >= 0
        nb = bitlen(x.hi)
        if nb == 0:
            return self.zeros(x.shape)
        terms = []
        for j in range(nb):
            if x.lo >= 1 << j:
                terms.append((self.const(np.ones(x.shape, np.int64)), 1))
            else:
                terms += [(IV(w, 0, 1), c) for w, c in self.o.ge([(x.w, 1)], 1 << j)]
        w = self.o.lin(*[(t.w, c) for t, c in terms])
        return IV(w, bitlen(x.lo), nb)

    def isqrt(self, X):
        """floor(sqrt(X)) for X >= 0, bit by bit."""
        assert X.lo >= 0
        Rt = math.isqrt(X.hi)
        nb = bitlen(Rt)
        root = self.zeros(X.shape)
        for kb in reversed(range(nb)):
            cnd = self.addk(root, 1 << kb)
            if cnd.hi > Rt + 1:
                cnd = self.mink(cnd, Rt + 1) if (cnd.hi * cnd.hi > LIM) else IV(cnd.w, cnd.lo, cnd.hi)
            f = self.ge2(X, self.mul(cnd, cnd))
            root = self.add(root, self.mulc(f, 1 << kb))
            root = IV(root.w, 0, min(root.hi, Rt))          # root^2 <= X throughout
        return IV(root.w, math.isqrt(X.lo), math.isqrt(X.hi))

    def udiv_shl(self, x, k, den):
        """floor((x << k) / den) for x >= 0, den >= 1, streamed over x's bits: the remainder stays below 2 den, so no
        wire nears 2^62 however large x << k is (the prover bounds every partial sum below 2^63)."""
        nb = max(bitlen(x.hi), 1)
        qb = bitlen((x.hi << k) // den.lo)
        bits = [IV(b_, 0, 1) for b_ in self.o.ubits(x.w, nb)[0]]
        Rm = self.zeros(np.broadcast_shapes(x.shape, den.shape))
        terms = []
        for i, bit in enumerate([bits[j] for j in reversed(range(nb))] + [None] * k):
            Rm = self.add(self.mulc(Rm, 2), bit) if bit is not None else self.mulc(Rm, 2)
            f = self.ge2(Rm, den)
            Rm = self.fact(self.sub(Rm, self.mul(den, f)), 0, den.hi - 1)
            j = nb + k - 1 - i
            if j < qb:
                terms.append((self.mulc(f, 1 << j), 1))
        q = self.lin(*terms) if terms else self.zeros(Rm.shape)
        return IV(q.w, 0, (x.hi << k) // den.lo)

    def recip_pow2(self, r, e):
        """floor(2^e / r) for r >= 1, streamed (the remainder stays below r)."""
        qb = bitlen((1 << e) // r.lo)
        Rm = self.const(np.full(r.shape, 1 << (e - qb)))          # < r.lo
        terms = []
        for i in reversed(range(qb)):
            Rm = self.mulc(Rm, 2)
            f = self.ge2(Rm, r)
            Rm = self.fact(self.sub(Rm, self.mul(r, f)), 0, r.hi - 1)
            terms.append((self.mulc(f, 1 << i), 1))
        q = self.lin(*terms)
        return IV(q.w, (1 << e) // r.hi, (1 << e) // r.lo)

    def isqrt_shl(self, x, k):
        """floor(sqrt(x << k)) for x >= 0, k even, digit by digit from x's bits (the remainder stays below
        2 root + 1)."""
        assert k % 2 == 0 and x.lo >= 0
        nb = max(bitlen(x.hi), 1)
        bits = [IV(b_, 0, 1) for b_ in self.o.ubits(x.w, nb)[0]]
        xb = [bits[j] for j in reversed(range(nb))] + [self.zeros(x.shape)] * k
        if len(xb) % 2:
            xb = [self.zeros(x.shape)] + xb
        R_ = self.zeros(x.shape)
        root = self.zeros(x.shape)
        for i in range(len(xb) // 2):
            R_ = self.lin((R_, 4), (xb[2 * i], 2), (xb[2 * i + 1], 1))
            trial = self.addk(self.mulc(root, 4), 1)
            f = self.ge2(R_, trial)
            R_ = self.fact(self.sub(R_, self.mul(trial, f)), 0, 1 << (i + 2))
            root = self.fact(self.add(self.mulc(root, 2), f), 0, (1 << (i + 1)) - 1)
        return IV(root.w, math.isqrt(x.lo << k), math.isqrt(x.hi << k))

    def table(self, x, tbl, base):
        """tbl[x - base] for x in [x.lo, x.hi] (a constant table): f(lo) + d1 (x - lo) + sum_j d2_j relu(x - j)."""
        f = np.asarray(tbl, np.int64)[x.lo - base:x.hi - base + 1]
        if len(f) == 1:
            return self.const(np.full(x.shape, int(f[0])))
        d1 = int(f[1] - f[0])
        d2 = np.diff(f, 2)
        js = np.nonzero(d2)[0]
        terms = [(self.const(np.full(x.shape, int(f[0]))), 1), (self.mulc(self.addk(x, -x.lo), d1), 1)]
        gates = []
        for j in js:
            c = int(d2[j])
            pt = x.lo + 1 + int(j)
            gates.append((self.o.gate([(self.b.const(c), 1)], [(x.w, 1), (self.b.const(-pt), 1)]), 1))
        w = self.o.lin(*[(t.w, c) for t, c in terms], *gates)
        return IV(w, int(f.min()), int(f.max()))

    # ------------------------------------------------------------ the counter-based PRNG
    def key(self, seed, ctr):
        """prng_key(seed, ctr) for a wire ctr in [0, 2^32)."""
        assert ctr.lo >= 0 and ctr.hi < 1 << 32
        return IV(self.o.key(seed, ctr.w), 0, (1 << 32) - 1)

    def hash(self, key, idx):
        """lowbias32((idx + key) mod 2^32) for constant indices: (value, low-bit picker)."""
        bits, m32, m16 = self.o.rnd(key.w, np.asarray(idx, np.int64))
        return bits, m32, m16

    def hval(self, h):
        return IV(self.o.value32(h), 0, (1 << 32) - 1)

    def hlow(self, h, nb):
        """h mod 2^nb (nb <= 16)."""
        bits = h[0]
        return IV(self.o.lin(*[(self.o.mulc(bits[i], 1 << i), 1) for i in range(nb)]), 0, (1 << nb) - 1)

    # ------------------------------------------------------------ intref.iexp
    def iexp_neg(self, nd):
        """iexp(-nd) for nd >= 0 (Q16 in, Q30 out), as tfs/reglu_learn.py lowers it."""
        o = self.o
        LN2 = R.LN2_S
        ZC = 32
        ndc = self.mink(nd, ZC * LN2)               # rshr(y, z) = 0 for z >= 32 (y <= 2^30)
        z, rr, zf = o.udivc(ndc.w, LN2, 6)
        steps, ylo, yhi = exp_bounds()
        y = o.k(np.full(ndc.shape, R.EXP_COEFFS[0], np.int64))
        for c, pb in zip(R.EXP_COEFFS[1:], steps):
            p = o.lin((o.mulpos(y, rr), -1))
            y = o.lin((o.rshr(p, R.F_S, pb), 1), (o.k(c), 1))
        P = o.lin((o.one, 1), *zf[0])
        for i in range(1, 6):
            Pb = o.gate([(P, 1)], zf[i])
            P = o.lin((P, 1), (o.mulc(Pb, (1 << (1 << i)) - 1), 1))
        num = o.lin((o.mulc(y, 2), 1), (P, 1))
        dens = []
        for i in range(31):
            cap = 1 << (32 - i)
            Pc = o.lin((P, 1), (o.relu((P, 1), (o.k(-cap), 1)), -1)) if cap < 1 << ZC else P
            dens.append(o.mulc(Pc, 1 << (i + 1)))
        e, _, _ = o.udiv(num, dens, 31)
        return IV(e, 0, 1 << 30)

    # ------------------------------------------------------------ finishing
    def domain(self):
        """the number of violated assumptions this step (a scalar)."""
        if not self.viol:
            return self.zeros(())
        v = cat(self.viol)
        return self.sumax(v)
