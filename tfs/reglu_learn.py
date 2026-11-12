"""One integer training step of one BitLinear layer, compiled into the recurrent ReGLU gates (docs/reglu_learn.md).

The circuit is ONE program of gates v[o] = (sum +-v) * relu(sum +-v) (checked int64, +-1 edges, constant cells),
the same gate the recurrent toy is made of (docs/tfs_flat_reglu_toy.md), built with that lowering's scalar builder
(tfs/flat_reglu.py Builder). Its recurrent state holds the layer's weights and the trainer's state; one tick is one
training step:

    state   W (m, n) trits, acc (m, n) 2-trit accumulators, the trit update's scalars t (= the step counter), flips,
            r2, c, rms, K, S; the batch slot q (T, n) int8 + a (T) Q24 (the BitLinear input as the trainer's inorm
            gives it) + tgt (T) class ids, written by the host before each tick; dx (T, n): the last step's input
            gradient
    tick    logits = BitLinear(W, scale)(q, a) (Q16)      intref.bitlinear, shift 32, 32 bits
            dlogits = softmax(logits) - onehot(tgt) (Q24)  intref_bwd.ice_bwd (iexp, one rounded division)
            dx = ierr_rescale(iqerr8(dlogits) @ W)        the BitLinear backward with the weights before the update
            G = iqerr8w(dlogits, a)^T @ q                 the int8 x int8 weight gradient (err_dw = 0, the default)
            W, acc, stats = trit update (G, eta, gamma)   intref_update.apply_update: EMA normalizer, (K, S),
                                                          threshold, stochastic rounding with lowbias32
    PRNG    every draw is lowbias32((i + key) mod 2^32) as the trainer's (seeds and counters of the trainer's layer 0,
            site 0: ctr = 256 t, 256 t + 1; the update's seed run_seed + 2^33), computed in gates on bits

Bit-exact against the Python spec (spec_step: the intref functions composed as intref_trainstep does for one BitLinear)
and the tern trainer (examples/reglu_learn_ref.tern: int_tensor.tern's residual / loss / lin_bwd and trit_update.tern's
update). Not in the circuit: the host's data loading and input normalization, the schedule (eta and gamma are
constants), the integer SR rule for the scale (fixed), the loss value itself (only its gradient).

Python, not tern: the circuit is built by the Python lowering (tfs/flat_reglu.py) and run by its C evaluator, and the
spec composes the Python references; tern can load neither.
"""
from dataclasses import dataclass, asdict
import numpy as np
from tern import intref as R
from tern import intref_bwd as B
from tern import intref_update as IU
from .flat_reglu import Builder, Network

LN2_S = R.LN2_S
ONE = IU.LEVEL_ONE
DCLAMP = 1 << 20          # the update's pressure is clamped here (the spec's sat32 at 2^31): the same trits / levels
C1, C2 = 0x7FEB352D, 0x846CA68B


@dataclass
class Config:
    m: int = 16               # outputs (classes)
    n: int = 16               # inputs
    T: int = 4                # examples per step
    scale: int = 1 << 23      # the BitLinear's scale, Q24 (fixed)
    a_max: int = 1 << 21      # bound on the input units a (Q24): scale * a < 2^44 (intref.irescale's C_MAX)
    seed: int = 1             # the run seed (the trainer's hp.seed)
    eta: int = 7864           # the trit update's gain (Q16; the trainer's peak, no schedule)
    gamma: int = 197          # accumulator decay (Q16)
    steps_max: int = 1 << 20  # bound on the step counter (the PRNG counters 256 t + 1 stay below 2^32)

    def check(self):
        if self.scale * self.a_max > R.C_MAX:
            raise ValueError('scale * a_max must be at most 2^44')
        if not (0 < self.eta < 1 << 31 and 0 <= self.gamma <= ONE):
            raise ValueError('eta / gamma outside the update domain')
        if self.steps_max * 256 + 1 >= 1 << 32:
            raise ValueError('steps_max too large for the PRNG counters')
        return self


def seed_err(cfg):
    return cfg.seed + (1 << 32)


def seed_tensor(cfg):
    return cfg.seed + (2 << 32)


# ---------------------------------------------------------------- the spec (Python references, composed)

def fresh(cfg, W0):
    """The trainer's state for W0: (W int8, TrainState)."""
    return np.array(W0, np.int8).copy(), IU.TrainState(cfg.m, cfg.n, seed_tensor(cfg))


def spec_step(cfg, W, st, q, a, tgt):
    """One training step on (W, st) in place, as intref_trainstep.Trainer.lin does for one BitLinear (err_dw = 0).
    Returns the step's intermediates."""
    q, a, tgt = (np.asarray(x, np.int64) for x in (q, a, tgt))
    t = st.t + 1
    logits = R.bitlinear(W, cfg.scale, 32, 32, q, a, exact=True)
    dl = B.ice_bwd(logits, tgt, 0)
    ctr = 256 * t
    qe, mrow = B.iqerr8(dl, seed_err(cfg), ctr + 1)
    dx = B.ierr_rescale(B._mm(qe, W), mrow, cfg.scale)
    qw = B.iqerr8w(dl, a, seed_err(cfg), ctr)
    G = B._mm(qw.T, q)
    W_before = W.copy()
    acc_before = st.acc.copy()
    flips = IU.apply_update(W, st, G, cfg.eta, cfg.gamma)
    return dict(logits=logits, dlogits=dl, qe=qe, dx=dx, qw=qw, G=G, flips=flips, W_before=W_before,
                acc_before=acc_before)


def spec_state(W, st):
    return dict(W=W.astype(np.int64).ravel(), acc=st.acc.astype(np.int64).ravel(), t=st.t, flips=st.flips, r2=st.r2,
                c=st.c, rms=st.rms_q, K=st.K, S=st.S)


# ---------------------------------------------------------------- gate helpers on the builder

def bitlen(v):
    return int(v).bit_length()


class Ops:
    """Vectorized gate constructors on wire-id arrays. A form is a list of (wires, +-1); every helper emits gates of
    the one kind (sum L) * relu(sum G) through Builder.gate."""

    def __init__(self, b):
        self.b = b
        self.one = b.one
        self.zero = b.zero
        self.count = 0

    def k(self, v):
        return self.b.const(v)

    def gate(self, L, G):
        terms = [t for t in L + G]
        arrs = np.broadcast_arrays(*[np.asarray(w, np.int64) for w, _ in terms])
        shape = arrs[0].shape
        flat = [x.reshape(-1) for x in arrs]
        nl = len(L)
        left = np.stack(flat[:nl], 1)
        right = np.stack(flat[nl:], 1)
        lc = np.array([c for _, c in L], np.int64)
        rc = np.array([c for _, c in G], np.int64)
        return self.b.gate(left, lc, right, rc).reshape(shape)

    def lin(self, *terms):
        return self.gate(list(terms), [(self.one, 1)])

    def relu(self, *terms):
        return self.gate([(self.one, 1)], list(terms))

    def mulc(self, x, c):
        """c x for an integer constant c (the constant in the gate's G form: a static relu)."""
        c = int(c)
        if c == 0:
            return np.broadcast_to(self.zero, np.shape(x)).copy()
        if c == 1:
            return x
        return self.gate([(x, 1 if c > 0 else -1)], [(self.k(abs(c)), 1)])

    def ge(self, terms, thr):
        """[sum terms >= thr] as a form r1 - r2 (integers): relu(x - thr + 1) - relu(x - thr)."""
        r1 = self.relu(*terms, (self.k(1 - thr), 1))
        r2 = self.relu(*terms, (self.k(-thr), 1))
        return [(r1, 1), (r2, -1)]

    def wire(self, form):
        return self.lin(*form)

    def mulform(self, a, b_):
        """a * b for any signs, as the form a relu(b) - a relu(-b)."""
        return [(self.gate([(a, 1)], [(b_, 1)]), 1), (self.gate([(a, 1)], [(b_, -1)]), -1)]

    def mulpos(self, a, b_):
        """a * b for b >= 0."""
        return self.gate([(a, 1)], [(b_, 1)])

    def maximum(self, a, b_):
        return self.lin((b_, 1), (self.relu((a, 1), (b_, -1)), 1))

    def rowmax(self, x):
        """max over the last axis (a tree of maximums)."""
        z = x
        while z.shape[-1] > 1:
            h = z.shape[-1] // 2
            v = self.maximum(z[..., :2 * h:2], z[..., 1:2 * h:2])
            z = np.concatenate([v, z[..., 2 * h:]], axis=-1)
        return z[..., 0]

    def absval(self, x):
        return self.lin((self.relu((x, 1)), 1), (self.relu((x, -1)), 1))

    def sumaxis(self, terms, axis=-1):
        """sum over an axis of a form whose wire arrays share one shape: one gate per output."""
        arrs = [np.moveaxis(np.asarray(w, np.int64), axis, -1) for w, _ in terms]
        arrs = np.broadcast_arrays(*arrs)
        shape = arrs[0].shape[:-1]
        k = arrs[0].shape[-1]
        left = np.concatenate([x.reshape(-1, k) for x in arrs], 1)
        lc = np.concatenate([np.full(k, c, np.int64) for _, c in terms])
        right = np.full((left.shape[0], 1), self.one)
        return self.b.gate(left, lc, right, np.array([1])).reshape(shape)

    def ubits(self, x, nbits):
        """x in [0, 2^nbits): bits (LSB first) and mods[k] = x mod 2^k (mods[nbits] = x)."""
        bits = [None] * nbits
        mods = [None] * (nbits + 1)
        mods[nbits] = rem = x
        for kb in reversed(range(nbits)):
            p = 1 << kb
            r1 = self.relu((rem, 1), (self.k(1 - p), 1))
            r2 = self.relu((rem, 1), (self.k(-p), 1))
            bit = self.lin((r1, 1), (r2, -1))
            bits[kb] = bit
            rem = self.lin((rem, 1), (self.mulc(bit, p), -1)) if kb else self.lin((rem, 1), (bit, -1))
            mods[kb] = rem
        return bits, mods

    def ushr(self, x, s, bound):
        """floor(x / 2^s) for 0 <= x <= bound."""
        nb = max(bitlen(bound), s)
        if s == 0:
            return x
        rem = x
        terms = []
        for kb in reversed(range(s, nb)):
            p = 1 << kb
            bf = self.ge([(rem, 1)], p)
            if kb == s:
                terms += bf
            else:
                terms.append((self.gate(bf, [(self.k(1 << (kb - s)), 1)]), 1))
                rem = self.lin((rem, 1), (self.gate(bf, [(self.k(p), 1)]), -1))
        return self.lin(*terms) if terms else np.broadcast_to(self.zero, np.shape(x)).copy()

    def sshr(self, x, s, bound):
        """floor(x / 2^s) for |x| <= bound (an offset makes it nonnegative)."""
        if s == 0:
            return x
        off = ((bound >> s) + 1) << s
        q = self.ushr(self.lin((x, 1), (self.k(off), 1)), s, 2 * off)
        return self.lin((q, 1), (self.k(-(off >> s)), 1))

    def rshr(self, x, s, bound):
        """intref.rshr: floor((x + 2^(s-1)) / 2^s), x for s = 0."""
        if s == 0:
            return x
        h = 1 << (s - 1)
        return self.sshr(self.lin((x, 1), (self.k(h), 1)), s, bound + h)

    def clip(self, x, lo, hi):
        return self.lin((self.k(lo), 1), (self.relu((x, 1), (self.k(-lo), 1)), 1), (self.relu((x, 1), (self.k(-hi), 1)), -1))

    def udiv(self, num, dens, qbits):
        """floor(num / den) and the remainder for num >= 0, den >= 1, quotient < 2^qbits; dens[i] = den 2^i (wires,
        shared or per element, or constants). Restoring division; returns (q, rem, quotient-bit forms)."""
        Rm = num
        terms = []
        qforms = [None] * qbits
        for i in reversed(range(qbits)):
            D = dens[i]
            f = self.ge([(Rm, 1), (D, -1)], 0)
            qforms[i] = f
            Rm = self.lin((Rm, 1), (self.gate([(D, 1)], f), -1))
            terms += f if i == 0 else [(self.gate(f, [(self.k(1 << i), 1)]), 1)]
        return self.lin(*terms), Rm, qforms

    def udivc(self, num, d, qbits):
        return self.udiv(num, [self.k(d << i) for i in range(qbits)], qbits)

    def shifts(self, den, qbits):
        return [self.mulc(den, 1 << i) for i in range(qbits)]

    # ---------------------------------------------------------- lowbias32 on bits

    def xor(self, a, b_):
        """a xor b for bits: (a + b) relu(2 - a - b)."""
        return self.gate([(a, 1), (b_, 1)], [(self.k(2), 1), (a, -1), (b_, -1)])

    def xorshift(self, bits, s):
        return [self.xor(bits[i], bits[i + s]) if i + s < 32 else bits[i] for i in range(32)]

    def mulmod(self, bits, C):
        cs = [(C << i) & IU.M32 for i in range(32)]
        terms = [(self.mulc(bits[i], c), 1) for i, c in enumerate(cs) if c]
        v = self.lin(*terms)
        out, mods = self.ubits(v, bitlen(sum(cs)))
        return out[:32], mods

    def lowbias32(self, bits):
        """lowbias32 of a 32-bit value given as bits; returns (bits, m32, m16): the result's bits, and the last
        product's x mod 2^32 and x mod 2^16 (so value = m32 - m16 + sum_{i<16} bits_i 2^i)."""
        x = self.xorshift(bits, 16)
        x, _ = self.mulmod(x, C1)
        x = self.xorshift(x, 15)
        x, mods = self.mulmod(x, C2)
        x = self.xorshift(x, 16)
        return x, mods[32], mods[16]

    def value32(self, h):
        bits, m32, m16 = h
        return self.lin((m32, 1), (m16, -1), *[(self.mulc(bits[i], 1 << i), 1) for i in range(16)])

    def flipc(self, bits, c):
        """bits xor a constant."""
        return [self.lin((self.one, 1), (b_, -1)) if (c >> i) & 1 else b_ for i, b_ in enumerate(bits)]

    def key(self, seed, ctr):
        """prng_key(seed, ctr) = lowbias32(seed_lo ^ lowbias32(ctr)) ^ seed_hi, ctr a wire in [0, 2^32)."""
        seed &= (1 << 64) - 1
        cb, _ = self.ubits(ctr, 32)
        h = self.lowbias32(cb)[0]
        h2 = self.lowbias32(self.flipc(h, seed & IU.M32))[0]
        kb = self.flipc(h2, seed >> 32)
        return self.lin(*[(self.mulc(kb[i], 1 << i), 1) for i in range(32)])

    def rnd(self, key, idx):
        """lowbias32((idx + key) mod 2^32) for constant indices idx (an array): the result as lowbias32 gives it."""
        x = self.lin((key, 1), (self.k(np.asarray(idx, np.int64)), 1))
        bits, _ = self.ubits(x, 33)
        return self.lowbias32(bits[:32])


# ---------------------------------------------------------------- the circuit

PORTS = ('W', 'acc', 't', 'flips', 'r2', 'c', 'rms', 'K', 'S', 'q', 'a', 'tgt', 'dx')


def ports(cfg):
    m, n, T = cfg.m, cfg.n, cfg.T
    return [('W', (m, n), 'int8'), ('acc', (m, n), 'int8'), ('t', (1,), 'int64'), ('flips', (1,), 'int64'),
            ('r2', (1,), 'int64'), ('c', (1,), 'int64'), ('rms', (1,), 'int64'), ('K', (1,), 'int64'),
            ('S', (1,), 'int64'), ('q', (T, n), 'int8'), ('a', (T,), 'int64'), ('tgt', (T,), 'int64'),
            ('dx', (T, n), 'int32')]


def exp_bounds():
    """The range of intref.iexp's polynomial over r in (-ln2, 0] (Q16), per Horner step: (lo, hi) of y before each
    product, of y * r, and the final y."""
    r = -np.arange(LN2_S, dtype=np.int64)
    y = np.full(r.shape, R.EXP_COEFFS[0], np.int64)
    steps = []
    for c in R.EXP_COEFFS[1:]:
        p = y * r
        steps.append(int(np.abs(p).max()))
        y = R.rshr(p, R.F_S) + c
    return steps, int(y.min()), int(y.max())


def build(cfg, stages=None):
    """The step as one scalar ReGLU Network. stages: an optional dict filled with each stage's builder-wire span."""
    cfg.check()
    m, n, T = cfg.m, cfg.n, cfg.T
    b = Builder()
    o = Ops(b)
    spans = []

    def stage(name):
        spans.append((name, b.size))

    lay = ports(cfg)
    inp = b.allocate(sum(int(np.prod(s)) for _, s, _ in lay))
    s, at = {}, 0
    for name, shape, _ in lay:
        k = int(np.prod(shape))
        s[name] = inp[at:at + k].reshape(shape)
        at += k
    W, A, q, a, tgt = s['W'], s['acc'], s['q'], s['a'], s['tgt']
    t0 = s['t'][0]

    # ------------------------------------------------ forward: logits = BitLinear(q, a), Q16
    stage('forward')
    acc_b = 127 * n
    prod = o.mulform(q[:, None, :], W[None, :, :])                       # (T, m, n)
    acc = o.sumaxis(prod)                                                # (T, m), |acc| <= 127 n
    cm = o.mulc(a, cfg.scale)                                            # scale * a < 2^44
    v = o.mulpos(acc, cm[:, None])
    vb = acc_b * cfg.scale * cfg.a_max
    logits = o.rshr(v, 32, vb)
    lgb = (vb >> 32) + 1
    if lgb >= 1 << 31:
        logits = o.clip(logits, -(1 << 31), (1 << 31) - 1)
        lgb = 1 << 31

    # ------------------------------------------------ loss gradient: ice_bwd (shift 0), Q24
    stage('loss')
    mx = o.rowmax(logits)
    nd = o.lin((mx[:, None], 1), (logits, -1))                           # -d >= 0
    ZC = 32                                                              # rshr(y, z) = 0 for z >= 32 (y <= 2^30)
    nd = o.lin((nd, 1), (o.relu((nd, 1), (o.k(-ZC * LN2_S), 1)), -1))    # min(-d, 32 ln2)
    z, rr, zf = o.udivc(nd, LN2_S, 6)                                    # z <= 32, rr = -r in [0, ln2)
    steps, ylo, yhi = exp_bounds()
    y = o.k(np.full(nd.shape, R.EXP_COEFFS[0], np.int64))
    for c, pb in zip(R.EXP_COEFFS[1:], steps):
        p = o.lin((o.mulpos(y, rr), -1))                                 # y * r (y > 0 throughout, r <= 0)
        y = o.lin((o.rshr(p, R.F_S, pb), 1), (o.k(c), 1))
    assert 0 < ylo and yhi <= 1 << 30
    P = o.lin((o.one, 1), *zf[0])                                         # 2^z: bits of z (from the division)
    for i in range(1, 6):
        if (1 << i) > ZC:
            break
        Pb = o.gate([(P, 1)], zf[i])
        P = o.lin((P, 1), (o.mulc(Pb, (1 << (1 << i)) - 1), 1))
    # rshr(y, z) = floor((2y + 2^z) / 2^(z+1)); divisor shifts capped where they exceed the numerator anyway
    num = o.lin((o.mulc(y, 2), 1), (P, 1))                               # < 2^31 + 2^32 < 2^33
    dens = []
    for i in range(31):
        cap = 1 << (32 - i)
        Pc = o.lin((P, 1), (o.relu((P, 1), (o.k(-cap), 1)), -1)) if cap < 1 << ZC else P
        dens.append(o.mulc(Pc, 1 << (i + 1)))
    e, _, _ = o.udiv(num, dens, 31)                                      # iexp(d), Q30
    S = o.sumaxis([(e, 1)])                                              # (T,), < m 2^30
    Sb = m << 30
    num = o.lin((o.mulc(e, 1 << 24), 1), (o.ushr(S, 1, Sb)[:, None], 1))
    p, _, _ = o.udiv(num, [o.mulc(S, 1 << i)[:, None] for i in range(25)], 25)
    cls = np.arange(m)
    f1, f2 = o.ge([(tgt[:, None], 1)], cls), o.ge([(tgt[:, None], 1)], cls + 1)
    onehot = o.wire(f1 + [(w, -c) for w, c in f2])                       # [tgt == j]
    dl = o.lin((p, 1), (o.mulc(onehot, 1 << 24), -1))                    # |dl| <= 2^24: satc is the identity

    # ------------------------------------------------ backward: dx (iqerr8 -> matvec_t -> ierr_rescale)
    stage('dx')
    t1 = o.lin((t0, 1), (o.one, 1))
    ctr = o.mulc(t1, 256)
    ae = o.absval(dl)
    mrow = o.rowmax(ae)                                                  # (T,)
    mm = o.maximum(mrow, o.one)
    e127 = o.mulc(ae, 127)
    q0, rem, _ = o.udiv(e127, [o.mulc(mm, 1 << i)[:, None] for i in range(7)], 7)
    k8 = o.key(seed_err(cfg), o.lin((ctr, 1), (o.one, 1)))
    r8 = o.value32(o.rnd(k8, np.arange(T * m).reshape(T, m)))
    bump = o.ge([(o.mulc(rem, 1 << 32), 1), (o.mulpos(r8, mm[:, None]), -1)], 1)
    qv = o.lin((q0, 1), *bump)
    qe = o.lin((o.gate([(qv, 1)], o.ge([(dl, 1)], 1)), 1), (o.gate([(qv, 1)], o.ge([(dl, -1)], 1)), -1))
    accx = o.sumaxis(o.mulform(qe[:, :, None], W[None, :, :]), axis=1)    # (T, n): qe @ W, |.| <= 127 m
    cb = (cfg.scale * (1 << 24) + 16256) // 32512
    crow, _, _ = o.udivc(o.lin((o.mulc(mrow, cfg.scale), 1), (o.k(16256), 1)), 32512, bitlen(cb))
    xb = 127 * m * cb
    dx = o.rshr(o.mulpos(accx, crow[:, None]), 16, xb)
    if (xb >> 16) + 1 >= (1 << 31) - 1:
        dx = o.clip(dx, -((1 << 31) - 1), (1 << 31) - 1)

    # ------------------------------------------------ weight gradient: G = iqerr8w(dl, a)^T @ q
    stage('grad')
    u = o.mulpos(dl, a[:, None])                                         # |u| <= 2^24 a_max
    ub = (1 << 24) * cfg.a_max
    M = o.rowmax(o.absval(u).reshape(1, -1))[0]
    kf = [o.ge([(M, 1)], 1 << j) for j in range(30, bitlen(ub))]         # [M >= 2^j]: k = bitlen(M) - 30, >= 0
    kmax = len(kf)
    oh = []                                                              # one-hot of k
    for i in range(kmax + 1):
        f = [(o.one, 1)] if i == 0 else list(kf[i - 1])
        if i < kmax:
            f += [(w, -c) for w, c in kf[i]]
        oh.append(f)
    def pick(vals):                                                      # sum_k oh_k vals[k] (constants)
        return o.lin(*[(o.gate(oh[i], [(o.k(int(v)), 1)]), 1) for i, v in enumerate(vals) if v])
    off = 1 << bitlen(ub)                                                # a multiple of every 2^k
    hk = pick([0] + [1 << (i - 1) for i in range(1, kmax + 1)])
    num = o.lin((u, 1), (hk, 1), (o.k(off), 1))                          # u + h_k + off >= 0
    pw = [pick([1 << min(i + j, 62) for i in range(kmax + 1)]) for j in range(bitlen(2 * off + 1))]  # (> num: capped)
    qs, _, _ = o.udiv(num, pw, len(pw))
    u2 = o.lin((qs, 1), (pick([off >> i for i in range(kmax + 1)]), -1))  # rshr(u, k), |u2| <= 2^30
    au2 = o.absval(u2)
    mw = o.maximum(o.rowmax(au2.reshape(1, -1))[0], o.one)
    q0, rem, _ = o.udiv(o.mulc(au2, 127), o.shifts(mw, 7), 7)
    k8w = o.key(seed_err(cfg), ctr)
    r8w = o.value32(o.rnd(k8w, np.arange(T * m).reshape(T, m)))
    bump = o.ge([(o.mulc(rem, 1 << 32), 1), (o.mulpos(r8w, mw), -1)], 1)
    qv = o.lin((q0, 1), *bump)
    qw = o.lin((o.gate([(qv, 1)], o.ge([(u2, 1)], 1)), 1), (o.gate([(qv, 1)], o.ge([(u2, -1)], 1)), -1))
    gterms = o.mulform(qw.T[:, None, :], q.T[None, :, :])                # (m, n, T): qw[t, i] q[t, j], as p - n
    G = o.sumaxis(gterms)                                                # (m, n), |G| <= 127^2 T
    gb = 127 * 127 * T

    # ------------------------------------------------ the trit update (intref_update.apply_update, frac 0)
    stage('stats')
    N = m * n
    sumsq = o.sumaxis([(w, c) for w, c in o.mulform(G, G)], axis=1)
    sumsq = o.sumaxis([(sumsq, 1)])
    sqb = N * gb * gb
    msqb = (sqb << 8) // N
    msq, _, _ = o.udivc(o.mulc(sumsq, 256), N, bitlen(msqb) + 1)
    r2b = 2 * msqb + 2

    def ema(r2, c):
        r2n = o.lin((r2, 1), (o.ushr(r2, 7, r2b), -1), (o.ushr(msq, 7, msqb), 1))
        cn = o.lin((c, 1), (o.ushr(c, 7, 1 << 32), -1), (o.k((1 << 32) >> 7), 1))
        return r2n, cn
    is1 = o.wire([(o.one, 1)] + [(w, -c) for w, c in o.ge([(t0, 1)], 1)])  # t (before) == 0
    r2e, ce = ema(s['r2'][0], s['c'][0])
    r2a = o.lin((s['r2'][0], 1), (o.gate([(r2e, 1), (s['r2'][0], -1)], [(is1, 1)]), 1))
    ca = o.lin((s['c'][0], 1), (o.gate([(ce, 1), (s['c'][0], -1)], [(is1, 1)]), 1))
    # params: rhat = (r2 << 32) // c (c >= 2^25 here), by long division on r2's bits; rms = isqrt(rhat << 8)
    nb = bitlen(r2b)
    rb, _ = o.ubits(r2a, nb)
    Rm = o.zero
    qt = []
    for i, bit in enumerate([rb[j] for j in reversed(range(nb))] + [None] * 32):
        Rm = o.lin((o.mulc(Rm, 2), 1), (bit, 1)) if bit is not None else o.mulc(Rm, 2)
        f = o.ge([(Rm, 1), (ca, -1)], 0)
        Rm = o.lin((Rm, 1), (o.gate([(ca, 1)], f), -1))
        j = nb + 32 - 1 - i
        if j < nb + 32 - 25:                                             # rhat < 2^(nb + 7)
            qt += f if j == 0 else [(o.gate(f, [(o.k(1 << j), 1)]), 1)]
    rhat = o.lin(*qt)
    X = o.mulc(rhat, 256)
    rmsb = int(np.sqrt(float(1 << (nb + 15)))) + 2
    root = o.zero
    for kb in reversed(range(bitlen(rmsb))):
        cnd = o.lin((root, 1), (o.k(1 << kb), 1))
        f = o.ge([(X, 1), (o.mulpos(cnd, cnd), -1)], 0)
        root = o.lin((root, 1), (o.gate(f, [(o.k(1 << kb), 1)]), 1))
    rms = root
    # (K, S): S the largest in 62..0 with (eta << (S + 8)) // rms < 2^31, i.e. rms >= floor(eta 2^(S-23)) + 1
    thr = [(cfg.eta << (S_ - 23) if S_ >= 23 else cfg.eta >> (23 - S_)) + 1 for S_ in range(63)]
    smax = max([S_ for S_ in range(63) if thr[S_] <= rmsb] + [-1])
    fits = [o.ge([(rms, 1)], thr[S_]) for S_ in range(smax + 1)]
    Sv = o.lin(*[x for S_ in range(1, smax + 1) for x in fits[S_]]) if smax >= 1 else o.zero
    ohS = []
    for S_ in range(smax + 1):                                           # one-hot of S (S = 0 when none fits)
        f = [(o.one, 1)] if S_ == 0 else list(fits[S_])
        if S_ < smax:
            f += [(w, -c) for w, c in fits[S_ + 1]]
        ohS.append(f)

    def pickS(vals):
        return o.lin(*[(o.gate(ohS[i], [(o.k(int(v)), 1)]), 1) for i, v in enumerate(vals) if v]) if any(vals) else o.zero
    # K = floor(eta 2^(S+8) / rms) < 2^31: long division, R0 = floor(N / 2^31), then N's 31 low bits
    Rm = pickS([thr[S_] - 1 for S_ in range(smax + 1)])
    kt = []
    for j in reversed(range(31)):
        nbits = [(ohS[S_], (cfg.eta >> (j - S_ - 8)) & 1) for S_ in range(smax + 1) if j - S_ - 8 >= 0]
        nbt = [x for f, bit in nbits if bit for x in f]
        Rm = o.lin((o.mulc(Rm, 2), 1), *nbt)
        f = o.ge([(Rm, 1), (rms, -1)], 0)
        Rm = o.lin((Rm, 1), (o.gate([(rms, 1)], f), -1))
        kt += f if j == 0 else [(o.gate(f, [(o.k(1 << j), 1)]), 1)]
    Kv = o.gate(kt, fits[0]) if smax >= 0 else o.zero                   # K = 0 when no S fits (rms = 0)

    stage('update')
    # delta = clamp(floor(G K / 2^S), +-DCLAMP) (|G K| <= Bx): with s = min(S, scap) and c = min(DCLAMP,
    # ceil((Bx + 1) / 2^s)), v = clamp(G K + c 2^s, 0, (2c + 1) 2^s - 1) and delta = floor(v / 2^s) - c. (c < DCLAMP:
    # no clamp is reached; S > scap: floor(G K / 2^S) is -[G K < 0] at every such S.)
    x = o.mulpos(G, Kv)
    Bx = gb * ((1 << 31) - 1)
    scap = bitlen(Bx) + 1
    sv = [min(S_, scap) for S_ in range(smax + 1)]
    cv = [min(DCLAMP, -(-(Bx + 1) >> s_)) for s_ in sv]
    O = pickS([c_ << s_ for c_, s_ in zip(cv, sv)])
    U = pickS([((2 * c_ + 1) << s_) - 1 for c_, s_ in zip(cv, sv)])
    r_lo = o.relu((x, 1), (O, 1))
    vv = o.lin((r_lo, 1), (o.relu((x, 1), (O, 1), (U, -1)), -1))
    dq = bitlen(2 * DCLAMP + 1)
    dS = [pickS([1 << min(s_ + i, 62) for s_ in sv]) for i in range(dq)]  # (> v: the trial fails either way)
    qd, _, _ = o.udiv(vv, dS, dq)
    u = o.lin((o.mulc(A, ONE - cfg.gamma), 1), (qd, 1), (pickS(cv), -1))
    pos = o.ge([(u, 1)], 2 * ONE + 1)                                    # u > TH
    neg = o.ge([(u, -1)], 2 * ONE + 1)                                   # u < -TH
    y = o.lin((W, 1), *[(w, -c) for w, c in pos], *neg)
    nt = o.clip(y, -1, 1)
    dmov = o.lin((nt, 1), (W, -1))
    moved = o.lin((o.relu((dmov, 1)), 1), (o.relu((dmov, -1)), 1))
    up = o.gate([(u, 1)], [(o.one, 1), (moved, -1)])                     # where(moved, 0, u)
    kt_ = o.key(seed_tensor(cfg), t1)
    hb, m32, m16 = o.rnd(kt_, np.arange(N).reshape(m, n))
    # lvl = clip(floor((u' + rnd >> 16) / 2^16), -4, 4) = -4 + sum_{j=-3..4} [2^16 u' + (rnd - rnd mod 2^16) >= j 2^32]
    u16 = o.mulc(up, 1 << 16)
    lv = [(o.k(-IU.LMAX), 1)]
    for j in range(-IU.LMAX + 1, IU.LMAX + 1):
        lv += o.ge([(u16, 1), (m32, 1), (m16, -1)], j << 32)
    acc_new = o.lin(*lv)
    fl = o.sumaxis([(moved.reshape(-1), 1)])

    stage('state')
    r2f, cf = ema(r2a, ca)
    r2n = o.lin((r2f, 1), (o.gate([(r2a, 1), (r2f, -1)], [(is1, 1)]), 1))
    cn = o.lin((cf, 1), (o.gate([(ca, 1), (cf, -1)], [(is1, 1)]), 1))
    new = dict(W=nt, acc=acc_new, t=t1, flips=o.lin((s['flips'][0], 1), (fl, 1)), r2=r2n, c=cn, rms=rms, K=Kv,
               S=Sv, q=q, a=a, tgt=tgt, dx=dx)
    obs = dict(logits=logits, dlogits=dl, G=G, step_flips=fl, qw=qw, qe=qe)
    stage('end')
    out, layout, at = [], {}, 0
    for name, shape, dt in lay:
        w = np.asarray(new[name], np.int64).reshape(-1)
        layout[name] = dict(start=at, stop=at + len(w), shape=list(shape), dtype=dt)
        out.append(w)
        at += len(w)
    observers = {}
    for name, v_ in obs.items():
        w = np.asarray(v_, np.int64).reshape(-1)
        observers[name] = dict(start=at, stop=at + len(w), shape=list(np.shape(v_)) or [1], dtype='int64')
        out.append(w)
        at += len(w)
    named = dict(G=G, qw=qw, q=q, dl=dl, u=u, x=x, qd=qd, Kv=Kv, Sv=Sv, moved=moved, nt=nt, a=a, u2=u2,
                 gterms=gterms)
    prog = b.finish(inp, np.concatenate(out))
    initial = {name: np.zeros(shape, dt) for name, shape, dt in lay}
    meta = dict(format='reglu-learn-v1', config=asdict(cfg), capacity=0, vocabulary=0, ticks_per_token=1,
                mode='learn', scalar_gates=len(prog['ow']), scalar_wires=len(prog['initial']))
    net = Network(prog, initial, layout, observers, meta)
    if stages is not None:
        remap = np.full(b.size, -1, np.int64)
        remap[b.retained] = np.arange(len(b.retained))
        stages.update(spans=spans, retained=b.retained, remap=remap, named=named, size=b.size)
    return net


# ---------------------------------------------------------------- running the circuit

def flat_state(net, state):
    return np.concatenate([np.asarray(state[k], np.int64).ravel() for k in net.initial])


def put_batch(net, flat, q, a, tgt):
    flat = flat.copy()
    for name, v in (('q', q), ('a', a), ('tgt', tgt)):
        L = net.layout[name]
        flat[L['start']:L['stop']] = np.asarray(v, np.int64).ravel()
    return flat


def read(net, flat, name):
    L = net.layout.get(name) or net.observer_layout[name]
    return flat[L['start']:L['stop']].reshape(L['shape'])


def check_batch(cfg, q, a, tgt):
    q, a, tgt = (np.asarray(x, np.int64) for x in (q, a, tgt))
    if q.shape != (cfg.T, cfg.n) or a.shape != (cfg.T,) or tgt.shape != (cfg.T,):
        raise ValueError('batch shape')
    if np.abs(q).max(initial=0) > 127 or a.min() < 0 or a.max() >= cfg.a_max or tgt.min() < 0 or tgt.max() >= cfg.m:
        raise ValueError('batch outside the circuit domain (q int8, 0 <= a < a_max, 0 <= tgt < m)')


def initial_flat(net, cfg, W0):
    st = {k: np.zeros(v.shape, np.int64) for k, v in net.initial.items()}
    st['W'] = np.asarray(W0, np.int64)
    return flat_state(net, st)


def run_circuit(net, cfg, W0, batches):
    """k ticks from W0 (fresh trainer state) with the host writing batch s before tick s. Returns the flat states
    S_0 .. S_k (S_s: after the host's write, before tick s+1, for s < k; S_k the last output) and the raw outputs."""
    flat = initial_flat(net, cfg, W0)
    states, outs = [], []
    for q, a, tgt in batches:
        check_batch(cfg, q, a, tgt)
        flat = put_batch(net, flat, q, a, tgt)
        states.append(flat)
        y = net.step(flat)
        outs.append(y)
        flat = y[:len(flat)].copy()
    states.append(flat)
    return states, outs


def circuit_state(net, flat):
    g = lambda k: read(net, flat, k)  # noqa: E731
    return dict(W=g('W').ravel(), acc=g('acc').ravel(), **{k: int(g(k)[0]) for k in ('t', 'flips', 'r2', 'c', 'rms', 'K', 'S')})


# ---------------------------------------------------------------- data

def make_task(cfg, seed, k):
    """A synthetic task: inputs x (Q16, the residual stream's format) normalized by the trainer's inorm (gains 1.0)
    into the BitLinear input (q, a); the class is the argmax of a fixed ternary teacher's logits. Returns W0 and k
    batches (q, a, tgt)."""
    rng = np.random.default_rng(seed)
    teacher = rng.integers(-1, 2, (cfg.m, cfg.n))
    W0 = rng.integers(-1, 2, (cfg.m, cfg.n)).astype(np.int8)
    g = np.full(cfg.n, 1 << 16, np.int64)
    batches = []
    for _ in range(k):
        x = rng.integers(-(3 << 16), 3 << 16, (cfg.T, cfg.n))
        qq, aa = R.inorm(x, g)
        tgt = np.argmax(x @ teacher.T, axis=1)
        batches.append((np.asarray(qq, np.int64), np.asarray(aa, np.int64), tgt.astype(np.int64)))
    return W0, batches


def run_spec(cfg, W0, batches):
    W, st = fresh(cfg, W0)
    out = []
    for q, a, tgt in batches:
        info = spec_step(cfg, W, st, q, a, tgt)
        out.append(dict(state=spec_state(W, st), **info))
    return out


# ---------------------------------------------------------------- counting

def gate_kinds(net):
    """Gates by kind: affine (G is the constant 1), relu (L is the constant 1), constant product (one form static),
    product (both forms dynamic)."""
    p = net.program
    known = np.ones(len(p['initial']), bool)
    known[p['fw']] = False
    known[p['ow']] = False
    lstatic = np.add.reduceat(~known[p['li']], p['lp'][:-1]) == 0 if len(p['li']) else np.zeros(0, bool)
    gstatic = np.add.reduceat(~known[p['gi']], p['gp'][:-1]) == 0 if len(p['gi']) else np.zeros(0, bool)
    nl = np.diff(p['lp'])
    ng = np.diff(p['gp'])
    lone = (nl == 1) & (p['initial'][p['li'][np.minimum(p['lp'][:-1], len(p['li']) - 1)]] == 1) & lstatic
    gone = (ng == 1) & (p['initial'][p['gi'][np.minimum(p['gp'][:-1], len(p['gi']) - 1)]] == 1) & gstatic
    affine = gone
    relu = lone & ~gone
    const = (lstatic | gstatic) & ~affine & ~relu
    product = ~(affine | relu | const)
    return dict(affine=int(affine.sum()), relu=int(relu.sum()), constant_product=int(const.sum()),
                product=int(product.sum()), total=len(p['ow']), edges=len(p['li']) + len(p['gi']),
                wires=len(p['initial']))


def stage_counts(net, stages):
    """Retained gates per build stage (forward, loss, dx, grad, stats, update, state)."""
    remap, spans = stages['remap'], stages['spans']
    ow = net.program['ow']
    out = {}
    for (name, lo), (_, hi) in zip(spans, spans[1:]):
        w = remap[lo:hi]
        w = w[w >= 0]
        out[name] = int(np.isin(w, ow).sum())
    return out


def state_bytes(cfg):
    typed = sum(int(np.prod(s)) * np.dtype(dt).itemsize for _, s, dt in ports(cfg))
    flat = 8 * sum(int(np.prod(s)) for _, s, _ in ports(cfg))
    return dict(typed=typed, flat_int64=flat)


# ---------------------------------------------------------------- the tern trainer (examples/reglu_learn_ref.tern)

def write_tern_inputs(directory, cfg, W0, batches):
    from pathlib import Path
    d = Path(directory)
    (d / 'out').mkdir(parents=True, exist_ok=True)
    np.save(d / 'cfg.npy', np.array([cfg.m, cfg.n, cfg.T, len(batches), cfg.scale, cfg.seed, cfg.eta, cfg.gamma],
                                    np.int64))
    np.save(d / 'W0.npy', np.asarray(W0, np.int8))
    np.save(d / 'q.npy', np.stack([np.asarray(b[0], np.int8) for b in batches]))
    np.save(d / 'a.npy', np.stack([np.asarray(b[1], np.int64) for b in batches]))
    np.save(d / 'tgt.npy', np.stack([np.asarray(b[2], np.int64) for b in batches]))


def run_tern(directory, compiled=False, timeout=600):
    """Run the tern reference on DIR (interpreted, or compiled with the default compiler). Returns per step a dict
    of the state (as spec_state) and dx, dlogits, G."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    from ternary.paths import ROOT
    src = ROOT / 'examples' / 'reglu_learn_ref.tern'
    env = dict(os.environ, TERN_NO_GPU='1', TERN_THREADS=os.environ.get('TERN_THREADS', '2'))
    exe = Path(directory) / 'reglu_learn_ref'
    cmd = [sys.executable, '-m', 'tern.compiler', str(src), '-o', str(exe), '--run', '--', str(directory)] if compiled \
        else [sys.executable, '-m', 'tern', str(src), str(directory)]
    subprocess.run(cmd, check=True, cwd=ROOT, env=env, timeout=timeout, capture_output=True)
    d = Path(directory) / 'out'
    k = int(np.load(Path(directory) / 'cfg.npy')[3])
    out = []
    for s in range(k):
        g = lambda name: np.load(d / f'{s}.{name}.npy')  # noqa: E731
        st = g('stats')
        out.append(dict(state=dict(W=g('W').astype(np.int64).ravel(), acc=g('acc').astype(np.int64).ravel(),
                                   t=int(st[0]), flips=int(st[1]), rms=int(st[2]), K=int(st[3]), S=int(st[4]),
                                   r2=int(st[5]), c=int(st[6])),
                        dx=g('dx').astype(np.int64), dlogits=g('dl').astype(np.int64), G=g('G').astype(np.int64)))
    return out
