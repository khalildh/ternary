"""The integer trainer's ops (tern/intref*.py, as tern/intref_trainstep.py composes them) lowered to ReGLU gates on
bound-tracked wires (tfs/reglu_block_ops.py). Each function mirrors one spec function and names it; the tests
compare each one to that function bit for bit (tests/test_reglu_block.py).

Python, not tern: these build gates with tfs/flat_reglu.py's Python Builder.
"""
import math

import numpy as np

from tern import intref as R
from tern import intref_bwd as B
from tern import intref_params as PR
from tern import intref_trainstep as TS
from tern import intref_update as IU
from .reglu_block_ops import IV, cat, stack, bitlen

I32M = (1 << 31) - 1
EXP0 = int(R.iexp(0))       # iexp(0) = 1073682383, the row maximum's term
A_MAX = (1 << 31) - 1          # a BitLinear input unit (Q24) is below 2^31 (intref_bwd.iqerr8w's domain)


def mulx(L, a, b, lo, hi):
    """a * b where the true product lies in [lo, hi] by a property of the spec the intervals can't see: the gate
    output is checked against [lo, hi] (the domain counter), then clipped."""
    w = L.mul(IV(a.w, a.lo, a.hi), IV(b.w, b.lo, b.hi)) if _fits(a, b) else _rawmul(L, a, b)
    return L.assume(w, lo, hi)


def _fits(a, b):
    lo = min(a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi)
    hi = max(a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi)
    return -(1 << 62) <= lo and hi <= 1 << 62


def _rawmul(L, a, b):
    g = L.o.gate
    if b.lo >= 0:
        w = g([(a.w, 1)], [(b.w, 1)])
    elif a.lo >= 0:
        w = g([(b.w, 1)], [(a.w, 1)])
    else:
        w = L.o.lin((g([(a.w, 1)], [(b.w, 1)]), 1), (g([(a.w, 1)], [(b.w, -1)]), -1))
    return IV(w, -(1 << 62), 1 << 62)       # (only its checked clip is used)


# ---------------------------------------------------------------- forward


def r_min(n):
    """The smallest r = isqrt(ms << 14) of intref_train.inorm: s = 0 gives ms >= EPS2; s > 0 means max|x| >= 2^(23+s),
    so max|zx| >= 2^23 and ms >= 2^46 // n."""
    return min(math.isqrt(R.EPS2 << 14), math.isqrt(((1 << 46) // n) << 14))


def inorm(L, x, g, n=None, amax=A_MAX):
    """intref_train.inorm: (q, a, rms) and the internals inorm_bwd recomputes (s, z, r). amax: the assumed bound on
    the unit a (default A_MAX, iqerr8w's domain; a caller whose gains are bounded may pass the tighter bound they
    imply, a <= sqrt(n) max|g| 2^8 / 127)."""
    N, D = x.shape
    n = n or D
    v = L.sat(L.rshr_c(L.mul(x, g.reshape(1, D)), R.F_G), 32)
    av = L.absval(v)
    m = L.maxax(av)
    X = L.maxax(L.absval(x))
    s = L.relu(L.addk(L.bitlen(X), -R.NORM_BITS))
    zx = L.assume(L.rshr_v(x, s.reshape(N, 1)), -(1 << 24), 1 << 24)
    az = L.absval(zx)
    ssq = L.sumax(L.mul(az, az))
    ms = L.add(L.udiv_c(ssq, n)[0], L.pick(L.onehot(s), lambda k: R.EPS2 >> (2 * k)))
    r = L.assume(L.isqrt_shl(ms, 2 * R.RSQ_FRAC), r_min(n), 1 << 40)
    rms = L.shl_v(r, s)
    pos = L.ge(m, 1)
    a0 = L.udiv_shl(m, R.F_A + R.RSQ_FRAC, L.mulc(rms, 127))
    a = L.assume(L.mul(a0, pos), 0, amax)
    Rq0, _ = L.udiv(L.const(np.full(m.shape, 127 << 32)), L.maxk(m, 1))
    Rq = L.mul(Rq0, pos)
    # |v| Rq <= m floor(127 2^32 / m) <= 127 2^32
    pr = mulx(L, av, Rq.reshape(N, 1), 0, 127 << 32)
    qa = L.udiv_c(L.addk(pr, 1 << 31), 1 << 32)[0]
    q = L.mul(qa, L.sign(v))
    return dict(q=q, a=a, rms=rms, s=s, z=zx, r=r, v=v)


def bitlinear(L, W, scale, shift, bits, h):
    """intref.bitlinear: sat_bits(rshr(acc (scale a), shift)), acc = q W^T; scale a < 2^44 (irescale raises else)."""
    acc = L.matmul(h['q'], W.T)
    c = mulx(L, scale, h['a'], 0, R.C_MAX - 1)
    return L.sat(L.rshr_c(L.mul(acc, c.reshape(-1, 1)), shift), bits)


def irope(L, x, pos, H, table, sign=1, lim=None):
    """intref.irope (sign=1) on (N, D) rows at positions pos; sign=-1 gives irope_bwd's rotation (satc32). lim: the
    forward's clamp to +-lim instead of int16 (the integer hybrid's rope: +-(2^20 - 1))."""
    N, D = x.shape
    hd = D // H
    half = hd // 2
    tb = np.asarray(table, np.int64).reshape(-1, half, 2)[np.asarray(pos)]          # (N, half, 2)
    c = np.tile(tb[:, None, :, 0], (1, H, 1)).reshape(N, H * half)
    s = np.tile(tb[:, None, :, 1], (1, H, 1)).reshape(N, H * half)
    v = x.reshape(N, H, hd)
    x1 = v[:, :, :half].reshape(N, H * half)
    x2 = v[:, :, half:2 * half].reshape(N, H * half)
    C, S = L.const(c), L.const(s)
    if sign > 0:
        o1 = L.sub(L.mul(x1, C), L.mul(x2, S))
        o2 = L.add(L.mul(x1, S), L.mul(x2, C))
    else:
        o1 = L.add(L.mul(x1, C), L.mul(x2, S))
        o2 = L.sub(L.mul(x2, C), L.mul(x1, S))
    o1, o2 = L.rshr_c(o1, R.F_ROPE), L.rshr_c(o2, R.F_ROPE)
    o = cat([o1.reshape(N, H, half), o2.reshape(N, H, half)], 2).reshape(N, D)
    if sign > 0 and lim is not None:
        return L.clip(o, -lim, lim)
    return L.sat(o, 16) if sign > 0 else L.satc(o)


def attend(L, Q, K, V, H, fh=R.F_H):
    """intref_train.attend for one window (T, D): out (T, D) Q16 and the probabilities p (H, T, T) Q15 (0 above
    the diagonal), which iattn_bwd recomputes identically. fh: q, k, v's fraction bits (R.F_H = 11; the integer
    hybrid's are Q12: tern/intref_hybrid.py attend)."""
    T, D = Q.shape
    hd = D // H
    isq = math.isqrt((1 << (2 * R.F_ISQ)) // hd)
    qh, kh, vh = (x.reshape(T, H, hd).transpose(1, 0, 2) for x in (Q, K, V))       # (H, T, hd)
    dot = L.sumax(L.mul(IV(qh.w[:, :, None, :], qh.lo, qh.hi), IV(kh.w[:, None, :, :], kh.lo, kh.hi)))  # (H, T, T)
    sc = L.rshr_c(L.mulc(dot, isq), 2 * fh + R.F_ISQ - R.F_S)
    rows = []
    for i in range(T):
        si = sc[:, i, :i + 1]                                                        # (H, i+1)
        mx = L.maxax(si)
        e = L.iexp_neg(L.sub(mx.reshape(H, 1).bc((H, i + 1)), si))
        S = L.assume(L.sumax(e), EXP0, (i + 1) << 30)                             # the max contributes iexp(0)
        num = L.add(L.mulc(e, 1 << R.F_P), L.shr_c(S, 1).reshape(H, 1).bc((H, i + 1)))
        p = L.fact(L.udiv(num, S.reshape(H, 1).bc((H, i + 1)))[0], 0, 1 << R.F_P)   # e <= S
        z = L.zeros((H, T - i - 1))
        rows.append(cat([p, z], 1) if T - i - 1 else p)
    P = stack(rows, 1)                                                               # (H, T, T)
    o = L.sumax(L.mul(IV(P.w[:, :, :, None], P.lo, P.hi), IV(vh.w[:, None, :, :], vh.lo, vh.hi)), axis=2)  # (H, T, hd)
    out = L.sat(L.rshr_c(o, R.F_P + fh - R.F_X), 32).transpose(1, 0, 2).reshape(T, D)
    return out, P


def softmax_grad(L, lg, tgt):
    """intref_train.loss's dlogits (= intref_bwd.ice_bwd, shift 0): p - onehot, Q24. tgt: (N,) class wires."""
    N, V = lg.shape
    mx = L.maxax(lg)
    e = L.iexp_neg(L.sub(mx.reshape(N, 1).bc((N, V)), lg))
    S = L.assume(L.sumax(e), EXP0, V << 30)
    num = L.add(L.mulc(e, 1 << 24), L.shr_c(S, 1).reshape(N, 1).bc((N, V)))
    p = L.fact(L.udiv(num, S.reshape(N, 1).bc((N, V)))[0], 0, 1 << 24)                   # e <= S
    oh = stack([L.eq(tgt, j) for j in range(V)], 1)
    return L.sub(p, L.mulc(oh, 1 << 24))


def onehot_tokens(L, tok, V):
    return stack([L.eq(tok, j) for j in range(V)], 1)                                # (N, V)


def iembed(L, E8, Es, oh):
    """intref.iembed: sat32(rshr(E8[tok] e[tok], 16)) with the token one-hot oh (N, V)."""
    N, V = oh.shape
    D = E8.shape[1]
    rows = L.sumax(L.mul(IV(oh.w[:, :, None], 0, 1), IV(E8.w[None], E8.lo, E8.hi)), axis=1)    # (N, D)
    es = L.sumax(L.mul(oh, Es.reshape(1, V)))                                                    # (N,)
    return L.sat(L.rshr_c(L.mul(rows, es.reshape(N, 1)), R.F_E - R.F_X), 32), es


def ihead(L, E8, Es, h):
    """intref.ihead: sat32(rshr((q E8^T) rshr(e a, 24), 16)); a < 2^24 (ihead_bwd's domain)."""
    a = L.assume(h['a'], 0, (1 << 24) - 1)
    dot = L.matmul(h['q'], E8.T)
    c = L.rshr_c(L.mul(IV(Es.w[None, :], Es.lo, Es.hi), IV(a.w[:, None], a.lo, a.hi)), R.F_A)          # (N, V)
    return L.sat(L.rshr_c(L.mul(dot, c), R.F_E - R.F_L), 32), a


def isilu(L, gate, table):
    return L.table(gate, table, -32768)


def imul(L, a, b, shift):
    return L.sat(L.rshr_c(L.mul(a, b), shift), 32)


# ---------------------------------------------------------------- backward


def ihead_bwd(L, E8, Es, q, a, dl):
    """intref_bwd.ihead_bwd: dh (N, D) Q24 int32, dE (V, D) Q24."""
    u = L.rshr_c(L.mul(dl, IV(Es.w[None, :], Es.lo, Es.hi)), 16)
    dh = L.satc(L.rshr_c(L.matmul(u, E8), 16))
    w = L.rshr_c(L.mul(dl, IV(a.w[:, None], a.lo, a.hi)), 16)
    dE = L.rshr_c(L.matmul(w.T, q), 8)
    return dh, dE


def inorm_bwd(L, x, g, dy, fw, n=None):
    """intref_bwd.inorm_bwd from the forward's s, z, r (it recomputes the same integers)."""
    N, D = x.shape
    n = n or D
    s, z, r = fw['s'], fw['z'], fw['r']
    Rc = L.recip_pow2(r, 62)
    t = L.relu(L.addk(L.bitlen(Rc), -39))
    Rt = L.shr_v(Rc, t)
    # |z Rt| ~ |z| 2^62 / (r 2^t), |z| <= sqrt(n (ms + 1)), r ~ sqrt(ms) 2^7: below 2^(56 + log2 sqrt n)
    zb = (1 << 56) * (math.isqrt(n) + 1)
    zr = mulx(L, z, Rt.reshape(N, 1), -zb, zb)
    xh = L.rshr_v(zr, L.lin((L.const(np.full(t.shape, 39)), 1), (t, -1)).reshape(N, 1))
    xh = L.assume(xh, -(1 << 23), 1 << 23)
    gd = L.rshr_c(L.mul(IV(g.w[None, :], g.lo, g.hi), dy), R.F_G)
    agd = L.maxax(L.absval(gd))
    k = L.relu(L.addk(L.bitlen(agd), -24))
    gk = L.assume(L.rshr_v(gd, k.reshape(N, 1)), -(1 << 24), 1 << 24)
    c = L.sumax(L.mul(xh, gk))
    oh = L.onehot(k)
    # mu = k <= 16 ? rdivs(c, n << (16 - k)) : rdivs(c, n) << (k - 16)
    lo_k = [kk for kk, _ in oh if kk <= 16]
    mu_parts = []
    if lo_k:
        den = L.pick(oh, lambda kk: n << max(16 - kk, 0))
        mu_parts.append((L.rdivs(c, den), [(kk, b) for kk, b in oh if kk <= 16]))
    if any(kk > 16 for kk, _ in oh):
        rq = L.rdivs(c, n)
        mu_parts.append((L.shl_v(rq, L.relu(L.addk(k, -16))), [(kk, b) for kk, b in oh if kk > 16]))
    if len(mu_parts) == 1:
        mu = mu_parts[0][0]
    else:
        big = L.ge(k, 17)
        mu = L.select(big, mu_parts[1][0], mu_parts[0][0])
    xm = mulx(L, xh, mu.reshape(N, 1), -(1 << 61), 1 << 61)
    u = L.sub(gd, L.rshr_c(xm, 16))
    au = L.maxax(L.absval(u))
    t2 = L.relu(L.add(L.addk(L.bitlen(au), -62), L.bitlen(Rc)))
    Rt2 = L.shr_v(Rc, t2)
    # dx = rshr(u Rt2, sh), sh = 39 + s - t2 >= 12, on Rt2's 12-bit split (u Rt2 nears 2^62): u Rt2 + h = A 2^12 + Bv + h
    # with A = u (Rt2 >> 12), Bv = u (Rt2 mod 2^12); floor(. / 2^sh) = floor((A + floor((Bv + h) / 2^12)) / 2^(sh - 12))
    sh = L.lin((L.const(np.full(s.shape, 39)), 1), (s, 1), (t2, -1))
    sh12 = L.assume(L.addk(sh, -12), 0, 64)
    R2h, R2l = L.udiv_c(Rt2, 1 << 12)
    A_ = mulx(L, u, R2h.reshape(N, 1), -(1 << 50), 1 << 50)          # bitlen(u) + bitlen(Rt2) <= 62
    Bv = L.mul(u, R2l.reshape(N, 1))
    h = L.pick(L.onehot(L.addk(sh12, 12)), lambda kk: 1 << (kk - 1))
    q1 = L.shr_c(L.add(Bv, h.reshape(N, 1)), 12)
    dx = L.satc(L.shr_v(L.add(A_, q1), sh12.reshape(N, 1)))
    dg = L.sumax(L.rshr_c(L.mul(dy, xh), 16), axis=0)
    return dx, dg


def isilu_bwd(L, gate, dy, dtable):
    d = L.table(gate, dtable, -32768)
    return L.satc(L.rshr_c(L.mul(d, dy), B.F_DSILU))


def imul_bwd(L, a, b, dy, fa, fb):
    return L.satc(L.rshr_c(L.mul(dy, b), fb)), L.satc(L.rshr_c(L.mul(dy, a), fa))


def iattn_bwd(L, Q, K, V, dO, P, H, fh=R.F_H):
    """intref_bwd.iattn_bwd for one window, with the forward's probabilities P (H, T, T) (identical to its
    recomputation). fh as attend's (the hybrid's attn_bwd: 12)."""
    T, D = Q.shape
    hd = D // H
    qh, kh, vh, dh = (x.reshape(T, H, hd).transpose(1, 0, 2) for x in (Q, K, V, dO))
    e3 = lambda x, ax: IV(np.expand_dims(x.w, ax), x.lo, x.hi)  # noqa: E731
    # dV[h, s] = sum_t P[h, t, s] dO[h, t]
    dV = L.satc(L.rshr_c(L.sumax(L.mul(e3(P, 3), e3(dh, 2)), axis=1), R.F_P))      # (H, T(s), hd)
    mask = np.tril(np.ones((T, T), bool))
    dPf = L.satc(L.rshr_c(L.sumax(L.mul(e3(dh, 2), e3(vh, 1))), fh))             # (H, T, T)
    dP = IV(np.where(mask[None], dPf.w, L.b.zero), min(dPf.lo, 0), max(dPf.hi, 0))
    rd = L.rshr_c(L.sumax(L.mul(P, dP)), R.F_P)                                      # (H, T)
    dS = L.rshr_c(L.mul(P, L.sub(dP, IV(rd.w[:, :, None], rd.lo, rd.hi))), R.F_P)
    dS = IV(np.where(mask[None], dS.w, L.b.zero), min(dS.lo, 0), max(dS.hi, 0))
    isq = math.isqrt((1 << (2 * R.F_ISQ)) // hd)
    dS = L.rshr_c(L.mulc(dS, isq), R.F_ISQ)
    dS = IV(np.where(mask[None], dS.w, L.b.zero), min(dS.lo, 0), max(dS.hi, 0))
    dQ = L.satc(L.rshr_c(L.sumax(L.mul(e3(dS, 3), e3(kh, 1)), axis=2), fh))     # (H, T, hd)
    dK = L.satc(L.rshr_c(L.sumax(L.mul(e3(dS, 3), e3(qh, 2)), axis=1), fh))
    back = lambda a: a.transpose(1, 0, 2).reshape(T, D)  # noqa: E731
    return back(dQ), back(dK), back(dV)


def iembed_bwd(L, dE, oh, dx):
    """dE[tok_t] += dx_t: dE (V, D) + oh^T dx."""
    add = L.sumax(L.mul(IV(oh.w[:, :, None], 0, 1), IV(dx.w[:, None, :], dx.lo, dx.hi)), axis=0)   # (V, D)
    return L.add(dE, add)


def iaddc(L, a, b):
    return L.satc(L.add(a, b))


# ---------------------------------------------------------------- BitLinear backward (as tfs/reglu_learn.py)


def iqerr8(L, e, seed, ctr, key=None):
    """intref_bwd.iqerr8: (q, m). key: the stream's key as a wire (default L.key(seed, ctr))."""
    N, n = e.shape
    ae = L.absval(e)
    m = L.maxax(ae)
    mm = L.maxk(m, 1)
    q0, rem = L.udiv(L.mulc(ae, 127), mm.reshape(N, 1), qmax=127)          # |e| <= m
    key = L.key(seed, ctr) if key is None else key
    h8 = L.hash(key, np.arange(N * n).reshape(N, n))
    bump = sr_bump(L, h8, rem, mm.reshape(N, 1))
    qv = L.fact(L.add(q0, bump), 0, 127)               # |e| <= m: q0 <= 127, and q0 = 127 leaves rem = 0
    return L.mul(qv, L.sign(e)), m


def sr_bump(L, h, rem, mm):
    """[r mm < rem 2^32] for r = the hash value h: directly while both sides stay below 2^62, else on r's 16-bit
    halves: with Ph = floor(r mm / 2^32), r mm < rem 2^32 iff Ph < rem."""
    if mm.hi <= 1 << 26:
        r = L.hval(h)
        return L.ge_terms([(L.mulc(rem, 1 << 32), 1), (L.mul(r, mm), -1)], 1)
    bits = h[0]
    rl = IV(L.o.lin(*[(L.o.mulc(bits[i], 1 << i), 1) for i in range(16)]), 0, (1 << 16) - 1)
    rh = IV(L.o.lin(*[(L.o.mulc(bits[i], 1 << (i - 16)), 1) for i in range(16, 32)]), 0, (1 << 16) - 1)
    lo = L.shr_c(L.mul(rl, mm), 16)
    Ph = L.shr_c(L.add(L.mul(rh, mm), lo), 16)
    return L.gt2(rem, Ph)


def ierr_rescale(L, acc, m, wscale):
    c = L.udiv_c(L.addk(L.mul(m, wscale), 127 * 128), 127 * 256)[0]
    return L.satc(L.rshr_c(L.mul(acc, c.reshape(-1, 1)), 16))


def iqerr8w(L, e, a, seed, ctr):
    """intref_bwd.iqerr8w: one global scale (the bit length of the max, a variable rounded shift)."""
    N, n = e.shape
    u = L.mul(e, a.reshape(N, 1))
    M = L.maxax(L.absval(u).reshape(-1))
    k = L.relu(L.addk(L.bitlen(M), -30))
    u2 = L.assume(L.rshr_v(u, k), -(1 << 30), 1 << 30)     # k makes |u2| <= 2^30
    au2 = L.absval(u2)
    mw = L.maxk(L.maxax(au2.reshape(-1)), 1)
    q0, rem = L.udiv(L.mulc(au2, 127), mw, qmax=127)                       # |u2| <= mw
    key = L.key(seed, ctr)
    r = L.hval(L.hash(key, np.arange(N * n).reshape(N, n)))
    bump = L.ge_terms([(L.mulc(rem, 1 << 32), 1), (L.mul(r, mw), -1)], 1)
    qv = L.fact(L.add(q0, bump), 0, 127)               # |e| <= m: q0 <= 127, and q0 = 127 leaves rem = 0
    return L.mul(qv, L.sign(u2))


def lin_bwd(L, W, scale, dy, h, seed, ctr):
    """Trainer.lin's backward (err_dw = 0): dx (weights before the update) and the trit update's gradient G."""
    qe, m = iqerr8(L, dy, seed, ctr + 1 if isinstance(ctr, int) else L.addk(ctr, 1))
    dx = ierr_rescale(L, L.matmul(qe, W), m, scale)
    qw = iqerr8w(L, dy, h['a'], seed, ctr)
    G = L.matmul(qw.T, h['q'])
    return dx, G


# ---------------------------------------------------------------- the trit update (intref_update.apply_update)

DCLAMP = 1 << 20


def ks_var(L, rms, eta):
    """(K, S) of upd_params for a wire eta >= 0: S the largest in 0..62 with (eta << (S + 8)) // rms < 2^31,
    K that quotient; K = S = 0 when rms = 0 or eta = 0, or when no S fits."""
    smax = 62
    fits = []
    for S_ in range(smax + 1):
        sh = S_ + 8
        if sh <= 31:            # eta 2^sh < rms 2^31  <=>  eta < rms 2^(31 - sh)
            f = L.ge_terms([(L.mulc(rms, 1 << (31 - sh)), 1), (eta, -1)], 1)
        else:                   # eta 2^(sh - 31) < rms
            cap = (rms.hi >> (sh - 31)) + 1
            if eta.lo >= cap:
                f = L.zeros(())
            else:
                f = L.ge_terms([(rms, 1), (L.mulc(L.mink(eta, cap), 1 << (sh - 31)), -1)], 1)
        fits.append(f)
        if f.hi == 0:
            break
    smax = len(fits) - 1
    while smax > 0 and fits[smax].hi == 0:
        smax -= 1
    ok = L.band(L.ge(rms, 1), L.ge(eta, 1))
    # S = (the number of S >= 1 that fit) (fits is monotone), the one-hot from consecutive differences
    Sraw = L.lin(*[(fits[S_], 1) for S_ in range(1, smax + 1)]) if smax >= 1 else L.zeros(())
    S = L.mul(Sraw, ok)
    oh = L.onehot(IV(Sraw.w, 0, smax))
    # numerator eta 2^(S+8) < rms 2^31 when fits[S]; with no fit (S = 0) K = 0 (it is multiplied out)
    numb = rms.hi << 31
    parts = []
    for S_, bit in oh:
        if numb >> (S_ + 8) == 0:          # only eta = 0 fits here, and then K = 0
            continue
        cap = (numb >> (S_ + 8)) + 1
        term = L.mulc(L.mink(eta, cap), 1 << (S_ + 8))
        parts.append(L.mul(term, bit))
    num = IV(L.o.lin(*[(p.w, 1) for p in parts]), 0, max(p.hi for p in parts))     # one term is live (one-hot)
    num = L.mink(num, numb)
    K0 = L.udiv(num, L.maxk(rms, 1))[0]
    K = L.mul(L.mink(K0, (1 << 31) - 1), L.band(ok, fits[0]))
    return K, S


def ema(L, r2, c, msq):
    """r2 - (r2 >> 7) + (msq >> 7), c likewise toward 2^32."""
    r2n = L.lin((r2, 1), (L.shr_c(r2, IU.BETA_SHIFT), -1), (L.shr_c(msq, IU.BETA_SHIFT), 1))
    cn = L.lin((c, 1), (L.shr_c(c, IU.BETA_SHIFT), -1), (L.const((1 << 32) >> IU.BETA_SHIFT), 1))
    return r2n, cn


def rms_of(L, r2, c):
    """rms = isqrt(((r2 << 32) // c) << 8) for a single-wire r2 >= 0 (c >= 2^25 once folded)."""
    bits, _ = L.o.ubits(r2.w, max(bitlen(r2.hi), 1))
    return rms_stream(L, [IV(b_, 0, 1) for b_ in bits], c)


def rms_stream(L, rbits, c):
    """rms = isqrt(rhat << 8), rhat = (r2 << 32) // c, from r2's bits (LSB first; any width): the division streams
    r2's bits (the remainder stays below 2c), and the square root takes rhat's bits two at a time (the remainder
    stays below 2 root + 1), so no wire passes 2^63 however wide r2 is. c >= 2^25 (it is, once folded)."""
    c = L.assume(c, 1 << 25, 1 << 32)
    nb = len(rbits)
    Rm = L.zeros(())
    qbits = []
    for i, bit in enumerate([rbits[j] for j in reversed(range(nb))] + [None] * 32):
        Rm = L.add(L.mulc(Rm, 2), bit) if bit is not None else L.mulc(Rm, 2)
        f = L.ge2(Rm, c)
        Rm = L.fact(L.sub(Rm, L.mul(c, f)), 0, (1 << 32) - 1)
        if nb + 32 - 1 - i < nb + 7:                    # rhat < 2^(nb + 7) (c >= 2^25)
            qbits.append(f)
    xb = qbits + [L.zeros(())] * 8                      # rhat << 8, MSB first
    if len(xb) % 2:
        xb = [L.zeros(())] + xb
    R_ = L.zeros(())
    root = L.zeros(())
    for k in range(len(xb) // 2):
        R_ = L.lin((R_, 4), (xb[2 * k], 2), (xb[2 * k + 1], 1))
        trial = L.addk(L.mulc(root, 4), 1)
        f = L.ge2(R_, trial)
        R_ = L.fact(L.sub(R_, L.mul(trial, f)), 0, (1 << (k + 2)))
        root = L.fact(L.add(L.mulc(root, 2), f), 0, (1 << (k + 1)) - 1)
    return root


def ks_const(L, rms, eta):
    """(K, S) of the normalizer for a constant eta (tfs/reglu_learn.py's construction): S is the count of passed
    thresholds rms >= floor(eta 2^(S-23)) + 1, K a 31-bit long division whose dividend bits are eta's, picked by
    S's one-hot."""
    rmsb = rms.hi
    thr = [(eta << (S_ - 23) if S_ >= 23 else eta >> (23 - S_)) + 1 for S_ in range(63)]
    smax = max([S_ for S_ in range(63) if thr[S_] <= rmsb] + [-1])
    if smax < 0:
        return L.zeros(()), L.zeros(())
    fits = [L.ge(rms, thr[S_]) for S_ in range(smax + 1)]
    Sv = L.fact(L.lin(*[(fits[S_], 1) for S_ in range(1, smax + 1)]), 0, smax) if smax >= 1 else L.zeros(())
    oh = L.onehot(Sv) if smax >= 1 else [(0, L.const(1))]
    Rm = L.pick(oh, lambda S_: thr[S_] - 1)
    kt = []
    for j in reversed(range(31)):
        nbt = [(b_, 1) for S_, b_ in oh if j - S_ - 8 >= 0 and (eta >> (j - S_ - 8)) & 1]
        Rm = L.lin((Rm, 2), *nbt)
        f = L.ge2(Rm, rms)
        Rm = L.fact(L.sub(Rm, L.mul(rms, f)), 0, rmsb)
        kt.append((L.mulc(f, 1 << j), 1))
    K = L.mul(L.lin(*kt), fits[0])
    return L.fact(K, 0, (1 << 31) - 1), Sv


def clamp_shr(L, x, S, lo, hi):
    """clamp(floor(x / 2^S), lo, hi) for a wire S >= 0 with lo = -2^k, hi = 2^k - 1, on |x|: a (k+1)-bit restoring
    division of |x| by 2^S gives (qa, ra) when the quotient fits and all ones (>= 2^k, clamped either way) when it
    doesn't; x >= 0: min(qa, hi); x < 0: max(-(qa + [ra > 0]), lo)."""
    assert lo == -hi - 1
    ax = L.absval(x)
    oh = L.onehot(S)
    qb = bitlen(hi) + 1
    q, r, _ = L.o.udiv(ax.w, L.dens(oh, qb, ax.hi + 1), qb)
    qa, ra = IV(q, 0, (1 << qb) - 1), IV(r, 0, ax.hi)
    pos = L.mink(qa, hi)
    neg = L.maxk(L.neg(L.add(qa, L.ge(ra, 1))), lo)
    return L.select(L.ge(L.neg(x), 1), neg, pos)


def trit_update(L, W, A, G, st, eta, gamma, seed, t0, t1):
    """intref_update.apply_update (frac 0) with eta, gamma wires. st: dict of the state scalars r2, c (wires).
    Returns (new W, new acc, dict(r2, c, rms, K, S, flips))."""
    m, n = W.shape
    N = m * n
    sumsq = L.sumax(L.sumax(L.mul(L.absval(G), L.absval(G))))
    msq = L.udiv_c(L.mulc(sumsq, 256), N)[0]
    is1 = L.bnot(L.ge(t0, 1))
    r2e, ce = ema(L, st['r2'], st['c'], msq)
    r2a = L.select(is1, r2e, st['r2'])
    ca = L.select(is1, ce, st['c'])
    rms = rms_of(L, r2a, ca)
    K, S = ks_var(L, rms, eta)
    # delta = clamp(floor(G K / 2^S), +-DCLAMP): the same trits and levels as the spec's sat32 (docs/reglu_learn.md)
    x = L.mul(G, K)
    Bx = max(abs(G.lo), abs(G.hi)) * K.hi
    scap = bitlen(Bx) + 1
    oh = L.onehot(S)
    sv = lambda k: min(k, scap)  # noqa: E731
    cv = lambda k: min(DCLAMP, -(-(Bx + 1) >> sv(k)))  # noqa: E731
    O = L.pick(oh, lambda k: cv(k) << sv(k))
    U = L.pick(oh, lambda k: ((2 * cv(k) + 1) << sv(k)) - 1)
    vv = L.lin((L.relu_terms([(x, 1), (O, 1)]), 1), (L.relu_terms([(x, 1), (O, 1), (U, -1)]), -1))
    vv = IV(vv.w, 0, max(((2 * cv(k) + 1) << sv(k)) - 1 for k, _ in oh))
    dq = bitlen(2 * DCLAMP + 1)
    qd, _, _ = L.o.udiv(vv.w, L.dens(oh, dq, vv.hi + 1, sv), dq)
    qd = IV(qd, 0, 2 * DCLAMP + 1)
    keep = L.lin((L.const(IU.LEVEL_ONE), 1), (gamma, -1))
    u = L.lin((L.mul(A, keep), 1), (qd, 1), (L.pick(oh, cv), -1))
    TH = 2 * IU.LEVEL_ONE
    pos = L.ge(u, TH + 1)
    neg = L.ge(L.neg(u), TH + 1)
    nt = L.clip(L.lin((W, 1), (pos, -1), (neg, 1)), -1, 1)
    dmov = L.sub(nt, W)
    moved = L.absval(dmov)
    up = L.mul(u, L.bnot(moved))
    key = L.key(seed, t1)
    hb, m32, m16 = L.hash(key, np.arange(N).reshape(m, n))
    u16 = L.mulc(up, 1 << 16)
    lv = [(L.const(-IU.LMAX), 1)]
    hi = IV(m32, 0, (1 << 32) - 1)
    lo16 = IV(m16, 0, (1 << 16) - 1)
    for j in range(-IU.LMAX + 1, IU.LMAX + 1):
        lv.append((L.ge_terms([(u16, 1), (hi, 1), (lo16, -1)], j << 32), 1))
    acc = L.lin(*lv)
    fl = L.sumax(L.sumax(moved))
    r2f, cf = ema(L, r2a, ca, msq)
    r2n = L.select(is1, r2a, r2f)
    cn = L.select(is1, ca, cf)
    return nt, acc, dict(r2=r2n, c=cn, rms=rms, K=K, S=S, flips=fl)


# ---------------------------------------------------------------- the schedule (intref_trainstep.sched)


def sched(L, s, total, warmup):
    """Q16 schedule factor of the step index s (a wire, s = t - 1 >= 0)."""
    warm = L.bnot(L.ge(s, warmup))
    A = L.udiv_c(L.mulc(L.addk(L.mink(s, warmup - 1), 1), 65536), warmup)[0] if warmup > 0 else L.zeros(())
    span = max(1, total - warmup)
    ds = L.relu(L.addk(s, -warmup))
    f = L.mink(L.udiv_c(L.mulc(ds, 65536), span)[0], 65536)
    i, fr = L.udiv_c(f, 1024)
    oh = L.onehot(i)
    CT = TS.COS_TABLE
    ci = L.pick(oh, lambda k: CT[k])
    di = L.pick(oh, lambda k: CT[k] - CT[k + 1] if k < 64 else 0)
    c = L.fact(L.sub(ci, L.udiv_c(L.mul(di, fr), 1024)[0]), 0, 65536)           # between COS[i + 1] and COS[i]
    sc = L.addk(L.udiv_c(L.mulc(c, TS.SCHED_SPAN), 65536)[0], TS.SCHED_MIN)
    return L.select(warm, A, sc) if warmup > 0 else sc


def scaled(L, peak, sc):
    """floor(peak sc / 2^16)."""
    return L.udiv_c(L.mulc(sc, peak), 65536)[0]


# ---------------------------------------------------------------- the integer SR rule (intref_params.update, "sr")

LIMB = 36                       # the SR normalizer's r2 (up to 2^71) is held as two 36-bit limbs


def ubits(L, x, nb):
    bits, _ = L.o.ubits(x.w, nb)
    return [IV(b_, 0, 1) for b_ in bits]


def ripple(L, a, b, sub=False):
    """a + b (or a - b, a >= b) on bit lists (LSB first)."""
    n = max(len(a), len(b))
    zero = L.zeros(a[0].shape if a else b[0].shape)
    a = a + [zero] * (n - len(a))
    b = b + [zero] * (n - len(b))
    out, cy = [], None
    for i in range(n):
        terms = [(a[i], 1), (b[i], -1 if sub else 1)] + ([(cy, -1 if sub else 1)] if cy is not None else [])
        sm = L.lin(*terms)
        if sub:
            cy = L.ge(L.neg(sm), 1)                     # borrow
            out.append(L.fact(L.add(sm, L.mulc(cy, 2)), 0, 1))
        else:
            cy = L.ge(sm, 2)
            out.append(L.fact(L.sub(sm, L.mulc(cy, 2)), 0, 1))
    if not sub:
        out.append(cy)
    return out


def from_bits(L, bits, lo, hi):
    """the value of bits[lo:hi] (LSB first) shifted down by lo."""
    sel = bits[lo:hi]
    if not sel:
        return L.zeros(bits[0].shape)
    return IV(L.o.lin(*[(L.o.mulc(b_.w, 1 << i), 1) for i, b_ in enumerate(sel)]), 0, (1 << len(sel)) - 1)


def msq_bits(L, G, n):
    """bits of msq = ((sum_j G_j^2) << 8) // n per group (rows of G (g, n), |G| < 2^31): on |G|'s 16-bit halves,
    sum G^2 << 8 = A 2^40 + B 2^25 + C 2^8 (A = sum h^2, B = sum h l, C = sum l^2), divided limb by limb."""
    aG = L.absval(G)
    h, l_ = L.udiv_c(aG, 1 << 16)
    A = L.sumax(L.mul(h, h))
    Bm = L.sumax(L.mul(h, l_))
    C = L.sumax(L.mul(l_, l_))
    qA, rA = L.udiv_c(A, n)
    qB, rB = L.udiv_c(L.add(L.mulc(rA, 1 << 15), Bm), n)
    qC, _ = L.udiv_c(L.mulc(L.add(L.mulc(rB, 1 << 17), C), 1 << 8), n)
    bA = [L.zeros(qA.shape)] * 40 + ubits(L, qA, max(bitlen(qA.hi), 1))
    bB = [L.zeros(qB.shape)] * 25 + ubits(L, qB, max(bitlen(qB.hi), 1))
    bC = ubits(L, qC, max(bitlen(qC.hi), 1))
    return ripple(L, ripple(L, bA, bB), bC)


def ema_bits(L, rbits, mbits):
    """bits of r2 - (r2 >> 7) + (msq >> 7)."""
    sh = IU.BETA_SHIFT
    return ripple(L, ripple(L, rbits, rbits[sh:], sub=True), mbits[sh:])


def sr_update(L, P, G, nst, lr, lrwd, gmul, seed, t, f=None, e=None):
    """intref_params.update for the rule "sr" with lag = False (the trainer's nolag = 1), eta = 2^16.
    P, G: (groups, n) (one group for a fixed-point tensor, rows for the embedding); nst: dict r2lo, r2hi (groups,),
    c (scalar); lr, lrwd, gmul, t: wires. Returns (P', e', nst')."""
    g, n = P.shape
    G = L.rshr_c(L.mul(G, gmul), 16)                    # G = rshr(G gmul, 16) (the identity at gmul = 2^16)
    # the normalizer, folded first (no lag): r2 per group in two limbs, on bits
    mb = msq_bits(L, G, n)
    rb = ubits(L, nst['r2lo'], LIMB) + ubits(L, nst['r2hi'], LIMB)
    nb = ema_bits(L, rb, mb)[:2 * LIMB]
    c = nst['c']
    cn = L.lin((c, 1), (L.shr_c(c, IU.BETA_SHIFT), -1), (L.const((1 << 32) >> IU.BETA_SHIFT), 1))
    cn = L.fact(cn, 0, 1 << 32)
    out = dict(r2lo=from_bits(L, nb, 0, LIMB), r2hi=from_bits(L, nb, LIMB, 2 * LIMB), c=cn)
    Ks, Ss = [], []
    for r in range(g):
        rms = rms_stream(L, [b_[r] if b_.shape else b_ for b_ in nb], cn)
        K, S = ks_const(L, rms, PR.ONE)
        Ks.append(K)
        Ss.append(S)
    K, S = stack(Ks), stack(Ss)
    x = L.mul(G, K.reshape(g, 1))
    z = clamp_shr(L, x, S.reshape(g, 1), -(1 << 31), I32M)
    if e is None:
        Lr = L.mulc(lr, 1 << (f - 16))
        d = L.shr_c(L.mul(z, Lr), 16)
    else:
        Lr = L.assume(L.udiv(L.mulc(lr, 1 << 16).bc((g,)), e)[0], 0, I32M)     # the spec raises at L >= 2^31
        d = L.shr_c(L.mul(z, Lr.reshape(g, 1)), 16)
    v = L.lin((L.mulc(P, 1 << 16), 1), (d, -1), (L.shr_c(L.mul(P, lrwd), 16), -1))
    key = L.key(seed, t)
    h = L.hash(key, np.arange(g * n).reshape(g, n))
    h16 = L.hlow(h, 16)
    if e is None:
        Pn = L.clip(L.shr_c(L.add(v, h16), 16), -I32M, I32M)
        return Pn, None, out
    vmax = L.maxax(L.absval(v))
    up = L.ge(vmax, (PR.QMAX8 << 16) + 1)
    P17 = L.shr_c(L.add(v, L.hlow(h, 17)), 17)
    P16 = L.shr_c(L.add(v, h16), 16)
    Pn = L.select(up.reshape(g, 1), P17, P16)
    e1 = L.select(up, L.mulc(e, 2), e)
    pmax = L.maxax(L.absval(Pn))
    down = L.band(L.bnot(up), L.ge(pmax, 1), L.bnot(L.ge(pmax, PR.QMAX8 // 4 + 1)), L.ge(e1, 2))
    Pn = L.select(down.reshape(g, 1), L.mulc(Pn, 2), Pn)
    e2 = L.select(down, L.udiv_c(e1, 2)[0], e1)
    return L.clip(Pn, -PR.QMAX8, PR.QMAX8), e2, out


def idot(L, a, b, shift):
    """intref_signsgd.idot: sum rshr(a b, shift), clamped to +-2^62 (never reached within the bounds here)."""
    if a is b:                                          # a square: on |a| (nonnegative terms)
        a = b = L.absval(a)
    s = L.sumax(L.rshr_c(L.mul(a, b), shift).reshape(-1))
    return L.clip(s, -(1 << 62), 1 << 62)


def isat_shr(L, x, k):
    return L.clip(L.rshr_c(x, k), -I32M, I32M)


def scale_grad(L, dot, sc, k):
    """intref_trainstep.scale_grad: round(|dot| 2^(21 or 24) / scale), sign of dot, saturated."""
    d = L.clip(dot, -I32M, I32M)
    a = L.mulc(L.absval(d), 1 << (21 if k in TS.Q19_DOTS else 24))
    g = L.clip(L.udiv(L.add(a, L.shr_c(sc, 1)), sc)[0], 0, I32M)
    return L.mul(g, L.sub(L.const(1), L.mulc(L.ge(L.neg(d), 1), 2)))


def clip_gmul(L, Ntok, ge, gains, gs):
    """intref_trainstep.clip_gmul (the saturating sum never saturates within these bounds)."""
    parts = [idot(L, ge, ge, 24)] + [idot(L, g_, g_, 32) for g_ in gains] + [idot(L, gs, gs, 16)]
    S2 = L.lin(*[(p_, 1) for p_ in parts])
    assert S2.hi < PU_DOT_MAX
    nt = Ntok << TS.CLIP_F
    over = L.ge(S2, nt * nt + 1)
    den = L.maxk(L.isqrt(S2), 1)
    q = L.fact(L.udiv(L.const(nt << 16), den)[0], 0, 1 << 16)       # isqrt(S2) >= nt where it is used
    return L.select(over, q, L.const(1 << 16))


PU_DOT_MAX = 1 << 62
