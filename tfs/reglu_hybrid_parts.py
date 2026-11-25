"""The integer hybrid's training ops (tern/intref_hybrid.py, as its Trainer composes them) lowered to ReGLU gates on
bound-tracked wires (tfs/reglu_block_ops.py). Each function mirrors one spec function and names it; the tests compare
each one to that function bit for bit (tests/test_reglu_hybrid_train.py). Where the hybrid's op is the same integer
function as intref_trainstep's, the lowering of tfs/reglu_block_parts.py is used as it is (inorm and its backward,
the embedding, the attention and its backward at the hybrid's Q12, RoPE, the loss gradient, the int8 error quantizer,
the schedule, the SR rule's normalizer pieces); what is new here is the hybrid's own: lin and its two backward
quantizers (per row with a variable shift, per output channel), absmax int8, ternary K / V, the codes, the pair code and
the cube with their backward (the l2 norm's), the srm rule (int16 masters with per-row scales and the momentum), and the
clipping norm.

Python, not tern: these build gates with tfs/flat_reglu.py's Python Builder.
"""
import math

import numpy as np

from tern import intref_hybrid as HY
from tern import intref_params as PR
from tern import intref_update as IU
from . import reglu_block_parts as P
from .reglu_block_ops import IV, cat, stack, bitlen

I32M = (1 << 31) - 1
QMAX16 = HY.QMAX16


def bc2(a, b):
    """a (N,), b (n,) -> (N, n) views a[:, None], b[None, :] broadcast."""
    N, n = a.shape[0], b.shape[0]
    return IV(np.broadcast_to(a.w[:, None], (N, n)).copy(), a.lo, a.hi), IV(np.broadcast_to(b.w[None, :], (N, n)).copy(), b.lo, b.hi)


def col(x, shape):
    return x.reshape(-1, 1).bc(shape)


def row(x, shape):
    return x.reshape(1, -1).bc(shape)


def kconst(L, shape, v):
    return L.const(np.full(shape, v, np.int64))


# ---------------------------------------------------------------- forward


def w8(L, Pm):
    """intref_hybrid.w8: the forward's int8 copy rshr(P, 8) of an int16 master."""
    return L.fact(L.rshr_c(Pm, 8), -127, 127)


def lin(L, q8, a, W8, e, s2, lim, res=None):
    """intref_hybrid.lin: clamp(rshr(acc rshr(a e, 24), s2), +-lim), acc = q8 W8^T; with res: satc(res + .)."""
    acc = L.matmul(q8, W8.T)
    A, E = bc2(a, e)
    mult = L.rshr_c(L.mul(A, E), 24)
    y = L.clip(L.rshr_c(L.mul(acc, mult), s2), -lim, lim)
    if res is not None:
        y = L.satc(L.add(res, y))
    return y


def quant(L, v):
    """intref_hybrid.quant: absmax int8 of the rows (q, unit a = (max << 8) // 127, Q24)."""
    N = v.shape[0]
    av = L.absval(v)
    m = L.maxax(av)
    pos = L.ge(m, 1)
    Rq0, _ = L.udiv(L.const(np.full(m.shape, 127 << 32)), L.maxk(m, 1))
    Rq = L.mul(Rq0, pos)
    pr = P.mulx(L, av, col(Rq, av.shape), 0, 127 << 32)         # |v| Rq <= m floor(127 2^32 / m)
    qa = L.udiv_c(L.addk(pr, 1 << 31), 1 << 32)[0]
    return L.mul(qa, L.sign(v)), L.udiv_c(L.mulc(m, 256), 127)[0]


def ternary(L, z, H):
    """intref_hybrid.ternary: per head vector S1 = sum |z|, keep 2 dh |z| > S1, s = (2 S1 + dh) // (2 dh)."""
    N, D = z.shape
    DH = D // H
    v = z.reshape(N, H, DH)
    az = L.absval(v)
    S1 = L.sumax(az)                                                    # (N, H)
    S1b = IV(np.broadcast_to(S1.w[:, :, None], v.shape).copy(), S1.lo, S1.hi)
    keep = L.ge_terms([(L.mulc(az, 2 * DH), 1), (S1b, -1)], 1)
    s = L.udiv_c(L.addk(L.mulc(S1, 2), DH), 2 * DH)[0]
    sb = IV(np.broadcast_to(s.w[:, :, None], v.shape).copy(), s.lo, s.hi)
    sg = L.mul(L.sign(v), keep)
    return L.mul(sg, sb).reshape(N, D)


def codes(L, p, F, CQ=127):
    """intref_hybrid.codes: per half (x, y) c8 = absmax of p on -CQ..CQ, n = isqrt(sum p^2 + EPS_CODE), unit
    ac = (max |p| << 32) // (CQ n) (<= 2^32 / CQ: max |p| <= n)."""
    c8s, acs, ns = [], [], []
    for h in range(2):
        Ph = p[:, h * F:(h + 1) * F]
        aP = L.absval(Ph)
        m = L.maxax(aP)
        pos = L.ge(m, 1)
        Rq0, _ = L.udiv(L.const(np.full(m.shape, CQ << 32)), L.maxk(m, 1))
        Rq = L.mul(Rq0, pos)
        pr = P.mulx(L, aP, col(Rq, aP.shape), 0, CQ << 32)
        c8s.append(L.mul(L.udiv_c(L.addk(pr, 1 << 31), 1 << 32)[0], L.sign(Ph)))
        nn = L.isqrt(L.addk(L.sumax(L.mul(aP, aP)), HY.EPS_CODE))
        ac = L.udiv(L.mulc(m, 1 << 32), L.mulc(nn, CQ), qmax=(1 << 32) // CQ)[0]
        acs.append(ac)
        ns.append(nn)
    return cat(c8s, 1), stack(acs, 1), stack(ns, 1)


def pair(L, c8, ac, F):
    """intref_hybrid.pair: xy16 = c8x (x) c8y (N, F^2), a_xy = rshr(ac_x ac_y, 24)."""
    N = c8.shape[0]
    cx = IV(np.broadcast_to(c8.w[:, :F, None], (N, F, F)).copy(), c8.lo, c8.hi)
    cy = IV(np.broadcast_to(c8.w[:, None, F:], (N, F, F)).copy(), c8.lo, c8.hi)
    return L.mul(cx, cy).reshape(N, F * F), L.rshr_c(L.mul(ac[:, 0], ac[:, 1]), 24)


def cube(L, xy, axy, C8, eC, xm, D0):
    """intref_hybrid.cube: satc(xm + clamp(rshr(acc rshr(rshr(a_xy sqd, 14) e, 34), 22))), acc = xy16 C8^T."""
    acc = L.matmul(xy, C8.T)
    a2 = L.rshr_c(L.mulc(axy, HY.sqd(D0)), 14)
    A, E = bc2(a2, eC)
    mult = L.rshr_c(L.mul(A, E), 34)
    y = L.satc(L.rshr_c(L.mul(acc, mult), 22))
    return L.satc(L.add(xm, y))


# ---------------------------------------------------------------- backward through a weight


def rshr_split(L, u, Rt, sh, prod_bits=62):
    """rshr(u Rt, sh) per row (u (N, n), Rt (N,), sh (N,) wires, sh >= 12, bitlen(u) + bitlen(Rt) <= prod_bits) on
    Rt's 12-bit split, so no wire nears 2^62: u Rt + h = A 2^12 + Bv + h with A = u (Rt >> 12), Bv = u (Rt mod 2^12),
    floor(. / 2^sh) = floor((A + floor((Bv + h) / 2^12)) / 2^(sh - 12)) (as reglu_block_parts.inorm_bwd)."""
    shape = u.shape
    sh12 = L.addk(sh, -12)
    assert sh12.lo >= 0, sh12
    Rh, Rl = L.udiv_c(Rt, 1 << 12)
    bnd = 1 << (prod_bits - 12)
    A_ = P.mulx(L, u, col(Rh, shape), -bnd, bnd)
    Bv = L.mul(u, col(Rl, shape))
    h = L.pick(L.onehot(sh), lambda k: 1 << (k - 1))
    q1 = L.shr_c(L.add(Bv, col(h, shape)), 12)
    return L.shr_v(L.add(A_, q1), sh12.reshape(-1, 1))


def lin_dx(L, dY, e, W8, seed, ctr, cube_sqd=0, key=None):
    """intref_hybrid.lin_dx: w = dY e, per row k = max(0, bitlen(max |w|) - 30), q8 = iqerr8(rshr(w, k)),
    c = ((m' << 8) + 63) // 127 (the cube: (m' sqd + 127 2^5) // (127 2^6)), dX = satc(rshr((q8 W8) c, 40 - k))."""
    N, n = dY.shape
    w = L.mul(dY, row(e, (N, n)))
    m = L.maxax(L.absval(w))
    k = L.relu(L.addk(L.bitlen(m), -30))
    w2 = L.fact(L.rshr_v(w, k.reshape(N, 1)), -(1 << 30), 1 << 30)      # |w| < 2^(k + 30)
    q, m2 = P.iqerr8(L, w2, seed, ctr, key=key)
    if cube_sqd:
        c = L.udiv_c(L.addk(L.mulc(m2, cube_sqd), 127 * 32), 127 * 64)[0]
    else:
        c = L.udiv_c(L.addk(L.mulc(m2, 256), 63), 127)[0]
    acc = L.matmul(q, W8)
    sh = L.lin((kconst(L, k.shape, 40), 1), (k, -1))
    return L.satc(L.rshr_v(L.mul(acc, col(c, acc.shape)), sh.reshape(N, 1)))


def lin_dw(L, dY, a, X8, A, seed, ctr, cube_sqd=0):
    """intref_hybrid.lin_dw: the rule's gradient (Q20 int32) of a weight from dY (N, out) and its input X8 with units
    a: u = dY a, per output channel r k_r = max(0, bitlen(max_t |u_tr|) - 22), u' = rshr(u, k_r), q8 = SR-int8
    against M_r = max_t |u'_tr|, G = q8^T X8, z = G M'_r (the cube: M' = rshr(M sqd, 14)), s_r = k_r + 20 - A - 24,
    satc(rdivs(shift(z, s_r), 127))."""
    N, n = dY.shape
    u = L.mul(dY, col(a, (N, n)))
    M0 = L.maxax(L.absval(u), axis=0)                                   # (n,)
    k = L.relu(L.addk(L.bitlen(M0), -HY.W_BITS))
    u2 = L.fact(L.rshr_v(u, k.reshape(1, n)), -(1 << HY.W_BITS), 1 << HY.W_BITS)
    au2 = L.absval(u2)
    M = L.maxk(L.maxax(au2, axis=0), 1)
    Mb = row(M, (N, n))
    q0, rem = L.udiv(L.mulc(au2, 127), Mb, qmax=127)                    # |u'| <= M
    key = L.key(seed, ctr)
    h = L.hash(key, np.arange(N * n).reshape(N, n))
    bump = P.sr_bump(L, h, rem, Mb)
    q = L.mul(L.fact(L.add(q0, bump), 0, 127), L.sign(u2))
    G = L.matmul(q.T, X8)                                               # (n, in)
    Mc = L.rshr_c(L.mulc(M, cube_sqd), 14) if cube_sqd else M
    z = L.mul(G, col(Mc, G.shape))
    sh = L.addk(k, HY.F_GW - A - 24)                                     # (n,)
    sneg = L.relu(L.neg(sh))
    zr = L.rshr_v(z, sneg.reshape(n, 1)) if sneg.hi > 0 else z
    if sh.hi > 0:
        spos = L.relu(sh)
        zl = L.shl_v(L.clip(z, -(1 << 50), 1 << 50), spos.reshape(n, 1))
        zr = L.select(col(L.ge(sh, 0), z.shape), zl, zr)
    return L.satc(L.rdivs(zr, 127))


def xh_mu(L, xh, mu):
    """rshr(xh mu, 28) per row (xh (N, F), mu (N,)). The plain product where its interval stays inside the lowering's
    bound (F <= 4: the programs of #413 / #416 unchanged); else on mu's 12-bit split, mu = mh 2^12 + ml with
    0 <= ml < 2^12: floor((xh mh 2^12 + xh ml + 2^27) / 2^28) = floor((xh mh + floor((xh ml + 2^27) / 2^12)) / 2^16),
    so no wire nears 2^62 (|xh| <= 2^28, |mh| <= |mu| / 2^12). At F = 8 the plain product's interval is 2^62.99:
    |s| <= F 2^28 2^24 and the shift 28 - k can be 21."""
    xa, ma = max(-xh.lo, xh.hi), max(-mu.lo, mu.hi)
    if xa * ma + (1 << 27) <= 3 << 61:
        return L.rshr_c(L.mul(xh, col(mu, xh.shape)), 28)
    mh = L.shr_c(mu, 12)
    ml = L.fact(L.sub(mu, L.mulc(mh, 1 << 12)), 0, (1 << 12) - 1)
    a = L.mul(xh, col(mh, xh.shape))
    b = L.shr_c(L.addk(L.mul(xh, col(ml, xh.shape)), 1 << 27), 12)
    return L.shr_c(L.add(a, b), 16)


def l2_bwd(L, g, Ph, n):
    """intref_hybrid._l2_bwd for one half: Rn = 2^62 // n, xh = rshr(p Rn, 34) (on Rn's 12-bit split: |p| <= n, so
    |p (Rn >> 12)| <= 2^50), k = max(0, bitlen(max |g|) - 24), mu = rshr(sum xh rshr(g, k), 28 - k), u = g - rshr(xh mu,
    28), t2 = max(0, bitlen(max |u|) + bitlen(Rn) - 62), dp = satc(rshr(u (Rn >> t2), 46 - t2)) (rshr_split)."""
    N, F = g.shape
    Rn = L.recip_pow2(n, 62)
    Rh, Rl = L.udiv_c(Rn, 1 << 12)
    A_ = P.mulx(L, Ph, col(Rh, Ph.shape), -(1 << 51), 1 << 51)
    Bv = L.mul(Ph, col(Rl, Ph.shape))
    xh = L.fact(L.shr_c(L.add(A_, L.shr_c(L.addk(Bv, 1 << 33), 12)), 22), -(1 << 28), 1 << 28)
    kk = L.relu(L.addk(L.bitlen(L.maxax(L.absval(g))), -24))
    gk = L.fact(L.rshr_v(g, kk.reshape(N, 1)), -(1 << 24), 1 << 24)
    s = L.sumax(L.mul(xh, gk))
    mu = L.rshr_v(s, L.lin((kconst(L, kk.shape, 28), 1), (kk, -1)))
    u = L.sub(g, xh_mu(L, xh, mu))
    t2 = L.relu(L.add(L.addk(L.bitlen(L.maxax(L.absval(u))), -62), L.bitlen(Rn)))
    Rt = L.shr_v(Rn, t2)
    sh = L.lin((kconst(L, t2.shape, 46), 1), (t2, -1))
    return L.satc(rshr_split(L, u, Rt, sh))


def codes_bwd(L, dXY, c8, ac, p, n, F):
    """intref_hybrid.codes_bwd (no gate): dcx = satc(rshr(rshr(sum_j dXY_ij c8y_j, 8) ac_y, 24)), dcy likewise, then
    the l2 norm's backward per half."""
    N = dXY.shape[0]
    d3 = dXY.reshape(N, F, F)
    cx = IV(np.broadcast_to(c8.w[:, :F, None], (N, F, F)).copy(), c8.lo, c8.hi)
    cy = IV(np.broadcast_to(c8.w[:, None, F:], (N, F, F)).copy(), c8.lo, c8.hi)
    sx = L.sumax(L.mul(d3, cy), axis=-1)
    sy = L.sumax(L.mul(d3, cx), axis=-2)
    dcx = L.satc(L.rshr_c(L.mul(L.rshr_c(sx, 8), col(ac[:, 1], sx.shape)), 24))
    dcy = L.satc(L.rshr_c(L.mul(L.rshr_c(sy, 8), col(ac[:, 0], sy.shape)), 24))
    return cat([l2_bwd(L, dcx, p[:, :F], n[:, 0]), l2_bwd(L, dcy, p[:, F:], n[:, 1])], 1)


def embed_grad(L, GE, oh, dx):
    """The embedding's part of E's gradient: satc(G_head + rshr(scatter_add(dx0), 4))."""
    add = L.sumax(L.mul(IV(oh.w[:, :, None], 0, 1), IV(dx.w[:, None, :], dx.lo, dx.hi)), axis=0)     # (V, D)
    return L.satc(L.add(GE, L.rshr_c(add, 4)))


# ---------------------------------------------------------------- the rule: srm (intref_params.update, lag off)


def sq_shift(L, G, sh):
    """(sum G^2) >> sh exactly for |G| < 2^31, sh <= 32: on |G|'s 16-bit halves, sum G^2 = A 2^32 + B 2^17 + C."""
    aG = L.absval(G.reshape(-1))
    h, l_ = L.udiv_c(aG, 1 << 16)
    A = L.sumax(L.mul(h, h))
    Bm = L.sumax(L.mul(h, l_))
    C = L.sumax(L.mul(l_, l_))
    low = L.udiv_c(L.add(L.mulc(Bm, 1 << 17), C), 1 << sh)[0]
    return L.add(L.mulc(A, 1 << (32 - sh)), low)


def clip_gmul(L, N, Gm, Gg):
    """intref_hybrid.Trainer.clip_gmul (clip_of): S2 = sum over the matrices of (sum G^2) >> 24 plus over the gains
    of (sum G^2) >> 32; gmul = 2^16 if S2 <= (N 2^8)^2 else (N 2^8 2^16) // isqrt(S2)."""
    S2 = L.lin(*[(sq_shift(L, g, 2 * HY.F_GW - 2 * HY.CLIP_F), 1) for g in Gm],
               *[(sq_shift(L, g, 2 * HY.F_GG - 2 * HY.CLIP_F), 1) for g in Gg])
    nt = N << HY.CLIP_F
    over = L.ge(S2, nt * nt + 1)
    den = L.maxk(L.isqrt(S2), 1)
    q = L.fact(L.udiv(L.const(nt << 16), den)[0], 0, 1 << 16)       # isqrt(S2) >= nt where it is used
    return L.select(over, q, L.const(1 << 16)), S2


def srm_update(L, Pm, G, nst, m, lr, lrwd, gmul, seed, t, f=None, e=None, qmax=QMAX16, key=None):
    """intref_params.update, rule "srm", lag = False (the integer hybrid's rule), eta = 2^16.
    Pm, G, m: (groups, n) (one group for a fixed-point tensor, rows for a matrix with row scales e); nst: dict r2lo,
    r2hi (groups,), c (scalar); lr, lrwd, gmul, t: wires. Returns (P', m', e', nst', diag)."""
    g, n = Pm.shape
    G = L.rshr_c(L.mul(G, gmul), 16)                    # rshr(G gmul, 16): the identity at gmul = 2^16
    mb = P.msq_bits(L, G, n)
    rb = P.ubits(L, nst['r2lo'], P.LIMB) + P.ubits(L, nst['r2hi'], P.LIMB)
    nb = P.ema_bits(L, rb, mb)[:2 * P.LIMB]
    c = nst['c']
    cn = L.fact(L.lin((c, 1), (L.shr_c(c, IU.BETA_SHIFT), -1), (L.const((1 << 32) >> IU.BETA_SHIFT), 1)), 0, 1 << 32)
    out = dict(r2lo=P.from_bits(L, nb, 0, P.LIMB), r2hi=P.from_bits(L, nb, P.LIMB, 2 * P.LIMB), c=cn)
    Ks, Ss = [], []
    for r in range(g):
        rms = P.rms_stream(L, [b_[r] if b_.shape else b_ for b_ in nb], cn)
        K, S = P.ks_const(L, rms, PR.ONE)
        Ks.append(K)
        Ss.append(S)
    K, S = stack(Ks), stack(Ss)
    z = P.clamp_shr(L, L.mul(G, col(K, (g, n))), col(S, (g, n)), -(1 << 31), I32M)
    zq = L.clip(L.shr_c(L.addk(z, 16), 5), -32767, 32767)
    key = L.key(seed, t) if key is None else key       # (key: the step's key as a wire, e.g. offset to a row)
    h = L.hash(key, np.arange(g * n).reshape(g, n))
    bits = h[0]
    h3 = IV(L.o.lin((bits[16], 1), (L.o.mulc(bits[17], 2), 1), (L.o.mulc(bits[18], 4), 1)), 0, 7)
    mn = L.clip(L.add(m, L.shr_c(L.lin((zq, 1), (m, -1), (h3, 1)), 3)), -32767, 32767)
    if e is None:
        Lr = L.mulc(lr, 1 << (f - 16))
        d = L.shr_c(L.mul(mn, Lr), 11)
    else:   # L = min((lr << 24) // e, 2^31 - 1): the restoring division with 31 quotient bits saturates by itself
        Lr = L.udiv(L.mulc(lr, 1 << (16 + 40 - 32)).bc((g,)), e, qmax=I32M)[0]
        d = L.shr_c(L.mul(mn, col(Lr, (g, n))), 11)
    v = L.lin((L.mulc(Pm, 1 << 16), 1), (d, -1), (L.shr_c(L.mul(Pm, lrwd), 16), -1))
    h16 = L.hlow(h, 16)
    if e is None:
        Pn = L.clip(L.shr_c(L.add(v, h16), 16), -I32M, I32M)
        return Pn, mn, None, out, dict(K=K, S=S)
    vmax = L.maxax(L.absval(v))
    up = L.ge(vmax, (qmax << 16) + 1)
    P17 = L.shr_c(L.add(v, L.hlow(h, 17)), 17)
    P16 = L.shr_c(L.add(v, h16), 16)
    Pn = L.select(col(up, (g, n)), P17, P16)
    e1 = L.select(up, L.mulc(e, 2), e)
    pmax = L.maxax(L.absval(Pn))
    down = L.band(L.bnot(up), L.ge(pmax, 1), L.bnot(L.ge(pmax, qmax // 4 + 1)), L.ge(e1, 2))
    Pn = L.select(col(down, (g, n)), L.mulc(Pn, 2), Pn)
    e2 = L.select(down, L.udiv_c(e1, 2)[0], e1)
    return L.clip(Pn, -qmax, qmax), mn, e2, out, dict(K=K, S=S, up=up, down=down)
