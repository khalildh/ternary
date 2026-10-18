"""Integer-only backward pass of the non-BitLinear ops, and the BitLinear error quantizers.

The exact reference (the spec) for stage 2 of float-free training; docs/integer_backward.md is
the prose version. examples/int_tensor.tern (tensor ops, interpreted and compiled) reproduces
it bit for bit (tests/test_int_backward.py).

Every op takes forward values in the formats of docs/integer_spec.md (tern/intref.py) and an
upstream gradient in the gradient format

    F_D = 24: gradient = int / 2^24, stored int32 (saturating symmetrically to +-(2^31 - 1), counted in `SAT`)

and returns gradients in the same format. Parameter gradients that accumulate over tokens (the
embedding, norm gains) are int64 in Q24 and are not saturated. The only rounding is `rshr`
(round half up) and `rdivs` (signed division rounding half away from zero); integer division
only divides non-negative numbers. Products are bounded below 2^63 (bounds in the docs).

Loss scaling: `ice_bwd(..., shift)` returns the gradient of sum_t CE_t / 2^shift. With shift = 0
(recommended) per-token gradients keep full resolution and the 1/N of a mean loss is a global
factor that the scale-invariant trit update ignores (the optimizer of the non-ternary
parameters folds it in as a shift).
"""

import math

import numpy as np

from . import intref as R
from .intref import I64, rshr, sat, bitlen, isqrt

F_D = 24       # gradients (activations): int32 Q24
F_DSILU = 14   # SiLU'(x) table: int16 Q14 over the Q11 int16 index
S_MAX = 258    # largest per-token scale for ternary errors: 258 * 127 <= 32767 (outer_acc's int16 path)
GRAD_FORMATS = dict(F_D=F_D, F_DSILU=F_DSILU, S_MAX=S_MAX)

SAT = {"n": 0}  # saturation counter: elements clipped by satc since the last sat_count()


def satc(v, bits=32):
    """Symmetric saturation to +-(2^(bits-1) - 1), counting clipped elements in SAT. Symmetric so that a
    saturated gradient is a valid input of the error quantizers (|e| < 2^31: iqerr8, iqerr8w, iqerr3)."""
    v = np.asarray(v, dtype=I64)
    hi = (1 << (bits - 1)) - 1
    lo = -hi
    SAT["n"] += int(np.count_nonzero((v < lo) | (v > hi)))
    return np.clip(v, lo, hi)


def sat_count():
    """Saturations since the last call (and reset)."""
    n, SAT["n"] = SAT["n"], 0
    return n


def rdivs(a, b):
    """round(a / b) for b > 0, ties away from zero: sign(a) * ((|a| + b // 2) // b)."""
    a = np.asarray(a, dtype=I64)
    b = np.asarray(b, dtype=I64)
    return np.sign(a) * ((np.abs(a) + (b >> 1)) // b)


def _mm(a, b):
    """Exact int64 matrix product (callers bound every partial sum below 2^63)."""
    return np.matmul(np.asarray(a, dtype=I64), np.asarray(b, dtype=I64))


# ------------------------------------------------------------------ PRNG (docs/integer_update.md)

M32 = 0xFFFFFFFF


def lowbias32(x):
    x = np.asarray(x, dtype=np.uint64) & np.uint64(M32)
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x7FEB352D)) & np.uint64(M32)
    x ^= x >> np.uint64(15)
    x = (x * np.uint64(0x846CA68B)) & np.uint64(M32)
    x ^= x >> np.uint64(16)
    return x


def prng_key(seed, ctr):
    """key = lowbias32(seed_lo ^ lowbias32(ctr_lo)) ^ seed_hi, as the trit update's step key."""
    seed &= (1 << 64) - 1
    return int(lowbias32((seed & M32) ^ int(lowbias32(ctr & M32)))) ^ (seed >> 32)


def rnd32(idx, key):
    """Uniform 32-bit integers (int64 >= 0) for flat element indices: lowbias32((i + key) mod 2^32)."""
    return lowbias32((np.asarray(idx, dtype=np.uint64) + np.uint64(key)) & np.uint64(M32)).astype(I64)


# ------------------------------------------------------------------ loss and tied head


def ice_bwd(logits, targets, shift=0):
    """Softmax cross-entropy backward. logits (..., V) Q16, targets (...) -> dlogits (..., V) Q24 int32
    = (softmax - onehot) / 2^shift, shift in 0..16 (shift = log2 N gives the mean loss). With the
    forward's integer exp (Q30): S = sum e, p = ((e << 24) + (S << shift) / 2) // (S << shift), one
    rounding; p[target] -= 2^(24 - shift). With shift = 0 this is bit for bit the `dlogits` of the
    training tape (tern/intref_train.py `loss`, docs/integer_training.md)."""
    L = np.asarray(logits, dtype=I64)
    e = R.iexp(L - L.max(axis=-1, keepdims=True))  # Q30, <= 2^30
    S = e.sum(axis=-1, keepdims=True) << shift  # < 2^43 * 2^16
    p = ((e << F_D) + (S >> 1)) // S
    t = np.asarray(targets, dtype=I64)
    p -= (np.arange(L.shape[-1]) == t[..., None]).astype(I64) << (F_D - shift)
    return satc(p)


def ihead_bwd(E8, Escale, q, a, dlogits):
    """Tied head backward. Forward logits = E h with h = q * a / 2^24, E = E8 * e / 2^32.
    Returns dh (T, D) Q24 int32 (gradient wrt h) and dE (V, D) Q24 int64 (wrt E).
      u  = rshr(dlogit * e_r, 16)       Q40 per (t, r)          |u| < 2^41
      dh = sat32(rshr(u @ E8, 16))      sum over V of int x int8: < 2^61 for V <= 2^13
      w  = rshr(dlogit * a_t, 16)       Q32 per (t, r)          (a < 2^24)
      dE = rshr(w^T @ q, 8)             sum over T: < T * 2^46"""
    dl = np.asarray(dlogits, dtype=I64)
    a = np.asarray(a, dtype=I64)
    if np.any(a < 0) or np.any(a >= 1 << 24) or np.any(np.abs(dl) >= 1 << 31):
        raise ValueError("ihead_bwd: unit a must be in [0, 2^24) and dlogits int32")
    u = rshr(dl * np.asarray(Escale, dtype=I64)[None, :], 16)
    dh = satc(rshr(_mm(u, E8), 16))
    w = rshr(dl * np.asarray(a, dtype=I64)[:, None], 16)
    dE = rshr(_mm(w.T, q), 8)
    return dh, dE


def iembed_bwd(dE, tokens, dx):
    """Embedding lookup backward: dE[tokens[t]] += dx[t] (Q24 int64, returns a new array)."""
    dE = np.array(dE, dtype=I64)
    np.add.at(dE, np.asarray(tokens), np.asarray(dx, dtype=I64))
    return dE


# ------------------------------------------------------------------ RMSNorm with gain


def inorm_bwd(x, g, dy, n=None):
    """RMSNorm backward. x (T, n) Q16 int32 (the forward input), g (n,) Q16, dy (T, n) Q24 = gradient
    wrt y = x / rms * g (the BitLinear / head input: absmax quantization is a straight-through
    estimator). Returns dx (T, n) Q24 int32 and dg (n,) Q24 int64:
        dx = (g dy - xhat * mean(xhat * g dy)) / rms,   xhat = x / rms,   dg = sum_t dy * xhat
    rms is recomputed exactly as inorm (s, ms, r = isqrt(ms << 14) = rms * 2^7 in units 2^(s - 16));
    1/rms is the reciprocal R = 2^62 // r, applied with a normalizing shift."""
    x = np.atleast_2d(np.asarray(x, dtype=I64))
    dy = np.atleast_2d(np.asarray(dy, dtype=I64))
    g = np.asarray(g, dtype=I64)
    n = n or x.shape[-1]      # the divisor of the mean square and of mu (the integer hybrid's base width D0)
    s = np.maximum(bitlen(np.abs(x).max(axis=-1)) - R.NORM_BITS, 0)  # (T,)
    z = rshr(x, s[:, None])  # |z| <= 2^24
    ms = (z * z).sum(axis=-1) // n + (R.EPS2 >> (2 * s))
    r = isqrt(ms << (2 * R.RSQ_FRAC))  # >= 181
    Rc = (I64(1) << 62) // r  # 2^62 / r < 2^55
    t = np.maximum(bitlen(Rc) - 39, 0)
    xh = rshr(z * (Rc >> t)[:, None], (39 - t)[:, None])  # xhat in Q16, |xh| <= 2^23
    gd = rshr(g[None, :] * dy, R.F_G)  # g dy, Q24 (int64)
    k = np.maximum(bitlen(np.abs(gd).max(axis=-1)) - 24, 0)
    c = (xh * rshr(gd, k[:, None])).sum(axis=-1)  # Q40 >> k, |c| < 2^61
    mu = np.where(k <= 16, rdivs(c, n << np.maximum(16 - k, 0)), rdivs(c, n) << np.maximum(k - 16, 0))  # Q24
    u = gd - rshr(xh * mu[:, None], 16)  # Q24
    t2 = np.maximum(bitlen(np.abs(u).max(axis=-1)) + bitlen(Rc) - 62, 0)
    dx = satc(rshr(u * (Rc >> t2)[:, None], (39 + s - t2)[:, None]))
    dg = rshr(dy * xh, 16).sum(axis=0)
    return dx, dg


# ------------------------------------------------------------------ SwiGLU


def dsilu_table():
    """SiLU'(i / 2^11) in Q14 for every int16 i (built offline, like the forward table)."""
    xs = np.arange(-32768, 32768) / 2**R.F_H
    sg = 1 / (1 + np.exp(-xs))
    return sat(np.round(sg * (1 + xs * (1 - sg)) * 2**F_DSILU), 16)


def isilu_bwd(x, dy, dtable):
    """dx = SiLU'(x) dy: table[sat16(x) + 32768] (Q14) * dy (Q24) -> Q24."""
    d = np.asarray(dtable, dtype=I64)[sat(x, 16) + 32768]
    return satc(rshr(d * np.asarray(dy, dtype=I64), F_DSILU))


def imul_bwd(a, b, dy, fa, fb):
    """Backward of y = a * b (a in Q_fa, b in Q_fb; any output format): da = dy b, db = dy a (Q24)."""
    a, b, dy = (np.asarray(v, dtype=I64) for v in (a, b, dy))
    return satc(rshr(dy * b, fb)), satc(rshr(dy * a, fa))


# ------------------------------------------------------------------ RoPE


def irope_bwd(dy, pos, n_heads, table):
    """Rotation by -theta with the forward's Q14 table: dx1 = dy1 c + dy2 s, dx2 = dy2 c - dy1 s."""
    dy = np.asarray(dy, dtype=I64)
    D = dy.shape[-1]
    hd = D // n_heads
    half = hd // 2
    v = dy.reshape(*dy.shape[:-1], n_heads, hd)
    tb = np.asarray(table, dtype=I64).reshape(-1, half, 2)[np.asarray(pos)]
    c, s = tb[..., None, :, 0], tb[..., None, :, 1]
    d1, d2 = v[..., :half], v[..., half:2 * half]
    o = np.concatenate([rshr(d1 * c + d2 * s, R.F_ROPE), rshr(d2 * c - d1 * s, R.F_ROPE)], axis=-1)
    return satc(o).reshape(dy.shape)


# ------------------------------------------------------------------ causal attention


def iattn_bwd(Q, K, V, dO, n_heads):
    """Backward of intref.iattend_seq. Q, K (after RoPE), V: (T, D) Q11, or (B, T, D); dO likewise, Q24.
    P is recomputed exactly as the forward (Q15). Returns dQ, dK, dV (T, D) Q24 int32:
        dV  = sat32(rshr(P^T dO, 15))
        dP  = sat32(rshr(dO V^T, 11))                         Q24
        rd  = rshr(sum_s P dP, 15)                            Q24 (row dot)
        dS  = rshr(P (dP - rd), 15)                           gradient wrt scores
        dS' = rshr(dS * isq, 15)                              wrt q.k (isq = 2^15 / sqrt(hd))
        dQ  = sat32(rshr(dS' K, 11)),  dK = sat32(rshr(dS'^T Q, 11))"""
    Q, K, V, dO = (np.asarray(a, dtype=I64) for a in (Q, K, V, dO))
    if Q.ndim > 2:  # a batch (..., T, D) of independent sequences
        outs = [iattn_bwd(*(a.reshape(-1, *Q.shape[-2:])[b] for a in (Q, K, V, dO)), n_heads)
                for b in range(int(np.prod(Q.shape[:-2])))]
        return tuple(np.stack([o[j] for o in outs]).reshape(Q.shape) for j in range(3))
    T, D = Q.shape
    hd = D // n_heads
    qh, kh, vh, dh = (a.reshape(T, n_heads, hd).transpose(1, 0, 2) for a in (Q, K, V, dO))
    mask = np.tril(np.ones((T, T), dtype=bool))
    P = R.isoftmax(R.iscores(qh, kh, hd, exact=True), mask)  # (H, T, T) Q15
    dV = satc(rshr(_mm(P.transpose(0, 2, 1), dh), R.F_P))
    dP = satc(np.where(mask, rshr(_mm(dh, vh.transpose(0, 2, 1)), R.F_H), 0))  # causal entries only
    rd = rshr((P * dP).sum(axis=-1, keepdims=True), R.F_P)
    dS = rshr(P * (dP - rd), R.F_P)
    isq = math.isqrt((1 << (2 * R.F_ISQ)) // hd)
    dS = rshr(dS * isq, R.F_ISQ)
    dQ = satc(rshr(_mm(dS, kh), R.F_H))
    dK = satc(rshr(_mm(dS.transpose(0, 2, 1), qh), R.F_H))
    back = lambda a: a.transpose(1, 0, 2).reshape(T, D)  # noqa: E731
    return back(dQ), back(dK), back(dV)


# ------------------------------------------------------------------ residual adds


def iaddc(a, b):
    """sat32(a + b), counting saturations (residual adds, forward Q16 or gradient Q24)."""
    return satc(np.asarray(a, dtype=I64) + np.asarray(b, dtype=I64))


# ------------------------------------------------------------------ BitLinear error quantizers


def iqerr8(e, seed, ctr):
    """Stochastic int8 errors for dx = W^T e. e (T, n) Q24 int32 -> q (T, n) in [-127, 127], m (T,)
    = max |e_t| (Q24), with E[q] = 127 e / m: q = sign(e) (floor(127|e| / m) + [r m < rem 2^32]),
    r = rnd32(t n + j) from (seed, ctr). Value: q * m / 127."""
    e = np.atleast_2d(np.asarray(e, dtype=I64))
    T, n = e.shape
    m = np.abs(e).max(axis=-1)
    mm = np.maximum(m, 1)[:, None]
    v = np.abs(e) * 127
    q0 = v // mm
    rem = v - q0 * mm
    r = rnd32(np.arange(T * n).reshape(T, n), prng_key(seed, ctr))
    q = np.sign(e) * (q0 + (r * mm < (rem << 32)))
    return q, m


def ierr_rescale(acc, m, wscale):
    """dx (T, n) Q24 from acc = W_trits^T q (int), q from iqerr8 with maxima m (T,), per-tensor weight
    scale wscale (Q24): c_t = round(wscale m_t / (127 * 2^8)) (Q40), dx = sat32(rshr(acc c_t, 16))."""
    acc = np.atleast_2d(np.asarray(acc, dtype=I64))
    c = (wscale * np.asarray(m, dtype=I64) + 127 * 128) // (127 * 256)
    return satc(rshr(acc * c[:, None], 16))


def iqerr3(e, a, seed, ctr):
    """Stochastic ternary errors for dW = sum_t e_t (x) h_t (h_t = q_t a_t, a_t the BitLinear input unit).
    e (T, n) Q24, a (T,) Q24 -> (tau (T, n) trits, s (T,) ints in [0, S_MAX], P) with
        tau = sign(e) [r m < |e| 2^32]          (m = max |e_t|: E[m tau] = e)
        p_t = rshr(m_t a_t, 16) (Q32),  P = max p_t,
        s_t = floor(S_MAX p_t / P) + [r16 P < rem 2^16]   (E[s_t] = S_MAX p_t / P)
    so that dW_real ~= outer_acc(tau, s, q) * P / (S_MAX * 2^32), unbiased. Element (t, j) uses
    random index t n + j, token scale t uses T n + t (r16 = top 16 bits)."""
    e = np.atleast_2d(np.asarray(e, dtype=I64))
    T, n = e.shape
    key = prng_key(seed, ctr)
    m = np.abs(e).max(axis=-1)
    r = rnd32(np.arange(T * n).reshape(T, n), key)
    tau = np.sign(e) * (r * np.maximum(m, 1)[:, None] < (np.abs(e) << 32))
    p = rshr(m * np.asarray(a, dtype=I64), 16)
    P = int(p.max()) if T else 0
    if P == 0:
        return tau, np.zeros(T, dtype=I64), 0
    num = S_MAX * p
    s0 = num // P
    rem = num - s0 * P
    r16 = rnd32(T * n + np.arange(T), key) >> 16
    return tau, s0 + (r16 * P < (rem << 16)), P


# ------------------------------------------------------------------ a whole model, from a minimal tape
#
# A minimal forward tape (not the training tape of tern/intref_train.py): per layer the integer
# values the backward ops consume. Attention probabilities are not stored (iattn_bwd recomputes
# them from Q, K); RoPE needs no saved values (its backward is linear).
#   x0     layer input (Q16)            n1  inorm(x0, attn_norm) = (q8, a)
#   Q, K   after RoPE (Q11), V (Q11)    att attention output (Q16), n2 = inorm(att, attn_subln)
#   x1     after the attention residual n3  inorm(x1, mlp_norm)
#   gate, up (Q11), sg = isilu(gate), gg = imul(sg, up, 6) (Q16), n4 = inorm(gg, mlp_subln)
# and at the top: x (final residual), nf = inorm(x, norm), logits.

LINEAR_IN = {"q": "n1", "k": "n1", "v": "n1", "o": "n2", "gate": "n3", "up": "n3", "down": "n4"}


def forward_tape(M, tokens):
    """intref.forward_seq, keeping the tape. Returns (logits, tape); logits equal forward_seq's."""
    tokens = np.asarray(tokens)
    T = len(tokens)
    pos = np.arange(T)
    x = R.iembed(M.E8, M.Escale, tokens)
    layers = []
    for i in range(M.n_layers):
        L = lambda k: M[f"layers.{i}.{k}"]  # noqa: E731
        t = {"x0": x, "n1": R.inorm(x, L("attn_norm"))}
        t["Q"] = R.irope(M.linear(i, "q", *t["n1"], exact=True), pos, M.n_heads, M["rope"])
        t["K"] = R.irope(M.linear(i, "k", *t["n1"], exact=True), pos, M.n_heads, M["rope"])
        t["V"] = M.linear(i, "v", *t["n1"], exact=True)
        t["att"] = R.iattend_seq(t["Q"], t["K"], t["V"], M.n_heads, exact=True)
        t["n2"] = R.inorm(t["att"], L("attn_subln"))
        x = t["x1"] = iaddc(x, M.linear(i, "o", *t["n2"], exact=True))
        t["n3"] = R.inorm(x, L("mlp_norm"))
        t["gate"], t["up"] = M.linear(i, "gate", *t["n3"], exact=True), M.linear(i, "up", *t["n3"], exact=True)
        t["sg"] = R.isilu(t["gate"], M["silu"])
        t["gg"] = R.imul(t["sg"], t["up"], R.MUL_SHIFT)
        t["n4"] = R.inorm(t["gg"], L("mlp_subln"))
        x = iaddc(x, M.linear(i, "down", *t["n4"], exact=True))
        layers.append(t)
    nf = R.inorm(x, M["norm"])
    logits = R.ihead(M.E8, M.Escale, *nf, exact=True)
    return logits, {"tokens": tokens, "layers": layers, "x": x, "nf": nf}


def bitlinear_bwd(codes, wscale, q8, a, dy, quant, seed=0, ctr=0):
    """BitLinear y = W h backward (h = q8 * a / 2^24, W = codes * wscale / 2^24), dy (T, out) Q24.
    Returns (G, gscale, dh): dW_real ~= G * gscale (float, for comparison only), dh (T, in) Q24.
    quant=True: the training path, errors ternarized for dW (iqerr3 -> outer_acc) and int8 for dx
    (iqerr8 -> matvec_t -> ierr_rescale), with PRNG counters 2 ctr and 2 ctr + 1.
    quant=False: a deterministic diagnostic with full-precision int32 errors."""
    W = np.asarray(codes, dtype=I64)
    if quant:
        tau, s, P = iqerr3(dy, a, seed, 2 * ctr)
        G = _mm((tau * s[:, None]).T, q8)  # = trainops.outer_acc(tau, s, q8)
        qe, m = iqerr8(dy, seed, 2 * ctr + 1)
        dh = ierr_rescale(_mm(qe, W), m, int(wscale))  # matvec_t(W, qe)
        return G, P / (S_MAX * 2.0**32), dh
    G = _mm(rshr(dy * np.asarray(a, dtype=I64)[:, None], 24).T, q8)
    dh = satc(rshr(rshr(_mm(dy, W), 8) * int(wscale), 16))
    return G, 2.0**-24, dh


def model_backward(M, tape, targets, quant=True, seed=1, shift=0):
    """Gradients of sum_t CE_t / 2^shift for every parameter, from the tape of forward_tape.
    Returns a dict: "embed" (V, D) Q24 int64, norm gains (Q24 int64) under their model keys,
    and for every BitLinear "layers.i.k" a pair (G, gscale) with dW_real ~= G * gscale."""
    tok = tape["tokens"]
    logits = R.ihead(M.E8, M.Escale, *tape["nf"], exact=True)
    dl = ice_bwd(logits, targets, shift)
    dh, dE = ihead_bwd(M.E8, M.Escale, *tape["nf"], dl)
    dx, out = inorm_bwd(tape["x"], M["norm"], dh)
    grads = {"norm": out}
    ctr = 0
    for i in reversed(range(M.n_layers)):
        t, p = tape["layers"][i], f"layers.{i}"

        def lin(k, dy):
            nonlocal ctr
            ctr += 1
            G, gs, dh_ = bitlinear_bwd(M[f"{p}.{k}.codes"], M[f"{p}.{k}.scale"], *t[LINEAR_IN[k]], dy, quant, seed, ctr)
            grads[f"{p}.{k}"] = (G, gs)
            return dh_

        dgg, grads[f"{p}.mlp_subln"] = inorm_bwd(t["gg"], M[f"{p}.mlp_subln"], lin("down", dx))
        dsg, dup = imul_bwd(t["sg"], t["up"], dgg, R.F_H, R.F_H)
        dgate = isilu_bwd(t["gate"], dsg, DSILU)
        dh3 = iaddc(lin("gate", dgate), lin("up", dup))
        dxb, grads[f"{p}.mlp_norm"] = inorm_bwd(t["x1"], M[f"{p}.mlp_norm"], dh3)
        dx = iaddc(dx, dxb)
        datt, grads[f"{p}.attn_subln"] = inorm_bwd(t["att"], M[f"{p}.attn_subln"], lin("o", dx))
        dQ, dK, dV = iattn_bwd(t["Q"], t["K"], t["V"], datt, M.n_heads)
        pos = np.arange(len(tok))
        dQ, dK = (irope_bwd(d, pos, M.n_heads, M["rope"]) for d in (dQ, dK))
        dh1 = iaddc(iaddc(lin("q", dQ), lin("k", dK)), lin("v", dV))
        dxb, grads[f"{p}.attn_norm"] = inorm_bwd(t["x0"], M[f"{p}.attn_norm"], dh1)
        dx = iaddc(dx, dxb)
    grads["embed"] = iembed_bwd(dE, tok, dx)
    return grads


DSILU = dsilu_table()


def iqerr8w(e, a, seed, ctr):
    """Stochastic int8 errors for dW = sum_t e_t (x) h_t with ONE scale per call (the int8 x int8
    weight-gradient path, outer_acc8; docs/integer_trainer.md). e (T, n) Q24 int32, a (T,) the
    BitLinear input units (Q24, [0, 2^31)). The token weight is folded in first, u = e a (exact,
    |u| < 2^62), then shifted to 30 bits, u' = rshr(u, k) with k = max(0, bitlen(max |u|) - 30), and
    quantized against the global max m = max |u'|:
        q = sign(u') (floor(127 |u'| / m) + [r m < rem 2^32]),  r = rnd32(t n + j)    (E[q] = 127 u' / m)
    so dW_real ~= outer_acc8(q, q8) * m 2^k / (127 2^48), unbiased. Returns q (T, n) in [-127, 127]."""
    e = np.atleast_2d(np.asarray(e, dtype=I64))
    T, n = e.shape
    u = e * np.asarray(a, dtype=I64)[:, None]
    M = int(np.abs(u).max()) if u.size else 0
    k = max(0, int(bitlen(M)) - 30)
    u = rshr(u, k)
    m = max(int(np.abs(u).max()) if u.size else 0, 1)
    v = np.abs(u) * 127
    q0 = v // m
    rem = v - q0 * m
    r = rnd32(np.arange(T * n).reshape(T, n), prng_key(seed, ctr))
    return np.sign(u) * (q0 + (r * m < (rem << 32)))
