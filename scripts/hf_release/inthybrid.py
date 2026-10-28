"""inthybrid: the integer-only ternary-KV / triadic-FFN language model, in numpy.

A standalone reference of the model's inference: every value of the forward pass is an integer in a fixed-point
format (Qf = value * 2^f), so the logits are bit-exact, independent of the machine and of the summation order. The
only dependencies are numpy (and `tokenizers` for text, see generate.py).

Files read: config.json, model.safetensors (integer weights). model_float.safetensors holds the same weights as
real numbers for porting; `float_forward` below is that float model, which is close to but NOT bit-exact with the
integer model.

Notation: rshr(v, s) = (v + 2^(s-1)) >> s (floor shift, ties up). Per layer (N rows, D = d_model, F = ffn_code_dim,
H heads of DH = D / H):

    x0     = rshr(E8[tok] e[tok], 16)                                   residual stream, int32 Q16
    h      = inorm(x, g_attn)       int8 per row + unit a (Q24)         integer RMSNorm (isqrt), eps 1e-5
    q,k,v  = lin(h, Wqkv) -> Q12, clamped to +-(2^20 - 1)               lin(q8, a, W8, e) = rshr(acc rshr(a e, 24), s2),
                                                                        acc = q8 @ W8^T (int8 x int8, exact)
    q, k   = rope(q), rope(k)       Q14 cos / sin table, rotate halves, base 10000
    k^, v^ = levels(k), levels(v)   per head vector: M = max |z|, n = sign(z) round(4 |z| / M) in -4..4 (two
                                    balanced trits), s = round(M / 4), z^ = n s
    scores = rshr((q . k^) isq, 23) Q16, isq = isqrt(2^30 / DH); causal integer softmax (iexp, exact division) Q15
    O      = rshr(p @ v^, 11)       Q16; int8 per row + unit (max << 8) // 127
    xm     = x + lin(o8, Wo)
    hm     = inorm(xm, g_mlp)
    p      = lin(hm, Wxy) -> Q16, clamped to +-(2^24 - 1)               x | y code projections (F each)
    codes  = per half: c8 = absmax int8, n = isqrt(sum p^2 + 4295), unit ac = (max |p| << 32) // (127 n) (Q32):
             the l2-normalized code is c8 ac / 2^32
    xy16   = c8x (x) c8y  (int16, F^2), a_xy = rshr(ac_x ac_y, 24) (Q40)
    x'     = xm + rshr(acc rshr(rshr(a_xy sqrtD_Q14, 14) e_d, 34), 22),  acc = xy16 @ C8^T
    logits = lin(inorm(x, g_final), E)  Q16 (tied embedding)

The incremental decoder keeps, per layer, position and head, the K / V levels n (int8, -4..4) and one int32 scale s,
and computes exactly the same integers as the full-window forward. Weights: W8 int8 (|W8| <= 127) and a per-row
scale e (int64, Q32): the real weight is W8 e / 2^32. Gains: int32 Q16.

Exact products in floating point: every int8 x int8 product summed over D = 768 terms is below 2^24, so float32
BLAS computes it exactly in any order; the cube's product (F^2 = 6400 terms of int16 x int8) is factored as
sum_i cx_i (sum_j C[d, i, j] cy_j), whose inner sums are below 2^24 too (float32) and outer sum is taken in int64.
"""

import json
import math
import os

import numpy as np

I64 = np.int64
I32MAX = (1 << 31) - 1
QKV_MAX = (1 << 20) - 1
P_MAX = (1 << 24) - 1
EPS_CODE = 4295                 # 1e-6 in Q32 (the code l2norm's epsilon)
EPS2 = 42950                    # RMSNorm epsilon 1e-5 in Q32 (squared Q16)
F_A, F_G, NORM_BITS, RSQ_FRAC = 24, 16, 24, 7
LN2_S = 45426                   # ln 2 in Q16
EXP_COEFFS = [127494503, 515997870, 1070942615, 1073682383]   # exp(r), r in (-ln 2, 0]: Q30 cubic
M32 = 0xFFFFFFFF


# ------------------------------------------------------------------ integer primitives

def rshr(v, s):
    """(v + 2^(s-1)) >> s, v for s = 0; s may be an array."""
    v = np.asarray(v, dtype=I64)
    s = np.asarray(s, dtype=I64)
    half = np.where(s > 0, np.left_shift(I64(1), np.maximum(s - 1, 0)), 0)
    return np.right_shift(v + half, s)


def bitlen(a):
    a = np.asarray(a, dtype=I64).copy()
    n = np.zeros(a.shape, dtype=I64)
    for k in (32, 16, 8, 4, 2, 1):
        big = a >= (I64(1) << k)
        n += np.where(big, k, 0)
        a = np.where(big, a >> k, a)
    return n + (a > 0)


def isqrt(a):
    """floor(sqrt(a)) of int64s in [0, 2^62): integer Newton from above."""
    a = np.asarray(a, dtype=I64)
    x = np.left_shift(I64(1), (bitlen(a) + 1) // 2)
    x = np.where(a == 0, 0, x)
    while True:
        y = np.where(x > 0, (x + a // np.maximum(x, 1)) >> 1, 0)
        done = y >= x
        if done.all():
            return x
        x = np.where(done, x, y)


def iexp(d):
    """exp(d / 2^16) in Q30 for d <= 0."""
    d = np.asarray(d, dtype=I64)
    z = (-d) // LN2_S
    r = d + z * LN2_S
    y = np.full(d.shape, EXP_COEFFS[0], dtype=I64)
    for c in EXP_COEFFS[1:]:
        y = rshr(y * r, 16) + c
    return np.where(z > 40, 0, rshr(y, np.minimum(z, 40)))


def clamp(v, lim):
    return np.clip(np.asarray(v, dtype=I64), -lim, lim)


def inorm(x, g):
    """Integer RMSNorm of Q16 rows with a Q16 gain: (int8 q, unit a Q24) with real output = q a / 2^24."""
    x = np.asarray(x, dtype=I64)
    n = x.shape[-1]
    v = np.clip(rshr(x * np.asarray(g, dtype=I64), F_G), -(1 << 31), (1 << 31) - 1)
    m = np.abs(v).max(axis=-1)
    s = np.maximum(bitlen(np.abs(x).max(axis=-1)) - NORM_BITS, 0)
    zx = rshr(x, s[..., None])
    ms = (zx * zx).sum(axis=-1) // n + (EPS2 >> (2 * s))
    rms = isqrt(ms << (2 * RSQ_FRAC)) << s
    a = np.where(m > 0, (m << (F_A + RSQ_FRAC)) // (127 * rms), 0)
    Rq = np.where(m > 0, (I64(127) << 32) // np.maximum(m, 1), 0)
    q = np.sign(v) * ((np.abs(v) * Rq[..., None] + (I64(1) << 31)) >> 32)
    return q, a


def quant(v):
    """Absmax int8 of Q16 rows: q, unit (max << 8) // 127 (Q24)."""
    v = np.asarray(v, dtype=I64)
    m = np.abs(v).max(axis=-1)
    Rq = np.where(m > 0, (I64(127) << 32) // np.maximum(m, 1), 0)
    q = np.sign(v) * ((np.abs(v) * Rq[:, None] + (I64(1) << 31)) >> 32)
    return q, (m << 8) // 127


def levels(z, H, DH, L):
    """K / V quantization per head vector: integers -L..L (L = 4: two balanced trits) times one scale."""
    N = z.shape[0]
    v = z.reshape(N, H, DH)
    if L == 1:   # ternary (older checkpoints): keep 2 DH |z| > sum |z|, scale round(sum |z| / DH)
        S1 = np.abs(v).sum(axis=-1, keepdims=True)
        return (np.sign(v) * (2 * DH * np.abs(v) > S1) * ((2 * S1 + DH) // (2 * DH))).reshape(N, H * DH)
    M = np.abs(v).max(axis=-1, keepdims=True)
    n = (2 * L * np.abs(v) + M) // np.maximum(2 * M, 1)
    s = (2 * M + L) // (2 * L)
    return (np.sign(v) * n * s).reshape(N, H * DH)


# The RoPE table in integers only (no libm: the same on every machine), the repository's tern/intref_rope.py plain
# table: frequencies theta_j = exp(-(2 j / DH) ln 10000) in turns per position phi_j = theta_j / (2 pi) (Q60, series),
# the turn (p phi) mod 2^60 (exact), cos / sin from a 4096-sector Q40 table and a Taylor step, rounded to Q14.
_ONE = 1 << 60
_LN2, _LN10000 = 799144290325165979, 10618799479599967255          # round(ln 2 2^60), round(ln 10000 2^60)
_INV2PI, _TP35, _TP48 = 183493156455125077, 215888603272, 1768559438007110   # 2^60 / (2 pi), 2 pi 2^35, 2 pi 2^48


def _exp_neg(x):
    k = x // _LN2
    y = x - k * _LN2
    s = t = _ONE
    for n in range(1, 23):
        t = ((t * y) >> 60) // n
        s = s - t if n % 2 else s + t
    return s >> k


def _sectors():
    c4, s4 = [], []
    for m in range(1024):
        x = m * _TP48
        t, c, s = _ONE, _ONE, 0
        for n in range(1, 28):
            t = ((t * x) >> 60) // n
            if n % 4 == 1:
                s += t
            elif n % 4 == 2:
                c -= t
            elif n % 4 == 3:
                s -= t
            else:
                c += t
        c4.append((c + (1 << 19)) >> 20)
        s4.append((s + (1 << 19)) >> 20)
    c4, s4 = np.array(c4, I64), np.array(s4, I64)
    return np.concatenate([c4, -s4, -c4, s4]), np.concatenate([s4, c4, -s4, -c4])


def rope_table(T, DH):
    """(T, DH / 2, 2) Q14 cos / sin of p 10000^(-2j / DH), integers only (above)."""
    phi = np.array([(_exp_neg((2 * j * _LN10000) // DH) * _INV2PI) >> 60 for j in range(DH // 2)], I64)
    CT, ST = _sectors()
    p = np.arange(T, dtype=I64)[:, None]
    m30, m20 = (1 << 30) - 1, (1 << 20) - 1
    u = ((((p * (phi >> 30)) & m30) << 30) + p * (phi & m30)) & ((1 << 60) - 1)
    k, r = u >> 48, u & ((1 << 48) - 1)
    d = ((r >> 24) * _TP35 + (((r & ((1 << 24) - 1)) * _TP35) >> 24)) >> 31
    d2 = (d * d) >> 40
    d3, d4 = (d2 * d) >> 40, (d2 * d2) >> 40
    sn, cm = d - d3 // 6, (d2 >> 1) - d4 // 24
    sh, sl = sn >> 20, sn & m20
    C, S = CT[k], ST[k]
    cv = C - ((C * cm) >> 40) - ((S * sh + ((S * sl) >> 20)) >> 20)
    sv = S - ((S * cm) >> 40) + ((C * sh + ((C * sl) >> 20)) >> 20)
    return np.stack([(cv + (1 << 25)) >> 26, (sv + (1 << 25)) >> 26], axis=-1)


# ------------------------------------------------------------------ the integer PRNG and sampler

def lowbias32(x):
    x = np.asarray(x, dtype=np.uint64) & np.uint64(M32)
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x7FEB352D)) & np.uint64(M32)
    x ^= x >> np.uint64(15)
    x = (x * np.uint64(0x846CA68B)) & np.uint64(M32)
    x ^= x >> np.uint64(16)
    return x


def prng_key(seed, ctr):
    seed &= (1 << 64) - 1
    return int(lowbias32((seed & M32) ^ int(lowbias32(ctr & M32)))) ^ (seed >> 32)


def rand32(idx, key):
    return lowbias32((np.asarray(idx, dtype=np.uint64) + np.uint64(key)) & np.uint64(M32)).astype(I64)


def q16(s):
    """A decimal string ("0.8") as Q16 (round half up, 12 digits at most), integers only."""
    whole, _, frac = str(s).partition(".")
    frac = frac[:12]
    num, den = int(frac or 0), 10 ** len(frac)
    return int(whole or 0) * 65536 + (num * 65536 * 2 + den) // (den * 2)


def sample(logits, temp, top_k, seed, ctr, row=0):
    """The integer sampler: temp in Q16 (0 = greedy, the first maximum), top_k (0 = all). Over the k largest
    logits (ties in index order) w = rshr(iexp(((l - l_max) << 16) // temp), 10), S = sum w, u = (r S) >> 24 with
    r = rand32(row, prng_key(seed, ctr)) >> 8; the token is the first whose running sum of w exceeds u."""
    lg = np.asarray(logits, I64)
    if temp <= 0:
        return int(np.argmax(lg))
    V = len(lg)
    k = V if top_k <= 0 or top_k >= V else top_k
    idx = np.argsort(-lg, kind="stable")[:k]
    lv = lg[idx]
    w = rshr(iexp(((lv - lv[0]) << 16) // temp), 10)
    S = int(w.sum())
    r = int(rand32(np.array([row]), prng_key(seed, ctr))[0]) >> 8
    u = (r * S) >> 24
    return int(idx[int(np.argmax(np.cumsum(w) > u))])


# ------------------------------------------------------------------ files

_DT = {"I8": np.int8, "I16": np.int16, "I32": np.int32, "I64": np.int64, "F32": np.float32, "F16": np.float16,
       "U8": np.uint8}


def load_safetensors(path):
    """{name: array} of a .safetensors file (numpy only; little-endian host)."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n))
        base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for name, d in hdr.items():
        if name == "__metadata__":
            continue
        a, b = d["data_offsets"]
        out[name] = np.frombuffer(mm[base + a:base + b], dtype=_DT[d["dtype"]]).reshape(d["shape"])
    return out


class Config:
    def __init__(self, d):
        self.V, self.D, self.NL, self.H = d["vocab_size"], d["d_model"], d["n_layers"], d["n_heads"]
        self.F, self.KVQ, self.T = d["ffn_code_dim"], d["kv_levels"], d["context_length"]
        self.DH = self.D // self.H

    @staticmethod
    def load(path):
        with open(path) as f:
            return Config(json.load(f))


class Model:
    """The integer weights, as int64 scales / gains and float32 copies of the int8 matrices (exact products)."""

    def __init__(self, folder):
        self.cfg = c = Config.load(os.path.join(folder, "config.json"))
        w = load_safetensors(os.path.join(folder, "model.safetensors"))
        f32 = lambda n: np.ascontiguousarray(w[n + ".weight"], dtype=np.float32)  # noqa: E731
        sc = lambda n: np.asarray(w[n + ".scale"], I64)  # noqa: E731
        self.E8 = np.asarray(w["embed.weight"], I64)
        self.E = f32("embed")
        self.Ee = sc("embed")
        self.layers = []
        for l in range(c.NL):
            p = f"layers.{l}."
            self.layers.append(dict(
                ga=np.asarray(w[p + "attn_norm.gain"], I64), gm=np.asarray(w[p + "ffn_norm.gain"], I64),
                qkv=f32(p + "attn.qkv"), qkv_e=sc(p + "attn.qkv"), o=f32(p + "attn.o"), o_e=sc(p + "attn.o"),
                xy=f32(p + "ffn.xy"), xy_e=sc(p + "ffn.xy"),
                C=f32(p + "ffn.cube").reshape(c.D * c.F, c.F), C_e=sc(p + "ffn.cube")))
        self.gf = np.asarray(w["final_norm.gain"], I64)
        self.sqd = math.isqrt(c.D << 28)        # sqrt(D) in Q14
        self.isq = math.isqrt((1 << 30) // c.DH)

    @staticmethod
    def lin(q8, a, W, e, s2, lim, res=None):
        acc = (np.asarray(q8, np.float32) @ W.T).astype(I64)                  # exact: |acc| < 2^24
        y = clamp(rshr(acc * rshr(np.asarray(a, I64)[:, None] * e[None, :], 24), s2), lim)
        return y if res is None else clamp(np.asarray(res, I64) + y, I32MAX)

    def ffn(self, L, xm):
        c = self.cfg
        F = c.F
        hq, ha = inorm(xm, L["gm"])
        p = self.lin(hq, ha, L["xy"], L["xy_e"], 16, P_MAX)
        c8 = np.zeros(p.shape, I64)
        ac = np.zeros((p.shape[0], 2), I64)
        for h in range(2):
            P = p[:, h * F:(h + 1) * F]
            m = np.abs(P).max(axis=-1)
            Rq = np.where(m > 0, (I64(127) << 32) // np.maximum(m, 1), 0)
            c8[:, h * F:(h + 1) * F] = np.sign(P) * ((np.abs(P) * Rq[:, None] + (I64(1) << 31)) >> 32)
            ac[:, h] = (m << 32) // (127 * isqrt((P * P).sum(axis=-1) + EPS_CODE))
        cx, cy = c8[:, :F], c8[:, F:]
        axy = rshr(ac[:, 0] * ac[:, 1], 24)
        # acc[r, d] = sum_{i, j} cx[r, i] cy[r, j] C[d, i F + j]
        inner = (L["C"] @ cy.T.astype(np.float32)).astype(I64)               # (D F, R), exact: < 2^24
        acc = np.einsum("dir,ri->rd", inner.reshape(c.D, F, -1), cx)
        mult = rshr(rshr(axy * self.sqd, 14)[:, None] * L["C_e"][None, :], 34)
        y = clamp(rshr(acc * mult, 22), I32MAX)
        return clamp(np.asarray(xm, I64) + y, I32MAX)

    def logits(self, x):
        fq, fa = inorm(x, self.gf)
        return self.lin(fq, fa, self.E, self.Ee, 16, I32MAX)


class Decoder:
    """Incremental decoding of R rows (independent sequences at the same position) with the integer K / V cache:
    per layer, position and head the levels n (int8) and one int32 scale s (k^ = n s)."""

    def __init__(self, model, rows=1, tmax=None):
        self.m, self.cfg, self.R = model, model.cfg, rows
        c = self.cfg
        self.tmax = tmax or c.T
        self.table = rope_table(self.tmax, c.DH)
        shp = (c.NL, self.tmax, rows, c.H, c.DH)
        self.KT, self.VT = np.zeros(shp, np.int8), np.zeros(shp, np.int8)
        self.KS, self.VS = np.zeros(shp[:4], np.int32), np.zeros(shp[:4], np.int32)
        self.pos = 0

    def rope_at(self, x):
        c = self.cfg
        hd = c.DH // 2
        v = x.reshape(self.R, c.H, c.DH)
        cs, sn = self.table[self.pos, :, 0], self.table[self.pos, :, 1]
        x1, x2 = v[..., :hd], v[..., hd:]
        o = np.concatenate([rshr(x1 * cs - x2 * sn, 14), rshr(x1 * sn + x2 * cs, 14)], axis=-1)
        return clamp(o, QKV_MAX).reshape(self.R, c.D)

    def step(self, tok):
        """Feed tok (R ids) at the current position; returns the next-token logits (R, V), int Q16."""
        m, c, t = self.m, self.cfg, self.pos
        D, Hh, DH = c.D, c.H, c.DH
        if t >= self.tmax:
            raise ValueError(f"context full ({self.tmax} positions)")
        tok = np.asarray(tok, I64).reshape(self.R)
        x = clamp(rshr(m.E8[tok] * m.Ee[tok][:, None], 16), I32MAX)
        for l, L in enumerate(m.layers):
            hq, ha = inorm(x, L["ga"])
            qkv = m.lin(hq, ha, L["qkv"], L["qkv_e"], 20, QKV_MAX)
            q = self.rope_at(qkv[:, :D])
            k = levels(self.rope_at(qkv[:, D:2 * D]), Hh, DH, c.KVQ)
            v = levels(qkv[:, 2 * D:], Hh, DH, c.KVQ)
            for z, Tc, Sc in ((k, self.KT, self.KS), (v, self.VT, self.VS)):
                zh = z.reshape(self.R, Hh, DH)
                s = np.abs(zh).max(axis=-1) // c.KVQ
                Tc[l, t] = zh // np.maximum(s, 1)[..., None]
                Sc[l, t] = s
            qh = q.reshape(self.R, Hh, DH)
            d = np.einsum("rhd,jrhd->rhj", qh, self.KT[l, :t + 1].astype(I64)) \
                * self.KS[l, :t + 1].astype(I64).transpose(1, 2, 0)
            S = rshr(d * m.isq, 23)
            e = iexp(S - S.max(axis=-1, keepdims=True))
            Ss = e.sum(axis=-1, keepdims=True)
            p = ((e << 15) + (Ss >> 1)) // Ss
            pw = p * self.VS[l, :t + 1].astype(I64).transpose(1, 2, 0)
            O = np.einsum("rhj,jrhd->rhd", pw, self.VT[l, :t + 1].astype(I64))
            O = clamp(rshr(O, 11).reshape(self.R, D), I32MAX)
            o8, ao = quant(O)
            xm = m.lin(o8, ao, L["o"], L["o_e"], 16, I32MAX, res=x)
            x = m.ffn(L, xm)
        self.pos += 1
        return m.logits(x)


def window_logits(model, tok):
    """Logits (T, V) Q16 of a token sequence (one row, position by position; equal to the full-window forward)."""
    dec = Decoder(model, 1, tmax=max(len(tok), 1))
    return np.stack([dec.step([t])[0] for t in tok])


def generate(model, prompt, n, temp=0, top_k=0, seed=0, rows=1, stop=None, tmax=None, on_token=None):
    """Continue `prompt` (ids) by up to n tokens in each of `rows` rows (row r draws PRNG element r); a row ends at a
    token in `stop`. Returns the R lists of new ids (the stop token excluded)."""
    dec = Decoder(model, rows, tmax)
    stop = set(stop or ())
    if len(prompt) > dec.tmax:
        raise ValueError(f"the prompt ({len(prompt)} tokens) is longer than the context ({dec.tmax})")
    lg = None
    for t in prompt:
        lg = dec.step([t] * rows)
    out = [[] for _ in range(rows)]
    done = [False] * rows
    for i in range(n):
        nxt = [sample(lg[r], temp, top_k, seed, dec.pos, r) for r in range(rows)]
        for r in range(rows):
            if not done[r]:
                if nxt[r] in stop:
                    done[r] = True
                else:
                    out[r].append(nxt[r])
                    if on_token and r == 0:
                        on_token(nxt[r])
        if all(done) or i == n - 1 or dec.pos >= dec.tmax:
            break
        lg = dec.step(nxt)
    return out


def cross_entropy(logits_q16, targets):
    """Mean cross-entropy (nats) of Q16 logits, in float64 (for reporting only)."""
    lg = np.asarray(logits_q16, np.float64) / 65536.0
    lg = lg - lg.max(axis=-1, keepdims=True)
    lse = np.log(np.exp(lg).sum(axis=-1))
    return float((lse - lg[np.arange(len(targets)), targets]).mean())


# ------------------------------------------------------------------ the float model (approximate, for porting)

def float_forward(folder, tok):
    """Logits (T, V) float32 of the float model on model_float.safetensors: RMSNorm (eps 1e-5), attention with
    RoPE (halves, base 10000) and keys / values rounded to -L..L times max|z| / L per head vector, triadic FFN
    sqrt(D) (l2norm(x) (x) l2norm(y)) @ C^T, tied head. Close to the integer model, not bit-exact."""
    c = Config.load(os.path.join(folder, "config.json"))
    w = load_safetensors(os.path.join(folder, "model_float.safetensors"))
    D, H, DH, F, L = c.D, c.H, c.DH, c.F, c.KVQ
    T = len(tok)
    rms = lambda x, g: x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g  # noqa: E731
    l2 = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)  # noqa: E731
    inv = 10000.0 ** (-np.arange(0, DH, 2) / DH)
    ang = np.arange(T)[:, None] * inv[None, :]
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]

    def rope(z):
        z1, z2 = z[..., :DH // 2], z[..., DH // 2:]
        return np.concatenate([z1 * cos - z2 * sin, z1 * sin + z2 * cos], -1)

    def kvq(z):
        sc = np.abs(z).max(-1, keepdims=True) / L + 1e-12
        return np.clip(np.round(z / sc), -L, L) * sc

    x = w["embed.weight"][np.asarray(tok)].astype(np.float32)
    mask = np.tril(np.ones((T, T), bool))
    for l in range(c.NL):
        p = f"layers.{l}."
        h = rms(x, w[p + "attn_norm.gain"])
        qkv = h @ w[p + "attn.qkv.weight"].T
        q, k, v = (qkv[:, i * D:(i + 1) * D].reshape(T, H, DH) for i in range(3))
        q, k, v = rope(q), kvq(rope(k)), kvq(v)
        s = np.einsum("thd,uhd->htu", q, k) / math.sqrt(DH)
        s = np.where(mask, s, -np.inf)
        a = np.exp(s - s.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        o = np.einsum("htu,uhd->thd", a, v).reshape(T, D)
        x = x + o @ w[p + "attn.o.weight"].T
        h = rms(x, w[p + "ffn_norm.gain"])
        pr = h @ w[p + "ffn.xy.weight"].T
        cx, cy = l2(pr[:, :F]), l2(pr[:, F:])
        xy = (cx[:, :, None] * cy[:, None, :]).reshape(T, F * F)
        x = x + math.sqrt(D) * (xy @ w[p + "ffn.cube.weight"].T)
    return rms(x, w["final_norm.gain"]) @ w["embed.weight"].T
