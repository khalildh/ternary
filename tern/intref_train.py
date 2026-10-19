"""Batched integer forward pass for training, with an activation tape, and the integer loss.

The exact numpy reference (the spec) for stage 1 of integer training; prose and the tape
layout: docs/integer_training.md. It reuses the formats and operations of tern/intref.py
(the decode-path spec) unchanged, so row t of a sequence gets exactly the integers that
`intref.Decoder.step` computes for position t (tests/test_int_train_forward.py).
examples/int_tensor.tern (tensor ops, interpreted and compiled) reproduces it
bit for bit (phase0/check_train_forward_int.py).

    forward(M, tokens[B, T], targets=None) -> Tape
        tape.layers[i][name]  per-layer tensors (LAYER_TAPE), leading dims (B, T)
        tape.final[name]      final residual, head-norm input, logits (and loss if targets)

Shapes use N = B * T token rows; tensors are int64 numpy arrays holding values of the
documented width (int8 / int16 / int32 / Q formats as in docs/integer_spec.md).
"""

import math
from dataclasses import dataclass, field

import numpy as np

from . import intref as R
from .intref import EPS2, F_A, F_H, F_P, F_X, I64, MUL_SHIFT, NORM_BITS, RSQ_FRAC

# ------------------------------------------------------------------ loss formats

F_PL = 24      # softmax probabilities of the loss and dlogits = p - onehot: int32 Q24
F_LN = 30      # internal precision of the integer log
F_LOSS = 16    # per-token loss (nats): Q16
LN2_30 = round(math.log(2) * 2**F_LN)  # 744261118
LN_DEGREE = 6


def _ln_coeffs(degree=LN_DEGREE):
    """Q30 coefficients (highest first) of a polynomial for ln(1 + u), u in [0, 1): least
    squares on Chebyshev nodes; built offline, pinned in LN_COEFFS and examples/int_tensor.tern iln."""
    n = 128
    t = np.cos((2 * np.arange(n) + 1) * np.pi / (2 * n))
    u = (t + 1) / 2
    return [int(round(v * 2**F_LN)) for v in np.polyfit(u, np.log1p(u), degree)]


LN_COEFFS = [-18698223, 88789040, -204391413, 339031100, -534050424, 1073578290, 1581]  # == _ln_coeffs(6)

TRAIN_FORMATS = dict(F_PL=F_PL, F_LN=F_LN, F_LOSS=F_LOSS, LN2_30=LN2_30)

# ------------------------------------------------------------------ the tape layout

# name -> (shape in terms of B, T, D, F, H, dtype width, Q format, stored?) ; docs/integer_training.md
NORM_FIELDS = ("q", "a", "rms")
LAYER_TAPE = [
    # name           shape        storage  format         store (False: recompute from stored tensors)
    ("x",            "N,D",       "int32", "Q16",         True),   # residual entering the layer
    ("h_attn.q",     "N,D",       "int8",  "int8",        False),  # inorm(x, attn_norm): BitLinear input of q, k, v
    ("h_attn.a",     "N",         "int32", "Q24",         True),
    ("h_attn.rms",   "N",         "int64", "Q23",         True),
    ("q",            "N,D",       "int16", "Q11",         True),   # after RoPE
    ("k",            "N,D",       "int16", "Q11",         True),   # after RoPE
    ("v",            "N,D",       "int16", "Q11",         True),
    ("att.mx",       "N,H",       "int32", "Q16",         True),   # row max of the causal scores
    ("att.sum",      "N,H",       "int64", "Q30",         True),   # sum of iexp(s - mx) over the row
    ("att",          "N,D",       "int32", "Q16",         True),   # attention output (input of attn_subln)
    ("h_o.q",        "N,D",       "int8",  "int8",        False),  # inorm(att, attn_subln): input of o
    ("h_o.a",        "N",         "int32", "Q24",         True),
    ("h_o.rms",      "N",         "int64", "Q23",         True),
    ("x_mlp",        "N,D",       "int32", "Q16",         True),   # residual after attention
    ("h_mlp.q",      "N,D",       "int8",  "int8",        False),  # inorm(x_mlp, mlp_norm): input of gate, up
    ("h_mlp.a",      "N",         "int32", "Q24",         True),
    ("h_mlp.rms",    "N",         "int64", "Q23",         True),
    ("gate",         "N,F",       "int16", "Q11",         True),   # SiLU input
    ("up",           "N,F",       "int16", "Q11",         True),
    ("g",            "N,F",       "int32", "Q16",         False),  # imul(isilu(gate), up, 6): input of mlp_subln
    ("h_down.q",     "N,F",       "int8",  "int8",        False),  # inorm(g, mlp_subln): input of down
    ("h_down.a",     "N",         "int32", "Q24",         True),
    ("h_down.rms",   "N",         "int64", "Q23",         True),
]
FINAL_TAPE = [
    ("x",            "N,D",       "int32", "Q16",         True),   # final residual
    ("h_head.q",     "N,D",       "int8",  "int8",        True),   # inorm(x, norm): input of the tied head
    ("h_head.a",     "N",         "int32", "Q24",         True),
    ("h_head.rms",   "N",         "int64", "Q23",         True),
    ("logits",       "N,V",       "int32", "Q16",         False),  # consumed by the loss right away
]
LOSS_TAPE = [
    ("loss",         "N",         "int32", "Q16",         True),   # per-token cross-entropy (nats)
    ("lmx",          "N",         "int32", "Q16",         True),   # row max of the logits
    ("lsum",         "N",         "int64", "Q30",         True),   # sum of iexp(logit - lmx)
    ("dlogits",      "N,V",       "int32", "Q24",         False),  # p - onehot(target); input of the backward
]
LAYER_NAMES = [f[0] for f in LAYER_TAPE]
LAYER_STORED = [f[0] for f in LAYER_TAPE if f[4]]
FINAL_NAMES = [f[0] for f in FINAL_TAPE]
LOSS_NAMES = [f[0] for f in LOSS_TAPE]
WIDTH = {"int8": 1, "int16": 2, "int32": 4, "int64": 8}


def tape_bytes(D, F, H, V, T, store_only=True, probs=False):
    """Bytes per token: (per layer, final + loss). probs adds stored Q15 int16 attention
    probabilities (dense T x T per head, i.e. 2 H T bytes per token)."""
    dims = {"N": 1, "D": D, "F": F, "H": H, "V": V}

    def size(fields):
        tot = 0
        for _, shape, st, _, stored in fields:
            if store_only and not stored:
                continue
            tot += math.prod(dims[s] for s in shape.split(",")) * WIDTH[st]
        return tot

    return size(LAYER_TAPE) + (2 * H * T if probs else 0), size(FINAL_TAPE) + size(LOSS_TAPE)


@dataclass
class Tape:
    B: int
    T: int
    layers: list = field(default_factory=list)  # list of dicts name -> array (B, T, ...)
    final: dict = field(default_factory=dict)

    def flat(self, stored_only=False):
        """The tape tensors flattened, in LAYER_TAPE order per layer, then FINAL_TAPE and LOSS_TAPE
        (all of them). stored_only drops the layers' recomputable fields: what the tern demo
        keeps and saves (save_ragged)."""
        out = []
        for L in self.layers:
            out += [L[n].reshape(-1) for n in (LAYER_STORED if stored_only else LAYER_NAMES)]
        out += [self.final[n].reshape(-1) for n in FINAL_NAMES]
        out += [self.final[n].reshape(-1) for n in LOSS_NAMES if n in self.final]
        return out


# ------------------------------------------------------------------ batched operations


def inorm(x, g, n=None):
    """intref.inorm that also returns the RMS: (q, a, rms) with rms = r << s in Q23
    (real rms = rms / 2^23), and a = (m << 31) // (127 * rms) exactly as in intref.inorm.
    n: the mean square's divisor (default the row length; the integer hybrid's base width D0, docs/grow.md)."""
    x = np.asarray(x, dtype=I64)
    n = n or x.shape[-1]
    v = R.sat(R.rshr(x * np.asarray(g, dtype=I64), R.F_G), 32)
    m = np.abs(v).max(axis=-1)
    s = np.maximum(R.bitlen(np.abs(x).max(axis=-1)) - NORM_BITS, 0)
    zx = R.rshr(x, s[..., None])
    ms = (zx * zx).sum(axis=-1) // n + (EPS2 >> (2 * s))
    r = R.isqrt(ms << (2 * RSQ_FRAC))
    rms = r << s
    a = np.where(m > 0, (m << (F_A + RSQ_FRAC)) // (127 * rms), 0)
    Rq = np.where(m > 0, (I64(127) << 32) // np.maximum(m, 1), 0)
    q = np.sign(v) * ((np.abs(v) * Rq[..., None] + (I64(1) << 31)) >> 32)
    return q, a, rms


def attend(Q, K, V, n_heads, exact=False):
    """Causal attention over (B, T, D) Q11 q (after RoPE), k (after RoPE), v.
    Returns out (B, T, D) Q16 and the row statistics mx (B, T, H) Q16, sum (B, T, H) Q30.
    Row t equals intref.iattend(Q[t], K[:t+1], V[:t+1]) bit for bit."""
    B, T, D = Q.shape
    hd = D // n_heads
    qh, kh, vh = (np.asarray(a, I64).reshape(B, T, n_heads, hd).transpose(0, 2, 1, 3) for a in (Q, K, V))
    s = R.iscores(qh, kh, hd, exact)  # (B, H, T, T)
    mask = np.tril(np.ones((T, T), dtype=bool))
    s = np.where(mask, s, np.iinfo(I64).min // 4)
    mx = s.max(axis=-1, keepdims=True)
    e = np.where(mask, R.iexp(s - mx), 0)
    S = e.sum(axis=-1, keepdims=True)
    p = ((e << F_P) + (S >> 1)) // S
    o = R._mm(p, vh, exact)
    out = R.sat(R.rshr(o, F_P + F_H - F_X), 32).transpose(0, 2, 1, 3).reshape(B, T, D)
    return out, mx[..., 0].transpose(0, 2, 1), S[..., 0].transpose(0, 2, 1)


def attn_probs(Q, K, mx, S, n_heads, exact=False):
    """Recompute the Q15 attention probabilities (B, H, T, T) (0 above the diagonal) from the
    tape: q, k after RoPE and the row statistics. Identical to the forward's p."""
    B, T, D = Q.shape
    hd = D // n_heads
    qh, kh = (np.asarray(a, I64).reshape(B, T, n_heads, hd).transpose(0, 2, 1, 3) for a in (Q, K))
    s = R.iscores(qh, kh, hd, exact)
    mask = np.tril(np.ones((T, T), dtype=bool))
    mx = np.asarray(mx, I64).transpose(0, 2, 1)[..., None]
    S = np.asarray(S, I64).transpose(0, 2, 1)[..., None]
    e = np.where(mask, R.iexp(np.where(mask, s - mx, 0)), 0)
    return ((e << F_P) + (S >> 1)) // S


def iln(S):
    """ln(S / 2^30) in Q16 for integers 0 < S < 2^62 (sums of Q30 exps; iexp(0) is 2^30 - 59441,
    so a row sum can be just below 2^30): S = f 2^(k-30) with k = bitlen(S) - 1 and the mantissa
    f in [2^30, 2^31) (S >> (k - 30), floor, or S << (30 - k), exact), ln = (k - 30) ln2 +
    poly(f / 2^30 - 1), Q30 inside."""
    S = np.asarray(S, dtype=I64)
    if np.any(S <= 0):
        raise ValueError("iln: argument must be positive")
    k = R.bitlen(S) - 1
    f = np.where(k >= F_LN, S >> np.maximum(k - F_LN, 0), S << np.maximum(F_LN - k, 0))
    u = f - (I64(1) << F_LN)
    y = np.full(S.shape, LN_COEFFS[0], dtype=I64)
    for c in LN_COEFFS[1:]:
        y = R.rshr(y * u, F_LN) + c
    return R.rshr((k - F_LN) * LN2_30 + y, F_LN - F_LOSS)


def loss(logits, targets):
    """Integer cross-entropy of Q16 logits (..., V) against targets (...):
    loss (...) Q16 = ln S - (l_target - lmx), lmx (...) Q16, lsum (...) Q30 = sum iexp(l - lmx),
    dlogits (..., V) Q24 = p - onehot(target) with p = ((iexp(l - lmx) << 24) + S/2) // S."""
    lg = np.asarray(logits, dtype=I64)
    t = np.asarray(targets, dtype=I64)
    lmx = lg.max(axis=-1, keepdims=True)
    e = R.iexp(lg - lmx)
    S = e.sum(axis=-1, keepdims=True)  # in [iexp(0), 2^30 V]
    p = ((e << F_PL) + (S >> 1)) // S
    tgt = np.take_along_axis(lg, t[..., None], axis=-1)[..., 0]
    lv = iln(S[..., 0]) - (tgt - lmx[..., 0])
    onehot = np.arange(lg.shape[-1]) == t[..., None]
    return lv, lmx[..., 0], S[..., 0], p - (onehot.astype(I64) << F_PL)


def loss_mean(lv):
    """Mean loss over the tokens, Q16 (floor; per-token losses are >= 0 up to rounding)."""
    lv = np.asarray(lv, dtype=I64)
    return int(lv.sum()) // lv.size


# ------------------------------------------------------------------ the forward pass


def forward(M, tokens, targets=None, exact=False):
    """Batched forward of tokens (B, T) (or (T,)) through IntModel M. Returns the Tape;
    tape.final["logits"] (B, T, V) Q16. With targets (same shape) the tape also holds the loss
    fields (LOSS_TAPE)."""
    tokens = np.asarray(tokens, dtype=I64)
    if tokens.ndim == 1:
        tokens = tokens[None]
    B, T = tokens.shape
    pos = np.arange(T)
    H = M.n_heads
    tape = Tape(B, T)
    x = R.iembed(M.E8, M.Escale, tokens)
    for i in range(M.n_layers):
        Lw = lambda k: M[f"layers.{i}.{k}"]  # noqa: E731
        t = {"x": x}
        q8, a, rms = inorm(x, Lw("attn_norm"))
        t["h_attn.q"], t["h_attn.a"], t["h_attn.rms"] = q8, a, rms
        t["q"] = R.irope(M.linear(i, "q", q8, a, exact), pos, H, M["rope"])
        t["k"] = R.irope(M.linear(i, "k", q8, a, exact), pos, H, M["rope"])
        t["v"] = M.linear(i, "v", q8, a, exact)
        t["att"], t["att.mx"], t["att.sum"] = attend(t["q"], t["k"], t["v"], H, exact)
        q8, a, rms = inorm(t["att"], Lw("attn_subln"))
        t["h_o.q"], t["h_o.a"], t["h_o.rms"] = q8, a, rms
        x = R.iadd(x, M.linear(i, "o", q8, a, exact))
        t["x_mlp"] = x
        q8, a, rms = inorm(x, Lw("mlp_norm"))
        t["h_mlp.q"], t["h_mlp.a"], t["h_mlp.rms"] = q8, a, rms
        t["gate"] = M.linear(i, "gate", q8, a, exact)
        t["up"] = M.linear(i, "up", q8, a, exact)
        t["g"] = R.imul(R.isilu(t["gate"], M["silu"]), t["up"], MUL_SHIFT)
        q8, a, rms = inorm(t["g"], Lw("mlp_subln"))
        t["h_down.q"], t["h_down.a"], t["h_down.rms"] = q8, a, rms
        x = R.iadd(x, M.linear(i, "down", q8, a, exact))
        tape.layers.append(t)
    f = tape.final
    f["x"] = x
    f["h_head.q"], f["h_head.a"], f["h_head.rms"] = inorm(x, M["norm"])
    f["logits"] = R.ihead(M.E8, M.Escale, f["h_head.q"], f["h_head.a"], exact)
    if targets is not None:
        tg = np.asarray(targets, dtype=I64).reshape(B, T)
        f["loss"], f["lmx"], f["lsum"], f["dlogits"] = loss(f["logits"], tg)
    return tape


def recompute(M, i, t):
    """The recomputable fields of layer i's tape dict from its stored ones (LAYER_TAPE store=False)."""
    out = {}
    out["h_attn.q"] = inorm(t["x"], M[f"layers.{i}.attn_norm"])[0]
    out["h_o.q"] = inorm(t["att"], M[f"layers.{i}.attn_subln"])[0]
    out["h_mlp.q"] = inorm(t["x_mlp"], M[f"layers.{i}.mlp_norm"])[0]
    out["g"] = R.imul(R.isilu(t["gate"], M["silu"]), t["up"], MUL_SHIFT)
    out["h_down.q"] = inorm(out["g"], M[f"layers.{i}.mlp_subln"])[0]
    return out

