"""The integer hybrid's exact forward (tern/intref_hybrid.py, B = 1) at any context length, with plain RoPE or YaRN
past the training length (1024), attention one head at a time (memory / H), log-probs only at the rows asked for.

At T <= 1024 with plain RoPE it is bilinear/core.py's Model.forward bit for bit (tests/test_trimem.py). Past 1024 the
Cfg's T <= 1024 assert (a bound of the training backward) is bypassed: the forward's integer sums stay in range at
any T (the attention's probabilities are Q15 and sum to 2^15 per row, so the value sums do not grow with T).

YaRN (Peng et al. 2023): rotary frequencies interpolated by parts (wavelengths longer than the training length
divided by s = T / 1024, short ones kept, a linear ramp between 1 and 32 rotations per training window) and the
logits' temperature as q's table scaled by (0.1 ln s + 1)^2 (q . k scales as the product of both tables' scales).
"""

import math

import numpy as np

from tern import intref as R
from tern import intref_hybrid as IH
from tern import intref_train as RT

I64 = np.int64
L0 = 1024


def tables(T, DH, mode="plain"):
    """(table for q, table for k): (T, DH / 2, 2) Q14 cos / sin. mode plain (at any T) or yarn (= plain at T <= L0)."""
    hd = DH // 2
    th = np.array([math.exp(-float(2 * j) / DH * math.log(10000.0)) for j in range(hd)])
    s = T / L0
    qscale = 1.0
    if mode == "yarn" and s > 1:
        r = L0 / (2 * math.pi / th)
        g = np.clip((r - 1) / (32 - 1), 0, 1)
        th = (1 - g) * th / s + g * th
        qscale = (0.1 * math.log(s) + 1) ** 2
    elif mode not in ("plain", "yarn"):
        raise ValueError(mode)

    def build(scale):
        a = np.arange(T, dtype=np.float64)[:, None] * th[None, :]
        t = np.zeros((T, hd, 2), I64)
        # rounding per element in float64 as IH.rope_table (math.cos == np.cos to the last bit is not guaranteed:
        # use math's, as tern does)
        for p in range(T):
            for j in range(hd):
                t[p, j, 0] = round(math.cos(a[p, j]) * 16384.0 * scale)
                t[p, j, 1] = round(math.sin(a[p, j]) * 16384.0 * scale)
        return t

    tk = build(1.0)
    return (build(qscale) if qscale != 1.0 else tk), tk


def attend(q, k, v, c):
    """IH.attend one head at a time (the same integer ops)."""
    qh, kh, vh = IH.heads(q, c), IH.heads(k, c), IH.heads(v, c)
    T = c.T
    mask = np.tril(np.ones((T, T), dtype=bool))
    out = np.zeros(qh.shape, I64)
    for h in range(c.H):
        S = IH.rshr(IH.mm(qh[0, h], kh[0, h].T) * IH.isq(c.DH), 23)
        S = np.where(mask, S, np.iinfo(I64).min // 4)
        e = np.where(mask, R.iexp(np.where(mask, S - S.max(-1, keepdims=True), 0)), 0)
        del S
        Ss = e.sum(-1, keepdims=True)
        pr = ((e << 15) + (Ss >> 1)) // Ss
        del e
        out[0, h] = IH.mm(pr, vh[0, h])
    return IH.clampc(IH.unheads(IH.rshr(out, 11), c), IH.I32MAX)


def load(ckpt):
    """bilinear.core.Model of a checkpoint, slimmed for inference: int8 weight copies (the products cast them per
    call), and no masters."""
    from bilinear.core import Model
    m = Model.load(ckpt)
    m.W8 = {n: np.asarray(w, np.int8) for n, w in m.W8.items()}
    m.par = {}
    return m


class LongForward:
    """forward(ids, rows) -> Q16 logits (len(rows), V) int64 of a bilinear.core.Model at any length."""

    def __init__(self, m, mode="plain"):
        self.m, self.mode = m, mode
        self._tab = {}

    def table(self, T):
        if T not in self._tab:
            self._tab = {T: tables(T, self.m.cfg.D // self.m.cfg.H, self.mode)}     # keep one length
        return self._tab[T]

    def forward(self, ids, rows=None, img=None):
        """img: (F8 (T, DI), FA (T)) projector inputs (a model with cfg DI > 0), as Trainer.forward."""
        m, c0 = self.m, self.m.cfg
        ids = np.asarray(ids, I64)
        T = len(ids)
        c = IH.Cfg(c0.V, c0.D, c0.NL, c0.H, c0.F, c0.KVQ, 1, min(T, L0), c0.CQ, DI=c0.DI, D0=c0.D0)
        c.T = c.N = T
        D = c.D
        tq, tk = self.table(T)
        x = IH.embed(m.W8["E"], m.e["E"], ids)
        if img is not None:
            x = IH.lin(np.asarray(img[0], I64), np.asarray(img[1], I64), m.W8["proj"], m.e["proj"], 16, IH.I32MAX,
                       res=x)
        for l in range(c.NL):
            hq, ha, _ = RT.inorm(x, m.g[f"{l}.ga"], c.D0)
            qkv = IH.lin(hq, ha, m.W8[f"{l}.qkv"], m.e[f"{l}.qkv"], 20, IH.QKV_MAX)
            q = IH.rope(qkv[:, :D], c, tq)
            k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tk), c)
            v = IH.kv_quant(qkv[:, 2 * D:], c)
            del qkv
            o8, ao = IH.quant(attend(q, k, v, c))
            del q, k, v
            xm = IH.lin(o8, ao, m.W8[f"{l}.o"], m.e[f"{l}.o"], 16, IH.I32MAX, res=x)
            mq, ma, _ = RT.inorm(xm, m.g[f"{l}.gm"], c.D0)
            p = IH.lin(mq, ma, m.W8[f"{l}.xy"], m.e[f"{l}.xy"], 16, IH.P_MAX)
            c8, ac, _ = IH.codes(p, c)
            xy, axy = IH.pair(c8, ac, c)
            x = IH.cube(xy, axy, m.W8[f"{l}.C"], m.e[f"{l}.C"], xm, c)
        rows = np.arange(T) if rows is None else np.atleast_1d(np.asarray(rows, I64))
        fq, fa, _ = RT.inorm(x[rows], m.g["gf"], c.D0)
        return IH.lin(fq, fa, m.W8["E"], m.e["E"], 16, IH.I32MAX)


def log_softmax(logits_q16):
    lg = np.asarray(logits_q16, np.float64) / 65536.0
    mx = lg.max(-1, keepdims=True)
    return lg - mx - np.log(np.exp(lg - mx).sum(-1, keepdims=True))
