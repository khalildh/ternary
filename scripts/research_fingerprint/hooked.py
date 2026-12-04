"""Hooked prefill of the integer hybrid (inthybrid.py from the HF repo): pooled per-layer activations per text.

Neuron spaces, per layer l:
  code  : the FFN code projections x|y (2F = 160), each half l2-normalized (the model's own normalization)
  pair  : the triadic FFN's hidden units x_i * y_j (F^2 = 6400), mean over tokens of the outer product
  resid : the residual stream after the layer (768), RMS-normalized per token
"""
import os, sys, time
import numpy as np

from paths import MODEL  # noqa: E402
sys.path.insert(0, str(MODEL))
import inthybrid as IH  # noqa: E402
from inthybrid import I64, I32MAX, QKV_MAX, P_MAX, EPS_CODE, inorm, levels, iexp, rshr, clamp, quant, isqrt  # noqa

_model = None
_tok = None


def model():
    global _model
    if _model is None:
        _model = IH.Model(MODEL)
    return _model


def tokenizer():
    global _tok
    if _tok is None:
        from tokenizers import Tokenizer
        _tok = Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))
    return _tok


def encode(text, tmax=256):
    return ([0] + tokenizer().encode(text).ids)[:tmax]


class Hooked(IH.Decoder):
    def step(self, tok, cap):
        m, c, t = self.m, self.cfg, self.pos
        D, Hh, DH, F = c.D, c.H, c.DH, c.F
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
            # float64 is exact here: |q| < 2^20, |n| <= 4, DH = 96 terms -> < 2^29
            KT = self.KT[l, :t + 1].transpose(1, 2, 3, 0).astype(np.float64)        # (R, H, DH, j)
            d = np.matmul(qh.astype(np.float64)[:, :, None, :], KT)[:, :, 0, :].astype(I64) \
                * self.KS[l, :t + 1].astype(I64).transpose(1, 2, 0)
            S = rshr(d * m.isq, 23)
            e = iexp(S - S.max(axis=-1, keepdims=True))
            Ss = e.sum(axis=-1, keepdims=True)
            p = ((e << 15) + (Ss >> 1)) // Ss
            pw = p * self.VS[l, :t + 1].astype(I64).transpose(1, 2, 0)
            VT = self.VT[l, :t + 1].transpose(1, 2, 0, 3).astype(np.float64)        # (R, H, j, DH)
            O = np.matmul(pw.astype(np.float64)[:, :, None, :], VT)[:, :, 0, :].astype(I64)   # exact: < 2^53
            O = clamp(rshr(O, 11).reshape(self.R, D), I32MAX)
            o8, ao = quant(O)
            xm = m.lin(o8, ao, L["o"], L["o_e"], 16, I32MAX, res=x)
            # hook: the FFN code projections (the same integers ffn() computes)
            gq, gaa = inorm(xm, L["gm"])
            pr = m.lin(gq, gaa, L["xy"], L["xy_e"], 16, P_MAX).astype(np.float64)
            cx = pr[:, :F] / (np.linalg.norm(pr[:, :F], axis=1, keepdims=True) + 1e-9)
            cy = pr[:, F:] / (np.linalg.norm(pr[:, F:], axis=1, keepdims=True) + 1e-9)
            x = ffn_fast(m, L, xm)
            xf = x.astype(np.float64)
            xr = xf / (np.sqrt((xf * xf).mean(1, keepdims=True)) + 1e-9)
            cap(l, cx, cy, xr)
        self.pos += 1
        return m.logits(x)


def ffn_fast(m, L, xm):
    """inthybrid.Model.ffn with the int64 einsum done in float64 (exact: |inner| < 2^24, |cx| <= 127, F terms)."""
    c = m.cfg
    F = c.F
    hq, ha = inorm(xm, L["gm"])
    p = m.lin(hq, ha, L["xy"], L["xy_e"], 16, P_MAX)
    c8 = np.zeros(p.shape, I64)
    ac = np.zeros((p.shape[0], 2), I64)
    for h in range(2):
        P = p[:, h * F:(h + 1) * F]
        mm = np.abs(P).max(axis=-1)
        Rq = np.where(mm > 0, (I64(127) << 32) // np.maximum(mm, 1), 0)
        c8[:, h * F:(h + 1) * F] = np.sign(P) * ((np.abs(P) * Rq[:, None] + (I64(1) << 31)) >> 32)
        ac[:, h] = (mm << 32) // (127 * isqrt((P * P).sum(axis=-1) + EPS_CODE))
    cx, cy = c8[:, :F], c8[:, F:]
    axy = rshr(ac[:, 0] * ac[:, 1], 24)
    if "C64T" not in L:      # (F^2, D) float64: products of int16 codes x int8 cube summed over F^2 stay < 2^53
        L["C64T"] = np.ascontiguousarray(L["C"].reshape(c.D, F * F).T, dtype=np.float64)
    xy = (cx[:, :, None] * cy[:, None, :]).reshape(-1, F * F).astype(np.float64)
    acc = (xy @ L["C64T"]).astype(I64)
    mult = rshr(rshr(axy * m.sqd, 14)[:, None] * L["C_e"][None, :], 34)
    y = clamp(rshr(acc * mult, 22), I32MAX)
    return clamp(np.asarray(xm, I64) + y, I32MAX)


def pooled(texts, rows=32, tmax=256, skip_bos=True, verbose=True):
    """For each text: dict code (NL, 2F), pair (NL, F*F), resid (NL, D): means over the text's tokens; plus ids."""
    m = model()
    c = m.cfg
    out = [None] * len(texts)
    ids = [encode(s, tmax) for s in texts]
    order = sorted(range(len(texts)), key=lambda i: len(ids[i]))
    t0 = time.time()
    done = 0
    for b in range(0, len(order), rows):
        idx = order[b:b + rows]
        R = len(idx)
        Tm = max(len(ids[i]) for i in idx)
        lens = np.array([len(ids[i]) for i in idx])
        acc_code = np.zeros((R, c.NL, 2 * c.F))
        acc_pair = np.zeros((R, c.NL, c.F, c.F))
        acc_res = np.zeros((R, c.NL, c.D))
        mx_code = np.full((R, c.NL, 2 * c.F), -np.inf); mn_code = np.full((R, c.NL, 2 * c.F), np.inf)
        mx_res = np.full((R, c.NL, c.D), -np.inf); mn_res = np.full((R, c.NL, c.D), np.inf)
        last_code = np.zeros((R, c.NL, 2 * c.F)); last_res = np.zeros((R, c.NL, c.D))
        dec = Hooked(m, R, tmax=Tm)
        for t in range(Tm):
            w = ((t < lens) & (t >= (1 if skip_bos else 0))).astype(np.float64)

            def cap(l, cx, cy, xr):
                acc_code[:, l, :c.F] += w[:, None] * cx
                acc_code[:, l, c.F:] += w[:, None] * cy
                acc_pair[:, l] += w[:, None, None] * cx[:, :, None] * cy[:, None, :]
                acc_res[:, l] += w[:, None] * xr
                on = w[:, None] > 0
                cc = np.concatenate([cx, cy], 1)
                mx_code[:, l] = np.where(on, np.maximum(mx_code[:, l], cc), mx_code[:, l])
                mn_code[:, l] = np.where(on, np.minimum(mn_code[:, l], cc), mn_code[:, l])
                mx_res[:, l] = np.where(on, np.maximum(mx_res[:, l], xr), mx_res[:, l])
                mn_res[:, l] = np.where(on, np.minimum(mn_res[:, l], xr), mn_res[:, l])
                lt = (t == lens - 1)[:, None]
                last_code[:, l] = np.where(lt, cc, last_code[:, l])
                last_res[:, l] = np.where(lt, xr, last_res[:, l])
            tok = [ids[i][t] if t < len(ids[i]) else 0 for i in idx]
            dec.step(tok, cap)
        n = np.maximum(lens - (1 if skip_bos else 0), 1)[:, None, None]
        for r, i in enumerate(idx):
            out[i] = dict(code=(acc_code[r] / n[r]).astype(np.float32),
                          pair=(acc_pair[r].reshape(c.NL, -1) / n[r]).astype(np.float32),
                          resid=(acc_res[r] / n[r]).astype(np.float32), ntok=int(lens[r]),
                          code_max=mx_code[r].astype(np.float32), code_min=mn_code[r].astype(np.float32),
                          resid_max=mx_res[r].astype(np.float32), resid_min=mn_res[r].astype(np.float32),
                          code_last=last_code[r].astype(np.float32), resid_last=last_res[r].astype(np.float32))
        done += R
        if verbose:
            el = time.time() - t0
            print(f"  {done}/{len(texts)} texts, {el:.0f} s", file=sys.stderr, flush=True)
    return out
