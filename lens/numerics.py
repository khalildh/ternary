"""Integer-numerics diagnostics for the chat inspector (docs/chat.md, Inspector: Numerics).

The integer-only models clip and round at fixed places; this module re-runs the numpy reference forward of a context
(the integer transformer: tern/intref.py forward_seq, as lens/inspector.py trace_int; the integer hybrid:
tern/intref_hybrid.py Trainer.forward's layer loop, as trace_hybrid) with every saturation and quantization
instrumented, computing its own outputs from the instrumented values (tests/test_numerics.py: the logits are the
reference's, bit for bit). Reported per layer and position:

- sites: every saturation (intref.sat, intref_hybrid.clampc): the number of entries clipped and the headroom in bits,
  log2(limit / max |value before the clip|) (negative: clipped by that many bits). limit_bits is log2 of the limit
  (sat to b bits: b - 1; the hybrid's QKV_MAX: 20, P_MAX: 24, I32MAX: 31).
- quant: every absmax quantization (the int8 input of each BitLinear / linear and the head (intref.inorm), the
  hybrid's quant of the attention output and its codes (CQ levels)): rel_err = |v - q m / Q| / |v| over the vector
  v that is rounded (the gain-scaled norm input: the norm's 1/rms is one factor per vector, so this is the relative
  error of the normed input; v is after the gain's saturation, which is a site of its own), crest = max |v| / rms(v)
  (a large crest: one huge entry leaves the rest few levels), zero_frac = the share of the nonzero entries of v that
  round to 0.
- kv (the hybrid): its keys (after RoPE) and values against their ternary / level quantization: rel_err, the share
  of zeros, the per-head scales (real values) and the levels' histogram per layer.
- softmax: the Q15 attention probabilities that are 0 on the causal past (underflow: those keys are not attended to
  at all), per layer and query position (summed over heads; zero_frac of the H (t + 1) entries).
"""

import math

import numpy as np

from tern import intref as R

I64 = np.int64
ROUND = 5


def _r(a):
    """A list of floats rounded for JSON (no NaN / inf)."""
    a = np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return [round(float(v), ROUND) for v in a.reshape(-1)] if a.ndim <= 1 else [_r(r) for r in a]


class Probe:
    """Collects the sites, quantizations, K / V and softmax statistics of one forward pass."""

    def __init__(self, T):
        self.T, self.sites, self.quant, self.kv, self.softmax = T, [], [], [], []

    def rows(self, v):
        """v as (T, n): positions first (heads-first attention tensors are transposed by the caller)."""
        v = np.asarray(v, dtype=I64)
        return v.reshape(self.T, -1)

    def sat(self, pre, lo, hi, name, layer, kind, limit_bits):
        """Clip pre to [lo, hi] (the reference's saturation) and record the site."""
        pre = np.asarray(pre, dtype=I64)
        r = self.rows(pre)
        clipped = ((r < lo) | (r > hi)).sum(-1)
        mx = np.abs(r).max(-1).astype(np.float64)
        head = limit_bits - np.log2(np.maximum(mx, 1.0))
        self.sites.append({"name": name, "layer": layer, "kind": kind, "limit_bits": limit_bits,
                           "size": int(r.shape[1]), "clipped": clipped.astype(int).tolist(),
                           "headroom_bits": _r(head)})
        return np.clip(pre, lo, hi)

    def sat_bits(self, pre, bits, name, layer, kind):
        """intref.sat(pre, bits)."""
        return self.sat(pre, -(1 << (bits - 1)), (1 << (bits - 1)) - 1, name, layer, kind, bits - 1)

    def clampc(self, pre, lim, name, layer, kind):
        """intref_hybrid.clampc(pre, lim) (lim = 2^k - 1: limit_bits k)."""
        return self.sat(pre, -lim, lim, name, layer, kind, (lim + 1).bit_length() - 1)

    def q(self, v, q, levels, name, layer, kind="int8"):
        """Record the absmax quantization of the rows v (T, n) to q on -levels..levels (scale max |v| / levels)."""
        v = self.rows(v).astype(np.float64)
        q = self.rows(q).astype(np.float64)
        m = np.abs(v).max(-1, keepdims=True)
        err = np.sqrt(((v - q * m / levels) ** 2).sum(-1))
        nv = np.sqrt((v * v).sum(-1))
        rms = nv / math.sqrt(v.shape[1])
        self.quant.append({"name": name, "layer": layer, "kind": kind, "levels": int(levels),
                           "rel_err": _r(np.where(nv > 0, err / np.maximum(nv, 1e-300), 0)),
                           "crest": _r(np.where(rms > 0, m[:, 0] / np.maximum(rms, 1e-300), 0)),
                           "zero_frac": _r(((q == 0) & (v != 0)).sum(-1) / v.shape[1])})


def _stats_json(P, ids):
    sites, quant = P.sites, P.quant
    total = int(sum(sum(s["clipped"]) for s in sites))
    worst = min(sites, key=lambda s: min(s["headroom_bits"]))
    wq = max(quant, key=lambda q: max(q["rel_err"]))
    clipped_sites = [{"name": s["name"], "layer": s["layer"], "clipped": int(sum(s["clipped"]))}
                     for s in sites if sum(s["clipped"])]
    sm = [x for s in P.softmax for x in s["zero_frac"]]
    summary = {"total_clipped": total, "clipped_sites": clipped_sites,
               "worst_headroom_bits": min(worst["headroom_bits"]),
               "worst_headroom_site": {"name": worst["name"], "layer": worst["layer"]},
               "worst_quant_site": {"name": wq["name"], "layer": wq["layer"], "rel_err": max(wq["rel_err"])},
               "softmax_zero_frac": round(float(np.mean(sm)), ROUND) if sm else 0.0}
    return {"T": len(ids), "sites": sites, "quant": quant, "softmax": P.softmax, "kv": P.kv or None,
            "summary": summary}


# ------------------------------------------------------------------ the integer transformer

def forward_int(M, ids):
    """tern/intref.py forward_seq, instrumented: (logits (T, V) Q16, Probe)."""
    tokens = np.asarray(ids)
    T = len(tokens)
    pos = np.arange(T)
    H, D = M.n_heads, M.D
    hd = D // H
    P = Probe(T)

    def norm(x, g, name, layer):
        """intref.inorm with its gain saturation and its quantization recorded."""
        x = np.asarray(x, I64)
        v = P.sat_bits(R.rshr(x * np.asarray(g, I64), R.F_G), 32, name + ".gain", layer, "norm")
        q, a = R.inorm(x, g)
        P.q(v, q, 127, name, layer)
        return q, a

    def linear(i, k, q, a):
        """intref.bitlinear (M.linear) with its output saturation recorded."""
        p = f"layers.{i}.{k}"
        acc = R._mm(q, np.asarray(M[p + ".codes"]).T)
        c = np.asarray(M[p + ".scale"], I64) * a
        if np.any(c < 0) or np.any(c >= R.C_MAX) or np.any(np.abs(acc) >= R.ACC_MAX):
            raise ValueError("irescale: out of range")
        pre = R.rshr(acc * c[..., None], int(M[p + ".shift"]))
        return P.sat_bits(pre, int(M[p + ".bits"]), k, i, "linear")

    def rope(x, name, layer):
        """intref.irope with its saturation recorded."""
        v = np.asarray(x, I64).reshape(T, H, hd)
        half = hd // 2
        t = np.asarray(M["rope"], I64).reshape(-1, half, 2)[pos]
        c, s = t[..., None, :, 0], t[..., None, :, 1]
        x1, x2 = v[..., :half], v[..., half:2 * half]
        o = np.concatenate([R.rshr(x1 * c - x2 * s, R.F_ROPE), R.rshr(x1 * s + x2 * c, R.F_ROPE)], axis=-1)
        return P.sat_bits(o.reshape(T, D), 16, name, layer, "rope")

    E = M.E8[tokens].astype(I64) * M.Escale[tokens][..., None]
    x = P.sat_bits(R.rshr(E, R.F_E - R.F_X), 32, "embed", None, "embed")
    mask = np.tril(np.ones((T, T), dtype=bool))
    for i in range(M.n_layers):
        L = lambda k: M[f"layers.{i}.{k}"]  # noqa: B023
        q8, a = norm(x, L("attn_norm"), "attn_norm", i)
        Q = rope(linear(i, "q", q8, a), "q.rope", i)
        K = rope(linear(i, "k", q8, a), "k.rope", i)
        V = linear(i, "v", q8, a)
        qh, kh, vh = (z.reshape(T, H, hd).transpose(1, 0, 2) for z in (Q, K, V))
        p = R.isoftmax(R.iscores(qh, kh, hd), mask)                              # (H, T, T) Q15
        z = ((p == 0) & mask).sum(axis=(0, 2))
        P.softmax.append({"layer": i, "zero": z.astype(int).tolist(),
                          "zero_frac": _r(z / (H * (np.arange(T) + 1)))})
        o = R.rshr(R._mm(p, vh), R.F_P + R.F_H - R.F_X).transpose(1, 0, 2).reshape(T, D)
        att = P.sat_bits(o, 32, "attn.out", i, "attention")
        x = P.sat_bits(x + linear(i, "o", *norm(att, L("attn_subln"), "attn_subln", i)), 32, "resid.attn", i,
                       "residual")
        q8, a = norm(x, L("mlp_norm"), "mlp_norm", i)
        gate, up = linear(i, "gate", q8, a), linear(i, "up", q8, a)
        g = P.sat_bits(R.rshr(R.isilu(gate, M["silu"]) * up, R.MUL_SHIFT), 32, "silu*up", i, "mul")
        x = P.sat_bits(x + linear(i, "down", *norm(g, L("mlp_subln"), "mlp_subln", i)), 32, "resid.mlp", i,
                       "residual")
    q, a = norm(x, M["norm"], "norm", None)
    dot = R._mm(q, M.E8.T)
    c = R.rshr(M.Escale.astype(I64) * np.asarray(a, I64)[..., None], R.F_A)
    logits = P.sat_bits(R.rshr(dot * c, R.F_E - R.F_L), 32, "logits", None, "head")
    return logits, P


# ------------------------------------------------------------------ the integer hybrid

def forward_hybrid(cfg, par, ids):
    """tern/intref_hybrid.py Trainer.forward's layer loop on one window, instrumented: (logits (T, V) Q16, Probe)."""
    from tern import intref_hybrid as IH
    from tern import intref_train as RT
    T = len(ids)
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0, NG=getattr(cfg, "NG", 0))
    tr = IH.Trainer(c, par, **IH.ckpt_kw(cfg, c.T))
    D, F, H, DH = c.D, c.F, c.H, c.DH
    tok = np.asarray(ids, I64)
    P = Probe(T)

    def norm(x, g, name, layer):
        v = P.sat_bits(R.rshr(np.asarray(x, I64) * np.asarray(g, I64), R.F_G), 32, name + ".gain", layer, "norm")
        q, a, _ = RT.inorm(x, g, c.D0)
        P.q(v, q, 127, name, layer)
        return q, a

    def lin(q8, a, n, s2, lim, name, layer, res=None, res_name=None):
        acc = IH.mm(q8, np.asarray(tr.W8(n)).T)
        mult = R.rshr(np.asarray(a, I64)[:, None] * np.asarray(tr.e(n), I64)[None, :], 24)
        pre = R.rshr(acc * mult, s2)
        if isinstance(name, tuple):                    # the qkv projection: one site per part
            y = np.concatenate([P.clampc(pre[:, j * D:(j + 1) * D], lim, nm, layer, "linear")
                                for j, nm in enumerate(name)], axis=1)
        else:
            y = P.clampc(pre, lim, name, layer, "linear")
        if res is not None:
            y = P.clampc(np.asarray(res, I64) + y, IH.I32MAX, res_name, layer, "residual")
        return y

    def rope(x, name, layer, table):
        v = x.reshape(T, H, DH)
        hd = DH // 2
        tb = table[np.arange(T) % T]
        cc, s = tb[:, None, :, 0], tb[:, None, :, 1]
        x1, x2 = v[..., :hd], v[..., hd:]
        o = np.concatenate([R.rshr(x1 * cc - x2 * s, 14), R.rshr(x1 * s + x2 * cc, 14)], axis=-1)
        return P.clampc(o.reshape(T, D), IH.QKV_MAX, name, layer, "rope")

    def kvq(z, L=c.KVQ):
        """kv_quant(z) (L levels; the queries': q_quant at qlevels L) and its statistics: rel_err, zero share,
        per-head scales (real), the levels' histogram."""
        zh = z.reshape(T, H, DH)
        zq = IH.q_quant(z, c, L)
        qh = zq.reshape(T, H, DH)
        if L == 1:
            s = (2 * np.abs(zh).sum(-1) + DH) // (2 * DH)                      # (T, H)
        else:
            M_ = np.abs(zh).max(-1)
            s = (2 * M_ + L) // (2 * L)
        n = np.where(s[..., None] > 0, qh // np.maximum(s[..., None], 1), 0)  # exact: qh = n s
        zf, qf = z.astype(np.float64), zq.astype(np.float64)
        nz = np.sqrt((zf * zf).sum(-1))
        hist = np.bincount((n + L).reshape(-1), minlength=2 * L + 1)
        return zq, {"rel_err": _r(np.where(nz > 0, np.sqrt(((qf - zf) ** 2).sum(-1)) / np.maximum(nz, 1e-300), 0)),
                    "zero_frac": _r((zq == 0).mean(-1)), "scale": _r(s / 4096.0), "hist": hist.astype(int).tolist()}

    E8, eE = tr.W8("E"), tr.e("E")
    ql = getattr(cfg, "qlevels", 0)
    x = P.clampc(R.rshr(E8[tok] * eE[tok][:, None], 16), IH.I32MAX, "embed", None, "embed")
    mask = np.tril(np.ones((T, T), dtype=bool))
    for l in range(c.NL):
        hq, ha = norm(x, tr.g(f"{l}.ga"), "ga", l)
        qkv = lin(hq, ha, f"{l}.qkv", 20, IH.QKV_MAX, ("q", "k", "v"), l)
        q = rope(qkv[:, :D], "q.rope", l, tr.tableq)
        if ql:                                    # quantized queries (Trainer.forward: q_quant after RoPE)
            q, qs = kvq(q, ql)
        k, ks = kvq(rope(qkv[:, D:2 * D], "k.rope", l, tr.table))
        v, vs = kvq(qkv[:, 2 * D:])
        P.kv.append({"layer": l, "k": ks, "v": vs, **({"q": qs} if ql else {})})
        lc = IH.ckpt_lcfg(cfg, c, l)                                           # (local heads: their windows)
        p = IH.probs(q, k, lc)[0]                                              # (H, T, T) Q15
        ml = mask if lc is c else np.broadcast_to(IH.attn_mask(lc), p.shape)    # the attended keys
        z = ((p == 0) & ml).sum(axis=(0, 2))
        P.softmax.append({"layer": l, "zero": z.astype(int).tolist(),
                          "zero_frac": _r(z / np.broadcast_to(ml, p.shape).sum(axis=(0, 2)))})
        O = P.clampc(IH.unheads(R.rshr(IH.mm(p[None], IH.heads(v, c)), 11), c), IH.I32MAX, "attn.out", l,
                     "attention")
        o8, ao = IH.quant(O)
        P.q(O, o8, 127, "attn.quant", l)
        xm = lin(o8, ao, f"{l}.o", 16, IH.I32MAX, "o", l, res=x, res_name="resid.attn")
        mq, ma = norm(xm, tr.g(f"{l}.gm"), "gm", l)
        pp = lin(mq, ma, f"{l}.xy", 16, IH.P_MAX, "xy", l)
        c8, ac, _ = IH.codes(pp, c)
        P.q(pp[:, :F], c8[:, :F], c.CQ, "codes.x", l, "codes")
        P.q(pp[:, F:], c8[:, F:], c.CQ, "codes.y", l, "codes")
        xy, axy = IH.pair(c8, ac, c)
        acc = IH.mm(xy, np.asarray(tr.W8(f"{l}.C")).T)
        a2 = R.rshr(axy * IH.sqd(c.D0), 14)
        mult = R.rshr(a2[:, None] * np.asarray(tr.e(f"{l}.C"), I64)[None, :], 34)
        y = P.clampc(R.rshr(acc * mult, 22), IH.I32MAX, "C", l, "linear")
        x = P.clampc(xm + y, IH.I32MAX, "resid.ffn", l, "residual")
    fq, fa = norm(x, tr.g("gf"), "gf", None)
    logits = lin(fq, fa, "E", 16, IH.I32MAX, "logits", None)
    P.sites[-1]["kind"] = "head"
    if getattr(cfg, "NG", 0):                 # the two-level head's group scores (tern/intref_head2.py group_logits)
        lin(fq, fa, "grp", 16, IH.I32MAX, "group_logits", None)
        P.sites[-1]["kind"] = "head"
    P.kv = {"kind": "ternary" if c.KVQ == 1 else "levels", "levels": int(c.KVQ), "layers": P.kv,
            "qlevels": int(ql)}
    return logits, P


# ------------------------------------------------------------------ the API

def numerics(backend, ids):
    """The numerics of the context ids (the model's own context: the end kept, as inspector.trace) as JSON."""
    from . import inspector as I
    k = I.kind_of(backend)
    ids = [int(t) for t in ids][-int(backend.info["max_len"]):]
    if not ids:
        raise ValueError("no tokens to inspect")
    if k == "int":
        M = backend.M if hasattr(backend, "M") else R.IntModel(dict(np.load(backend.model_path)))
        _, P = forward_int(M, ids)
    elif k == "hybrid":
        cfg, par = (backend.cfg, backend.par) if hasattr(backend, "par") else I._hybrid_params(backend.model_path)
        _, P = forward_hybrid(cfg, par, ids)
    else:
        raise ValueError(f"numerics need a numpy reference of the model: {backend.info.get('model')} has none")
    out = _stats_json(P, ids)
    out["kind"] = k
    return out


def of_trace(trace, backend):
    """numerics(backend, trace.ids), computed once per trace (kept on it)."""
    if getattr(trace, "numerics", None) is None:
        trace.numerics = numerics(backend, trace.ids)
    return trace.numerics
