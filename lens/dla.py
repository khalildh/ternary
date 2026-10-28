"""Direct logit attribution (docs/chat.md, Inspector): one position's logit of a target token, split into what each
part of the model wrote into the residual stream.

The residual stream at the last layer is a sum: x_L = embedding + sum over layers (attention output + FFN output),
exactly (the integer adds; the parts are the trace's differences x[l + 1] - mid[l], mid[l] - x[l]). The logits are
the tied head applied to the final norm of x_L: logit_v = E_v . (g * x_L / rms(x_L)), read through an int8
quantization. With the final norm's per-position scale frozen at its actual value (1 / rms and the int8 unit of this
position) and the int8 rounding taken as identity in real units, the logit is linear in x_L, so each part c gets
the share E_v . (g * c) * k (k: the frozen scale): these shares sum to the linearized logit (`total`). `actual` is the
model's logit and `error` = actual - total is the int8 quantization (and rounding) at the head, at most `bound`
(each int8 entry is off by at most a half step from the linear value). The same split of E_v - mean_u E_u gives the
logit difference target - mean logit (`diff`).

Attention per head: the attention output (H heads side by side) goes through a norm (the int transformer's sub-layer
norm; the hybrid has none) and an int8 quantization with one scale per position, then o_proj. With that per-position
scale frozen (here: the actual int8 values, whose rounding is per entry), o_proj's accumulator is a sum over the
heads' column blocks, sum_h W_o[:, h] q_h, so head h contributes W_o[:, h] q_h times the position's unit. The heads'
parts sum to the layer's attention part up to o_proj's output rounding (half a Q16 step per entry: `heads_error`).

A two-level head (the hybrid with cfg.NG groups, tern/intref_head2.py): log p(v) = s_v - log Z_group - log Z_v's group
with the linear score s_v = gl_g(v) + l_v (the group scorer's row G_g plus E_v, both read from the same final norm):
the split attributes s_v (`actual`, `value`: the score), its `diff` s_v - mean_u s_u; the normalizers are not
attributed (they are not linear in the residual). `logit` / `p` / `rank` of the tokens are log p(v) / p(v) of the
exact two-level distribution; `head` says which head was attributed.

Supported: the integer transformer (tern/intref.py: per head) and the integer hybrid (tern/intref_hybrid.py: its
attention per head through its o projection, its FFN, the triadic cube, as one block).
"""

import numpy as np

from tern import intref as R
from tern import intref_train as RT

from . import inspector as I

Q16 = 65536.0
TOP = 8


def _ints(a):
    """A trace's real values back to their Q16 integers (exact: they are integers / 2^16)."""
    return np.rint(np.asarray(a, np.float64) * Q16).astype(np.int64)


def _int_model(backend):
    return backend.M if hasattr(backend, "M") else R.IntModel(dict(np.load(backend.model_path)))


def _hybrid(backend):
    return (backend.cfg, backend.par) if hasattr(backend, "par") else I._hybrid_params(backend.model_path)


def _heads_int(M, trace, l, t):
    """The integer transformer's layer l at position t: each head's share of o_proj's output, (H, D) real."""
    H, D = M.n_heads, M.D
    hd = D // H
    L = lambda k: M[f"layers.{l}.{k}"]                                      # noqa: E731
    x = _ints(trace.x[l][:t + 1])
    q8, a = R.inorm(x, L("attn_norm"))
    pos = np.arange(t + 1)
    Q = R.irope(M.linear(l, "q", q8, a), pos, H, M["rope"])
    K = R.irope(M.linear(l, "k", q8, a), pos, H, M["rope"])
    V = M.linear(l, "v", q8, a)
    att = R.iattend(Q[t], K, V, H)                                           # (D,) Q16
    qs, us = R.inorm(att, L("attn_subln"))                                  # int8, its unit (Q24)
    codes = np.asarray(L("o.codes"), np.int64)
    c = float(int(L("o.scale")) * int(us))                                  # o_proj's multiplier (Q48)
    unit = c / 2.0 ** (int(L("o.shift")) + R.F_X)
    return np.stack([(codes[:, h * hd:(h + 1) * hd] @ qs[h * hd:(h + 1) * hd]).astype(np.float64) * unit
                     for h in range(H)])


def _heads_hybrid(cfg, par, trace, l, t):
    """The hybrid's layer l at position t: each head's share of its o projection, (H, D) real."""
    from tern import intref_hybrid as IH
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, t + 1, cfg.CQ, D0=cfg.D0, NG=getattr(cfg, "NG", 0))
    D, DH = c.D, c.DH
    table, tableq = IH.ckpt_tables(cfg, c.T)
    W8 = lambda n: IH.w8(par[n])                                            # noqa: E731
    x = _ints(trace.x[l][:t + 1])
    hq, ha, _ = RT.inorm(x, np.asarray(par[f"{l}.ga"]).reshape(-1), c.D0)
    qkv = IH.lin(hq, ha, W8(f"{l}.qkv"), par[f"{l}.qkv.e"], 20, IH.QKV_MAX)
    table, tableq = IH.ckpt_layer_tables(cfg, c.T, l, (table, tableq))      # (rope_glob: its global heads')
    q = IH.q_quant(IH.rope(qkv[:, :D], c, tableq), c, getattr(cfg, "qlevels", 0))
    k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, table), c)
    v = IH.kv_quant(qkv[:, 2 * D:], c)
    O = IH.gate_par(par, l, hq, ha, IH.attend(q, k, v, IH.ckpt_lcfg(cfg, c, l)), c.H)
    o8, ao = IH.quant(O[t:t + 1])
    mult = IH.rshr(ao[:, None] * np.asarray(par[f"{l}.o.e"], np.int64)[None, :], 24)[0].astype(np.float64)
    Wo = np.asarray(W8(f"{l}.o"), np.int64)
    return np.stack([(Wo[:, h * DH:(h + 1) * DH] @ o8[0, h * DH:(h + 1) * DH]).astype(np.float64) * mult / Q16 / Q16
                     for h in range(c.H)])


def components(backend, trace, pos):
    """(parts, head) of position pos: parts [(name, layer, kind, head, vector (D,) real)] in layer order (the heads
    after their layer's attention); head = (E8 (V, D), row scale (V,) Q32, final gain (D,) Q16)."""
    k = I.kind_of(backend)
    t = pos
    if k == "int":
        M = _int_model(backend)
        heads = lambda l: _heads_int(M, trace, l, t)                        # noqa: E731
        head = (M.E8, M.Escale, M["norm"])
    elif k == "hybrid":
        from tern import intref_hybrid as IH
        cfg, par = _hybrid(backend)
        heads = lambda l: _heads_hybrid(cfg, par, trace, l, t)              # noqa: E731
        head = (IH.w8(par["E"]), par["E.e"], np.asarray(par["gf"]).reshape(-1))
    else:
        raise ValueError(f"direct logit attribution needs a numpy reference of the model: "
                         f"{backend.info.get('model')} has none")
    parts = [("embedding", None, "embed", None, trace.x[0][t])]
    for l in range(trace.n_layers):
        parts.append((f"L{l} attention", l, "attn", None, trace.mid[l][t] - trace.x[l][t]))
        for h, v in enumerate(heads(l)):
            parts.append((f"L{l} head {h}", l, "head", h, v))
        parts.append((f"L{l} FFN", l, "ffn", None, trace.x[l + 1][t] - trace.mid[l][t]))
    return parts, head


def dla(backend, trace, pos, target=None, pieces=None):
    """The direct logit attribution of position pos to the token `target` (default: the model's top prediction)."""
    T = len(trace.ids)
    pos = int(pos)
    if not 0 <= pos < T:
        raise IndexError(f"position {pos} of {T}")
    pieces = pieces or (lambda ids: [str(i) for i in ids])
    logits = np.asarray(trace.logits[pos], np.float64)
    Vn = len(logits)
    target = int(np.argmax(logits)) if target is None else int(target)
    if not 0 <= target < Vn:
        raise ValueError(f"target {target} is not in the vocabulary ({Vn})")
    parts, (E8, escale, g) = components(backend, trace, pos)
    E8 = np.asarray(E8, np.int64)
    escale = np.asarray(escale, np.float64)
    g = np.asarray(g, np.int64)

    # the final norm with this position's scale frozen: normed(c) = c * g * k (c real, g Q16), as the int8 path
    xf = _ints(trace.x[-1][pos])
    v = R.sat(R.rshr(xf * g, R.F_G), 32)
    m = int(np.abs(v).max())
    _, a, _ = RT.inorm(xf, g, _hybrid(backend)[0].D0 if I.kind_of(backend) == "hybrid" else None)
    a = int(a)
    kf = 127.0 * a / (m * 2.0 ** R.F_A) if m > 0 else 0.0
    w_t = E8[target] * (escale[target] / 2.0 ** 32)                       # the target's head row, real
    w_mean = (escale @ E8.astype(np.float64)) / Vn / 2.0 ** 32               # the mean row
    two = I.kind_of(backend) == "hybrid" and getattr(_hybrid(backend)[0], "NG", 0)
    if two:                                 # a two-level head: s_v's row G_g(v) + E_v, the mean over v of both
        from tern import intref_hybrid as IH
        cfg, par = _hybrid(backend)
        G8, eg = np.asarray(IH.w8(par["grp"]), np.int64), np.asarray(par["grp.e"], np.float64)
        gt = int(np.asarray(cfg.groups)[target])
        w_g = G8[gt] * (eg[gt] / 2.0 ** 32)
        w_t = w_t + w_g
        w_mean = w_mean + (eg @ G8.astype(np.float64)) / len(eg) / 2.0 ** 32   # (balanced groups: mean_v G_g(v))
    scores = np.asarray(getattr(trace, "scores", trace.logits)[pos], np.float64)
    gk = g.astype(np.float64) * kf

    def share(vec):
        u = np.asarray(vec, np.float64) * gk
        return float(u @ w_t), float(u @ (w_t - w_mean))

    out, heads_sum = [], {}
    total, total_d = 0.0, 0.0
    for name, layer, kind, h, vec in parts:
        val, d = share(vec)
        out.append({"name": name, "layer": layer, "kind": kind, "head": h, "value": val, "diff": d})
        if kind == "head":
            heads_sum[layer] = heads_sum.get(layer, 0.0) + val
        else:
            total += val
            total_d += d
    for p in out:
        if p["kind"] == "attn" and p["layer"] in heads_sum:
            p["heads_error"] = p["value"] - heads_sum[p["layer"]]
    actual = float(scores[target])
    actual_d = float(scores[target] - scores.mean())
    # |int8 - linear| <= 1/2 + (the gain product's rounding) 127 / (2 m) per entry; the head's multiplier and output
    # roundings add |E8 . q| / 2^33 + 2^-17
    q, _ = R.inorm(xf, g)
    per = 0.5 + (63.5 / m if m else 0.0) + 1e-6
    bound = per * float(np.abs(w_t).sum()) * a / 2.0 ** R.F_A + abs(float(E8[target] @ q)) / 2.0 ** 33 \
        + 2.0 ** -17
    if two:                                 # the group score's own multiplier and output roundings
        bound += abs(float(G8[gt] @ q)) / 2.0 ** 33 + 2.0 ** -17

    def tok(i):
        return {"id": int(i), "piece": pieces([int(i)])[0], "logit": float(logits[i]), "p": float(P[i]),
                "rank": int((logits > logits[i]).sum())}

    P = I.softmax(logits)
    top = np.argsort(-logits, kind="stable")[:TOP]
    nxt = trace.ids[pos + 1] if pos + 1 < T else None
    return {"pos": pos, "target": tok(target), "next": tok(nxt) if nxt is not None else None,
            "top": [tok(i) for i in top], "parts": out, "total": total, "actual": actual, "error": actual - total,
            "bound": bound, "diff": {"total": total_d, "actual": actual_d, "error": actual_d - total_d},
            "mean_logit": float(scores.mean()), "norm_scale": kf * Q16, "n_layers": trace.n_layers,
            "head": "two-level: s_v = group score + token score" if two else "flat: logit"}
