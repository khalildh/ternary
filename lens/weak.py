"""Weak-activation ablation (docs/neuron_development.md; Cammarata 2026, "Neural Networks Are Already Clean",
https://already-clean.goodfire.com/): keep only each layer's strongest FFN activations and see what the model loses.

The essay's claim: zeroing the weakest p% of a layer's activations barely changes accuracy (the weakest 75% cost about
one point), and what does change are near-ties between related answers; removing the strongest few percent is
catastrophic. Here it is measured on the integer models' FFN hidden units, exactly, in the integer domain:

    int model   the MLP's hidden units g = SiLU(gate) * up (Q16 int32), before mlp_subln and down
    hybrid      the triadic code units c8 (x_0..x_{F-1}, y_0..y_{F-1}: int8, |c| <= CQ), before the pair products and
                the cube (the codes' scales ac stay: zeroing every code zeroes the FFN's output). A code is its half's
                projection over the half's max (every token has a code of +-CQ in each half), so the strength of a
                code unit is the code times its half's scale: act = rshr(c8 * ac, 16), Q16 of p_i / |p_half|

The forwards are lens/patching.py's hookable ones (IntRef, HybridRef) with two more sites, "L.hidden" (B, T, U: g or
c8) and "L.act" (the units' strengths: g, or the hybrid's scaled codes): with no hook they are the reference bit for
bit (tests/test_weak.py). A hook sees the layer's activations as they arrive
(after any ablation upstream), so with every layer ablated at once each layer's threshold is computed on what it
actually receives.

Two ways to pick "weak", per context (one window) and layer:

    layer   the weakest p% of the layer's |activations| (all units x all positions, by rank; p = 100 zeroes them all:
            the FFN block ablated)
    unit    per unit, the activations below p% of that unit's max |activation| over the context

The control (the essay's): remove the strongest activations instead, of the same total |activation| mass as the
weak removal took at that layer (the largest first, the count whose mass is closest).

    sweep(ref, windows, ps=PS, mode="layer", layers="all")  -> loss / accuracy per p for both, and the base
    flips(ref, ids, p, mode, layers, tie=TIE)               -> the positions whose top-1 changes: old / new token,
                                                               the base top-2 margin (a near-tie when below tie)

    uv run python -m lens.weak --model m.npz --text story.txt [--mode unit] [--layers 3]
"""

import argparse
import sys
import time

import numpy as np

from tern import intref as R

from . import patching as P

I64 = np.int64
PS = (25, 50, 75, 90, 95, 99)
MODES = ("layer", "unit")
TIE = 1.0                 # nats: a base top-2 margin (log p1 - log p2) below this is a near-tie
MAX_FLIPS = 200
ROWS = 4096               # batch rows x tokens per forward


# ------------------------------------------------------------------ the hookable forwards with the hidden site

class IntRefH(P.IntRef):
    """lens/patching.py IntRef with the MLP's hidden units as a site: hidden(layer, g (B, T, F) int64, act = g) -> g,
    before mlp_subln. record: True (every site) or a set of site keys; stop: return after layer `stop` (logits None)."""

    def forward(self, toks, edits=None, start=0, x0=None, want=None, record=False, hidden=None, stop=None):
        M, H = self.M, self.n_heads
        toks = np.asarray(toks)
        B, T = toks.shape
        pos = np.arange(T)
        rec = {}

        def hook(key, v):
            v = P.apply_edits(key, v, edits)
            if record is True or (record and key in record):
                rec[key] = v
            return v

        x = hook("embed", R.iembed(M.E8, M.Escale, toks)) if start == 0 else np.asarray(x0, I64)
        mask = np.tril(np.ones((T, T), dtype=bool))

        def lin(i, k, q8, a):
            return M.linear(i, k, q8.reshape(B * T, -1), a.reshape(B * T)).reshape(B, T, -1)

        for i in range(start, M.n_layers):
            L = lambda k: M[f"layers.{i}.{k}"]  # noqa: E731
            q8, a = R.inorm(x, L("attn_norm"))
            Q = R.irope(lin(i, "q", q8, a), pos, H, M["rope"])
            K = R.irope(lin(i, "k", q8, a), pos, H, M["rope"])
            V = lin(i, "v", q8, a)
            qh, kh, vh = (np.ascontiguousarray(z.reshape(B, T, H, self.head_dim).transpose(0, 2, 1, 3)) for z in (Q, K, V))
            p = R.isoftmax(R.iscores(qh, kh, self.head_dim), mask)
            att = R.sat(R.rshr(R._mm(p, vh), R.F_P + R.F_H - R.F_X), 32).transpose(0, 2, 1, 3).reshape(B, T, self.dim)
            att = hook(f"{i}.heads", att)
            y = hook(f"{i}.attn", lin(i, "o", *R.inorm(att, L("attn_subln"))))
            x = hook(f"{i}.mid", R.iadd(x, y))
            q8, a = R.inorm(x, L("mlp_norm"))
            g = R.imul(R.isilu(lin(i, "gate", q8, a), M["silu"]), lin(i, "up", q8, a), R.MUL_SHIFT)
            if hidden is not None:
                g = np.asarray(hidden(i, g, g), I64)
            g = hook(f"{i}.hidden", g)
            if record is True or (record and f"{i}.act" in record):
                rec[f"{i}.act"] = g
            if stop == i:
                return None, rec
            y = hook(f"{i}.ffn", lin(i, "down", *R.inorm(g, L("mlp_subln"))))
            x = hook(f"{i}.resid", R.iadd(x, y))
        if want is not None:
            x = x[:, want]
        n = x.shape[1]
        lg = R.ihead(M.E8, M.Escale, *R.inorm(x.reshape(B * n, -1), M["norm"]))
        return lg.reshape(B, n, -1), rec


class HybridRefH(P.HybridRef):
    """lens/patching.py HybridRef with the code units as a site: hidden(layer, c8 (B, T, 2F) int64, act) -> c8,
    before the pair products (x_i: columns 0..F-1, y_i: F..2F-1); act (B, T, 2F): the codes' strengths
    rshr(c8 * ac, 16) (Q16 of p_i / |p_half|), which a hook ranks by."""

    def forward(self, toks, edits=None, start=0, x0=None, want=None, record=False, hidden=None, stop=None):
        IH, RT, c0 = self.IH, self.RT, self.cfg
        toks = np.asarray(toks)
        B, T = toks.shape
        c = IH.Cfg(c0.V, c0.D, c0.NL, c0.H, c0.F, c0.KVQ, B, T, c0.CQ, D0=c0.D0, NG=getattr(c0, "NG", 0))
        D, N = c.D, B * T
        W, e, gn = self.W, self.e, self.g
        rec = {}

        def hook(key, v):
            w = v.shape[-1]
            v = P.apply_edits(key, v.reshape(B, T, w), edits)
            if record is True or (record and key in record):
                rec[key] = v
            return v.reshape(N, w)

        x = hook("embed", IH.embed(W["E"], e["E"], toks.reshape(-1))) if start == 0 else np.asarray(x0, I64).reshape(N, D)
        table = self.table
        for l in range(start, c.NL):
            hq, ha, _ = RT.inorm(x, gn[f"{l}.ga"], c.D0)
            qkv = IH.lin(hq, ha, W[f"{l}.qkv"], e[f"{l}.qkv"], 20, IH.QKV_MAX)
            q = self.q(qkv, c, l)
            tk = IH.ckpt_layer_tables(c0, c0.T, l, (table, self.tableq))[0]
            k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tk), c)
            v = IH.kv_quant(qkv[:, 2 * D:], c)
            O = hook(f"{l}.heads", IH.gate_of(W.get(f"{l}.g"), e.get(f"{l}.g"), hq, ha,
                                              IH.attend(q, k, v, IH.ckpt_lcfg(c0, c, l)), c.H))
            o8, ao = IH.quant(O)
            y = hook(f"{l}.attn", IH.lin(o8, ao, W[f"{l}.o"], e[f"{l}.o"], 16, IH.I32MAX))
            xm = hook(f"{l}.mid", IH.clampc(x + y, IH.I32MAX))
            mq, ma, _ = RT.inorm(xm, gn[f"{l}.gm"], c.D0)
            p = IH.lin(mq, ma, W[f"{l}.xy"], e[f"{l}.xy"], 16, IH.P_MAX)
            c8, ac, _ = IH.codes(p, c)
            if hidden is not None:
                c8 = np.asarray(hidden(l, c8.reshape(B, T, -1), scaled(c8, ac, c.F).reshape(B, T, -1)), I64).reshape(N, -1)
            c8 = hook(f"{l}.hidden", c8)
            if record is True or (record and f"{l}.act" in record):
                rec[f"{l}.act"] = scaled(c8, ac, c.F).reshape(B, T, -1)
            if stop == l:
                return None, rec
            xy, axy = IH.pair(c8, ac, c)
            acc = IH.mm(xy, np.asarray(W[f"{l}.C"]).T)
            a2 = IH.rshr(axy * IH.sqd(c.D0), 14)
            mult = IH.rshr(a2[:, None] * e[f"{l}.C"][None, :], 34)
            y = hook(f"{l}.ffn", IH.clampc(IH.rshr(acc * mult, 22), IH.I32MAX))
            x = hook(f"{l}.resid", IH.clampc(xm + y, IH.I32MAX))
        x = x.reshape(B, T, D)
        if want is not None:
            x = x[:, want]
        x = x.reshape(-1, D)
        fq, fa, _ = RT.inorm(x, gn["gf"], c.D0)
        return self.head(fq, fa).reshape(B, -1, c.V), rec


def scaled(c8, ac, F):
    """The code units' strengths: rshr(c8 * ac of their half, 16) (N, 2F), Q16 of p_i / |p_half|."""
    from tern import intref_hybrid as IH
    a = np.repeat(np.asarray(ac, I64), F, axis=1)
    return IH.rshr(np.asarray(c8, I64) * a, 16)


def int_max_len(M):
    return len(M["rope"]) // M.D * M.n_heads


def ref_of_int(M):
    return IntRefH(M, int_max_len(M))


def reference(backend):
    """The hookable forward with the hidden site of a backend's model (kept on the backend). Always numpy (the base is
    lens/patching.py reference(backend, "numpy")): the hook decides what to zero from the activations a layer receives
    after the ablations upstream (and from the codes' scales, the L.act site), which the tern forward's declarative
    edits can't express in one forward."""
    ref = getattr(backend, "_weak_ref", None)
    if ref is None:
        base = P.reference(backend, "numpy")
        if base.kind == "int":
            ref = IntRefH(base.M, base.max_len)
        else:
            ref = HybridRefH.__new__(HybridRefH)
            ref.__dict__.update(base.__dict__)
        backend._weak_ref = ref
    return ref


def unit_scale(ref):
    """Real value of a unit's strength (the "L.act" site): g / 2^16 (int), the scaled code / 2^16 (hybrid)."""
    return float(2 ** R.F_X)


def n_units(ref):
    return int(ref.M["layers.0.gate.codes"].shape[0]) if ref.kind == "int" else 2 * int(ref.cfg.F)


# ------------------------------------------------------------------ the masks

def weak_mask(a, p, mode):
    """a: (T, U) activations of one context at one layer -> the bool mask of the weak ones to zero at p (percent)."""
    m = np.abs(np.asarray(a, I64))
    if p <= 0:
        return np.zeros(m.shape, bool)
    if mode == "unit":
        mx = m.max(axis=0)
        return m.astype(np.float64) < (p / 100.0) * mx[None, :]
    if mode != "layer":
        raise ValueError(f"mode {mode!r}: layer or unit")
    flat = m.reshape(-1)
    n = int(round(min(p, 100) / 100.0 * flat.size))
    out = np.zeros(flat.size, bool)
    out[np.argsort(flat, kind="stable")[:n]] = True
    return out.reshape(m.shape)


def strong_mask(a, mass):
    """The largest |a| first, the count whose total is closest to mass (the essay's control)."""
    m = np.abs(np.asarray(a, I64)).reshape(-1)
    out = np.zeros(m.size, bool)
    if mass <= 0:
        return out.reshape(np.shape(a))
    order = np.argsort(-m, kind="stable")
    cum = np.cumsum(m[order])
    k = int(np.searchsorted(cum, mass, side="left"))          # cum[k] >= mass
    if k >= len(cum):
        k = len(cum) - 1
    elif k > 0 and mass - cum[k - 1] < cum[k] - mass:
        k -= 1
    out[order[:k + 1]] = True
    return out.reshape(np.shape(a))


def _layers(layers, n):
    if layers in (None, "all", "", []):
        return list(range(n))
    if isinstance(layers, (int, np.integer)):
        layers = [layers]
    if isinstance(layers, str):
        layers = [int(v) for v in layers.split(",") if v.strip()]
    out = sorted({int(v) for v in layers})
    for v in out:
        if not 0 <= v < n:
            raise ValueError(f"layer {v}: the model has {n}")
    return out


class Ablator:
    """The hidden hook for a batch whose rows are variants: per row (kind, p) with kind none | weak | strong; it
    accumulates per row the share (count) and |mass| of the activations it zeroed."""

    def __init__(self, variants, mode, layers):
        self.variants, self.mode, self.layers = variants, mode, set(layers)
        self.zeroed = np.zeros(len(variants))
        self.mass = np.zeros(len(variants))
        self.total = np.zeros(len(variants))
        self.count = np.zeros(len(variants))

    def __call__(self, layer, g, act):
        if layer not in self.layers:
            return g
        g = np.array(g, I64)
        for b, (kind, p) in enumerate(self.variants):
            a = np.asarray(act[b], I64)
            self.total[b] += np.abs(a).sum()
            self.count[b] += a.size
            if kind == "none" or p <= 0:
                continue
            w = weak_mask(a, p, self.mode)
            m = w if kind == "weak" else strong_mask(a, float(np.abs(a[w]).sum()))
            self.zeroed[b] += m.sum()
            self.mass[b] += np.abs(a[m]).sum()
            g[b][m] = 0
        return g


# ------------------------------------------------------------------ measures

def _metrics(lg, ids):
    """(loss sum, correct, n, top-1 (T,), log-probs (T, V)) of one row's Q16 logits on ids."""
    lp = P.log_softmax(lg)
    tgt = np.asarray(ids[1:])
    n = len(tgt)
    loss = float(-lp[np.arange(n), tgt].sum())
    top1 = lp.argmax(-1)
    return loss, int((top1[:n] == tgt).sum()), n, top1, lp


def _run(ref, windows, variants, mode, layers, keep=False):
    """Every window under every variant -> per variant the sums (loss, correct, n, zeroed share, mass share, KL from
    the first variant summed over positions), and with keep the per-window logits (a list over the windows of
    (variants, T, V) arrays)."""
    nv = len(variants)
    layers = _layers(layers, ref.n_layers)
    acc = np.zeros((nv, 6))
    logits = []
    for w in windows:
        ids = [int(t) for t in w]
        T = len(ids)
        rows = max(1, ROWS // T)
        lw, lp0 = [], None
        for s in range(0, nv, rows):
            vs = variants[s:s + rows]
            ab = Ablator(vs, mode, layers)
            lg, _ = ref.forward(np.broadcast_to(np.asarray(ids), (len(vs), T)), hidden=ab)
            for j in range(len(vs)):
                loss, cor, n, _, lp = _metrics(lg[j], ids)
                if lp0 is None:
                    lp0 = lp
                kl = float((np.exp(lp0) * (lp0 - lp)).sum())
                acc[s + j] += [loss, cor, n, ab.zeroed[j] / max(ab.count[j], 1), ab.mass[j] / max(ab.total[j], 1), kl]
            if keep:
                lw.append(lg)
        if keep:
            logits.append(np.concatenate(lw))
    return acc, logits


def sweep(ref, windows, ps=PS, mode="layer", layers="all"):
    """Loss (mean next-token NLL, nats) and accuracy (top-1 = the next token) on the windows with the weakest p%
    removed and, as the control, the strongest activations of the same mass removed, for each p; and the base. Also
    per variant: zeroed (the share of the layers' activations zeroed), mass (the share of their |activation| mass) and
    kl (the mean KL divergence from the base's next-token distribution, nats, over every position)."""
    t0 = time.perf_counter()
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}: layer or unit")
    layers = _layers(layers, ref.n_layers)
    ps = [float(p) for p in ps]
    variants = [("none", 0.0)] + [("weak", p) for p in ps] + [("strong", p) for p in ps]
    acc, _ = _run(ref, windows, variants, mode, layers)
    nw = max(len(windows), 1)

    def m(i):
        loss, cor, n, z, mass, kl = acc[i]
        tot = sum(len(w) for w in windows)
        return {"loss": loss / max(n, 1), "acc": cor / max(n, 1), "zeroed": z / nw, "mass": mass / nw,
                "kl": kl / max(tot, 1)}

    k = len(ps)
    return {"mode": mode, "layers": layers, "ps": ps, "base": m(0), "weak": [m(1 + j) for j in range(k)],
            "strong": [m(1 + k + j) for j in range(k)], "tokens": int(acc[0, 2]), "windows": len(windows),
            "ms": round((time.perf_counter() - t0) * 1000, 1)}


def flips(ref, ids, p, mode="layer", layers="all", tie=TIE, logits=None):
    """The positions whose top-1 prediction changes when the weakest p% are removed: per flip the position, the token
    there, the old and new top-1 with their base and new log-probs, the base top-2 margin and whether it is a
    near-tie (margin < tie), and whether the old / new top-1 was the next token."""
    ids = [int(t) for t in ids]
    layers = _layers(layers, ref.n_layers)
    if logits is None:
        variants = [("none", 0.0), ("weak", float(p))]
        _, lgs = _run(ref, [ids], variants, mode, layers, keep=True)
        logits = lgs[0]
    lb, lw = P.log_softmax(logits[0]), P.log_softmax(logits[1])
    T = len(ids)
    ob, ow = lb.argmax(-1), lw.argmax(-1)
    srt = np.sort(lb, axis=-1)
    margin = srt[:, -1] - srt[:, -2]
    out = []
    for t in np.nonzero(ob != ow)[0]:
        t = int(t)
        nxt = ids[t + 1] if t + 1 < T else None
        out.append({"pos": t, "token": ids[t], "next": nxt, "old": int(ob[t]), "new": int(ow[t]),
                    "old_logp": [round(float(lb[t, ob[t]]), 5), round(float(lw[t, ob[t]]), 5)],
                    "new_logp": [round(float(lb[t, ow[t]]), 5), round(float(lw[t, ow[t]]), 5)],
                    "margin": round(float(margin[t]), 5), "near_tie": bool(margin[t] < tie),
                    "old_correct": nxt is not None and int(ob[t]) == nxt,
                    "new_correct": nxt is not None and int(ow[t]) == nxt})
    near = int(sum(f["near_tie"] for f in out))
    return {"p": float(p), "tie": tie, "flips": out[:MAX_FLIPS], "n_flips": len(out), "n_near_tie": near,
            "positions": T, "base_near_tie": float((margin < tie).mean()) if T else 0.0}


def weak_ablation(backend_or_ref, ids, p=75, mode="layer", layers="all", ps=PS, tie=TIE):
    """One context: the sweep (the base, weak and strong removal per p) and the flips at p."""
    ref = backend_or_ref if hasattr(backend_or_ref, "forward") else reference(backend_or_ref)
    ids = P._ids(ids, ref)
    if len(ids) < 2:
        raise ValueError("at least two tokens: the loss is of next-token predictions")
    out = sweep(ref, [ids], ps, mode, layers)
    out.update(flips(ref, ids, p, mode, out["layers"], tie))
    out["ids"] = ids
    out["kind"] = ref.kind
    out["units"] = n_units(ref)
    return out


# ------------------------------------------------------------------ the server's request

def api(chat, body):
    """POST /api/patch/weak {model, text | ids, p, mode, layers, ps, tie} -> weak_ablation with pieces."""
    backend = chat.get(body.get("model") or None)
    ids = P._context(chat, body.get("ids") or body.get("text", ""), "ids")
    ps = body.get("ps") or PS
    p = float(body.get("p", 75))
    if not 0 <= p <= 100 or any(not 0 <= float(v) <= 100 for v in ps):
        raise ValueError("p: a percentage, 0 to 100")
    out = weak_ablation(backend, ids, p, body.get("mode") or "layer", body.get("layers", "all"), ps,
                        float(body.get("tie", TIE)))
    return P._pieces(chat, out, ids + [f[k] for f in out["flips"] for k in ("old", "new")])


# ------------------------------------------------------------------ the CLI

def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m lens.weak", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="an integer model .npz or a hybrid checkpoint RUN/step_N")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="a text file: its tokens, cut into windows")
    src.add_argument("--corpus", help="a prepared corpus (tinystories, data/<name>): random windows of valid.bin")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--len", type=int, default=None, help="window length (default: min(128, the context))")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=MODES, default="layer")
    ap.add_argument("--layers", default="all", help="all, or layer indices: 3 or 1,2")
    ap.add_argument("--ps", default=",".join(str(p) for p in PS))
    a = ap.parse_args(argv)
    from .dictionaries import _windows_of
    from chat.engine import open_backend
    backend = open_backend("ref", a.model)
    ref = reference(backend)
    windows, T = _windows_of(a, backend)
    ps = [float(v) for v in a.ps.split(",")]
    s = sweep(ref, windows, ps, a.mode, a.layers)
    print(f"{len(windows)} windows of {T} tokens, mode {a.mode}, layers {s['layers']}  ({s['ms'] / 1000:.1f} s)")
    b = s["base"]
    print(f"{'p':>6} {'weak loss':>10} {'acc':>7} {'mass':>6}   {'strong loss':>11} {'acc':>7} {'mass':>6}")
    print(f"{0:>6} {b['loss']:>10.4f} {b['acc']:>7.4f} {0:>6.3f}   {b['loss']:>11.4f} {b['acc']:>7.4f} {0:>6.3f}")
    for p, w, st in zip(ps, s["weak"], s["strong"]):
        print(f"{p:>6g} {w['loss']:>10.4f} {w['acc']:>7.4f} {w['mass']:>6.3f}   {st['loss']:>11.4f} {st['acc']:>7.4f} "
              f"{st['mass']:>6.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
