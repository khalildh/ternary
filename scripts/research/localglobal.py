"""Local / global attention on a trained hybrid, no training: the exact integer forward (tern/intref_hybrid.py Trainer,
the checkpoint's own RoPE / YaRN tables) with some layers or heads restricted to a sliding window of W keys, loss by
position bucket on long book windows (docs/next_pretraining.md "Local / global attention").

    uv run python scripts/research/localglobal.py CKPT T N W CONFIG[;CONFIG...] [yarn=L] [sinks=S] [spec=1] [--nocheck]

CONFIG: name=spec, spec a comma list of L (layer L local) or L.H (head H of layer L local); "base" = none local.
Prints per config the loss by bucket and its difference to base; writes runs/localglobal_T{T}_W{W}_y{yarn}.json.

The windowed attention here (wattend: one head at a time, the last W keys, no sinks) is the measurement's own; the
trainer's local / global attention (tern/intref_hybrid.py window_layout, Trainer(window=)) is the same mask plus the
first S keys (sinks). spec=1 runs the configs through the spec's windows instead (sinks=S, default 0: then the same
integers as wattend: tests/test_hybrid_window.py), e.g. to measure the sinks."""
import json
import sys
import time

import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from tern import intref as R  # noqa: E402
from tern import intref_hybrid as IH  # noqa: E402
I64 = np.int64

STATE = {"layer": 0, "local": set(), "W": 0, "spec": None}   # local: {(layer, head)}; spec: a window vector or None
_ATTEND = IH.attend


def wattend(q, k, v, c):
    """IH.attend one head at a time, heads in STATE['local'] of the current layer masked to the last W keys."""
    L = STATE["layer"] % c.NL
    STATE["layer"] += 1
    W = STATE["W"]
    qh, kh, vh = IH.heads(q, c), IH.heads(k, c), IH.heads(v, c)
    Tn = qh.shape[2]
    i = np.arange(Tn)[:, None]; j = np.arange(Tn)[None, :]
    causal = j <= i
    window = causal & (i - j < W)
    out = np.zeros(qh.shape[:3] + (vh.shape[-1],), I64)
    for h in range(c.H):
        mask = window if (L, h) in STATE["local"] else causal
        S = IH.rshr(IH.mm(qh[0, h], kh[0, h].T) * IH.isq(c.DH), 23)
        S = np.where(mask, S, np.iinfo(I64).min // 4)
        e = np.where(mask, R.iexp(np.where(mask, S - S.max(-1, keepdims=True), 0)), 0); del S
        Ss = e.sum(-1, keepdims=True)
        pr = ((e << 15) + (Ss >> 1)) // Ss; del e
        out[0, h] = IH.mm(pr, vh[0, h])
    return IH.clampc(IH.unheads(IH.rshr(out, 11), c), IH.I32MAX)


def sattend(q, k, v, c, whole=False):
    """The spec's local / global attention: the mask of the layer's cfg with its windows (IH.with_window,
    IH.mask_block), one head at a time (memory: the T x T scores of one head); whole: IH.attend itself, all heads."""
    L = STATE["layer"] % c.NL
    STATE["layer"] += 1
    win = IH.window_split(STATE["spec"], c.NL, c.H)
    lc = c if win is None else IH.with_window(c, win[0][L], win[1])
    if whole:
        return _ATTEND(q, k, v, lc)
    qh, kh, vh = IH.heads(q, c), IH.heads(k, c), IH.heads(v, c)
    Tn = qh.shape[2]
    mk = IH.mask_block(lc, 0, Tn, 0, Tn)
    out = np.zeros(qh.shape[:3] + (vh.shape[-1],), I64)
    for h in range(c.H):
        mask = mk[h] if mk.ndim == 3 else mk
        S = IH.rshr(IH.mm(qh[0, h], kh[0, h].T) * IH.isq(c.DH), 23)
        S = np.where(mask, S, np.iinfo(I64).min // 4)
        e = np.where(mask, R.iexp(np.where(mask, S - S.max(-1, keepdims=True), 0)), 0); del S
        Ss = e.sum(-1, keepdims=True)
        pr = ((e << 15) + (Ss >> 1)) // Ss; del e
        out[0, h] = IH.mm(pr, vh[0, h])
    return IH.clampc(IH.unheads(IH.rshr(out, 11), c), IH.I32MAX)


def parse(spec, NL, H):
    s = set()
    for x in filter(None, spec.split(",")):
        if "." in x:
            l, h = x.split("."); s.add((int(l), int(h)))
        else:
            s |= {(int(x), h) for h in range(H)}
    return s


def layout(local, NL, H, W, sinks):
    """The spec's window vector (IH.window_layout) of a set of local (layer, head)s."""
    w = np.zeros((NL, H), I64)
    for l, h in local:
        w[l, h] = W
    return IH.window_layout(NL, H, heads=w, sinks=sinks)


def set_config(local, cfg, W, sinks=0, spec=False):
    """The attention of the next nll_of: wattend with `local` (W keys), or (spec) the spec's windows."""
    STATE["local"], STATE["W"] = set(local), W
    STATE["spec"] = layout(local, cfg.NL, cfg.H, W, sinks) if spec else None
    IH.attend = sattend if spec else wattend


def nll_of(window, cfg, par, yarn, t0):
    """Trainer.forward's integer ops without the tape (memory), the FFN and the head by blocks of 1024 rows."""
    T = len(window) - 1
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0)
    tr = IH.Trainer(c, par, yarn=yarn, yarn_t0=t0)
    STATE["layer"] = 0
    D = c.D
    tok_ = np.asarray(window[:-1], I64)
    x = IH.embed(tr.W8("E"), tr.e("E"), tok_)
    for l in range(c.NL):
        hq, ha, _ = IH.RT.inorm(x, tr.g(f"{l}.ga"), c.D0)
        qkv = IH.lin(hq, ha, tr.W8(f"{l}.qkv"), tr.e(f"{l}.qkv"), 20, IH.QKV_MAX)
        q = IH.rope(qkv[:, :D], c, getattr(tr, "tableq", tr.table))
        k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tr.table), c)
        v = IH.kv_quant(qkv[:, 2 * D:], c)
        del qkv, hq
        o8, ao = IH.quant(IH.attend(q, k, v, c))
        xm = IH.lin(o8, ao, tr.W8(f"{l}.o"), tr.e(f"{l}.o"), 16, IH.I32MAX, res=x)
        xs = []
        for r0 in range(0, T, 1024):
            xr = xm[r0:r0 + 1024]
            mq, ma, _ = IH.RT.inorm(xr, tr.g(f"{l}.gm"), c.D0)
            pp = IH.lin(mq, ma, tr.W8(f"{l}.xy"), tr.e(f"{l}.xy"), 16, IH.P_MAX)
            c8, ac, _ = IH.codes(pp, c)
            xy, axy = IH.pair(c8, ac, c)
            xs.append(IH.cube(xy, axy, tr.W8(f"{l}.C"), tr.e(f"{l}.C"), xr, c))
        x = np.concatenate(xs)
    out = []
    for r0 in range(0, T, 1024):
        fq, fa, _ = IH.RT.inorm(x[r0:r0 + 1024], tr.g("gf"), c.D0)
        lg = IH.lin(fq, fa, tr.W8("E"), tr.e("E"), 16, IH.I32MAX).astype(np.float64) / 65536.0
        mx = lg.max(-1, keepdims=True)
        out.append(lg - mx - np.log(np.exp(lg - mx).sum(-1, keepdims=True)))
    lp = np.concatenate(out)
    return -lp[np.arange(T), window[1:]]


def nll_ref(window, cfg, par, yarn, t0):
    """The Trainer's own forward (for the check that nll_of equals it)."""
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, len(window) - 1, cfg.CQ, D0=cfg.D0)
    tr = IH.Trainer(c, par, yarn=yarn, yarn_t0=t0)
    STATE["layer"] = 0
    lg = tr.forward(np.asarray(window[:-1], I64), np.zeros(len(window) - 1, I64))["logits"].astype(np.float64) / 65536.0
    mx = lg.max(-1, keepdims=True)
    lp = lg - mx - np.log(np.exp(lg - mx).sum(-1, keepdims=True))
    return -lp[np.arange(len(window) - 1), window[1:]]


def main():
    import os
    from tern import intref_hybrid_decode as DEC
    from ternary.paths import DATA, RUNS
    CK, T, N, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    CONFIGS = [c.split("=", 1) for c in sys.argv[5].split(";")]
    cfg, par = DEC.load_params(CK)
    yarn, t0 = DEC.rope_of(CK)
    sinks, spec = 0, False
    for a in sys.argv[6:]:                     # yarn=L: YaRN tables for L positions instead of the checkpoint's own
        if a.startswith("yarn="):
            yarn, t0 = int(a.split("=")[1]), (t0 or 1024)
        elif a.startswith("sinks="):
            sinks = int(a.split("=")[1])
        elif a.startswith("spec="):
            spec = a.split("=")[1] == "1"
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(os.path.dirname(os.path.abspath(CK)), "tokenizer.json"))
    text = open(DATA / "mix/text/gutenberg.valid.txt", encoding="utf-8", errors="ignore").read()
    ids = np.array(tok.encode(text).ids, I64)
    rng = np.random.default_rng(0)
    wins = [ids[o:o + T + 1] for o in rng.integers(0, len(ids) - T - 1, N)]

    # the unmasked version is the spec's attention bit for bit
    _c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, 64, cfg.CQ, D0=cfg.D0)
    _r = np.random.default_rng(1); _q, _k, _v = (_r.integers(-2**12, 2**12, (64, cfg.D)) for _ in range(3))
    set_config(set(), cfg, W)
    assert np.array_equal(wattend(_q, _k, _v, _c), _ATTEND(_q, _k, _v, _c))

    if "--nocheck" not in sys.argv:
        set_config(set(), cfg, W)
        assert np.allclose(nll_of(wins[0][:257], cfg, par, yarn, t0), nll_ref(wins[0][:257], cfg, par, yarn, t0)), \
            "lean forward != Trainer.forward"
    B = [(0, 1024), (1024, 2048), (2048, 3072), (3072, 4096), (4096, 6144), (6144, 8192)]
    B = [b for b in B if b[1] <= T]
    res = {}
    sums = {name: np.zeros(T) for name, _ in CONFIGS}
    t1 = time.time()
    for wi, w in enumerate(wins):              # windows outer: running results after every window
        for name, sp in CONFIGS:
            set_config(parse(sp if sp != "base" else "", cfg.NL, cfg.H), cfg, W, sinks, spec)
            sums[name] += nll_of(w, cfg, par, yarn, t0)
        n = wi + 1
        for name, sp in CONFIGS:
            nll = sums[name] / n
            res[name] = {"local": sp, "all": round(float(nll.mean()), 4),
                         **{f"{a}-{b}": round(float(nll[a:b].mean()), 4) for a, b in B}}
        print(f"after {n}/{len(wins)} windows ({time.time() - t1:.0f}s):", flush=True)
        base = res[CONFIGS[0][0]]
        for name, _ in CONFIGS:
            r = res[name]
            d = "  ".join(f"{k} {r[k] - base[k]:+.4f}" for k in r if k != "local")
            print(f"  {name:12s} all {r['all']:.4f}   diff: {d}", flush=True)
    sfx = f"_spec_s{sinks}" if spec else ""
    json.dump({"ckpt": CK, "T": T, "N": N, "W": W, "yarn": [yarn, t0], "sinks": sinks, "spec": spec, "res": res},
              open(RUNS / f"localglobal_T{T}_W{W}_y{yarn}{sfx}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
