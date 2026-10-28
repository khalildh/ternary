"""How predictable is the residual stream from itself? (docs/next_pretraining.md, "Predicting activations".)

The question behind EAGLE-style feature autoregression and early-exit layer skipping: can a block's output be
predicted from its input, cheaply enough to skip the block? In a residual network the honest answer is hidden by the
identity: x_out = satc(x_in + delta), so predicting x_out is trivial and useless, and the quantity that matters is
delta. Everything here is reported against the identity baseline (predict delta = 0), and the predictor is an
unconstrained float64 least squares map -- an upper bound on any cheap int8 map, so a negative result here kills the
cheap versions too.

The exact integer forward (tern/intref_hybrid.py ops, the checkpoint's RoPE / YaRN tables) over held-out windows, no
training. Per layer, for the attention delta (xm - x) and the cube delta (x' - xm), and for the two directions a
predictor could run in:

  depth  x_in[l]      -> delta of layer l       (skip a block)
  time   x_in[l][t-1] -> x_in[l][t]             (EAGLE: the next position's state)

reporting the share of int values hit bit for bit (an exact skip needs every value of a row right), the share of
rows that are exactly zero anyway, and R^2 on the delta.

    uv run python scripts/research/actpred.py CKPT DATA_DIR T N
"""
import os, sys, time
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as DEC

I64 = np.int64
RIDGE = float(os.environ.get("ACTPRED_RIDGE", "1e-3"))   # only ever helps the predictor, so a negative result holds
CK, DD, T, N = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
cfg, par = DEC.load_params(CK)
yarn, t0 = DEC.rope_of(CK)
ids = np.fromfile(os.path.join(DD, "valid.bin"), np.uint16).astype(I64)
rng = np.random.default_rng(0)
wins = [ids[o:o + T] for o in rng.integers(0, len(ids) - T, N)]


def states(tok):
    """(x_in, xm, x_out) per layer for one window: the residual stream entering the layer, after the attention
    add, and after the cube add. Trainer.forward's ops (ffn_sparsity.py), no tape."""
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0)
    tr = IH.Trainer(c, par, yarn=yarn, yarn_t0=t0)
    D = c.D
    x = IH.embed(tr.W8("E"), tr.e("E"), tok)
    out = []
    for l in range(c.NL):
        hq, ha, _ = IH.RT.inorm(x, tr.g(f"{l}.ga"), c.D0)
        qkv = IH.lin(hq, ha, tr.W8(f"{l}.qkv"), tr.e(f"{l}.qkv"), 20, IH.QKV_MAX)
        q = IH.rope(qkv[:, :D], c, getattr(tr, "tableq", tr.table))
        k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tr.table), c)
        v = IH.kv_quant(qkv[:, 2 * D:], c)
        o8, ao = IH.quant(IH.attend(q, k, v, c))
        xm = IH.lin(o8, ao, tr.W8(f"{l}.o"), tr.e(f"{l}.o"), 16, IH.I32MAX, res=x)
        mq, ma, _ = IH.RT.inorm(xm, tr.g(f"{l}.gm"), c.D0)
        p = IH.lin(mq, ma, tr.W8(f"{l}.xy"), tr.e(f"{l}.xy"), 16, IH.P_MAX)
        c8, ac, _ = IH.codes(p, c)
        xy, axy = IH.pair(c8, ac, c)
        xo = IH.cube(xy, axy, tr.W8(f"{l}.C"), tr.e(f"{l}.C"), xm, c)
        out.append((x, xm, xo, hq, c8))
        x = xo
    return out


def narrow(a):
    """Store the states as int32 (the streams) / int16 (the int8 views): 12 layers x 5 arrays of int64 at the
    sample a 768-wide fit needs is several GB, and this box gives WSL 5."""
    lo, hi = int(a.min()), int(a.max())
    assert -2 ** 31 < lo and hi < 2 ** 31, f"state outside int32: {lo}..{hi}"
    return a.astype(np.int16 if -32768 < lo and hi < 32767 else np.int32)


t_start = time.time()
X, XM, XO, HQ, C8 = [], [], [], [], []
for i, w in enumerate(wins):
    for l, st in enumerate(states(w)):
        if i == 0:
            for v in (X, XM, XO, HQ, C8):
                v.append([])
        for v, s in zip((X, XM, XO, HQ, C8), st):
            v[l].append(narrow(s))
NL = cfg.NL
X, XM, XO, HQ, C8 = ([np.concatenate(v) for v in g] for g in (X, XM, XO, HQ, C8))
ntok = X[0].shape[0]
print(f"{CK}")
print(f"  d{cfg.D} H{cfg.H} L{NL} F{cfg.F} V{cfg.V} CQ{cfg.CQ}; {N} windows x {T} tokens = {ntok}; "
      f"forward {time.time() - t_start:.1f} s")
if ntok < 20 * cfg.D:
    print(f"  WARNING: {ntok} tokens for a {cfg.D}-wide fit is too few; test R^2 will be overfit. Raise N.")


def fit_eval(src, tgt, half):
    """Least squares src -> tgt on the first half, scored on the second. Returns (exact value share, exact row
    share, R^2) for the identity-style baseline (predict 0) and for the fitted map."""
    A = np.hstack([src[:half].astype(np.float64), np.ones((half, 1))])
    B = tgt[:half].astype(np.float64)
    At = np.hstack([src[half:].astype(np.float64), np.ones((len(src) - half, 1))])
    Bt = tgt[half:].astype(np.float64)
    G = A.T @ A
    lam = RIDGE * np.trace(G) / G.shape[0]    # scale free, so the fit stays stable when tokens < 20 x D
    W = np.linalg.solve(G + lam * np.eye(G.shape[0]), A.T @ B)
    P = np.rint(At @ W)
    ss = float(((Bt - Bt.mean(0)) ** 2).sum()) or 1.0
    def sc(pred):
        eq = pred == Bt
        return (eq.mean(), eq.all(1).mean(), 1.0 - float(((Bt - pred) ** 2).sum()) / ss)
    return sc(np.zeros_like(Bt)), sc(P)


half = ntok // 2
print()
print("  DEPTH: predict a block's delta from the stream entering it")
print("  (zero% = the delta is already exactly 0; exact% = values hit bit for bit; row% = whole rows hit)")
print(f"  {'layer':6} {'block':6} {'|x|med':>7} {'|d|med':>7} {'zero%':>7} "
      f"{'exact% id':>10} {'row% id':>8} {'exact% lin':>11} {'row% lin':>9} {'R2 lin':>8}")
for l in range(NL):
    for nm, pre, post in (("attn", X[l], XM[l]), ("cube", XM[l], XO[l])):
        d = post - pre
        (e0, r0, _), (e1, r1, q1) = fit_eval(pre, d, half)
        print(f"  {l:<6} {nm:6} {np.median(np.abs(pre)):7.0f} {np.median(np.abs(d)):7.0f} "
              f"{100 * (d == 0).mean():7.2f} {100 * e0:10.2f} {100 * r0:8.3f} "
              f"{100 * e1:11.2f} {100 * r1:9.3f} {q1:8.4f}")

print()
print("  Whole-layer identity: how much of x_out is just x_in? contribution = 1 - R2, the share of the")
print("  outgoing state's variance the layer actually creates. A fresh grown layer starts at exactly 0.")
print(f"  {'layer':6} {'exact%':>8} {'row%':>8} {'R2 of identity':>16} {'contribution':>14}")
contrib = []
for l in range(NL):
    a, b = X[l].astype(np.float64), XO[l].astype(np.float64)
    ss = float(((b - b.mean(0)) ** 2).sum()) or 1.0
    r2 = 1.0 - float(((b - a) ** 2).sum()) / ss
    contrib.append(1.0 - r2)
    print(f"  {l:<6} {100 * (X[l] == XO[l]).mean():8.2f} {100 * (X[l] == XO[l]).all(1).mean():8.3f} "
          f"{r2:16.4f} {100 * (1.0 - r2):13.1f}%")
if len(sys.argv) > 5:
    new = {int(i) for i in sys.argv[5].split(",")}
    old = [contrib[l] for l in range(NL) if l not in new and l > 0]
    nw = [contrib[l] for l in range(NL) if l in new]
    if old and nw:
        print(f"  grown layers {sorted(new)}: contribution {100 * np.mean(nw):.1f}% against "
              f"{100 * np.mean(old):.1f}% for the layers that were already there "
              f"({np.mean(old) / np.mean(nw):.1f}x)")

print()
print(f"  THE INT8 VIEWS, which is what downstream actually reads and the only place bit-exactness is plausible:")
print(f"  hq = the normalized stream the QKV sees; c8 = the FFN codes (|code| <= CQ = {cfg.CQ}).")
print(f"  {'layer':6} {'what':5} {'range':>12} {'zero%':>7} {'depth: exact% id':>17} {'exact% lin':>11} "
      f"{'time: exact% copy':>18} {'exact% lin':>11}")
for l in range(NL):
    for nm, S in (("hq", HQ), ("c8", C8)):
        cur = S[l]
        rng_s = f"{cur.min()}..{cur.max()}"
        zero = 100 * (cur == 0).mean()
        if l == 0:
            de = dl = float("nan")
        else:
            prev = S[l - 1]
            h = ntok // 2
            (e0, _, _), (e1, _, _) = fit_eval(prev, cur - prev, h)
            de, dl = 100 * e0, 100 * e1
        s = cur.reshape(N, T, -1)
        src = s[:, :-1].reshape(-1, s.shape[-1])
        tgt = s[:, 1:].reshape(-1, s.shape[-1])
        (t0_, _, _), (t1, _, _) = fit_eval(src, tgt - src, len(src) // 2)
        print(f"  {l:<6} {nm:5} {rng_s:>12} {zero:7.2f} {de:17.2f} {dl:11.2f} "
              f"{100 * t0_:18.2f} {100 * t1:11.2f}")

print()
print("  TIME (EAGLE direction): predict position t's stream from t-1's, same layer")
print(f"  {'layer':6} {'exact% copy':>12} {'row% copy':>10} {'exact% lin':>11} {'row% lin':>9} {'R2 lin':>8}")
for l in range(NL):
    s = X[l].reshape(N, T, -1)
    src = s[:, :-1].reshape(-1, s.shape[-1])
    tgt = s[:, 1:].reshape(-1, s.shape[-1])
    d = tgt - src                      # copy-the-previous-state baseline is delta = 0, as above
    h = len(src) // 2
    (e0, r0, _), (e1, r1, q1) = fit_eval(src, d, h)
    print(f"  {l:<6} {100 * e0:12.2f} {100 * r0:10.3f} {100 * e1:11.2f} {100 * r1:9.3f} {q1:8.4f}")
print()
print(f"done in {time.time() - t_start:.1f} s")
