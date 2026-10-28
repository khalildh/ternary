"""Can a later point in the stream still say what an earlier layer did? (docs/next_pretraining.md.)

The precondition for a model that talks about its own activations without being shown them. Reporting on a *later*
layer is impossible (it would cost at least as much as running it) and on the *same* layer is self-reference, so the
only feasible version is reporting on what the model has already done -- which needs the earlier layer's work to
still be legible further up the residual stream. This measures exactly that, with no training of the model.

Target: layer L's FFN codes c8 (2F int8 values in +-CQ), the closest thing here to "which features fired", and the
unit a transcoder reads. Source: the residual stream entering layer M > L. Ridge, fit on half the tokens, scored on
the other half.

Two controls, because the naive version of this measurement is wrong twice over:

  static   the same prediction for every token, from the training half's mean |code| per unit. Codes are not
           uniformly used, so "always name the same features" already scores well on top-k agreement; only the
           margin over this is evidence of anything.
  shuffled layer M's state for token t against layer L's codes for a *different* token. Scores the marginal
           statistics alone, so it is the floor that R^2 has to clear.

    uv run python scripts/research/selfknow.py CKPT DATA_DIR T N [TOPK]
"""
import os, sys, time
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as DEC

I64 = np.int64
RIDGE = float(os.environ.get("SELFKNOW_RIDGE", "1e-3"))
CK, DD, T, N = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
TOPK = int(sys.argv[5]) if len(sys.argv) > 5 else 8
cfg, par = DEC.load_params(CK)
yarn, t0 = DEC.rope_of(CK)
ids = np.fromfile(os.path.join(DD, "valid.bin"), np.uint16).astype(I64)
rng = np.random.default_rng(0)
wins = [ids[o:o + T] for o in rng.integers(0, len(ids) - T, N)]


def states(tok):
    """(x entering each layer, c8 of each layer) for one window (ffn_sparsity.py's ops, no tape)."""
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0)
    tr = IH.Trainer(c, par, yarn=yarn, yarn_t0=t0)
    D = c.D
    x = IH.embed(tr.W8("E"), tr.e("E"), tok)
    xs, cs = [], []
    for l in range(c.NL):
        xs.append(x)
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
        cs.append(c8)
        xy, axy = IH.pair(c8, ac, c)
        x = IH.cube(xy, axy, tr.W8(f"{l}.C"), tr.e(f"{l}.C"), xm, c)
    xs.append(x)
    return xs, cs


t_start = time.time()
X, C8 = [], []
for i, w in enumerate(wins):
    xs, cs = states(w)
    if i == 0:
        X = [[] for _ in xs]
        C8 = [[] for _ in cs]
    for v, a in zip(X, xs):
        v.append(a.astype(np.int32))
    for v, a in zip(C8, cs):
        v.append(a.astype(np.int16))
X = [np.concatenate(v) for v in X]
C8 = [np.concatenate(v) for v in C8]
NL = cfg.NL
ntok = X[0].shape[0]
half = ntok // 2
print(f"{CK}")
print(f"  d{cfg.D} H{cfg.H} L{NL} F{cfg.F} CQ{cfg.CQ}; {N} x {T} = {ntok} tokens "
      f"({half} fit / {ntok - half} held out); forward {time.time() - t_start:.1f} s")
if half < 20 * cfg.D:
    print(f"  NOTE: {half} fit tokens for a {cfg.D}-wide probe is thin; the ridge absorbs it and the scores "
          f"below are therefore conservative.")


def design(M):
    """[x_M, 1] for the fit and the held-out half, and the factored normal matrix (shared by every target L)."""
    A = np.hstack([X[M][:half].astype(np.float64), np.ones((half, 1))])
    At = np.hstack([X[M][half:].astype(np.float64), np.ones((ntok - half, 1))])
    G = A.T @ A
    G.flat[:: G.shape[0] + 1] += RIDGE * np.trace(G) / G.shape[0]
    return A, At, np.linalg.cholesky(G)


def solve(L, A, At, Lc):
    B = C8[L][:half].astype(np.float64)
    W = np.linalg.solve(Lc.T, np.linalg.solve(Lc, A.T @ B))
    return At @ W


def _mask(v):
    m = np.zeros(v.shape, bool)
    np.put_along_axis(m, np.argpartition(-np.abs(v), TOPK - 1, axis=1)[:, :TOPK], True, axis=1)
    return m


def topk_hit(pred, true):
    """Mean overlap of the TOPK largest-|code| units per token, as a fraction (masks, not per-row intersects:
    at d768 this is called a few hundred times over ~12k rows)."""
    return (_mask(pred) & _mask(true)).sum(1).mean() / TOPK


def r2(pred, true):
    ss = float(((true - true.mean(0)) ** 2).sum()) or 1.0
    return 1.0 - float(((true - pred) ** 2).sum()) / ss


# the static control: one fixed answer for every token, from the fit half
static_r2, static_top = {}, {}
for L in range(NL):
    tr_, te = C8[L][:half].astype(np.float64), C8[L][half:].astype(np.float64)
    static_r2[L] = r2(np.broadcast_to(tr_.mean(0), te.shape), te)
    prof = np.broadcast_to(np.abs(tr_).mean(0), te.shape)
    static_top[L] = topk_hit(prof, te)

print()
print(f"  Recovering layer L's codes from the stream at layer M > L.  R^2, and top-{TOPK} feature overlap.")
print(f"  {'L':>3} {'static R2':>10} {'static top':>11}   then by M:")
rows = []
for M in range(1, NL + 1):
    A, At, Lc = design(M)
    for L in range(M):
        te = C8[L][half:].astype(np.float64)
        P = solve(L, A, At, Lc)
        sh = np.random.default_rng(1).permutation(len(te))
        rows.append((L, M, r2(P, te), topk_hit(P, te), r2(P[sh], te), topk_hit(P[sh], te)))
    del A, At, Lc

by = {}
for L, M, q, tk, sq, stk in rows:
    by.setdefault(L, []).append((M, q, tk, sq, stk))
for L in range(NL):
    head = f"  {L:>3} {static_r2[L]:10.3f} {100 * static_top[L]:10.1f}%"
    print(head)
    print(f"      {'M':>4} {'gap':>4} {'R2':>8} {'top' + str(TOPK):>8} {'shuf R2':>9} {'shuf top':>9}")
    for M, q, tk, sq, stk in by[L]:
        print(f"      {M:>4} {M - L:>4} {q:8.3f} {100 * tk:7.1f}% {sq:9.3f} {100 * stk:8.1f}%")

print()
print(f"  Decay with distance: mean over all (L, M) at each gap M - L")
print(f"  {'gap':>4} {'pairs':>6} {'R2':>8} {'top' + str(TOPK):>8} {'shuf R2':>9} {'over static':>12}")
for g in range(1, NL + 1):
    sel = [(q, tk, sq, static_top[L]) for L, M, q, tk, sq, stk in rows if M - L == g]
    if not sel:
        continue
    q = np.mean([s[0] for s in sel]); tk = np.mean([s[1] for s in sel])
    sq = np.mean([s[2] for s in sel]); st = np.mean([s[3] for s in sel])
    print(f"  {g:>4} {len(sel):>6} {q:8.3f} {100 * tk:7.1f}% {sq:9.3f} {100 * (tk - st):11.1f}pp")
print()
print(f"done in {time.time() - t_start:.1f} s")
