"""Can a later point in the stream still say what an earlier layer did? (docs/next_pretraining.md.)

The precondition for a model that talks about its own activations without being shown them. Reporting on a *later*
layer is impossible (it would cost at least as much as running it) and on the *same* layer is self-reference, so the
only feasible version is reporting on what the model has already done -- which needs the earlier layer's work to
still be legible further up the residual stream. This measures exactly that, with no training of the model.

Two targets, because which units a report should name is itself in question (PR #162):

  codes   layer L's FFN codes c8 (2F int8 values in +-CQ). A *rotation of the code half leaves the model's
          function unchanged* (l2-normalised projection into a bilinear form, absorbed by C), so the coordinates
          are not a privileged basis: R^2 is still meaningful (orthogonal maps preserve SSE and SST alike) but
          top-k identity is not, it is recovery of one arbitrary coordinate pattern.
  heads   layer L's per-head activity |O_h| (H values, the L1 magnitude of each head's slice of the attention
          output). A head is an architectural unit, not a choice of coordinates, so no rotation argument applies
          and top-k identity means what it says. PR #162 also found heads the cleanest native units of this model
          (40 % one job, 20 % related) after sparse-dictionary features.

Source in both cases: the residual stream entering layer M > L. Ridge, fit on half the tokens, scored on the other.

Two controls, because the naive version of this measurement is wrong twice over:

  static   the same prediction for every token, from the training half's mean. Units are not used uniformly, so
           "always name the same ones" already scores well on top-k; only the margin over this is evidence.
  shuffled layer M's state for token t against layer L's target for a *different* token. Scores the marginal
           statistics alone, so it is the floor R^2 has to clear.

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
    """(x entering each layer, c8 per layer, |O_h| per layer) for one window (ffn_sparsity.py's ops, no tape)."""
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0)
    tr = IH.Trainer(c, par, yarn=yarn, yarn_t0=t0)
    D, dh = c.D, c.D // c.H
    x = IH.embed(tr.W8("E"), tr.e("E"), tok)
    xs, cs, hs, os_ = [], [], [], []
    for l in range(c.NL):
        xs.append(x)
        hq, ha, _ = IH.RT.inorm(x, tr.g(f"{l}.ga"), c.D0)
        qkv = IH.lin(hq, ha, tr.W8(f"{l}.qkv"), tr.e(f"{l}.qkv"), 20, IH.QKV_MAX)
        q = IH.rope(qkv[:, :D], c, getattr(tr, "tableq", tr.table))
        k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tr.table), c)
        v = IH.kv_quant(qkv[:, 2 * D:], c)
        o8, ao = IH.quant(IH.attend(q, k, v, c))
        os_.append(np.asarray(o8, I64))                                      # the raw attention output
        hs.append(np.abs(np.asarray(o8, I64)).reshape(-1, c.H, dh).sum(2))   # |O_h| per head
        xm = IH.lin(o8, ao, tr.W8(f"{l}.o"), tr.e(f"{l}.o"), 16, IH.I32MAX, res=x)
        mq, ma, _ = IH.RT.inorm(xm, tr.g(f"{l}.gm"), c.D0)
        p = IH.lin(mq, ma, tr.W8(f"{l}.xy"), tr.e(f"{l}.xy"), 16, IH.P_MAX)
        c8, ac, _ = IH.codes(p, c)
        cs.append(c8)
        xy, axy = IH.pair(c8, ac, c)
        x = IH.cube(xy, axy, tr.W8(f"{l}.C"), tr.e(f"{l}.C"), xm, c)
    xs.append(x)
    return xs, cs, hs, os_


t_start = time.time()
X, C8, HD, O8 = [], [], [], []
for i, w in enumerate(wins):
    xs, cs, hs, os_ = states(w)
    if i == 0:
        X, C8, HD, O8 = ([[] for _ in g] for g in (xs, cs, hs, os_))
    for v, a in zip(X, xs):
        v.append(a.astype(np.int32))
    for v, a in zip(C8, cs):
        v.append(a.astype(np.int16))
    for v, a in zip(HD, hs):
        v.append(a.astype(np.int32))
    for v, a in zip(O8, os_):
        v.append(a.astype(np.int16))
X, C8, HD, O8 = ([np.concatenate(v) for v in g] for g in (X, C8, HD, O8))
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


def r2(pred, true):
    ss = float(((true - true.mean(0)) ** 2).sum()) or 1.0
    return 1.0 - float(((true - pred) ** 2).sum()) / ss


def run(TGT, label, k):
    """The decay of recoverability with distance, for one target family."""
    def _mask(v):
        m = np.zeros(v.shape, bool)
        np.put_along_axis(m, np.argpartition(-np.abs(v), k - 1, axis=1)[:, :k], True, axis=1)
        return m

    def hit(pred, true):
        return (_mask(pred) & _mask(true)).sum(1).mean() / k

    static = {}
    for L in range(NL):
        tr_, te = TGT[L][:half].astype(np.float64), TGT[L][half:].astype(np.float64)
        static[L] = hit(np.broadcast_to(np.abs(tr_).mean(0), te.shape), te)
    rows = []
    for M in range(1, NL + 1):
        A, At, Lc = design(M)
        for L in range(M):
            te = TGT[L][half:].astype(np.float64)
            B = TGT[L][:half].astype(np.float64)
            W = np.linalg.solve(Lc.T, np.linalg.solve(Lc, A.T @ B))
            P = At @ W
            sh = np.random.default_rng(1).permutation(len(te))
            rows.append((L, M, r2(P, te), hit(P, te), r2(P[sh], te), hit(P[sh], te), static[L]))
        del A, At, Lc
    print()
    print(f"  {label}: recovering layer L's target from the stream at layer M > L  (top-{k} of {TGT[0].shape[1]})")
    print(f"  {'gap':>4} {'pairs':>6} {'R2':>8} {'top' + str(k):>8} {'static':>8} {'margin':>8} {'shuf R2':>9} {'shuf top':>9}")
    for g in range(1, NL + 1):
        sel = [r for r in rows if r[1] - r[0] == g]
        if not sel:
            continue
        q, tk = np.mean([r[2] for r in sel]), np.mean([r[3] for r in sel])
        sq, stk, st = np.mean([r[4] for r in sel]), np.mean([r[5] for r in sel]), np.mean([r[6] for r in sel])
        print(f"  {g:>4} {len(sel):>6} {q:8.3f} {100 * tk:7.1f}% {100 * st:7.1f}% {100 * (tk - st):+7.1f}pp "
              f"{sq:9.3f} {100 * stk:8.1f}%")
    far = [r for r in rows if r[0] == 0 and r[1] == NL]
    if far:
        L, M, q, tk, sq, stk, st = far[0]
        print(f"  layer 0 read off the final stream (gap {M}): R^2 {q:.3f}, top-{k} {100 * tk:.1f}% "
              f"against {100 * st:.1f}% static and {100 * stk:.1f}% shuffled")


run(C8, "CODES  (not a privileged basis: read R^2, not top-k)", min(TOPK, max(1, C8[0].shape[1] // 4)))
run(O8, "ATTN OUT  (raw, linear in the stream: the fair test of whether head information survives)",
    min(TOPK, max(1, O8[0].shape[1] // 4)))
run(HD, "HEADS |O_h|  (what a report would name, but a NORM: a linear probe cannot compute one, so a low R^2 "
        "here against a high one above is the probe's limit, not the model's)",
    max(1, min(TOPK, cfg.H // 4)))
print()
print(f"done in {time.time() - t_start:.1f} s")
