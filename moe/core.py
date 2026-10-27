"""Upcycling a dense hybrid checkpoint into a mixture of experts (docs/next_pretraining.md).

Every expert starts as a copy of the trained FFN cube, so at the moment of conversion the model computes
the same function whatever the router does. That is what makes the conversion free: no capability is lost
and the experts only diverge once trained, exactly as grow/ adds depth or width without changing the
function (docs/grow.md).

Exactness has one requirement, measured in scripts/research/moe_split.py: the scale, the rounding and the
residual are applied ONCE after the experts are summed. Round each expert's own output and every layer
differs by 2-5 units. This module keeps the accumulate / scale split that tern/intref_hybrid.py's cube()
and the GPU's cube_epi already have.

Routing:
  k=1  the top expert runs, its gate is 1. Exact, and compute per token is unchanged -- which is the whole
       point of experts. But a hard argmax passes no gradient, so the router can only be moved by the
       balancing bias and never learns task-relevant routing.
  k=2  the top two run with gates normalised to sum to 1. Identical experts then give
       sum_e g_e FFN(x) = FFN(x), so upcycling is still exact, and the gates carry a gradient once the
       experts differ. The cost is two cubes per token instead of one.

Balancing is a per-expert bias on the router scores, nudged by usage (DeepSeek's scheme rather than an
auxiliary loss: no extra gradient, and it suits an integer pipeline). It is also what breaks the symmetry
at conversion -- with identical experts the router's gradient is exactly zero, so something has to move
the experts apart before the loss can tell them apart.
"""
import numpy as np

from tern import intref_hybrid as IH

I64 = np.int64
GATE_Q = 1 << 16          # gates in Q16: g1 + g2 == GATE_Q exactly for k=2


def router_init(D, NE, seed=0):
    """A small int8 router, NE x D. Random: with identical experts the choice cannot change the output,
    so any initialisation is exact, and the balancing bias moves it from there."""
    return np.random.default_rng(seed).integers(-127, 128, (NE, D)).astype(I64)


def route(h8, R, bias, k):
    """Scores h8 @ R^T + bias, then the top k. Returns (idx (N,k), gates (N,k) in Q16).

    Ties go to the lowest expert index, so routing is deterministic and a rerun reproduces it.
    For k=1 the gate is exactly GATE_Q, which is what keeps upcycling exact.
    """
    s = IH.mm(np.asarray(h8, I64), np.asarray(R, I64).T) + np.asarray(bias, I64)[None, :]
    if k == 1:
        idx = np.argmax(s, axis=1)[:, None]
        return idx, np.full_like(idx, GATE_Q)
    # top-2 by score; the gates split GATE_Q by the integer score gap, so they sum to GATE_Q exactly
    order = np.argsort(-s, axis=1, kind="stable")[:, :2]
    top = np.take_along_axis(s, order, axis=1)
    d = (top[:, 0] - top[:, 1]).astype(I64)                  # >= 0
    # a bounded, monotone split: the wider the gap the more weight the winner takes
    w0 = GATE_Q - (GATE_Q // 2) * GATE_Q // (GATE_Q + d)     # in [GATE_Q/2, GATE_Q)
    return order, np.stack([w0, GATE_Q - w0], axis=1)


def cube_moe(xy, axy, experts, scales, xm, cfg, idx, gates):
    """The cube as a mixture: each token's chosen experts, gated, summed, THEN one scale / round / residual.

    The gate multiplies the accumulator, not the rounded output, so k=2 with identical experts is exact:
    (g1 + g2) * acc >> 16 == acc when g1 + g2 == GATE_Q.
    """
    N, k = idx.shape
    a2 = IH.rshr(axy * IH.sqd(cfg.D0), 14)
    y = np.zeros((N, cfg.D), I64)
    for e in range(len(experts)):
        mult = IH.rshr(a2[:, None] * np.asarray(scales[e], I64)[None, :], 34)
        for j in range(k):
            m = idx[:, j] == e
            if not m.any():
                continue
            acc = IH.mm(xy[m], np.asarray(experts[e]).T)     # gather -> GEMM -> scatter
            y[m] += IH.rshr(acc * mult[m] * gates[m, j][:, None], 16)
    return IH.clampc(np.asarray(xm, I64) + IH.clampc(IH.rshr(y, 22), IH.I32MAX), IH.I32MAX)


def balance_step(bias, counts, target, rate=1):
    """DeepSeek-style balancing: nudge each expert's bias against its usage. No auxiliary loss, so no
    extra gradient path -- and it is what pulls identical experts apart at conversion, when the router's
    own gradient is exactly zero by symmetry."""
    return np.asarray(bias, I64) - rate * np.sign(np.asarray(counts, I64) - target)


def upcycle(par, cfg, NE, k=1, seed=0):
    """A dense parameter dict -> an expert one: NE copies of each layer's cube, plus a router and bias."""
    out = dict(par)
    for l in range(cfg.NL):
        C, e = par[f"{l}.C"], par[f"{l}.C.e"]
        # expert 0 stays at the dense cube's own name and index (mi(l, 3)); 1..NE-1 are the appended block
        for i in range(1, NE):
            out[f"{l}.C.{i}"] = C.copy()
            out[f"{l}.C.{i}.e"] = e.copy()
        # the router is an ordinary matrix to the trainer: an int16 master (NE x D) whose int8 copy the
        # kernel reads, and row scales that carry the balancing bias (one per expert, 0 at conversion)
        out[f"{l}.rt"] = (router_init(cfg.D, NE, seed + l) << 8).astype(np.int16)
        out[f"{l}.rt.e"] = np.zeros(NE, I64)
    return out


# ---------------------------------------------------------------- backward
#
# The same rule as the forward: accumulate per expert, scale and round ONCE on the sum. lin_dw cannot be
# called per expert as it stands, for two reasons, and both would silently break the sum:
#
#   - it chooses the error quantizer's shift k and scale M from the maximum over the tokens it is given,
#     so each expert would pick its own (the effect scripts/research/gradq.py measured for shards);
#   - its stochastic-rounding draw is indexed by a token's POSITION in the array it is handed, so
#     gathering tokens per expert would give them different draws than the dense pass.
#
# So the scales are chosen once over all tokens, the draw is indexed by each token's original row, and
# each expert returns its raw integer accumulator. Then sum_e G_e is exactly the dense G.

from tern import intref_bwd as B


def dw_scales(dY, a):
    """The per-output-channel shift and scale lin_dw would choose, over ALL tokens."""
    u = np.asarray(dY, I64) * np.asarray(a, I64)[:, None]
    k = np.maximum(IH.bitlen(np.abs(u).max(axis=0)) - IH.W_BITS, 0)
    return k, np.maximum(np.abs(IH.rshr(u, k[None, :])).max(axis=0), 1)


def dw_acc(dY, a, X8, seed, ctr, k, M, rows):
    """One expert's raw gradient accumulator over its tokens: q^T X8, with the global scales and the
    draw indexed by each token's original row. Additive, so the experts' accumulators sum to the dense one."""
    u = IH.rshr(np.asarray(dY, I64) * np.asarray(a, I64)[:, None], k[None, :])
    n = u.shape[1]
    v = np.abs(u) * 127
    q0 = v // M[None, :]
    rem = v - q0 * M[None, :]
    idx = np.asarray(rows, I64)[:, None] * n + np.arange(n, dtype=I64)[None, :]
    r = B.rnd32(idx, B.prng_key(seed, ctr))
    q = np.sign(u) * (q0 + (r * M[None, :] < (rem << 32)))
    return IH.mm(q.T, np.asarray(X8, I64))


def dw_finish(G, M, A, k, cube_sqd=0):
    """lin_dw's tail, applied once to a summed accumulator: the channel scale, the shift, the divide."""
    Mc = IH.rshr(M * cube_sqd, 14) if cube_sqd else M
    z = np.asarray(G, I64) * Mc[:, None]
    sh = k + IH.F_GW - A - 24
    z = np.where(sh[:, None] >= 0, np.clip(z, -(1 << 50), 1 << 50) << np.maximum(sh, 0)[:, None],
                 IH.rshr(z, np.maximum(-sh, 0)[:, None]))
    return np.clip(B.rdivs(z, 127), -IH.I32MAX, IH.I32MAX)


def router_grad(dy, outs, idx, gates, h8, k):
    """The router's gradient. dL/dg_j = <dy, expert_j(x)>; the gates split GATE_Q by the score gap, so
    dL/d(gap) follows, then the scores are h8 @ R^T.

    At conversion this is exactly zero, and that is not a bug: identical experts give identical
    <dy, expert(x)> for every j, so the gate derivatives cancel. The balancing bias is what has to pull
    the experts apart before the loss can tell them apart.
    """
    N, kk = idx.shape
    if kk == 1:
        return np.zeros((0, 0), I64), np.zeros(N, I64)      # hard argmax: no path from the loss
    g = np.stack([np.einsum("nd,nd->n", np.asarray(dy, I64), np.asarray(outs[j], I64)) for j in range(kk)])
    dgap = (g[0] - g[1])                                     # dL/dw0 - dL/dw1, up to the monotone split
    ds = np.zeros((N, 0), I64)
    return ds, dgap
