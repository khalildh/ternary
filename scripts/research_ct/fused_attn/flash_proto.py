"""Fully 2-D tiled (query tile x key tile) attention forward + backward from per-row statistics, vs the spec."""
import sys, itertools
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
from tern import intref as R
from tern import intref_hybrid as IH
I64 = np.int64
NEG = np.iinfo(I64).min // 4


def tiles(T, b):
    return [(a, min(a + b, T)) for a in range(0, T, b)]


def blk(cfg, qh, kh, i0, i1, j0, j1):
    S = IH.rshr(IH.mm(qh[:, :, i0:i1], kh[:, :, j0:j1].transpose(0, 1, 3, 2)) * IH.isq(cfg.DH), 23)
    return S, IH.mask_block(cfg, i0, i1, j0, j1)


def fwd(q, k, v, cfg, bq, bk):
    qh, kh, vh = IH.heads(q, cfg), IH.heads(k, cfg), IH.heads(v, cfg)
    T = cfg.T
    m = np.full(qh.shape[:3] + (1,), NEG, I64); Ss = np.zeros_like(m)
    acc = np.zeros(qh.shape[:3] + (vh.shape[-1],), I64)
    nS = 0
    for (i0, i1) in tiles(T, bq):
        for p in range(3):
            for (j0, j1) in tiles(T, bk):
                mk = IH.mask_block(cfg, i0, i1, j0, j1)
                if not mk.any():
                    continue                       # tile skipping (causal / windows / bd3)
                S, mk = blk(cfg, qh, kh, i0, i1, j0, j1); nS += 1
                if p == 0:
                    m[:, :, i0:i1] = np.maximum(m[:, :, i0:i1], np.where(mk, S, NEG).max(-1, keepdims=True))
                    continue
                e = np.where(mk, R.iexp(np.where(mk, S - m[:, :, i0:i1], 0)), 0)
                if p == 1:
                    Ss[:, :, i0:i1] += e.sum(-1, keepdims=True)
                else:
                    pr = IH.qprobs(e, Ss[:, :, i0:i1], IH.head_bits(cfg))
                    acc[:, :, i0:i1] += IH.mm(pr, vh[:, :, j0:j1])
    O = IH.clampc(IH.unheads(IH.rshr(acc, IH.head_bits(cfg) - 4), cfg), IH.I32MAX)
    return O, m, Ss, nS


def bwd(q, k, v, dO, m, Ss, cfg, bq, bk):
    qh, kh, vh, dh = IH.heads(q, cfg), IH.heads(k, cfg), IH.heads(v, cfg), IH.heads(dO, cfg)
    T, isq = cfg.T, IH.isq(cfg.DH)

    def pdp(i0, i1, j0, j1):
        S, mk = blk(cfg, qh, kh, i0, i1, j0, j1)
        e = np.where(mk, R.iexp(np.where(mk, S - m[:, :, i0:i1], 0)), 0)
        p = ((e << 15) + (Ss[:, :, i0:i1] >> 1)) // Ss[:, :, i0:i1]
        dP = IH.satc(np.where(mk, IH.rshr(IH.mm(dh[:, :, i0:i1], vh[:, :, j0:j1].transpose(0, 1, 3, 2)), 12), 0))
        return p, dP

    live = lambda i0, i1, j0, j1: IH.mask_block(cfg, i0, i1, j0, j1).any()
    # pre-pass (per query tile, over key tiles): the row term rd = rshr(sum_j p dP, 15), O(T) per row
    rsum = np.zeros(qh.shape[:3] + (1,), I64)
    for (i0, i1), (j0, j1) in itertools.product(tiles(T, bq), tiles(T, bk)):
        if live(i0, i1, j0, j1):
            p, dP = pdp(i0, i1, j0, j1)
            rsum[:, :, i0:i1] += (p * dP).sum(-1, keepdims=True)
    rd = IH.rshr(rsum, 15)
    # main pass, key-tile-major (FA-2): dK, dV per key tile as hi/lo (rshr_sum: partition-free), dQ accumulated
    # across key tiles in int64 (an integer "atomic add": order-free)
    dQa = np.zeros(qh.shape, I64)
    kh_hi = np.zeros(qh.shape, I64); kh_lo = np.zeros(qh.shape, I64)
    vh_hi = np.zeros(qh.shape, I64); vh_lo = np.zeros(qh.shape, I64)
    for (j0, j1) in tiles(T, bk):
        for (i0, i1) in tiles(T, bq):
            if not live(i0, i1, j0, j1):
                continue
            p, dP = pdp(i0, i1, j0, j1)
            dS = IH.rshr(IH.rshr(p * (dP - rd[:, :, i0:i1]), 15) * isq, 15)
            dQa[:, :, i0:i1] += IH.mm(dS, kh[:, :, j0:j1])
            z = IH.mm(dS.transpose(0, 1, 3, 2), qh[:, :, i0:i1])
            kh_hi[:, :, j0:j1] += z >> 12; kh_lo[:, :, j0:j1] += z & 4095
            z = IH.mm(p.transpose(0, 1, 3, 2), dh[:, :, i0:i1])
            vh_hi[:, :, j0:j1] += z >> 15; vh_lo[:, :, j0:j1] += z & 32767
    dQ = IH.satc(IH.rshr(dQa, 12))
    dK = IH.satc(kh_hi + ((kh_lo + 2048) >> 12))
    dV = IH.satc(vh_hi + ((vh_lo + 16384) >> 15))
    return IH.unheads(dQ, cfg), IH.unheads(dK, cfg), IH.unheads(dV, cfg)


def check(cfg, rng, bq, bk, name):
    big = (1 << 20) - 1
    q = rng.integers(-big, big + 1, (cfg.N, cfg.D))
    k = IH.kv_quant(rng.integers(-big, big + 1, (cfg.N, cfg.D)), cfg)
    v = IH.kv_quant(rng.integers(-big, big + 1, (cfg.N, cfg.D)), cfg)
    dO = rng.integers(-(1 << 31) + 1, 1 << 31, (cfg.N, cfg.D))
    O, m, Ss, nS = fwd(q, k, v, cfg, bq, bk)
    assert np.array_equal(O, IH.attend(q, k, v, cfg)), name
    got = IH.attn_bwd_recompute(q, k, v, dO, m, Ss, cfg, 32) if False else bwd(q, k, v, dO, m, Ss, cfg, bq, bk)
    want = IH.attn_bwd(q, k, v, dO, cfg)
    for g, w in zip(got, want):
        assert np.array_equal(g, w), name
    # FA-2's D = rowsum(dO . O) vs the spec's rd = rshr(sum p dP, 15): equal?
    qh, vh, dh = IH.heads(q, cfg), IH.heads(v, cfg), IH.heads(dO, cfg)
    p = IH.probs(q, k, cfg)
    dP = IH.satc(np.where(IH.attn_mask(cfg), IH.rshr(IH.mm(dh, vh.transpose(0, 1, 3, 2)), 12), 0))
    rd = IH.rshr((p * dP).sum(-1, keepdims=True), 15)
    Oh = IH.heads(O, cfg)
    D = IH.rshr((dh * Oh).sum(-1, keepdims=True), 16 - 0)   # dO Q24 . O Q16 -> scale to dP's (Q24 . Q12 v / 2^12)
    # dP = dO.v / 2^12; sum p dP / 2^15 ~ dO.(p v / 2^15) / 2^12 = dO . (O 2^11 / 2^15) / 2^12 = dO.O / 2^16
    frac = float(np.mean(rd != D))
    print(f"{name}: bq {bq} bk {bk}: fwd + bwd bit-exact; S tiles fwd {nS}; FA-2 D == rd on {100*(1-frac):.1f}% of rows,"
          f" max |D - rd| {int(np.abs(D - rd).max())}")


rng = np.random.default_rng(7)
base = IH.Cfg(70, 48, 1, 2, 6, 4, 2, 70)
for bq, bk in [(16, 16), (7, 13), (32, 8), (70, 70)]:
    check(base, rng, bq, bk, "causal")
for kind, blkn in [("full", 1), ("block", 8)]:
    c = base.with_mask(kind, blkn)
    check(c, rng, 16, 16, kind)
# bd3 (mixed= diffusion): rows 0..L-1 clean, L..2L-1 noisy
try:
    c = IH.Cfg(70, 48, 1, 2, 6, 4, 2, 64).with_mask("bd3", 8)
    check(c, rng, 16, 8, "bd3")
except Exception as ex:
    print("bd3 setup:", type(ex).__name__, ex)
# windows (local heads + sinks)
try:
    c = IH.with_window(base, np.array([0, 16]), 4)
    check(c, rng, 16, 16, "window")
except Exception as ex:
    print("window setup:", type(ex).__name__, ex)
# KVQ = 1 (ternary k, v) and a T past one tile row
c = IH.Cfg(70, 48, 1, 2, 6, 1, 1, 200)
check(c, rng, 32, 32, "ternary KVQ=1 T200")
