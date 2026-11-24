"""Per-head attention survey over real text: which heads could be decompiled to code (docs/head_survey.md).

The strategies of docs/wire_transformer_programs.md ("Soft attention: decompiling it exactly") applied as
measurements to every head of a trained model, over a sample of windows of a corpus:

- harden: the head is (nearly) hard attention to a position a short rule picks;
- fixed blend: its weights depend only on the distance to the query (plus a share on position 0);
- function of the inputs / content: its weights follow the content of the keys, in a few classes of key tokens;
- transcription (opaque here): none of the above at the thresholds.

Per layer and head, over the queries q >= min_query of every window (each window: seq_len tokens of the corpus):

- effective positions: exp(entropy) of each query's distribution and n90, the fewest positions holding 90% of its
  mass (means and quarter-octave histograms; medians / percentiles read from those);
- sharpness: the share of queries whose top position has >= 0.9 / >= 0.99 of the mass, the mean top mass;
- rules, each choosing one key position per query (position 0 where the rule has none: the head's default):
  sink (0), prev (q - 1), self (q), offset (q - k, the k in 2..max_offset with the most hits; measured on queries
  q >= k only), same (the most recent earlier occurrence of the query's token), induction (the position after it),
  set (the most recent key at or before q whose token is in the head's token set, below). fidelity = the share of queries where the rule's
  position has the row's largest probability (ties count: the integer probabilities can tie), fid_def the same over
  the queries where the rule has its own position (coverage: their share), mass = the mean probability on it;
- token set: the key tokens the head's mass concentrates on beyond chance: lift(t) = (mass on keys with token t + 1)
  / (Z u(t) + 1), u(t) what a uniform-over-the-past head would put there, Z = total mass / total u (key 0
  excluded: the sink is its own rule); the set is the fewest tokens with lift >= set_min_lift holding set_cov of the
  mass (at most set_max tokens);
- positional vs content: a fixed blend by offset fitted on separate calibration windows (`cal`): weights f(o)
  renormalized over the offsets a query has, f of the largest likelihood (fit_blend; a uniform head gives f = 1)
  ("offset"), or the same over keys >= 1 plus a constant share s0 on position 0 ("offset+sink"); tv = the mean total variation 1/2 sum_k |p(q, k) - model(q, k)|;
  positional = 1 - the smaller tv;
- token classes (an estimate): a fixed blend (offset or offset+sink, whichever fits better at that C) times a
  weight per key token class, w = exp(the class's mean log lift) of a weighted 1-D k-means of the calibration's log
  lifts (weights u) into C = 2, 4, 8, 16 classes; classes = the smallest C whose tv <= class_tv (1: the positional
  model already does). It sees only query-independent key
  preferences: a head whose choice depends on the query's content (same-token, induction) needs its rule instead.

Classification (THRESHOLDS; --thr NAME=VALUE): rule when the best rule's fidelity >= rule_fid and its mass >=
hard_mass (hardening keeps most of the head's output); else fixed-blend when positional >= positional; else content
when some C <= 16 reaches class_tv; else opaque.

    uv run python -m lens.head_survey --model RUN/step_NNNNN --data data/mix --seqs 256 --out runs/heads.json

Models: an integer hybrid checkpoint (its attention probabilities computed exactly: by the lens's tern forward,
lens/tern_forward.py's record-only site L.probs, or by the numpy reference tern/intref_hybrid.py, the forward without
the head; the integers of inspector.trace) or an integer transformer .npz (inspector.trace). --engine (else
LENS_ENGINE): tern (the default, auto) or numpy, the same probabilities.
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from ternary.corpus import read_tokens

THRESHOLDS = {
    "rule_fid": 0.9,       # rule: its position is the head's argmax on >= this share of the queries
    "hard_mass": 0.7,      # ... and gets >= this mean probability (hardening keeps most of the output)
    "positional": 0.9,     # fixed blend: 1 - tv of the offset model >= this
    "class_tv": 0.1,       # content: a positional x C-class model within this tv
    "set_cov": 0.8,        # token set: the tokens holding this share of the (non-sink) mass
    "set_max": 16,         # ... at most this many
    "set_min_lift": 2.0,   # ... each with at least this lift
    "max_offset": 64,      # offset rule: k in 2..max_offset
}
RULES = ("sink", "prev", "self", "same", "induction", "set")
ORDER = ("sink", "self", "prev", "offset", "same", "induction", "set")      # tie order of the best rule
CLASSES = (2, 4, 8, 16)
NB = 45                                         # quarter-octave bins of 1..2^11
EDGES = 2.0 ** (np.arange(NB + 1) / 4.0)
CATEGORIES = ("rule", "fixed-blend", "content", "opaque")


# ------------------------------------------------------------------ models: exact attention probabilities

def _tern(engine):
    """Whether the probabilities come from the tern forward (lens/patching.py engine_of: engine, else $LENS_ENGINE;
    auto is tern)."""
    from lens import patching as P
    return P.engine_of(None, engine) != "numpy"


class HybridModel:
    """An integer hybrid checkpoint: per layer (H, T, T) probabilities (Q15 / 2^15) of the reference forward: the
    tern forward's L.probs (engine tern / auto, the default) or the numpy reference's (engine numpy), the same."""

    def __init__(self, path, engine=None):
        from tern import intref_hybrid as IH
        from tern import intref_hybrid_decode as HD
        from chat.engine import hybrid_info
        self.IH = IH
        self.ref = None
        if _tern(engine):
            from lens import tern_forward as TF
            self.ref = TF.TernHybridRef(path)
            self.cfg = self.ref.cfg
            self.info = hybrid_info(str(path))
            self.L, self.H, self.V, self.max_len = self.cfg.NL, self.cfg.H, self.cfg.V, self.cfg.T
            return
        self.cfg, self.par = HD.load_params(str(path))
        self.W8 = {n: IH.w8(self.par[n]) for n, _, _ in IH.mat_names(self.cfg)}
        for n, _, _ in IH.mat_names(self.cfg):
            del self.par[n]                                         # (the int16 masters: only W8 is used)
        self.info = hybrid_info(str(path))
        self.L, self.H, self.V, self.max_len = self.cfg.NL, self.cfg.H, self.cfg.V, self.cfg.T
        self.tables, self.tri = {}, {}

    def attention(self, ids):
        if self.ref is not None:                    # the tern forward's L.probs (Q15 / 2^15: exact in float32)
            _, rec = self.ref.forward(np.asarray([ids], np.int64), keep=[f"{l}.probs" for l in range(self.L)],
                                      head=False)
            return [rec[f"{l}.probs"][0].astype(np.float32) / 2.0 ** 15 for l in range(self.L)]
        from tern import intref_train as RT
        IH, cfg, par, W8 = self.IH, self.cfg, self.par, self.W8
        T, D = len(ids), cfg.D
        c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0, NG=getattr(cfg, "NG", 0))
        if T not in self.tables:
            self.tables[T] = IH.ckpt_tables(cfg, T)
        table, tableq = self.tables[T]
        x = IH.embed(W8["E"], par["E.e"], np.asarray(ids, np.int64))
        # (a model with images adds lin(0 features) = 0 to the embedding: x unchanged)
        out = []
        for l in range(cfg.NL):
            hq, ha, _ = RT.inorm(x, par[f"{l}.ga"], c.D0)
            qkv = IH.lin(hq, ha, W8[f"{l}.qkv"], par[f"{l}.qkv.e"], 20, IH.QKV_MAX)
            tk, tq = IH.ckpt_layer_tables(cfg, T, l, (table, tableq))       # (rope_glob: its global heads')
            q = IH.q_quant(IH.rope(qkv[:, :D], c, tq), c, getattr(cfg, "qlevels", 0))
            k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tk), c)
            last = l == cfg.NL - 1
            v = None if last else IH.kv_quant(qkv[:, 2 * D:], c)
            P, O = self._heads(q, k, v, IH.ckpt_lcfg(cfg, c, l))
            out.append(P)
            if last:
                break
            O = IH.gate_of(W8.get(f"{l}.g"), par.get(f"{l}.g.e"), hq, ha, O, c.H)      # (the output gate)
            o8, ao = IH.quant(O)
            xm = IH.lin(o8, ao, W8[f"{l}.o"], par[f"{l}.o.e"], 16, IH.I32MAX, res=x)
            mq, ma, _ = RT.inorm(xm, par[f"{l}.gm"], c.D0)
            pp = IH.lin(mq, ma, W8[f"{l}.xy"], par[f"{l}.xy.e"], 16, IH.P_MAX)
            c8, ac, _ = IH.codes(pp, c)
            xy, axy = IH.pair(c8, ac, c)
            x = IH.cube(xy, axy, W8[f"{l}.C"], par[f"{l}.C.e"], xm, c)
        return out


    def _heads(self, q, k, v, c):
        """IH.probs and IH.attend one head at a time (the same integers; small temporaries): the probabilities
        (H, T, T) as floats and the attention output O (T, D) Q16 (None without v)."""
        IH, T, DH = self.IH, c.T, c.DH
        if getattr(c, "hw", None) is not None:                     # local heads (windows): the spec's own
            return IH.probs(q, k, c)[0].astype(np.float32) / 2.0 ** 15, None if v is None else IH.attend(q, k, v, c)
        if T not in self.tri:
            self.tri[T] = np.tril_indices(T)
        ti, tj = self.tri[T]                                       # the causal entries (row-major)
        rows = np.arange(T) * (np.arange(T) + 1) // 2              # where each row starts in them
        P = np.zeros((c.H, T, T), np.float32)                      # (Q15 / 2^15: exact in float32)
        O = None if v is None else np.empty((T, c.D), np.int64)
        p = np.zeros((T, T), np.int64)
        for h in range(c.H):
            sl = slice(h * DH, (h + 1) * DH)
            S = IH.rshr(IH.mm(q[:, sl], k[:, sl].T)[ti, tj] * IH.isq(DH), 23)
            mx = np.maximum.reduceat(S, rows)
            e = IH.R.iexp(S - mx[ti])
            Ss = np.add.reduceat(e, rows)                            # int64 sums: exact
            p[ti, tj] = ((e << 15) + (Ss[ti] >> 1)) // Ss[ti]
            P[h] = p / 2.0 ** 15
            if v is not None:
                O[:, sl] = IH.rshr(IH.mm(p, v[:, sl]), 11)
        return P, None if O is None else IH.clampc(O, IH.I32MAX)


class IntModel:
    """An integer transformer .npz (tern/intref.py): the probabilities of inspector.trace_int."""

    def __init__(self, path, engine=None):
        from chat.engine import RefBackend
        self.b = RefBackend(path)
        self.engine = "tern" if _tern(engine) else "numpy"
        self.info = self.b.info
        self.L, self.H, self.V, self.max_len = self.info["layers"], self.info["heads"], self.info["vocab"], \
            self.info["max_len"]

    def attention(self, ids):
        from lens import inspector as I
        return I.trace(self.b, list(ids), engine=self.engine).attn


def open_model(path, engine=None):
    from chat.engine import is_hybrid
    if is_hybrid(path):
        return HybridModel(path, engine)
    if str(path).endswith(".npz"):
        return IntModel(path, engine)
    raise ValueError(f"{path}: not an integer hybrid checkpoint (RUN/step_NNNNN with RUN/cfg.npy) or an integer "
                     "transformer .npz")


# ------------------------------------------------------------------ data

def token_file(data, split="valid"):
    p = Path(data)
    return p if p.is_file() else p / f"{split}.bin"


def windows(data, n, T, seed=0, split="valid"):
    """n windows of T tokens (n, T) at random starts (sorted) of a corpus's uint16 token file."""
    tok = read_tokens(token_file(data, split))
    if len(tok) < T:
        raise ValueError(f"{token_file(data, split)}: {len(tok)} tokens, fewer than one window of {T}")
    starts = np.sort(np.random.default_rng(seed).integers(0, len(tok) - T + 1, n))
    return np.stack([np.asarray(tok[s:s + T], np.int64) for s in starts])


# ------------------------------------------------------------------ detectors (per window)

def recent_same(ids):
    """(same, induction) targets (T,) and defined (T,): the most recent j < q with ids[j] == ids[q], and j + 1."""
    T = len(ids)
    last, same = {}, np.full(T, -1, np.int64)
    for q, t in enumerate(ids):
        t = int(t)
        if t in last:
            same[q] = last[t]
        last[t] = q
    d = same >= 0
    return np.where(d, same, 0), np.where(d, same + 1, 0), d


def recent_in_set(ids, member):
    """The most recent key j <= q whose token is a member (member: bool per token id) and defined (T,)."""
    ids = np.asarray(ids)
    inset = member[ids]
    j = np.maximum.accumulate(np.where(inset, np.arange(len(ids)), -1))
    return np.where(j >= 0, j, 0), j >= 0


def lift(mass, u, a=1.0):
    """Per token: (mass + a) / (Z u + a), Z = sum mass / sum u."""
    mass, u = np.asarray(mass, np.float64), np.asarray(u, np.float64)
    Z = mass.sum() / u.sum() if u.sum() > 0 else 0.0
    return (mass + a) / (Z * u + a)


def token_set(mass, u, cov=0.5, max_size=16, min_lift=2.0):
    """(ids, coverage, base share): the fewest tokens of lift >= min_lift, by mass, holding cov of the mass (at most
    max_size); coverage = their share of the mass, base = their share of u."""
    mass, u = np.asarray(mass, np.float64), np.asarray(u, np.float64)
    tot, utot = mass.sum(), u.sum()
    if tot <= 0 or utot <= 0:
        return [], 0.0, 0.0
    lf = lift(mass, u)
    order = [int(t) for t in np.argsort(-mass, kind="stable") if lf[t] >= min_lift and mass[t] > 0]
    ids, c = [], 0.0
    for t in order[:int(max_size)]:
        ids.append(t)
        c += mass[t] / tot
        if c >= cov:
            break
    return ids, float(mass[ids].sum() / tot) if ids else 0.0, float(u[ids].sum() / utot) if ids else 0.0


def kmeans1d(x, w, C, iters=50):
    """Weighted 1-D k-means: (centroids (C',), labels) with C' <= C distinct centroids, quantile-initialized."""
    x, w = np.asarray(x, np.float64), np.asarray(w, np.float64)
    if w.sum() <= 0:
        return np.zeros(1), np.zeros(len(x), np.int64)
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o]) / w.sum()
    cen = np.unique(x[o][np.searchsorted(cw, (np.arange(C) + 0.5) / C).clip(0, len(x) - 1)])
    for _ in range(iters):
        lab = np.abs(x[:, None] - cen[None, :]).argmin(1)
        s = np.bincount(lab, weights=w * x, minlength=len(cen))
        n = np.bincount(lab, weights=w, minlength=len(cen))
        new = np.where(n > 0, s / np.maximum(n, 1e-300), cen)
        if np.allclose(new, cen):
            break
        cen = new
    lab = np.abs(x[:, None] - cen[None, :]).argmin(1)
    return cen, lab


def fit_blend(prof, q0, k0=0, iters=100):
    """The fixed blend by offset of the largest likelihood (p(q, k) = f(q - k) / sum of f over q's offsets, keys k
    >= k0) given the summed probabilities prof (..., T) at each offset over the queries q >= q0 (of any number of
    windows): the fixed point f(o) = prof(o) / sum_{q >= max(o + k0, q0)} 1 / Z_q, Z_q = sum_{o' <= q - k0} f(o')."""
    prof = np.asarray(prof, np.float64)
    T = prof.shape[-1]
    f = np.ones_like(prof)
    valid = (np.arange(T) <= T - 1 - k0)
    for _ in range(iters):
        Z = np.cumsum(f, -1)                                   # Z[..., j] = sum_{o <= j} f(o): for q, j = q - k0
        inv = np.zeros_like(f)
        q = np.arange(T)
        j = q - k0
        ok = (q >= q0) & (j >= 0)
        inv[..., q[ok]] = 1.0 / np.maximum(Z[..., j[ok]], 1e-300)
        tail = np.cumsum(inv[..., ::-1], -1)[..., ::-1]         # tail[..., m] = sum_{q >= m} inv
        o = np.arange(T)
        den = tail[..., np.minimum(np.maximum(o + k0, q0), T - 1)] * ((o + k0) <= T - 1)
        new = np.where(den > 0, prof / np.maximum(den, 1e-300), 0) * valid
        new = new / max(new.max(), 1e-300) if new.ndim == 1 else new / np.maximum(new.max(-1, keepdims=True), 1e-300)
        if np.allclose(new, f, rtol=1e-9, atol=1e-12):
            f = new
            break
        f = new
    return f


class Geometry:
    """Index arrays of a window length T and the first query q0."""

    def __init__(self, T, q0, kmax):
        self.T, self.q0 = T, q0
        q = np.arange(q0, T)
        self.q = q
        self.off = (np.arange(T)[:, None] - np.arange(T)[None, :])             # q - k
        self.low = self.off >= 0
        self.low1 = self.low.copy()
        self.low1[:, 0] = False                                                # keys >= 1
        self.tq, self.tk = np.nonzero(self.low[q0:])                           # lower triangle of the queries
        self.toff = self.tq + q0 - self.tk
        o = np.arange(T)
        self.nA = (T - np.maximum(o, q0)).clip(0).astype(np.float64)          # queries with offset o available
        self.nB = self.nA - (o >= q0)                                          # ... at a key >= 1
        self.kmax = min(kmax, T - 1)
        self.offq = np.where(self.low, self.off, 0)[q0:]                       # (Q, T) offsets of the queries' keys
        self.lowq, self.low1q = self.low[q0:], self.low1[q0:]
        # u: what a uniform-over-the-past head puts on key k >= 1 (summed over the queries q >= max(k, q0))
        inv = np.zeros(T)
        inv[q0:] = 1.0 / (np.arange(q0, T) + 1)
        tail = np.cumsum(inv[::-1])[::-1]                                      # sum_{q >= k} inv
        self.ukey = np.concatenate([[0.0], tail[1:]])


# ------------------------------------------------------------------ the survey

class Survey:
    def __init__(self, L, H, V, T, q0=1, thr=None):
        assert 1 <= q0 < T, "min_query: 1 .. T - 1"
        self.L, self.H, self.V, self.T = L, H, V, T
        self.thr = {**THRESHOLDS, **(thr or {})}
        self.g = Geometry(T, q0, int(self.thr["max_offset"]))
        z = lambda *s: np.zeros((L, H) + s)                                    # noqa: E731
        self.n = 0                                                             # windows
        self.nq = 0                                                            # queries per head
        self.ent, self.eff, self.n90, self.top = z(), z(), z(), z()
        self.sh90, self.sh99 = z(), z()
        self.eff_hist, self.n90_hist, self.top_hist = z(NB), z(NB), z(10)
        self.hit, self.hit_def, self.mass, self.ndef = (z(len(RULES)) for _ in range(4))
        self.offhit = z(self.g.kmax + 1)
        self.prof = z(T)                                                       # sum of p at offset o
        self.p0 = z()                                                          # sum of p on key 0
        self.counts = np.zeros(T)                                              # nA per window, summed
        self.tokmass, self.u = z(V), np.zeros(V)
        self.tv = z(2 + 2 * len(CLASSES))              # offset, offset+sink, per class count: x offset, x offset+sink
        self.cal = None

    # ---------------------------------------------- calibration: the fixed blends and the token weights
    def calibrate(self, windows_attn):
        """windows_attn: iterable of (ids, [per layer (H, T, T)]). Fits the offset models, the token lifts, token sets
        and class weights on these windows (separate from the measured ones)."""
        L, H, V, T, g = self.L, self.H, self.V, self.T, self.g
        prof, profB, p0 = np.zeros((L, H, T)), np.zeros((L, H, T)), np.zeros((L, H))
        tm, u, nwin = np.zeros((L, H, V)), np.zeros(V), 0
        for ids, attn in windows_attn:
            nwin += 1
            ids = np.asarray(ids)
            np.add.at(u, ids[1:], g.ukey[1:])
            for l, A in enumerate(attn):
                for h in range(H):
                    a = np.asarray(A[h], np.float64)
                    pr = self._profile(a)
                    prof[l, h] += pr
                    pr[g.q0:] -= a[g.q0:, 0]                                  # key 0 is at offset q
                    profB[l, h] += pr
                    p0[l, h] += a[g.q0:, 0].sum()
                    tm[l, h] += self._tokmass(a, ids)
        if nwin == 0:
            raise ValueError("no calibration windows")
        mA = fit_blend(prof, g.q0, 0)
        mB = fit_blend(profB, g.q0, 1)
        s0 = p0 / (len(g.q) * nwin)
        member = np.zeros((L, H, V), bool)
        sets = [[None] * H for _ in range(L)]
        w = np.ones((L, H, len(CLASSES), V))
        t = self.thr
        for l in range(L):
            for h in range(H):
                ids_, cov, base = token_set(tm[l, h], u, t["set_cov"], t["set_max"], t["set_min_lift"])
                member[l, h, ids_] = True
                sets[l][h] = {"ids": ids_, "coverage": cov, "base": base}
                ll = np.log(lift(tm[l, h], u))
                for ci, C in enumerate(CLASSES):
                    cen, lab = kmeans1d(ll, u, C)
                    w[l, h, ci] = np.exp(np.clip(cen[lab], -20, 20))
        # (floored: no offset gets exactly 0, and no subnormal floats, which are slow)
        self.cal = {"windows": nwin, "mA": np.maximum(mA, 1e-9), "mB": np.maximum(mB, 1e-9), "s0": s0,
                    "member": member, "sets": sets, "w": w}
        return self.cal

    # ---------------------------------------------- pieces (one head: a (T, T); per head, so that every temporary is
    # small: large arrays are fresh pages from the OS at every allocation, which is slow)
    def _profile(self, a):
        """(T,): sum over the queries of p at offset o."""
        g = self.g
        return np.bincount(g.toff, weights=a[g.q0:][g.tq, g.tk], minlength=self.T)

    def _tokmass(self, a, ids):
        """(V,): the mass of the queries on the keys >= 1, by key token."""
        return np.bincount(np.asarray(ids)[1:], weights=a[self.g.q0:, 1:].sum(0), minlength=self.V)

    def _models(self, l, h, ids):
        """The model distributions (Q, T) of head (l, h) for the queries, one at a time: offset, offset+sink, then
        per class count C: offset x classes, offset+sink x classes."""
        g, c = self.g, self.cal
        RA = c["mA"][l, h][g.offq] * g.lowq
        yield RA / RA.sum(-1, keepdims=True)
        RB = c["mB"][l, h][g.offq] * g.low1q
        s0 = c["s0"][l, h]

        def withsink(R):
            P = R * ((1 - s0) / np.maximum(R.sum(-1, keepdims=True), 1e-300))
            P[:, 0] = s0
            return P

        yield withsink(RB)
        for ci in range(len(CLASSES)):
            wk = c["w"][l, h, ci][ids][None, :]
            RC = RA * wk
            yield RC / RC.sum(-1, keepdims=True)
            RC = RB * wk
            yield withsink(RC)

    # ---------------------------------------------- the measurements
    def add(self, ids, attn):
        """One window: ids (T,) and its per-layer (H, T, T) probabilities."""
        assert self.cal is not None, "calibrate first"
        g, T = self.g, self.T
        ids = np.asarray(ids, np.int64)
        assert len(ids) == T
        same, ind, dsame = recent_same(ids)
        Qi = np.arange(len(g.q))
        qs = g.q
        targets = [(np.zeros(len(qs), np.int64), np.ones(len(qs), bool)), (qs - 1, np.ones(len(qs), bool)),
                   (qs, np.ones(len(qs), bool)), (same[qs], dsame[qs]), (ind[qs], dsame[qs])]
        self.n += 1
        self.nq += len(qs)
        self.counts += g.nA
        np.add.at(self.u, ids[1:], g.ukey[1:])
        oq = [(Qi[qs >= o], qs[qs >= o] - o) for o in range(g.kmax + 1)]
        for l, A in enumerate(attn):
            for h in range(self.H):
                a = np.asarray(A[h], np.float64)
                aq = a[g.q0:]                                                  # (Q, T)
                mx = aq.max(-1)
                ismax = aq >= mx[:, None]
                ent = -(aq * np.log(np.where(aq > 0, aq, 1.0))).sum(-1)
                eff = np.exp(ent)
                srt = np.sort(aq, axis=-1)[:, ::-1]
                n90 = (np.cumsum(srt, -1) < 0.9 - 1e-9).sum(-1) + 1
                self.ent[l, h] += ent.sum()
                self.eff[l, h] += eff.sum()
                self.n90[l, h] += n90.sum()
                self.top[l, h] += mx.sum()
                self.sh90[l, h] += (mx >= 0.9).sum()
                self.sh99[l, h] += (mx >= 0.99).sum()
                self.eff_hist[l, h] += np.bincount(np.digitize(eff, EDGES[1:-1]), minlength=NB)
                self.n90_hist[l, h] += np.bincount(np.digitize(n90, EDGES[1:-1]), minlength=NB)
                self.top_hist[l, h] += np.bincount(np.minimum((mx * 10).astype(int), 9), minlength=10)
                ts = list(targets)
                mem = self.cal["member"][l, h]
                if mem.any():
                    t_, d_ = recent_in_set(ids, mem)
                    ts.append((t_[qs], d_[qs]))
                for ri, (tgt, d) in enumerate(ts):
                    hit = ismax[Qi, tgt]
                    self.hit[l, h, ri] += hit.sum()
                    self.hit_def[l, h, ri] += (hit & d).sum()
                    self.ndef[l, h, ri] += d.sum()
                    self.mass[l, h, ri] += aq[Qi, tgt].sum()
                for o, (qi, k) in enumerate(oq):
                    self.offhit[l, h, o] += ismax[qi, k].sum()
                self.prof[l, h] += self._profile(a)
                self.p0[l, h] += aq[:, 0].sum()
                self.tokmass[l, h] += self._tokmass(a, ids)
                for mi, P in enumerate(self._models(l, h, ids)):
                    P -= aq
                    self.tv[l, h, mi] += 0.5 * np.abs(P).sum()

    # ---------------------------------------------- the report
    def head(self, l, h, pieces=None):
        t, nq, g = self.thr, self.nq, self.g
        rules = {}
        for ri, r in enumerate(RULES):
            nd = self.ndef[l, h, ri]
            if r == "set" and not self.cal["member"][l, h].any():
                rules[r] = None
                continue
            rules[r] = {"fid": self.hit[l, h, ri] / nq, "fid_def": self.hit_def[l, h, ri] / nd if nd else None,
                        "coverage": nd / nq, "mass": self.mass[l, h, ri] / nq}
        nqo = np.array([(g.q >= o).sum() for o in range(g.kmax + 1)]) * self.n
        fo = self.offhit[l, h] / np.maximum(nqo, 1)
        if g.kmax >= 2:
            # the k whose position is the argmax on the most queries (not the best share: a k near T has only a few
            # queries q >= k, and one of them hitting position 0 = q - k gave a sink head "offset-(T - 1)", fid 1)
            k = int(2 + np.argmax(self.offhit[l, h, 2:]))
            rules["offset"] = {"k": k, "fid": float(fo[k]), "fid_def": float(fo[k]), "coverage": float(nqo[k] / nq),
                               "mass": float(self.prof[l, h, k] / max(self.counts[k], 1))}
        best = max((r for r in ORDER if rules.get(r)), key=lambda r: (rules[r]["fid"], -ORDER.index(r)))
        tv = self.tv[l, h] / nq
        tvA, tvB = float(tv[0]), float(tv[1])
        tvC = [float(min(tv[2 + 2 * i], tv[3 + 2 * i])) for i in range(len(CLASSES))]
        positional = 1 - min(tvA, tvB)
        classes = 1 if min(tvA, tvB) <= t["class_tv"] else next((C for C, x in zip(CLASSES, tvC) if x <= t["class_tv"]), None)
        b = rules[best]
        if b["fid"] >= t["rule_fid"] and b["mass"] >= t["hard_mass"]:
            cat = "rule"
        elif positional >= t["positional"]:
            cat = "fixed-blend"
        elif classes is not None:
            cat = "content"
        else:
            cat = "opaque"
        rname = f"offset-{rules['offset']['k']}" if best == "offset" else best
        label = {"rule": f"rule:{rname}", "fixed-blend": "fixed-blend", "content": f"content:{classes}",
                 "opaque": "opaque"}[cat]
        # the token set of the whole sample (for reading) and the calibration's (the set rule's)
        ids_, cov, base = token_set(self.tokmass[l, h], self.u, t["set_cov"], t["set_max"], t["set_min_lift"])
        lf = lift(self.tokmass[l, h], self.u)
        tot = self.tokmass[l, h].sum()

        def members(ids):
            ps = pieces(ids) if pieces and ids else [None] * len(ids)
            return [{"id": int(i), "piece": p, "share": float(self.tokmass[l, h, i] / tot) if tot else 0.0,
                     "lift": float(lf[i])} for i, p in zip(ids, ps)]

        cs = self.cal["sets"][l][h]
        return {
            "layer": l, "head": h, "category": cat, "label": label,
            "eff": {"mean": self.eff[l, h] / nq, "exp_mean_entropy": float(np.exp(self.ent[l, h] / nq)),
                    **pct(self.eff_hist[l, h]), "hist": self.eff_hist[l, h].astype(int).tolist()},
            "n90": {"mean": self.n90[l, h] / nq, **pct(self.n90_hist[l, h]),
                    "hist": self.n90_hist[l, h].astype(int).tolist()},
            "top_mass": self.top[l, h] / nq, "sharp90": self.sh90[l, h] / nq, "sharp99": self.sh99[l, h] / nq,
            "top_hist": self.top_hist[l, h].astype(int).tolist(),
            "sink_share": self.p0[l, h] / nq,
            "rules": rules, "best_rule": rname, "best_fid": b["fid"], "best_mass": b["mass"],
            "positional": {"score": positional, "tv_offset": tvA, "tv_offset_sink": tvB,
                           "model": "offset" if tvA <= tvB else "offset+sink"},
            "classes": {"estimate": classes, "tv": dict(zip(map(str, CLASSES), tvC))},
            "token_set": {"members": members(ids_), "size": len(ids_), "coverage": cov, "base": base,
                          "reached": cov >= t["set_cov"],
                          "lift": cov / base if base > 0 else None},
            "rule_set": {"members": members(cs["ids"]), "coverage_cal": cs["coverage"], "base_cal": cs["base"]},
        }

    def report(self, pieces=None):
        heads = [self.head(l, h, pieces) for l in range(self.L) for h in range(self.H)]
        heads = [{k: _py(v) for k, v in e.items()} for e in heads]
        counts = {c: sum(e["category"] == c for e in heads) for c in CATEGORIES}
        by_layer = [{c: sum(e["category"] == c and e["layer"] == l for e in heads) for c in CATEGORIES}
                    for l in range(self.L)]
        rules = {}
        for e in heads:
            if e["category"] == "rule":
                rules[e["best_rule"]] = rules.get(e["best_rule"], 0) + 1
        return {"layers": self.L, "heads_per_layer": self.H, "seq_len": self.T, "windows": self.n,
                "queries_per_head": self.nq, "min_query": self.g.q0, "calibration_windows": self.cal["windows"],
                "thresholds": self.thr, "classes_tried": list(CLASSES),
                "summary": {"counts": counts, "by_layer": by_layer, "rules": rules},
                "heads": heads}


def pct(hist, ps=(0.1, 0.5, 0.9)):
    """Percentiles read from a quarter-octave histogram (the bin's geometric middle)."""
    c = np.cumsum(hist)
    if c[-1] == 0:
        return {}
    mid = np.sqrt(EDGES[:-1] * EDGES[1:])
    mid[0] = 1.0
    out = {}
    for p in ps:
        b = int(np.searchsorted(c, p * c[-1]))
        out[f"p{int(p * 100)}"] = float(mid[min(b, NB - 1)])
    out["median"] = out.pop("p50")
    return out


def _py(v):
    if isinstance(v, dict):
        return {k: _py(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_py(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


# ------------------------------------------------------------------ markdown

def _f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def markdown(rep):
    t = rep["thresholds"]
    s = rep["summary"]
    out = [f"# Head survey: {rep.get('model', {}).get('model', '')}", "",
           f"{rep['windows']} windows of {rep['seq_len']} tokens ({rep.get('data', '')}), queries q >= "
           f"{rep['min_query']}: {rep['queries_per_head']} per head; calibration (offset models, token weights, "
           f"token sets) on {rep['calibration_windows']} other windows. "
           f"{rep.get('seconds', 0):.0f} s.", "",
           f"Thresholds: rule = best rule's fidelity >= {t['rule_fid']} and mass >= {t['hard_mass']}; fixed-blend = "
           f"positional >= {t['positional']}; content = a positional x C-class key model within tv "
           f"{t['class_tv']} (C <= 16, an estimate); else opaque.", "",
           "| category | heads |", "|---|---|"]
    out += [f"| {c} | {n} |" for c, n in s["counts"].items()]
    if s["rules"]:
        out += ["", "Rules: " + ", ".join(f"{r} {n}" for r, n in sorted(s["rules"].items(), key=lambda z: -z[1]))]
    out += ["", "| layer | " + " | ".join(CATEGORIES) + " |", "|---" * (len(CATEGORIES) + 1) + "|"]
    out += [f"| {l} | " + " | ".join(str(d[c]) for c in CATEGORIES) + " |" for l, d in enumerate(s["by_layer"])]
    out += ["", "Per head: eff = mean exp(entropy) (median), n90 = mean positions for 90% of the mass, sharp = "
            "share of queries with top mass >= 0.9 / 0.99, best rule (fidelity / mass), positional = 1 - tv of "
            "the offset model, classes = key-token classes for tv <= class_tv (estimate), token set = top members "
            "(share of the mass; shown when it holds set_cov).", "",
            "| L | H | label | eff | n90 | sharp .9/.99 | sink | best rule | fid / mass | positional | classes "
            "(tv@16) | token set |", "|---" * 12 + "|"]
    for e in rep["heads"]:
        ts = e["token_set"]
        mem = ", ".join(f"`{_piece(m)}` {m['share']:.2f}" for m in ts["members"][:4])
        if ts["size"] and ts["coverage"] >= t["set_cov"]:
            mem = f"{ts['size']} tok, cov {ts['coverage']:.2f} (base {ts['base']:.2f}): {mem}"
        else:
            mem = "-"                                  # no small set holds set_cov of the mass (the JSON has it)
        cl = e["classes"]["estimate"]
        out.append(f"| {e['layer']} | {e['head']} | {e['label']} | {e['eff']['mean']:.1f} "
                   f"({e['eff'].get('median', 0):.1f}) | {e['n90']['mean']:.1f} | {e['sharp90']:.2f} / "
                   f"{e['sharp99']:.2f} | {e['sink_share']:.2f} | {e['best_rule']} | {e['best_fid']:.2f} / "
                   f"{e['best_mass']:.2f} | {e['positional']['score']:.2f} | {cl if cl else '>16'} "
                   f"({e['classes']['tv']['16']:.2f}) | {mem} |")
    return "\n".join(out) + "\n"


def _piece(m):
    p = m["piece"] if m["piece"] is not None else f"#{m['id']}"
    return p.replace("\n", "\\n").replace("|", "\\|").replace("`", "'")


# ------------------------------------------------------------------ driver

def survey(model, data, seqs=256, seq_len=None, cal=None, min_query=1, seed=0, split="valid", thr=None,
           tokenizer=None, log=None, engine=None):
    """Run the survey: the report (dict). engine: the forward that computes the probabilities (open_model)."""
    t0 = time.perf_counter()
    m = open_model(model, engine) if isinstance(model, (str, Path)) else model
    T = int(seq_len or m.max_len)
    if T > m.max_len:
        raise ValueError(f"seq_len {T} > the model's context {m.max_len}")
    ncal = int(cal if cal is not None else max(4, min(32, seqs // 8)))
    W = windows(data, seqs + ncal, T, seed, split)
    order = np.random.default_rng(seed + 1).permutation(len(W))
    calw, mainw = W[order[:ncal]], W[order[ncal:]]
    S = Survey(m.L, m.H, m.V, T, min_query, thr)
    fwd = [0.0]

    def run(ws, what):
        for i, ids in enumerate(ws):
            t = time.perf_counter()
            a = m.attention(ids)
            fwd[0] += time.perf_counter() - t
            if log and (i % 10 == 0 or i == len(ws) - 1):
                log(f"{what} {i + 1}/{len(ws)}  {time.perf_counter() - t0:.0f} s")
            yield ids, a

    S.calibrate(run(calw, "calibration"))
    for ids, a in run(mainw, "survey"):
        S.add(ids, a)
    pieces = None
    tok = tokenizer
    if tok is None:
        from chat.engine import run_tokenizer
        tok = run_tokenizer(model) if isinstance(model, (str, Path)) else None
        if tok is None and Path(data).is_dir() and (Path(data) / "tokenizer.json").exists():
            tok = Path(data) / "tokenizer.json"
    if tok is not None:
        from ternary.tokens import Tokenizer
        pieces = Tokenizer(tok).pieces
    rep = S.report(pieces)
    total = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rep.update(model=m.info, data=str(token_file(data, split)), tokenizer=str(tok) if tok else None, seed=seed,
               seconds=total, forward_seconds=fwd[0],
               peak_rss_mb=rss / (1 << 20) if sys.platform == "darwin" else rss / 1024)
    return rep


def write(rep, out):
    out = Path(out)
    base = out.with_suffix("") if out.suffix in (".json", ".md") else out
    base.parent.mkdir(parents=True, exist_ok=True)
    Path(str(base) + ".json").write_text(json.dumps(rep, indent=1))
    Path(str(base) + ".md").write_text(markdown(rep))
    return Path(str(base) + ".json"), Path(str(base) + ".md")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m lens.head_survey", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="RUN/step_NNNNN (integer hybrid) or an integer transformer .npz")
    ap.add_argument("--data", required=True, help="a corpus directory (its SPLIT.bin) or a uint16 token file")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--seqs", type=int, default=256, help="windows measured")
    ap.add_argument("--seq-len", type=int, default=None, help="tokens per window (default: the model's context)")
    ap.add_argument("--cal", type=int, default=None, help="calibration windows (default max(4, min(32, seqs/8)))")
    ap.add_argument("--min-query", type=int, default=1, help="first query position measured")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--engine", default=None, choices=("tern", "numpy", "auto"),
                    help="the forward: tern (lens/tern_forward.py) or numpy (default: LENS_ENGINE, else tern)")
    ap.add_argument("--tokenizer", default=None, help="default: the run's tokenizer.json, else DATA/tokenizer.json")
    ap.add_argument("--thr", action="append", default=[], metavar="NAME=VALUE",
                    help="override a threshold: " + ", ".join(THRESHOLDS))
    ap.add_argument("--out", default="head_survey.json", help="writes OUT.json and OUT.md")
    a = ap.parse_args(argv)
    thr = {}
    for kv in a.thr:
        k, v = kv.split("=", 1)
        if k not in THRESHOLDS:
            ap.error(f"unknown threshold {k!r}")
        thr[k] = float(v)
    rep = survey(a.model, a.data, a.seqs, a.seq_len, a.cal, a.min_query, a.seed, a.split, thr, a.tokenizer,
                 log=lambda s: print(s, file=sys.stderr, flush=True), engine=a.engine)
    j, md = write(rep, a.out)
    s = rep["summary"]["counts"]
    print(f"{rep['layers'] * rep['heads_per_layer']} heads: " + ", ".join(f"{c} {n}" for c, n in s.items()) +
          f"  ({rep['seconds']:.0f} s, forward {rep['forward_seconds']:.0f} s, peak {rep['peak_rss_mb']:.0f} MB)")
    print(f"wrote {j} and {md}")


if __name__ == "__main__":
    main()
