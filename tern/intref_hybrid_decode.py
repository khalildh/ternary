"""Incremental decoding of the integer-only hybrid (tern/intref_hybrid.py): the spec of examples/hybrid_int_decode.tern.

One token per step and row, with a cache of the quantized keys and values: per layer, position and head the levels
n (int8, -L..L for KVQ = L; L = 1: the trits sign(k^)) and the scale s with k^ = s n (Q12, < 2^20; the largest |n| of
a nonzero head vector is L, so s = max |k^| / L), the same for v^. The step computes
row t of the training forward (tern/intref_hybrid.py Trainer.forward) exactly: every op of the forward is per row
except attention, and there q . k^_j = s_j (q . sign(k^_j)) and sum_j p_j v^_j = sum_j (p_j s_j) sign(v^_j) are the
same integers. So the logits of a prompt equal the training forward's, position by position (tests/test_hybrid_decode.py).

Sampling is integer too (no float after loading): temperature tq in Q16 (0: greedy, the first maximum), top-k
(0: all): the k largest logits (ties in index order), weights w = rshr(iexp(floor(((l - l_max) << 16) / tq)), 10)
(Q20), S = sum w, u = (r S) >> 24 with r = rand32's 32-bit draw >> 8 (element `row` of the counter-based PRNG,
key prng_key(seed, ctr), ctr = the position of the drawn token), the token is the first whose running sum of w
exceeds u.

Block diffusion (a checkpoint trained with mixed=, docs/diffusion.md): generate_diffusion, blocks of dblock positions
over the cache, each filled in dsteps steps that unmask the most confident positions (sample_conf).

CLI: uv run python -m tern.intref_hybrid_decode RUN/step_NNNNN --ids 0,1,2 --n 20 [--temp 52429 --top-k 40 --seed 1]
     [--sparse THR.npy] [--diffusion --dblock 16 --dsteps 4 --mask-id 8]
"""

import math
import os

import numpy as np

from . import intref as R
from . import intref_bwd as B
from . import intref_hybrid as H
from . import intref_train as RT
from . import intref_sparse as SP

I64 = np.int64


def load_params(d, cfg=None):
    """Parameters of a checkpoint directory (examples/hybrid_int_train.tern save_state): {name: P, name.e: e, gains}."""
    if cfg is None:
        cfg = H.Cfg.load(os.path.dirname(os.path.abspath(d)))
    cfg.yarn = rope_of(d)               # a YaRN fine-tune's (L, T0), (0, 0) without rope.npy: H.ckpt_tables, H.yarn_kw
    cfg.groups = load_groups(d) if getattr(cfg, "NG", 0) else None   # a two-level head's map (H.ckpt_kw)
    cfg.qlevels = qlevels_of(d)         # quantized queries (qlevels.npy; 0: none): H.ckpt_kw
    cfg.window = window_of(d)           # local / global attention (window.npy; None: all global): H.ckpt_kw, ckpt_lcfg
    cfg.ropeint = ropeint_of(d)         # 1: the integer RoPE tables (default), 0: libm's (ropeint.npy = [0])
    cfg.rope_glob = rope_glob_of(d)     # the global heads' RoPE (rope_glob.npy; (0, 10000): the run's tables)
    cfg.codegate = codegate_of(d)       # the sparse gate on the codes (codegate.npy; None: off): Decoder, train_logits
    par = {}
    for n, _, _ in H.mat_names(cfg):
        par[n] = np.load(os.path.join(d, n + ".npy")).astype(I64)
        par[n + ".e"] = np.load(os.path.join(d, n + ".e.npy")).astype(I64)
    for n in H.gain_names(cfg):
        par[n] = np.load(os.path.join(d, n + ".npy")).astype(I64)
    return cfg, par


def load_groups(d):
    """A two-level checkpoint's token -> group map (tern/intref_head2.py): d/groups.npy, else its run's."""
    for f in (os.path.join(d, "groups.npy"), os.path.join(os.path.dirname(os.path.abspath(d)), "groups.npy")):
        if os.path.exists(f):
            return np.load(f).astype(I64)
    raise FileNotFoundError(f"{d}: a two-level head without groups.npy")


def rope_of(d):
    """A YaRN fine-tune's RoPE (examples/hybrid_int_train.tern rope=yarn): (L, T0) from rope.npy = [T0, L] in the
    checkpoint directory d or its run directory, as examples/hybrid_int_gen.tern and the trainer's eval read it;
    (0, 0) without one (the plain table). Pass them on as yarn=L, yarn_t0=T0 (Decoder, H.Trainer, train_logits)."""
    d = os.path.abspath(str(d))
    for f in (os.path.join(d, "rope.npy"), os.path.join(os.path.dirname(d), "rope.npy")):
        if os.path.exists(f):
            t0, L = (int(x) for x in np.load(f).reshape(-1)[:2])
            if t0 > 0:
                return L, t0
    return 0, 0


def qlevels_of(d):
    """A run trained with quantized queries (examples/hybrid_int_train.tern qlevels=L): L from qlevels.npy = [L] in the
    checkpoint directory d or its run directory (the checkpoint's first), as examples/hybrid_int_gen.tern reads it; 0
    without one. Pass it on as qlevels=L (Decoder, H.Trainer, train_logits)."""
    d = os.path.abspath(str(d))
    for f in (os.path.join(d, "qlevels.npy"), os.path.join(os.path.dirname(d), "qlevels.npy")):
        if os.path.exists(f):
            return int(np.load(f).reshape(-1)[0])
    return 0


def ropeint_of(d):
    """Which RoPE tables a run uses: 1 the integer ones (tern/intref_rope.py; the default, also without a file), 0 libm's
    (machine-dependent; examples/hybrid_int_train.tern rope_int=0 writes ropeint.npy = [0]): the flag from ropeint.npy
    in the checkpoint directory d or its run directory (the checkpoint's first), as examples/hybrid_int_gen.tern reads
    it."""
    d = os.path.abspath(str(d))
    for f in (os.path.join(d, "ropeint.npy"), os.path.join(os.path.dirname(d), "ropeint.npy")):
        if os.path.exists(f):
            return int(np.load(f).reshape(-1)[0])
    return 1


def rope_glob_of(d):
    """The global heads' RoPE of a run (examples/hybrid_int_train.tern rope_glob= rope_glob_theta=): (mode, theta) from
    rope_glob.npy = [mode, theta] (0 full, 1 partial, 2 none; H.glob_tables) in the checkpoint directory d or its run
    directory (the checkpoint's first); (0, 10000) without one (the run's tables on every head)."""
    d = os.path.abspath(str(d))
    for f in (os.path.join(d, "rope_glob.npy"), os.path.join(os.path.dirname(d), "rope_glob.npy")):
        if os.path.exists(f):
            v = np.load(f).astype(I64).reshape(-1)
            return H.rope_glob_of(int(v[0]), int(v[1]))
    return H.ROPE_GLOB_DEFAULT


def codegate_of(d):
    """A run trained with the sparse gate on the codes (examples/hybrid_int_train.tern codegate=): [mode, K, pos]
    from codegate.npy in the checkpoint directory d or its run directory (the checkpoint's first); None without one
    (off). With a ramp (codegate_ramp=: [mode, K, pos, U, R, t0]) [mode, K, pos, U], U the strength (Q16) the
    checkpoint's file records. The Decoder and train_logits read it as cfg.codegate (H.gated_codes)."""
    d = os.path.abspath(str(d))
    for f in (os.path.join(d, "codegate.npy"), os.path.join(os.path.dirname(d), "codegate.npy")):
        if os.path.exists(f):
            g = [int(x) for x in np.load(f).reshape(-1)[:4]]
            return g if g[0] else None
    return None


def window_of(d):
    """A run with local / global attention (examples/hybrid_int_train.tern window=): its window vector [S, W(l, h)...]
    (H.window_layout) from window.npy in the checkpoint directory d or its run directory (the checkpoint's first), as
    examples/hybrid_int_gen.tern reads it; None without one (every head global). Pass it on as window= (Decoder,
    H.Trainer, train_logits)."""
    d = os.path.abspath(str(d))
    for f in (os.path.join(d, "window.npy"), os.path.join(os.path.dirname(d), "window.npy")):
        if os.path.exists(f):
            return np.load(f).astype(I64).reshape(-1)
    return None


def train_logits(cfg, par, tok, thr=None, qlevels=0, yarn=None, yarn_t0=0, window=None, ropeint=None, pbits=H.PBITS,
                 rope_glob=None):
    """The training forward's logits (Q16, (T, V)) of one window tok (T tokens); thr: the cube's pair thresholds
    (NL, F^2) (H.sparse_pairs) or None (dense); qlevels: quantized queries (H.q_quant; 0: none); yarn, yarn_t0:
    YaRN's tables for L = yarn over T0 = yarn_t0 (rope_of; 0: the plain table; None: the checkpoint's, cfg.yarn, for
    T positions: H.yarn_at); window: local / global attention's window vector (window_of; None: all global); ropeint:
    the integer tables (None: the checkpoint's, cfg.ropeint); pbits: the global heads' probabilities in QN (H.attend);
    rope_glob: the global heads' RoPE (H.glob_tables; None: the checkpoint's, cfg.rope_glob)."""
    T = len(tok)
    if yarn is None:
        yarn, yarn_t0 = H.yarn_at(getattr(cfg, "yarn", (0, 0)), T)
    if ropeint is None:
        ropeint = getattr(cfg, "ropeint", 1)
    if rope_glob is None:
        rope_glob = getattr(cfg, "rope_glob", H.ROPE_GLOB_DEFAULT)
    c = H.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0, GATE=getattr(cfg, "GATE", 0))
    tr = H.Trainer(c, par, yarn=yarn, yarn_t0=yarn_t0, window=window, ropeint=ropeint, pbits=pbits,
                   rope_glob=rope_glob, codegate=getattr(cfg, "codegate", None))
    tr.thr = thr
    tr.qlevels = qlevels
    tok = np.asarray(tok, I64)
    return tr.forward(tok, np.zeros(T, I64))["logits"]


def rope_tables(tmax, DH, T0, yarn=0, ropeint=1):
    """The RoPE tables of k and q (H.rope_tables: plain, or YaRN's for the target length yarn over T0 positions;
    ropeint: 1 the integer tables, the default; 0 libm's)."""
    return H.rope_tables(tmax, DH, T0, yarn, ropeint)


class Decoder:
    """R rows (independent sequences, all at the same position) of at most tmax tokens; thr: the cube's pair
    thresholds (NL, F^2) int64 (H.sparse_pairs: pairs below them zeroed before the C product), or None (dense);
    yarn: 0 (the plain RoPE table, extrapolated past T) or the target length of YaRN's table (rope_tables) for a model
    trained on yarn_t0 positions (0: cfg.T; a YaRN fine-tune's rope.npy holds [yarn_t0, yarn]); None (the default):
    the checkpoint's (cfg.yarn of load_params: a YaRN fine-tune's tables, for L = tmax past its L (H.yarn_at), else
    the plain table); ropeint: 1 the integer RoPE tables (tern/intref_rope.py), 0 libm's (None: the checkpoint's, cfg.ropeint, 1 by
    default);
    pbits: the probabilities' fraction bits on the global heads (default 15, the trained integers; N > 15, or "auto"
    (H.pbits_auto(tmax)): p = ((e << N) + Ss / 2) // Ss and O = rshr(sum_j p_j v^_j, 11 + N - 15), the local heads
    (window) at 15: less of the row's mass lost to rounding over long contexts, docs/integer_hybrid.md "Long contexts");
    qlevels: quantized queries (docs/integer_hybrid.md "Trit queries"; 0: int32 q, the default): q after RoPE
    quantized per head vector as K is with KVQ = qlevels (H.q_quant; 4: two trits, 1: ternary), q^ = s_q n_q, and the
    scores read s_q s_j (n_q . n_j), the same integers as (q^ . k^_j): the training forward with H.q_quant's q.
    window: local / global attention (H.window_layout's vector [S, W(l, h)...]; window_of; None: all global): a local
    head's query at position p reads the cached keys j with p - j < W and the sinks j < S (the training forward's
    mask; the cache keeps every position, the attention reads only those).
    rope_glob: the global heads' RoPE (H.glob_tables; None: the checkpoint's, cfg.rope_glob).
    steer: activation steering (lens/steer.py), None or {layer l: (D,) int64}: added (clamped) to the residual after
    layer l at the positions fed while it is set."""

    def __init__(self, cfg, par, rows=1, tmax=None, thr=None, yarn=None, qlevels=0, yarn_t0=0, window=None,
                 ropeint=None, pbits=H.PBITS, rope_glob=None, sparse=None):
        self.tmax = tmax or cfg.T
        self.sparse = sparse                # (win, nsel): the block-sparse prefill (tern/intref_sparse.py)
        if yarn is None:
            yarn, yarn_t0 = H.yarn_at(getattr(cfg, "yarn", (0, 0)), self.tmax)
        if ropeint is None:
            ropeint = getattr(cfg, "ropeint", 1)
        if pbits == "auto":
            pbits = H.pbits_auto(self.tmax)
        assert H.PBITS <= pbits <= H.PBITS_MAX, f"pbits={pbits}: {H.PBITS}..{H.PBITS_MAX}"
        self.cfg, self.R = cfg, rows
        self.thr = thr
        self.qlevels = qlevels
        self.pbits = pbits
        self.win = H.window_split(window, cfg.NL, cfg.H)
        self.yarn, self.yarn_t0, self.ropeint = yarn, yarn_t0 or cfg.T, ropeint
        self.table, self.tableq = rope_tables(self.tmax, cfg.DH, yarn_t0 or cfg.T, yarn, ropeint)
        if rope_glob is None:
            rope_glob = getattr(cfg, "rope_glob", H.ROPE_GLOB_DEFAULT)
        self.rope_glob = tuple(rope_glob)
        self.gtab = H.glob_tables(self.tmax, cfg.DH, yarn_t0 or cfg.T, yarn, ropeint, self.rope_glob)
        names = H.mat_names(cfg)
        self.gate = int(bool(getattr(cfg, "GATE", 0)) or "0.g" in par)   # per-head output gates (H.gate_mul)
        if self.gate and not getattr(cfg, "GATE", 0):
            names = names + H.gate_names(cfg)
        self.W8 = {n: H.w8(par[n]) for n, _, _ in names}
        self.e = {n: par[n + ".e"] for n, _, _ in names}
        self.g = {n: par[n] for n in H.gain_names(cfg)}
        self.c = Cfg1(cfg, rows)
        shp = (cfg.NL, self.tmax, rows, cfg.H, cfg.DH)
        self.KT, self.VT = np.zeros(shp, np.int8), np.zeros(shp, np.int8)
        self.KS, self.VS = np.zeros(shp[:4], np.int32), np.zeros(shp[:4], np.int32)
        self.pos = 0
        self.steer = None
        # Optional CPU experiment hook: logical RoPE positions and a causal
        # visibility matrix over the flat cache. No actor policy lives here.
        self.attention_view = None
        self.attention_observer = None
        self.cache_adapter = None  # optional CPU experiment, see intref_field
        # Optional experiment boundary after each complete transformer block.
        # The callback runs inside forward_rows, before the next block's norm,
        # QKV projection and attention. Ordinary decoding has no callback.
        self.block_transform = None
        self.block_observer = None

    def step(self, tok):
        """Feed tok (R ids) at the current position: the logits (R, V) Q16 of the next token."""
        return self.forward_rows(np.asarray(tok, I64).reshape(1, self.R))

    def prefill(self, toks, chunk=128):
        """Feed the prompt toks (n, R) (row t: the R ids at position pos + t) in chunks of `chunk` positions, every
        chunk's chunk R rows at once (row t R + r: position pos + t of row r; causal within the chunk and over the
        cache), writing the cache: the logits (R, V) of the last position, and the cache, equal step's token by
        token (examples/hybrid_int_decode.tern feed's batched prefill)."""
        toks = np.asarray(toks, I64).reshape(-1, self.R)
        lg = None
        for a in range(0, len(toks), chunk):
            lg = self.forward_rows(toks[a:a + chunk])
        return lg

    def scale_levels(self, zh):
        """The cache's form of quantized head vectors zh (..., DH): levels n (int8) and scales s = max |z^| / L."""
        s = np.abs(zh).max(axis=-1) // self.cfg.KVQ
        return zh // np.maximum(s, 1)[..., None], s

    def forward_rows(self, tok, bidir=False):
        """Positions pos .. pos + C - 1 of the R rows (tok (C, R)) at once: the logits (R, V) of the last one.
        bidir: a block-diffusion step (block_logits): the C positions attend to the cache and to each other (all
        of [0, pos + C)), the logits of all of them (C R, V) are returned and pos stays (their K / V are written to
        the cache's slots pos .. pos + C - 1, to be overwritten by the block's clean rows)."""
        cfg, D, Hh, DH, p0 = self.cfg, self.cfg.D, self.cfg.H, self.cfg.DH, self.pos
        C, Rr = tok.shape
        assert Rr == self.R and p0 + C <= self.tmax
        N = C * Rr
        L = p0 + C
        x = H.embed(self.W8["E"], self.e["E"], tok.reshape(N))
        posn = p0 + np.arange(N) // Rr                  # the rows' positions
        visibility = None
        if self.attention_view is not None:
            if Rr != 1 or bidir or self.win is not None or self.sparse is not None:
                raise ValueError("custom attention view requires one causal row and global dense heads")
            posn, visibility = self.attention_view(p0, C)
            posn, visibility = np.asarray(posn), np.asarray(visibility)
            if (posn.shape != (C,) or not np.issubdtype(posn.dtype, np.integer)
                    or np.any(posn < 0) or np.any(posn >= self.tmax)
                    or visibility.shape != (C, L) or visibility.dtype != np.bool_
                    or not np.all(visibility.any(axis=1))):
                raise ValueError("invalid attention view")
            if np.any(visibility & (np.arange(L)[None, :] > (p0 + np.arange(C))[:, None])):
                raise ValueError("attention view cannot expose future keys")
        for l in range(cfg.NL):
            hq, ha, _ = RT.inorm(x, self.g[f"{l}.ga"], cfg.D0)
            qkv = H.lin(hq, ha, self.W8[f"{l}.qkv"], self.e[f"{l}.qkv"], 20, H.QKV_MAX)
            if self.cache_adapter is not None:
                self.cache_adapter.capture(l, p0, qkv[:, D:])
            q = self.rope_rows(qkv[:, :D], posn, True, l)
            k = H.kv_quant(self.rope_rows(qkv[:, D:2 * D], posn, False, l), self.c)
            v = H.kv_quant(qkv[:, 2 * D:], self.c)
            for z, Tc, Sc in ((k, self.KT, self.KS), (v, self.VT, self.VS)):
                n_, s_ = self.scale_levels(z.reshape(C, Rr, Hh, DH))
                Tc[l, p0:L] = n_
                Sc[l, p0:L] = s_
            qh = q.reshape(C, Rr, Hh, DH)
            kt = self.KT[l, :L].astype(I64)                 # (L, R, H, DH)
            ks = self.KS[l, :L].astype(I64)                 # (L, R, H)
            if self.qlevels:
                # trit queries: q^ = s_q n_q, the scores s_q s_j (n_q . n_j) (|n_q . n_j| <= L KVQ DH)
                qn, qs = self.scale_levels_q(H.q_quant(q, cfg, self.qlevels).reshape(C, Rr, Hh, DH))
                d = np.einsum("crhd,jrhd->crhj", qn, kt) * qs[..., None] * ks.transpose(1, 2, 0)[None]
            else:
                d = np.einsum("crhd,jrhd->crhj", qh, kt) * ks.transpose(1, 2, 0)[None]
            # (C, R, H, L): query position p0 + c sees the keys j <= p0 + c
            mask = np.arange(L)[None, :] <= (p0 + np.arange(C))[:, None]           # (C, L)
            if bidir:
                mask = np.ones((C, L), bool)
            if visibility is not None:
                mask &= visibility
            mask = mask[:, None, None, :]
            if self.win is not None and self.win[0][l].any():
                # local heads: the keys of the window (|p - j| < W: bidir's block too) and the sinks (j < S)
                w = self.win[0][l][None, None, :, None]                                # (1, 1, H, 1)
                dist = np.abs((p0 + np.arange(C))[:, None] - np.arange(L)[None, :])    # (C, L)
                keep = (w == 0) | (dist[:, None, None, :] < w) | (np.arange(L) < self.win[1])[None, None, None, :]
                mask = mask & keep
            if self.sparse is not None and not bidir and C >= 8:
                # the block-sparse prefill: each query block of a global head reads its selected key blocks only
                qe = qn * qs[..., None] if self.qlevels else qh.astype(I64)
                glob = np.ones(Hh, bool) if self.win is None else self.win[0][l] == 0
                mask = mask & SP.keep(qe, kt * ks[..., None], p0, C, self.sparse[0], self.sparse[1], glob)
            S = np.where(mask, H.rshr(d * H.isq(DH), 23), np.iinfo(I64).min // 4)
            if self.cache_adapter is not None:
                S += self.cache_adapter.bias[l, :L]
            mx = S.max(axis=-1, keepdims=True)
            e = np.where(mask, R.iexp(np.where(mask, S - mx, 0)), 0)
            Ss = e.sum(axis=-1, keepdims=True)
            nb = self.head_bits(l)                                                     # (1, 1, H, 1)
            p = H.qprobs(e, Ss, nb)
            if self.attention_observer is not None:
                self.attention_observer(l, p, mask)
            pw = p * self.VS[l, :L].astype(I64).transpose(1, 2, 0)[None]
            O = np.einsum("crhj,jrhd->crhd", pw, self.VT[l, :L].astype(I64))
            O = H.clampc(H.rshr(O, nb - 4).reshape(N, D), H.I32MAX)
            if self.gate:                   # the per-head output gate (H.gate_mul): the training forward's
                z = H.lin(hq, ha, self.W8[f"{l}.g"], self.e[f"{l}.g"], 16, H.Z_MAX)
                O = H.gate_apply(O, H.gate_mul(z), Hh)
            o8, ao = H.quant(O)
            xm = H.lin(o8, ao, self.W8[f"{l}.o"], self.e[f"{l}.o"], 16, H.I32MAX, res=x)
            mq, ma, _ = RT.inorm(xm, self.g[f"{l}.gm"], cfg.D0)
            pp = H.lin(mq, ma, self.W8[f"{l}.xy"], self.e[f"{l}.xy"], 16, H.P_MAX)
            _, c8, ac, _ = H.gated_codes(pp, cfg, getattr(cfg, "codegate", None))
            xy, axy = H.pair(c8, ac, cfg)
            x = H.cube(xy, axy, self.W8[f"{l}.C"], self.e[f"{l}.C"], xm, cfg, None if self.thr is None else self.thr[l])
            if self.steer is not None and l in self.steer:
                x = H.clampc(x + self.steer[l], H.I32MAX)
            if self.block_transform is not None:
                transformed = np.asarray(self.block_transform(l, x, posn))
                if transformed.shape != x.shape or transformed.dtype != np.int64:
                    raise ValueError("block transform must preserve shape and int64 residual units")
                if np.any((transformed < -H.I32MAX) | (transformed > H.I32MAX)):
                    raise ValueError("block transform exceeded residual bounds")
                x = transformed
            if self.block_observer is not None:
                self.block_observer(l, x)
        xl = x if bidir else x[N - Rr:]
        fq, fa, _ = RT.inorm(xl, self.g["gf"], cfg.D0)
        if not bidir:
            self.pos = L
            # the last position's final residual and token (R rows): tern/intref_latent.py's recurrence reads them;
            # bookkeeping only (reassigned, never mutated in place), the logits are unchanged
            self.xlast, self.tlast = xl, tok[-1].copy()
        if getattr(cfg, "NG", 0):           # the two-level head: the group scores of the same rows (self.gl)
            self.gl = H.lin(fq, fa, self.W8["grp"], self.e["grp"], 16, H.I32MAX)
        return H.lin(fq, fa, self.W8["E"], self.e["E"], 16, H.I32MAX)

    def head_bits(self, l):
        """(1, 1, H, 1) layer l's probabilities' fraction bits: pbits on its global heads, 15 on its local ones."""
        nb = np.full(self.cfg.H, self.pbits, I64)
        if self.win is not None:
            nb = np.where(self.win[0][l] > 0, H.PBITS, nb)
        return nb.reshape(1, 1, self.cfg.H, 1)

    def block_logits(self, tok):
        """A block-diffusion step: the block tok (C, R) at positions pos .. pos + C - 1 over the cache, bidirectional
        within the block (BD3-LM's noisy rows: the cache is the clean copy of the earlier blocks), the logits of every
        position (C, R, V); pos stays."""
        tok = np.asarray(tok, I64)
        return self.forward_rows(tok, bidir=True).reshape(tok.shape[0], self.R, -1)

    def scale_levels_q(self, zh):
        """q^'s levels and scales (C, R, H, DH), (C, R, H): s_q = max |q^| / qlevels (as the cache's)."""
        s = np.abs(zh).max(axis=-1) // self.qlevels
        return zh // np.maximum(s, 1)[..., None], s

    def rope_rows(self, x, posn, q=False, l=0):
        """RoPE of rows (N, D) Q12 at their positions posn (N) (q: the queries' table; layer l: rope_glob's tables on
        its global heads), clamped."""
        cfg = self.cfg
        hd = cfg.DH // 2
        v = x.reshape(len(x), cfg.H, cfg.DH)
        tab = self.tableq if q else self.table
        if self.gtab is not None:
            tab = H.layer_table(tab, self.gtab[1] if q else self.gtab[0], H.glob_heads(self.win, l, cfg.H))
        if tab.ndim == 4:
            c, s = tab[posn, :, :, 0], tab[posn, :, :, 1]
        else:
            c, s = tab[posn, :, 0][:, None], tab[posn, :, 1][:, None]
        x1, x2 = v[..., :hd], v[..., hd:]
        o = np.concatenate([H.rshr(x1 * c - x2 * s, 14), H.rshr(x1 * s + x2 * c, 14)], axis=-1)
        return H.clampc(o, H.QKV_MAX).reshape(len(x), cfg.D)

    def kv_bytes_per_token(self):
        """Cache bytes per token and row as stored here: int8 levels + an int32 scale per head, for k and v."""
        return 2 * self.cfg.NL * (self.cfg.D + 4 * self.cfg.H)


class Cfg1:
    """The shape fields H.ternary reads, for R rows."""

    def __init__(self, cfg, rows):
        self.H, self.DH, self.KVQ = cfg.H, cfg.DH, cfg.KVQ


def sample(logits, temp, top_k, seed, ctr, row=0):
    """The integer sampler (module docstring): temp Q16 (0 = greedy), top_k (0 = all)."""
    lg = np.asarray(logits, I64)
    if temp <= 0:
        return int(np.argmax(lg))
    V = len(lg)
    k = V if top_k <= 0 or top_k >= V else top_k
    idx = np.argsort(-lg, kind="stable")[:k]
    lv = lg[idx]
    s = ((lv - lv[0]) << 16) // temp
    w = R.rshr(R.iexp(s), 10)
    S = int(w.sum())
    r = int(B.rnd32(np.array([row]), B.prng_key(seed, ctr))[0]) >> 8
    u = (r * S) >> 24
    j = int(np.argmax(np.cumsum(w) > u))
    return int(idx[j])


MASK_FLOOR = -(1 << 31)  # the MASK id's logit in the diffusion sampler: below every int32 logit, never drawn


def sample_conf(logits, temp, top_k, seed, ctr, row=0, mask_id=H.MASK_ID):
    """The block-diffusion sampler's draw at a masked position: (token, confidence), with the logit of mask_id set to
    MASK_FLOOR first (the MASK input is never generated). The token is sample()'s; the confidence its probability
    under the sampler's integer weights, floor(w_y 2^30 / S) (Q30): for temp > 0 the top-k weights of sample(), for
    greedy (temp 0) the weights at temperature 1 over the whole vocabulary, w = rshr(iexp(l - l_max), 10) (the
    argmax's w is 2^20)."""
    lg = np.array(logits, I64)
    if 0 <= mask_id < len(lg):
        lg[mask_id] = MASK_FLOOR
    y = sample(lg, temp, top_k, seed, ctr, row)
    if temp <= 0:
        w = R.rshr(R.iexp(lg - lg.max()), 10)
        return y, (int(w[y]) << 30) // int(w.sum())
    V = len(lg)
    k = V if top_k <= 0 or top_k >= V else top_k
    idx = np.argsort(-lg, kind="stable")[:k]
    w = R.rshr(R.iexp(((lg[idx] - lg[idx[0]]) << 16) // temp), 10)
    return y, (int(w[int(np.flatnonzero(idx == y)[0])]) << 30) // int(w.sum())


def _wconf(lg, temp, top_k, i):
    """The sampler's confidence in index i of the scores lg (temp > 0): floor(w_i 2^30 / S) over its top-k weights."""
    lg = np.asarray(lg, I64)
    V = len(lg)
    k = V if top_k <= 0 or top_k >= V else top_k
    idx = np.argsort(-lg, kind="stable")[:k]
    w = R.rshr(R.iexp(((lg[idx] - lg[idx[0]]) << 16) // temp), 10)
    return (int(w[int(np.flatnonzero(idx == i)[0])]) << 30) // int(w.sum())


def sample_conf2(gl, logits, groups, temp, top_k, seed, ctr, row, rows, mask_id=H.MASK_ID):
    """sample_conf for a two-level head (tern/intref_head2.py): the group scores gl (NG) and the logits (V, its token
    scores), mask_id's token score MASK_FLOOR first (a group of that one token: its group score too). temp > 0: the
    group by sample() on gl (the PRNG's element row), the token by sample() on its scores (element rows + row), as
    intref_head2.sample; the confidence rshr(cg ct, 30) of the two levels' sampler confidences (Q30). temp 0: the
    certified greedy token (intref_head2.greedy) and its probability p (Q30)."""
    from . import intref_head2 as H2
    lg = np.array(logits, I64)
    g = np.array(gl, I64)
    NG, S, members = H2.check_groups(groups, len(lg))
    if 0 <= mask_id < len(lg):
        lg[mask_id] = MASK_FLOOR
        if S == 1:
            g[int(groups[mask_id])] = MASK_FLOOR
    if temp <= 0:
        y, p, _ = H2.greedy(g, lambda gg: lg[members[gg]], members)
        return y, p
    gs = sample(g, temp, top_k, seed, ctr, row)
    ts = lg[members[gs]]
    j = sample(ts, temp, top_k, seed, ctr, rows + row)
    return int(members[gs][j]), R.rshr(_wconf(g, temp, top_k, gs) * _wconf(ts, temp, top_k, j), 30)


def generate_diffusion(dec, prompts, n, dblock=16, dsteps=None, temp=0, top_k=0, seed=0, mask_id=H.MASK_ID,
                       stop=(), groups=None):
    """Block-diffusion generation (BD3-LM; docs/diffusion.md "The sampler") of the R prompts (lists of the same
    length P) by n tokens each: the R lists of new ids (each cut before its first stop id) and the number of block
    steps (forwards of a block's rows).

    Blocks are aligned to multiples of dblock from position 0, as in training: the block holding position P starts
    at g0 = P - P mod dblock, the prompt's tail g0 .. P - 1 sits in it as known tokens. The cache holds the clean
    rows of positions < g0 (the prompt's head, then every finished block; ordinary causal rows: the clean copy of the
    bd3 window). A block of nb = min(dblock, tmax - g0) positions starts with mask_id at every position >= P;
    those below P + n are to fill (todo; the rest stay mask_id). Each of the dsteps steps (default dblock: one token
    per step) runs the block's rows over the cache (Decoder.block_logits: RoPE at the absolute positions, which is
    the noisy copy's convention: a noisy row sits at its clean twin's position), draws a token and its confidence at
    every todo position (sample_conf, never mask_id; the PRNG's counter = the position, its element s R + r for step s
    and row r: so one block of one token, one step, draws as the AR sampler at that position) and unmasks the
    k = ceil(|todo| / (steps left)) most confident (ties: the lower position). When the block is full its tokens
    are fed as clean rows (Decoder.prefill: the causal rows that overwrite the noisy ones' cache slots) and the next
    block starts; generation ends at P + n positions, at tmax, or when every row has met a stop id (a row's
    tokens after its first stop are dropped; the rest of that block is still filled). groups: a two-level head's map
    (cfg NG > 0): each draw is sample_conf2 on the position's group scores (dec.gl) and logits, the token level's PRNG
    elements after every step's group draws (element dsteps R + s R + r: dsteps 1 draws as the AR sampler)."""
    R_ = dec.R
    P = np.asarray(prompts, I64).reshape(R_, -1)
    L0 = P.shape[1]
    b = dblock
    S = dsteps or b
    assert b >= 1 and S >= 1 and dec.pos == 0
    end = min(L0 + n, dec.tmax)
    g0 = (L0 // b) * b
    if g0 > 0:
        dec.prefill(P[:, :g0].T)
    out = [[] for _ in range(R_)]
    done = [False] * R_
    steps = 0
    while g0 < end:
        nb = min(b, dec.tmax - g0)
        cur = np.full((nb, R_), mask_id, I64)
        kn = max(0, min(nb, L0 - g0))
        cur[:kn] = P[:, g0:g0 + kn].T
        todo = [[j for j in range(kn, nb) if g0 + j < end] for _ in range(R_)]
        for s in range(S):
            if not todo[0]:
                break
            lg = dec.block_logits(cur)
            steps += 1
            k = -(-len(todo[0]) // (S - s))
            for r in range(R_):
                if groups is not None:
                    gl = np.asarray(dec.gl).reshape(nb, R_, -1)
                    dc = {j: sample_conf2(gl[j, r], lg[j, r], groups, temp, top_k, seed, g0 + j, s * R_ + r, S * R_,
                                          mask_id) for j in todo[r]}
                else:
                    dc = {j: sample_conf(lg[j, r], temp, top_k, seed, g0 + j, s * R_ + r, mask_id) for j in todo[r]}
                pick = sorted(todo[r], key=lambda j: (-dc[j][1], j))[:k]
                for j in pick:
                    cur[j, r] = dc[j][0]
                todo[r] = [j for j in todo[r] if j not in pick]
        for r in range(R_):
            for j in range(kn, nb):
                if g0 + j >= end or done[r]:
                    break
                if int(cur[j, r]) in stop:
                    done[r] = True
                else:
                    out[r].append(int(cur[j, r]))
        if all(done) or g0 + nb >= end:
            break
        dec.prefill(cur)
        g0 += nb
    return out, steps


def q16(s):
    """A decimal string ("0.8") as Q16, as examples/hybrid_int_decode.tern q16: round half up, 12 digits at most."""
    whole, _, frac = s.partition(".")
    frac = frac[:12]
    num, den = int(frac or 0), 10 ** len(frac)
    return int(whole or 0) * 65536 + (num * 65536 * 2 + den) // (den * 2)


def generate(dec, prompts, n, temp=0, top_k=0, seed=0, groups=None):
    """Continue the prompts (R lists of the same length) by n tokens each: the R lists of new ids. groups: a two-level
    head's map (cfg NG > 0): each draw is tern/intref_head2.py sample on the step's group scores dec.gl and the logits
    (its token scores), temp 0 the certified greedy search."""
    if groups is not None:
        from . import intref_head2 as H2
        members = H2.check_groups(groups, dec.cfg.V)[2]
    R_ = dec.R
    P = np.asarray(prompts, I64).reshape(R_, -1)
    lg = None
    for t in range(P.shape[1]):
        lg = dec.step(P[:, t])
    out = [[] for _ in range(R_)]
    for i in range(n):
        if groups is not None:
            nxt = np.array([H2.sample(dec.gl[r], lambda g, r=r: lg[r][members[g]], members, temp, top_k, seed, dec.pos,
                                      r, R_) for r in range(R_)], I64)
        else:
            nxt = np.array([sample(lg[r], temp, top_k, seed, dec.pos, r) for r in range(R_)], I64)
        for r in range(R_):
            out[r].append(int(nxt[r]))
        if i == n - 1 or dec.pos >= dec.tmax:
            break
        lg = dec.step(nxt)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description="integer hybrid decoding (the reference)")
    ap.add_argument("ckpt")
    ap.add_argument("--ids", default="0")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--temp", type=int, default=0, help="Q16 (65536 = 1.0); 0 = greedy")
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--sparse", default="", help="the cube's pair thresholds (NL, F^2) .npy (H.sparse_pairs)")
    ap.add_argument("--diffusion", action="store_true", help="block diffusion (generate_diffusion)")
    ap.add_argument("--dblock", type=int, default=16)
    ap.add_argument("--dsteps", type=int, default=0, help="denoising steps per block (0: dblock)")
    ap.add_argument("--mask-id", type=int, default=H.MASK_ID)
    ap.add_argument("--tmax", type=int, default=0)
    ap.add_argument("--pbits", default="15", help="the global heads' probabilities in QN (15, as trained; or auto)")
    a = ap.parse_args()
    cfg, par = load_params(a.ckpt)
    ids = [int(x) for x in a.ids.split(",")]
    # a YaRN fine-tune's tables (rope.npy; past its L: L = tmax, H.yarn_at), as hybrid_int_gen
    yarn, t0 = H.yarn_at(rope_of(a.ckpt), a.tmax or cfg.T)
    pb = a.pbits if a.pbits == "auto" else int(a.pbits)
    dec = Decoder(cfg, par, rows=a.rows, tmax=a.tmax or None, thr=H.load_thr(a.sparse, cfg) if a.sparse else None,
                  yarn=yarn, yarn_t0=t0, qlevels=qlevels_of(a.ckpt), window=window_of(a.ckpt), pbits=pb,
                  rope_glob=rope_glob_of(a.ckpt))
    if a.diffusion:
        outs, _ = generate_diffusion(dec, [ids] * a.rows, a.n, a.dblock, a.dsteps or None, a.temp, a.top_k, a.seed,
                                     a.mask_id)
    else:
        outs = generate(dec, [ids] * a.rows, a.n, a.temp, a.top_k, a.seed)
    for r, o in enumerate(outs):
        print(r, ",".join(map(str, o)))


if __name__ == "__main__":
    main()
