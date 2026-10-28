"""Native-neuron attribution graphs (docs/attribution.md, Native-neuron graphs): attribution graphs over a model's own
FFN units, no dictionary, in the style of Cammarata 2026 ("Neural Networks Are Already Clean",
https://already-clean.goodfire.com/): no transcoder, so no reconstruction loss and no FFN error nodes.

Reuses lens/attribution.py's frozen linear model (Linearization: attention patterns, norm scales and int8
quantizations frozen) and its pruning / scores; only the FFN changes.

Integer transformer (tern/intref.py): a neuron is (layer l, position t, unit u) with h = SiLU(gate) up != 0. Frozen
for the prompt, besides attribution.py's: the mlp_norm scale (s2_t = mlp_norm / rms(mid_t)), the mlp_subln scale of the
hidden vector (s3_t = mlp_subln / rms(h_t): a per-position diagonal like every other norm), the int8 quantizations as
the identity in real units, and each neuron's gate factor sigma = h / up_lin (SiLU(gate) up to the int8 rounding of
the input and the integer roundings), with up_lin = Wup (s2_t * mid_t) its linear pre-activation. So h = sigma up_lin
is linear in mid[l] and writes h s3_tu Wdown[:, u] into x[l+1]. The FFN's quantization gap (the true FFN output minus
those writes: the down / subln int8 roundings) joins the attention gap in the error node of (l, t): no reconstruction
error. Neurons with h < 0 (the negative pole) are nodes like the others.

Integer hybrid (tern/intref_hybrid.py): the FFN is the triadic cube, bilinear in two families of codes x, y (F each),
quantized (absmax int8 / CQ levels, l2-normalized). Its output decomposes exactly into the pairs (i, j) of active codes;
a node here is a code unit (layer, position, x_i or y_j) carrying half of each of its pairs (the symmetric split of a
bilinear term: sum over units = the cube output, up to its final rounding, which goes to the error node). A unit's
activation is its real code value c (signed); its write c dir_tu is exact at the trace, so its influence on the target
is exact. Its in-edges are a straight-through proxy: the code's frozen gate sigma = c / p_lin (p_lin its code
projection's linear pre-activation, through the frozen mlp_norm) makes c linear in mid[l] at the trace, the totals
exact, but the quantizer and the l2 norm of the code are not linear off the trace; such edges carry "approx": true.
Ablating a unit removes its whole pairs (both halves), so it moves the logit by about twice its node's share.

API: neuron_graph(backend, ids, pos=-1, target=None, node_threshold=0.8, edge_threshold=0.98, max_nodes=200,
pieces=None, group="none" | "unit") -> the JSON of lens/attribution.graph with "neuron" nodes.
"""

import time

import numpy as np

from . import attribution as A

Q16 = A.Q16
MINUS = "−"       # a negative-pole neuron's label: L{l}/n{u}− (a positive one: L{l}/n{u}+)


# ------------------------------------------------------------------ the FFN units of one layer, frozen

class IntFFN:
    """Layer l of the integer transformer: units u (F), acts h (T, F) actual, linear in mid via s2, sigma; writes
    h s3 Wdown[:, u]."""

    kind = "mlp"

    def __init__(self, s2, Wup, Wdown, s3, h, gate, up):
        self.s2, self.Win, self.Wdown, self.s3 = s2, Wup, Wdown, s3
        self.h, self.gate, self.up = h, gate, up

    def pre_of(self, mid):
        return (mid * self.s2) @ self.Win.T

    def out(self, acts):
        return (acts * self.s3) @ self.Wdown.T

    def out_vjp(self, Gx):
        """(B, T, D) gradient at x[l+1] -> (B, T, U): the direct effect of a unit at activation 1."""
        B, T, D = Gx.shape
        return (Gx.reshape(B * T, D) @ self.Wdown).reshape(B, T, -1) * self.s3

    def in_dirs(self, t, u):
        return self.s2[t] * self.Win[u]

    def out_dirs(self, t, u):
        return self.s3[t, u, None] * self.Wdown[:, u].T


class CodeFFN:
    """Layer l of the hybrid: units u in [0, 2F) (x codes, then y codes), acts c (T, 2F) the real codes; a unit's
    write is c dir (T, 2F, D): half of each of its pairs."""

    kind = "code"

    def __init__(self, s, Wxy, dirs, c, p):
        self.s2, self.Win, self.dirs, self.h, self.up = s, Wxy, dirs, c, p
        self.gate = None

    def pre_of(self, mid):
        return (mid * self.s2) @ self.Win.T

    def out(self, acts):
        return np.einsum("tu,tud->td", acts, self.dirs)

    def out_vjp(self, Gx):
        return np.einsum("btd,tud->btu", Gx, self.dirs, optimize=True)

    def in_dirs(self, t, u):
        return self.s2[t] * self.Win[u]

    def out_dirs(self, t, u):
        return self.dirs[t, u]


def _freeze(f, mid):
    """The frozen gate sigma = act / pre_lin of the units with act != 0 and pre_lin != 0 (the nodes)."""
    f.pre = f.pre_of(mid)
    f.node = (f.h != 0) & (f.pre != 0)
    f.sigma = np.where(f.node, f.h / np.where(f.pre != 0, f.pre, 1), 0.0)
    return f


def ffn_int(M, lin):
    from tern import intref as R
    real = lambda n: M[f"{n}.codes"].astype(np.float64) * (float(M[f"{n}.scale"]) / 2.0 ** R.F_W)
    out = []
    for i in range(lin.n_layers):
        Lg = lambda k, i=i: M[f"layers.{i}.{k}"]
        mi = np.rint(lin.mid[i] * Q16).astype(np.int64)
        q8, a = R.inorm(mi, Lg("mlp_norm"))
        gate = R.isilu(M.linear(i, "gate", q8, a), M["silu"])
        up = M.linear(i, "up", q8, a)
        g = R.imul(gate, up, R.MUL_SHIFT)
        h = g / 2.0 ** R.F_X
        s2 = Lg("mlp_norm") / 2.0 ** R.F_G / A._rms(lin.mid[i])
        s3 = Lg("mlp_subln") / 2.0 ** R.F_G / A._rms(h)
        f = IntFFN(s2, real(f"layers.{i}.up"), real(f"layers.{i}.down"), s3, h, gate / 2.0 ** R.F_H,
                   up / 2.0 ** R.F_H)
        out.append(_freeze(f, lin.mid[i]))
    return out


def ffn_hybrid(cfg, par, lin):
    from tern import intref_hybrid as IH
    from tern import intref_train as RT
    T, D, F = len(lin.ids), cfg.D, cfg.F
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0, NG=getattr(cfg, "NG", 0))
    real = lambda n: IH.w8(par[n]).astype(np.float64) * (par[n + ".e"].astype(np.float64) / 2.0 ** 32)[:, None]
    out = []
    for l in range(cfg.NL):
        xm = np.rint(lin.mid[l] * Q16).astype(np.int64)
        mq, ma, _ = RT.inorm(xm, par[f"{l}.gm"], c.D0)
        p = IH.lin(mq, ma, IH.w8(par[f"{l}.xy"]), par[f"{l}.xy.e"], 16, IH.P_MAX)
        c8, ac, _ = IH.codes(p, c)
        _, axy = IH.pair(c8, ac, c)
        a2 = IH.rshr(axy * IH.sqd(c.D0), 14)
        mult = IH.rshr(a2[:, None] * par[f"{l}.C.e"].astype(np.int64)[None, :], 34) / 2.0 ** 38   # (T, D) real
        C8 = IH.w8(par[f"{l}.C"]).astype(np.float64).reshape(D, F, F)                           # [d, i, j]
        cx, cy = c8[:, :F].astype(np.float64), c8[:, F:].astype(np.float64)
        # half of each pair (i, j): x unit i writes 1/2 cx_i sum_j cy_j C[:, i, j] mult, y unit j likewise
        wx = 0.5 * np.einsum("tj,dij->tid", cy, C8) * mult[:, None, :]
        wy = 0.5 * np.einsum("ti,dij->tjd", cx, C8) * mult[:, None, :]
        code = np.concatenate([c8[:, :F] * (ac[:, :1] / 2.0 ** 32), c8[:, F:] * (ac[:, 1:] / 2.0 ** 32)], 1)
        # dirs: the write per unit of real code (write = c8 w, c = c8 ac / 2^32)
        scale = np.concatenate([np.repeat(ac[:, :1], F, 1), np.repeat(ac[:, 1:], F, 1)], 1) / 2.0 ** 32
        dirs = np.concatenate([wx, wy], 1) / np.where(scale > 0, scale, 1)[:, :, None]
        s = par[f"{l}.gm"] / Q16 / A._rms(lin.mid[l])
        f = CodeFFN(s, real(f"{l}.xy"), dirs, code, p / Q16)
        f.F, f.c8, f.ac = F, c8, ac
        out.append(_freeze(f, lin.mid[l]))
    return out


def frozen(backend, ids):
    """(Linearization, [FFN per layer]) of a backend on the context ids."""
    from . import inspector as I
    lin = A.linearize(backend, ids)
    k = I.kind_of(backend)
    if k == "int":
        from tern import intref as R
        M = backend.M if hasattr(backend, "M") else R.IntModel(dict(np.load(backend.model_path)))
        return lin, ffn_int(M, lin)
    cfg, par = (backend.cfg, backend.par) if hasattr(backend, "par") else I._hybrid_params(backend.model_path)
    return lin, ffn_hybrid(cfg, par, lin)


# ------------------------------------------------------------------ the linear replacement (no dictionary)

def ffn_gaps(lin, ffns):
    """err_ffn[l] = the true FFN output minus the nodes' writes (quantization / rounding gap, no reconstruction)."""
    return [lin.x[l + 1] - lin.mid[l] - f.out(f.h * f.node) for l, f in enumerate(ffns)]


def replay(lin, ffns, zero=None, gaps=True):
    """The frozen linear model's residual stream (xs, mids): every node's activation sigma * pre_lin recomputed from the
    stream, the nodes in zero ({layer: bool (T, U)}) at 0; with gaps (the attention and FFN quantization gaps, the
    error nodes) at their actual values. With no zeros and gaps it reproduces the trace exactly."""
    eff = ffn_gaps(lin, ffns)
    x = lin.x[0]
    xs, mids = [x], []
    for l, (Al, f) in enumerate(zip(lin.layers, ffns)):
        m = x + Al.forward(x) + (lin.attn_res[l] if gaps else 0)
        mids.append(m)
        a = f.sigma * f.pre_of(m)
        if zero and l in zero:
            a = np.where(zero[l], 0.0, a)
        x = m + f.out(a) + (eff[l] if gaps else 0)
        xs.append(x)
    return xs, mids


# ------------------------------------------------------------------ attribution over neurons

class NeuronAttribution(A.Attribution):
    """lens/attribution.py's Attribution with the FFN units for features: nodes [0, nF) the neurons (ordered by layer,
    position, unit), then the error nodes (attention + FFN quantization gaps), embeddings, the logit. A neuron row's
    sum is its activation (exact); the logit row's its linear value. Rows are computed in order of estimated influence,
    at most max_rows (default: as many as max_entries adjacency entries allow)."""

    def __init__(self, lin, ffns, target, attn_res=True, max_rows=None, max_entries=1 << 25, batch=None,
                 inputs=True):
        t0 = time.perf_counter()
        self.lin, self.ffns = lin, ffns
        L, T = lin.n_layers, len(lin.ids)
        D = lin.x[0].shape[1]
        self.L, self.T, self.D, self.pos, self.target = L, T, D, T - 1, int(target)
        self.notes, self.tcs = [], []
        fl, fp, fu, fa, fs, fpre = [], [], [], [], [], []
        self.base, self.idx = [], []
        n0 = 0
        for l, f in enumerate(ffns):
            t, u = np.nonzero(f.node)
            self.base.append(n0)
            self.idx.append((t, u))
            n0 += len(t)
            fl.append(np.full(len(t), l)), fp.append(t), fu.append(u)
            fa.append(f.h[t, u]), fs.append(f.sigma[t, u]), fpre.append(f.pre[t, u])
        cat = lambda a, dt: np.concatenate(a).astype(dt) if a else np.zeros(0, dt)
        self.f_layer, self.f_pos, self.f_feat = cat(fl, np.int64), cat(fp, np.int64), cat(fu, np.int64)
        self.f_act, self.f_gain, self.f_pre = cat(fa, np.float64), cat(fs, np.float64), cat(fpre, np.float64)
        self.f_const = np.zeros(len(self.f_act))
        self.err_ffn = ffn_gaps(lin, ffns)
        self.err_attn = [lin.attn_res[l] if attn_res else np.zeros((T, D)) for l in range(L)]
        nF = len(self.f_act)
        self.nF, self.nE = nF, L * T
        self.emb0 = nF + L * T
        self.n = self.emb0 + T + 1
        self.logit_node = self.n - 1
        U = max([f.h.shape[1] for f in ffns] + [1])
        self.batch = batch or int(max(1, min(512, (1 << 22) // max(1, T * max(D, U)))))
        cap = nF if max_rows is None else min(nF, int(max_rows))
        cap = min(cap, max(0, int(max_entries) // self.n - 1))
        if not inputs:
            cap = 0
        self.rows = np.zeros((cap + 1, self.n))
        self.norm = np.zeros((cap + 1, self.n), np.float32)
        self.feat_rows = []
        G = np.zeros((1, T, D))
        G[0, self.pos] = lin.readout(self.target, self.pos)
        self._put(0, self._rows(L, G))
        visited = np.zeros(nF, bool)
        while len(self.feat_rows) < cap:
            nr = len(self.feat_rows) + 1
            infl = self._influence(self.norm[:nr], self._target_nodes(), normalized=True)[:nF]
            cand = np.flatnonzero(~visited)
            if not len(cand):
                break
            cand = cand[np.argsort(-infl[cand], kind="stable")][:min(self.batch, cap - len(self.feat_rows))]
            for l in sorted(set(self.f_layer[cand].tolist())):
                sel = cand[self.f_layer[cand] == l]
                G = np.zeros((len(sel), T, D))
                G[np.arange(len(sel)), self.f_pos[sel]] = ffns[l].in_dirs(self.f_pos[sel], self.f_feat[sel]) * \
                    self.f_gain[sel, None]
                self._put(len(self.feat_rows) + 1, self._rows(l, G))
                self.feat_rows.extend(sel.tolist())
            visited[cand] = True
        nr = len(self.feat_rows) + 1
        self.rows, self.norm = self.rows[:nr], self.norm[:nr]
        self.values = self.rows.sum(1)
        self.feat_rows = np.asarray(self.feat_rows, np.int64)
        self.has_row = np.zeros(self.n, bool)
        self.has_row[self.feat_rows] = True
        self.seconds = time.perf_counter() - t0

    def _put(self, i, r):
        self.rows[i:i + len(r)] = r
        nm = self.norm[i:i + len(r)]                 # |r| normalized, in place (float32: the rows are large)
        np.abs(r, out=nm, casting="same_kind")
        nm *= (1 / np.maximum(nm.sum(1, dtype=np.float64), 1e-10)).astype(np.float32)[:, None]

    def _rows(self, lt, G):
        B, T = G.shape[0], self.T
        rows = np.zeros((B, self.n))
        errs = self.nF + np.arange(T)
        if lt < self.L:
            rows[:, errs + lt * T] += (G * self.err_attn[lt]).sum(-1)
            Gx = G + self.lin.layers[lt].vjp(G)
        else:
            Gx = G
        for l in range(lt - 1, -1, -1):
            t, u = self.idx[l]
            if len(t):
                ov = self.ffns[l].out_vjp(Gx)
                b = self.base[l]
                rows[:, b:b + len(t)] = ov[:, t, u] * self.f_act[b:b + len(t)]
            rows[:, errs + l * T] = (Gx * self.err_ffn[l]).sum(-1) + (Gx * self.err_attn[l]).sum(-1)
            Gx = Gx + self.lin.layers[l].vjp(Gx)
        rows[:, self.emb0:self.emb0 + T] = (Gx * self.lin.x[0]).sum(-1)
        return rows

    def prune(self, node_threshold=0.8, edge_threshold=0.98, max_nodes=200):
        """attribution.Attribution.prune, but a neuron without a computed row (a source only) is not dropped for
        having no kept incoming edges, and the edges are scored on the kept columns only (the same result: the others
        are 0): (node mask (n,), (kept columns kc, edge mask (n_targets, len(kc))))."""
        tn = self._target_nodes()
        infl = self._influence(self.norm, tn, normalized=True)
        keep = infl >= A._threshold(infl, node_threshold)
        forced = np.zeros(self.n, bool)
        forced[self.emb0:] = True
        keep |= forced
        if keep.sum() > max_nodes:
            rank = np.where(forced, np.inf, np.where(keep, infl, -np.inf))
            rank[self.logit_node] = -np.inf
            order = np.argsort(-rank, kind="stable")
            keep = np.zeros(self.n, bool)
            keep[order[:max(int(max_nodes) - 1, 0)]] = True
            keep[self.logit_node] = True
        # the pruned adjacency on the kept columns only (the others are 0): with a zero column last for the targets
        # that are not kept, so the influence's tnodes index it
        kc = np.flatnonzero(keep)
        cpos = np.full(self.n, len(kc))
        cpos[kc] = np.arange(len(kc))
        tc = cpos[tn]
        P = np.zeros((len(tn), len(kc) + 1))
        P[:, :-1] = self.rows[:, kc] * keep[tn][:, None]
        An = self._normalize(P)
        pin = self._influence(An, tc, normalized=True)
        w = pin[tc]
        w[0] += 1
        es = An * w[:, None]
        emask = es >= A._threshold(es.ravel(), edge_threshold)
        emask &= P != 0
        emask = emask[:, :-1]
        while True:
            old = keep.copy()
            emask &= keep[tn][:, None] & keep[None, kc]
            out_any = np.zeros(self.n, bool)
            out_any[kc] = emask.any(0)
            keep[:self.emb0] &= out_any[:self.emb0]
            inc = ~self.has_row.copy()
            inc[tn] = emask.any(1)
            keep[:self.nF] &= inc[:self.nF]
            if np.array_equal(keep, old):
                break
        return keep, (kc, emask)                    # the edge mask on the kept columns kc

    def total_effects(self):
        """The signed total effect on the logit of removing each node (the linear model: direct plus every path
        through the rowed neurons), from the rows: e = r0 + sum_k e_k rows[k] / act_k (a DAG: layers increase)."""
        tn = self._target_nodes()
        eff = self.rows[0].copy()
        # process rowed neurons from the top layer down so each one's own total is final when it is propagated
        order = sorted(range(1, len(tn)), key=lambda r: -self.f_layer[tn[r]])
        for r in order:
            k = tn[r]
            a = self.f_act[k]
            if a != 0:
                eff += eff[k] * self.rows[r] / a
        return eff


# ------------------------------------------------------------------ ablation (the integer models, mirrored)

def ablate_int(M, ids, zero):
    """The integer transformer's logits (T, V, real) with the neurons zero ({layer: bool (T, F)}) at h = 0: the
    reference forward (tern/intref.py forward_seq) with the MLP's hidden vector edited."""
    from tern import intref as R
    tokens = np.asarray(ids)
    T = len(tokens)
    pos = np.arange(T)
    x = R.iembed(M.E8, M.Escale, tokens)
    for i in range(M.n_layers):
        Lg = lambda k, i=i: M[f"layers.{i}.{k}"]
        q8, a = R.inorm(x, Lg("attn_norm"))
        Q = R.irope(M.linear(i, "q", q8, a), pos, M.n_heads, M["rope"])
        K = R.irope(M.linear(i, "k", q8, a), pos, M.n_heads, M["rope"])
        V = M.linear(i, "v", q8, a)
        x = R.iadd(x, M.linear(i, "o", *R.inorm(R.iattend_seq(Q, K, V, M.n_heads), Lg("attn_subln"))))
        q8, a = R.inorm(x, Lg("mlp_norm"))
        g = R.imul(R.isilu(M.linear(i, "gate", q8, a), M["silu"]), M.linear(i, "up", q8, a), R.MUL_SHIFT)
        if i in zero:
            g = np.where(zero[i], 0, g)
        x = R.iadd(x, M.linear(i, "down", *R.inorm(g, Lg("mlp_subln"))))
    return R.ihead(M.E8, M.Escale, *R.inorm(x, M["norm"])) / Q16


def ablate_hybrid(cfg, par, ids, zero):
    """The hybrid's logits (T, V, real) with the code units zero ({layer: bool (T, 2F)}) at c8 = 0 (their pairs gone;
    the codes' scales kept): tern/intref_hybrid.py Trainer.forward with the codes edited."""
    from tern import intref_hybrid as IH
    from tern import intref_train as RT
    T, D = len(ids), cfg.D
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0, NG=getattr(cfg, "NG", 0))
    tr = IH.Trainer(c, par, **IH.ckpt_kw(cfg, c.T))
    x = IH.embed(tr.W8("E"), tr.e("E"), np.asarray(ids, np.int64))
    for l in range(cfg.NL):
        hq, ha, _ = RT.inorm(x, tr.g(f"{l}.ga"), c.D0)
        qkv = IH.lin(hq, ha, tr.W8(f"{l}.qkv"), tr.e(f"{l}.qkv"), 20, IH.QKV_MAX)
        q = IH.q_quant(IH.rope(qkv[:, :D], c, tr.tableq), c, tr.qlevels)
        k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tr.table), c)
        v = IH.kv_quant(qkv[:, 2 * D:], c)
        o8, ao = IH.quant(IH.attend(q, k, v, tr.lcfg(l)))
        xm = IH.lin(o8, ao, tr.W8(f"{l}.o"), tr.e(f"{l}.o"), 16, IH.I32MAX, res=x)
        mq, ma, _ = RT.inorm(xm, tr.g(f"{l}.gm"), c.D0)
        p = IH.lin(mq, ma, tr.W8(f"{l}.xy"), tr.e(f"{l}.xy"), 16, IH.P_MAX)
        c8, ac, _ = IH.codes(p, c)
        if l in zero:
            c8 = np.where(zero[l], 0, c8)
        xy, axy = IH.pair(c8, ac, c)
        x = IH.cube(xy, axy, tr.W8(f"{l}.C"), tr.e(f"{l}.C"), xm, c)
    fq, fa, _ = RT.inorm(x, tr.g("gf"), c.D0)
    from . import inspector as I
    return I.hybrid_head(cfg, fq, fa, tr.W8, tr.e)["logits"] / Q16      # (a two-level head: log p(v))


def ablate(backend, ids, zero):
    from . import inspector as I
    if I.kind_of(backend) == "int":
        from tern import intref as R
        M = backend.M if hasattr(backend, "M") else R.IntModel(dict(np.load(backend.model_path)))
        return ablate_int(M, ids, zero)
    cfg, par = (backend.cfg, backend.par) if hasattr(backend, "par") else I._hybrid_params(backend.model_path)
    return ablate_hybrid(cfg, par, ids, zero)


# ------------------------------------------------------------------ the API

def unit_name(f, u):
    if f.kind == "code":
        return f"x{u}" if u < f.F else f"y{u - f.F}"
    return f"n{u}"


def neuron_graph(backend, ids, pos=-1, target=None, node_threshold=0.8, edge_threshold=0.98, max_nodes=200,
                 pieces=None, group="none", max_rows=None, max_entries=1 << 25, inputs=True):
    """The pruned native-neuron attribution graph of the logit of target (default: the top token) at position pos of
    the context ids, as a JSON-serializable dict in lens/attribution.graph's shape (docs/attribution.md).
    group="unit": neurons of one unit at several positions merged into one supernode (activations, influences and
    edge weights summed). inputs=False: no rows for the units (output-side attribution only: which units drive the
    logit, exactly)."""
    if group not in ("none", "unit"):
        raise ValueError(f"group: none or unit, not {group!r}")
    ids = [int(t) for t in ids][-int(backend.info["max_len"]):]
    if not ids:
        raise ValueError("no tokens to attribute")
    T0 = len(ids)
    pos = int(pos) % T0 if -T0 <= int(pos) < T0 else None
    if pos is None:
        raise IndexError(f"position out of the context ({T0} tokens)")
    t0 = time.perf_counter()
    lin, ffns = frozen(backend, ids[:pos + 1])
    t1 = time.perf_counter()
    return graph_of(lin, ffns, target, node_threshold, edge_threshold, max_nodes, pieces, tokens=ids, group=group,
                    max_rows=max_rows, max_entries=max_entries, inputs=inputs, t_linearize=t1 - t0)


def graph_of(lin, ffns, target=None, node_threshold=0.8, edge_threshold=0.98, max_nodes=200, pieces=None, tokens=None,
             group="none", max_rows=None, max_entries=1 << 25, inputs=True, t_linearize=0.0):
    pos = len(lin.ids) - 1
    true = np.asarray(lin.trace.logits[pos], np.float64)      # (a two-level head: log p(v))
    sc = np.asarray(getattr(lin.trace, "scores", lin.trace.logits)[pos], np.float64)   # the linear scores
    target = int(np.argmax(true)) if target is None else int(target)
    if not 0 <= target < len(true):
        raise IndexError(f"target {target} outside the vocabulary ({len(true)})")
    at = NeuronAttribution(lin, ffns, target, max_rows=max_rows, max_entries=max_entries, inputs=inputs)
    t2 = time.perf_counter()
    repl, compl = at.scores()
    keep, (kc, emask) = at.prune(node_threshold, edge_threshold, max_nodes)
    tn = at._target_nodes()
    tn_infl = at._influence(at.norm, tn, normalized=True)
    t_prune = time.perf_counter() - t2
    p = np.exp(true - true.max())
    p /= p.sum()
    piece = (lambda i: pieces([i])[0]) if pieces else (lambda i: str(i))
    L, T = at.L, at.T
    code = bool(ffns) and ffns[0].kind == "code"
    nid, nodes = {}, []

    def add(i, d):
        nid[i] = d["id"]
        nodes.append(d)

    units = {}
    for i in np.flatnonzero(keep):
        i = int(i)
        if i < at.nF:
            l, t, u = int(at.f_layer[i]), int(at.f_pos[i]), int(at.f_feat[i])
            f = ffns[l]
            a = float(at.f_act[i])
            pole = "+" if a > 0 else "-"
            name = unit_name(f, u)
            d = {"id": f"n.{l}.{t}.{u}", "type": "neuron", "layer": l, "pos": t, "unit": u, "feature": None,
                 "pole": pole, "activation": a, "gate": float(f.gate[t, u]) if f.gate is not None else
                 float(at.f_gain[i]), "up": float(f.up[t, u]), "pre": float(at.f_pre[i]),
                 "frozen_gate": float(at.f_gain[i]), "influence": float(tn_infl[i]), "has_inputs": bool(at.has_row[i]),
                 "label": f"L{l}/{name}" + ("+" if a > 0 else MINUS)}
            if code:
                d["half"] = "x" if u < f.F else "y"
                d["approx_inputs"] = True
            add(i, d)
            units.setdefault((l, u), None)
        elif i < at.emb0:
            l, t = divmod(i - at.nF, T)
            e = float(np.sqrt((at.err_ffn[l][t] ** 2).sum() + (at.err_attn[l][t] ** 2).sum()))
            add(i, {"id": f"err.{l}.{t}", "type": "error", "layer": l, "pos": t, "feature": None,
                    "activation": e, "influence": float(tn_infl[i]), "label": f"err L{l}"})
        elif i < at.logit_node:
            t = i - at.emb0
            add(i, {"id": f"emb.{t}", "type": "embedding", "layer": -1, "pos": t, "feature": None,
                    "activation": None, "influence": float(tn_infl[i]), "label": f"tok {piece(lin.ids[t])!r}"})
        else:
            add(i, {"id": f"logit.{pos}.{target}", "type": "logit", "layer": L, "pos": pos, "feature": None,
                    "activation": float(at.values[0]), "influence": 1.0, "label": f"logit {piece(target)!r}"})
    edges = []
    for r, c in zip(*np.nonzero(emask)):
        c = int(kc[c])
        s, d = c, int(tn[r])
        if s in nid and d in nid:
            e = {"source": nid[s], "target": nid[d], "weight": float(at.rows[r, c])}
            if code and d < at.nF:
                e["approx"] = True
            edges.append(e)
    # per unit in the graph: its activation at every position, the tokens its output promotes / suppresses (its write
    # direction through the frozen final norm and the head, at the graph's position)
    Em = lin.E.mean(0)                  # (the centred rows without a second (V, D) copy)
    unit_info = {}
    for (l, u) in units:
        f = ffns[l]
        tt = int(np.argmax(np.abs(f.h[:, u])))
        w = f.out_dirs(np.asarray([tt]), np.asarray([u]))[0] * np.sign(f.h[tt, u] or 1) * lin.sf[pos]
        lg = lin.E @ w - Em @ w
        top = np.argsort(-lg, kind="stable")[:5]
        bot = np.argsort(lg, kind="stable")[:5]
        unit_info[f"{l}.{u}"] = {"layer": l, "unit": u, "name": unit_name(f, u), "acts": f.h[:, u].tolist(),
                                 "promotes": [[int(i), float(lg[i])] for i in top],
                                 "suppresses": [[int(i), float(lg[i])] for i in bot]}
    if group == "unit":
        nodes, edges = _group(nodes, edges)
    edges.sort(key=lambda e: -abs(e["weight"]))
    lin_val = float(at.values[0])
    true_val = float(sc[target] - sc.mean())
    eff = at.total_effects()
    nrm = lambda a, b: float(np.linalg.norm(a) / max(np.linalg.norm(b), 1e-300))
    stats = {"neurons": int(at.nF), "neuron_rows": len(at.feat_rows), "features": int(at.nF),
             "feature_rows": len(at.feat_rows), "linear_value": lin_val, "true_value": true_val,
             "head_gap": lin_val - true_val,
             "attn_gap": [nrm(at.err_attn[l], lin.mid[l] - lin.x[l]) for l in range(L)],
             "ffn_gap": [nrm(at.err_ffn[l], lin.x[l + 1] - lin.mid[l]) for l in range(L)],
             "ffn_error": [nrm(at.err_ffn[l], lin.x[l + 1] - lin.mid[l]) for l in range(L)],
             "negative_pole": {"nodes": int((at.f_act < 0).sum()),
                               "effect": float(eff[:at.nF][at.f_act < 0].sum()),
                               "positive_effect": float(eff[:at.nF][at.f_act > 0].sum())},
             "seconds": {"linearize": t_linearize, "rows": at.seconds, "prune": t_prune}}
    notes = []
    if code:
        notes.append("hybrid: nodes are code units (x_i, y_j), each carrying half of its pairs of the triadic cube; "
                     "their outputs are exact, their in-edges a straight-through proxy (frozen code gate), marked "
                     "approx")
    if len(at.feat_rows) < at.nF and inputs:
        notes.append(f"in-edges computed for {len(at.feat_rows)} of {at.nF} neurons (by estimated influence); the "
                     "rest are sources")
    if not inputs:
        notes.append("output-side attribution only: the units are sources, no in-edges")
    return {"pos": pos, "target": {"id": target, "logit": float(true[target]), "prob": float(p[target]),
                                   "value": true_val, "head": getattr(lin.trace, "head", "flat")},
            "tokens": list(tokens if tokens is not None else lin.ids), "n_layers": L, "kind": lin.kind,
            "source": "neurons", "group": group, "unit_kind": "code" if code else "mlp",
            "nodes": nodes, "edges": edges, "replacement_score": repl, "completeness": compl, "stats": stats,
            "units": unit_info, "notes": notes}


def _group(nodes, edges):
    """Supernodes: the neurons of one (layer, unit) across positions summed (activation, influence; edges between
    the groups summed; pos: the latest position, positions: all)."""
    gid, out, by = {}, [], {}
    for n in nodes:
        if n["type"] != "neuron":
            out.append(n)
            gid[n["id"]] = n["id"]
            continue
        k = f"n.{n['layer']}.u{n['unit']}"
        gid[n["id"]] = k
        g = by.get(k)
        if g is None:
            g = by[k] = {**n, "id": k, "positions": [], "activation": 0.0, "influence": 0.0, "pos": n["pos"],
                         "label": n["label"][:-1]}
            out.append(g)
        g["positions"].append(n["pos"])
        g["activation"] += n["activation"]
        g["influence"] += n["influence"]
        g["pos"] = max(g["pos"], n["pos"])
    for g in by.values():
        g["pole"] = "+" if g["activation"] > 0 else "-"
        g["label"] += "+" if g["activation"] > 0 else MINUS
        g["positions"].sort()
    w = {}
    for e in edges:
        k = (gid[e["source"]], gid[e["target"]])
        if k[0] == k[1]:
            continue
        if k not in w:
            w[k] = {"source": k[0], "target": k[1], "weight": 0.0, **({"approx": True} if e.get("approx") else {})}
        w[k]["weight"] += e["weight"]
    return out, list(w.values())
