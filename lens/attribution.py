"""Attribution graphs (docs/attribution.md): circuit tracing in the style of Ameisen et al. 2025 ("Circuit Tracing:
Revealing Computational Graphs in Language Models"; safety-research/circuit-tracer) for the integer transformer
(tern/intref.py) and the integer hybrid (tern/intref_hybrid.py), on a chat inspector trace (lens/inspector.py).

The replacement model, linearized around one prompt (local replacement):
- every FFN is replaced by its transcoder (site "ffn.{l}": input Trace.mid[l], output x[l+1] - mid[l]) with its
  active set frozen (TopK selection and ReLU gating fixed; for signed ternary codes s z, as sae/model.py's trit kinds,
  the selection, the signs / levels and the per-token scale s fixed): a feature's activation is c times its encoder
  pre-activation with a frozen gate c = activation / pre-activation (1 for TopK-ReLU), so linear in mid[l];
- every error node (l, t) holds what the replacement misses there: the FFN output minus the transcoder's
  a @ W_dec (so b_dec is in it), plus the gap between the true attention output of layer l and its frozen linear
  map below. With all sources at their actual values the replacement reproduces the trace's residual stream exactly;
- attention is the frozen linear map of its OV path: patterns fixed (Trace.attn), every RMSNorm's 1 / rms * gain a
  fixed per-position diagonal, the int8 quantizations of BitLinear / head inputs the identity in real units, the
  hybrid's K / V quantization (ternary or levels) a fixed per-position diagonal on v (v^ / v, from the actual values:
  exact at the trace, an approximation of the quantizer's effect around it);
- the target is the chosen token's logit minus the mean logit at the position, read through the frozen final norm
  and the tied embedding (head) rows: a linear function of the final residual x[L]. A two-level head
  (tern/intref_head2.py): its linear score s_v = gl_g(v) + l_v (rows G_g(v) + E_v, head_rows) minus the mean score;
  log p(v) is s_v minus the two softmax normalizers, which are not linear (target.logit / prob: the exact log p, p).

Nodes: embeddings (one per position), active transcoder features (layer, position, feature), error nodes (layer,
position), the logit. Edges are direct effects (through the residual stream and frozen attention only), computed by
propagating target directions backward through the linear system (vector-Jacobian products, no perturbation): an
edge into a feature is the source's contribution to that feature's encoder pre-activation, into the logit its
contribution to the target. Exact (float64 roundoff): every target's direct contributions sum to its value (a
feature: its activation minus c (b_enc - pre_bias . w_enc); the logit: the linear target value).
Approximate: the linear target value vs the model's integer logit difference (the final norm's int8 quantization and
the head's rounding: measured in stats["head_gap"]).

Pruning as circuit-tracer: influence through the row-normalized |adjacency| ((I - A)^-1 restricted to the target),
nodes kept up to a cumulative node_threshold of influence, edges up to edge_threshold, at most max_nodes nodes.
"""

import numpy as np

EPS = 1e-5          # RMSNorm epsilon of both models (intref.EPS2 / 2^32), in real units
Q16 = 65536.0


# ------------------------------------------------------------------ the frozen linear model

class AttnLin:
    """Layer l's attention as a frozen linear map of its input x (T, D) (real units):
    out_t = Wo (s2_t * O_t), O_t[head] = sum_j P[head, t, j] (mv_j * (Wv (s1_j * x_j)))[head]."""

    def __init__(self, s1, Wv, P, Wo, s2=None, mv=None):
        self.s1, self.Wv, self.P, self.Wo, self.s2, self.mv = s1, Wv, P, Wo, s2, mv
        self.H = P.shape[0]

    def forward(self, x):
        T, D = x.shape
        v = (x * self.s1) @ self.Wv.T
        if self.mv is not None:
            v = v * self.mv
        O = np.einsum("htj,jhd->thd", self.P, v.reshape(T, self.H, -1)).reshape(T, D)
        if self.s2 is not None:
            O = O * self.s2
        return O @ self.Wo.T

    def vjp(self, G):
        """G (B, T, D): the gradient at the output -> the gradient at the input x."""
        B, T, D = G.shape
        H, dh = self.H, D // self.H
        gO = (G.reshape(B * T, D) @ self.Wo).reshape(B, T, D)
        if self.s2 is not None:
            gO = gO * self.s2
        gh = gO.reshape(B, T, H, dh).transpose(2, 1, 0, 3).reshape(H, T, B * dh)
        gv = np.matmul(self.P.transpose(0, 2, 1), gh).reshape(H, T, B, dh).transpose(2, 1, 0, 3).reshape(B, T, D)
        if self.mv is not None:
            gv = gv * self.mv
        return (gv.reshape(B * T, D) @ self.Wv).reshape(B, T, D) * self.s1


class Linearization:
    """A trace's frozen linear model: layers (AttnLin per layer), the readout (sf: final norm diagonal (T, D),
    E: real head rows (V, D)), the trace (x, mid, logits in real units) and the attention gaps
    attn_res[l] = (mid[l] - x[l]) - layers[l].forward(x[l])."""

    def __init__(self, kind, ids, trace, layers, sf, E):
        self.kind, self.ids, self.trace, self.layers, self.sf, self.E = kind, list(ids), trace, layers, sf, E
        self.x = [np.asarray(v, np.float64) for v in trace.x]
        self.mid = [np.asarray(v, np.float64) for v in trace.mid]
        self.attn_res = [self.mid[l] - self.x[l] - A.forward(self.x[l]) for l, A in enumerate(layers)]

    @property
    def n_layers(self):
        return len(self.layers)

    def readout(self, target, pos):
        """The target's direction on x[L] at pos: logit(target) - mean logit through the frozen final norm."""
        return self.sf[pos] * (self.E[target] - self.E.mean(0))

    def logits(self, x=None):
        """The linear readout's logits (T, V) of x (default: the trace's final residual)."""
        x = self.x[-1] if x is None else x
        return (x * self.sf) @ self.E.T

    def replay(self, ffn_out, attn_res=True):
        """The residual stream of the frozen linear model given each layer's FFN output (T, D): with the attention
        gaps (attn_res) it reproduces the trace; without, the linearized model's own stream."""
        x = self.x[0]
        xs, mids = [x], []
        for l, A in enumerate(self.layers):
            m = x + A.forward(x) + (self.attn_res[l] if attn_res else 0)
            mids.append(m)
            x = m + ffn_out[l]
            xs.append(x)
        return xs, mids


def _rms(x):
    return np.sqrt((x * x).mean(-1, keepdims=True) + EPS)


def linearize(backend, ids):
    """The frozen linear model of a backend's model on the context ids (all positions are kept)."""
    from . import inspector as I
    k = I.kind_of(backend)
    # the trace on the lens's engine (inspector.trace: tern by default, numpy's integers bit for bit)
    tr = I.trace(backend, ids) if k in ("int", "hybrid") and I.trace_engine(backend) == "tern" else None
    if k == "int":
        from tern import intref as R
        M = backend.M if hasattr(backend, "M") else R.IntModel(dict(np.load(backend.model_path)))
        return linearize_int(M, ids, tr)
    if k == "hybrid":
        cfg, par = (backend.cfg, backend.par) if hasattr(backend, "par") else I._hybrid_params(backend.model_path)
        return linearize_hybrid(cfg, par, ids, tr)
    raise NotImplementedError(f"attribution needs a numpy reference of the model: {backend.info.get('model')} "
                              f"({getattr(backend, 'name', type(backend).__name__)}) has none (the integer "
                              "transformer and the integer hybrid have)")


def linearize_int(M, ids, tr=None):
    """tr: the context's Trace (inspector.trace), else numpy's (inspector.trace_int)."""
    from tern import intref as R

    from . import inspector as I
    ids = [int(t) for t in ids]
    if tr is None and M.n_layers:
        tr = I.trace_int(M, ids)
    elif tr is None:                                                     # no layers: the head on the embedding
        x0 = R.iembed(M.E8, M.Escale, np.asarray(ids))
        lg = R.ihead(M.E8, M.Escale, *R.inorm(x0, M["norm"])) / Q16
        tr = I.Trace(ids, [x0 / Q16], [], [], [], [], lg, "")
    T, H = len(ids), M.n_heads
    pos = np.arange(T)
    real = lambda n: M[f"{n}.codes"].astype(np.float64) * (float(M[f"{n}.scale"]) / 2.0 ** R.F_W)
    layers = []
    for i in range(M.n_layers):
        L = lambda k, i=i: M[f"layers.{i}.{k}"]
        xi = np.rint(tr.x[i] * Q16).astype(np.int64)            # the trace's integers (exact in float64)
        q8, a = R.inorm(xi, L("attn_norm"))
        Q = R.irope(M.linear(i, "q", q8, a), pos, H, M["rope"])
        K = R.irope(M.linear(i, "k", q8, a), pos, H, M["rope"])
        V = M.linear(i, "v", q8, a)
        O = R.iattend_seq(Q, K, V, H) / Q16
        s1 = L("attn_norm") / 2.0 ** R.F_G / _rms(tr.x[i])
        s2 = L("attn_subln") / 2.0 ** R.F_G / _rms(O)
        layers.append(AttnLin(s1, real(f"layers.{i}.v"), np.asarray(tr.attn[i], np.float64), real(f"layers.{i}.o"),
                              s2=s2))
    sf = M["norm"] / 2.0 ** R.F_G / _rms(tr.x[-1])
    E = M.E8.astype(np.float64) * (M.Escale.astype(np.float64) / 2.0 ** R.F_E)[:, None]
    return Linearization("int", ids, tr, layers, sf, E)


def linearize_hybrid(cfg, par, ids, tr=None):
    """tr: the context's Trace (inspector.trace), else numpy's (inspector.trace_hybrid)."""
    from tern import intref_hybrid as IH
    from tern import intref_train as RT

    from . import inspector as I
    ids = [int(t) for t in ids]
    tr = I.trace_hybrid(cfg, par, ids) if tr is None else tr
    T, D = len(ids), cfg.D
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0, NG=getattr(cfg, "NG", 0))
    real = lambda n: IH.w8(par[n]).astype(np.float64) * (par[n + ".e"].astype(np.float64) / 2.0 ** 32)[:, None]
    layers = []
    for l in range(cfg.NL):
        xi = np.rint(tr.x[l] * Q16).astype(np.int64)
        hq, ha, _ = RT.inorm(xi, par[f"{l}.ga"], c.D0)
        qkv = IH.lin(hq, ha, IH.w8(par[f"{l}.qkv"]), par[f"{l}.qkv.e"], 20, IH.QKV_MAX)
        v = qkv[:, 2 * D:]
        vq = IH.kv_quant(v, c)
        mv = np.where(v != 0, vq / np.where(v != 0, v, 1), 0.0)  # the K / V quantizer as a fixed diagonal on v
        s1 = par[f"{l}.ga"] / Q16 / _rms(tr.x[l])
        Wqkv = real(f"{l}.qkv")
        layers.append(AttnLin(s1, Wqkv[2 * D:], np.asarray(tr.attn[l], np.float64), real(f"{l}.o"), mv=mv))
    sf = par["gf"] / Q16 / _rms(tr.x[-1])
    return Linearization("hybrid", ids, tr, layers, sf, head_rows(cfg, par))


def head_rows(cfg, par):
    """The hybrid's real head rows (V, D) of its linear scores: E's (the flat logits); a two-level head's s_v = gl_g(v)
    + l_v: E_v + G_g(v) (lens/inspector.py hybrid_head's scores). Built in place, group by group (V D float64 once)."""
    from tern import intref_hybrid as IH
    W = IH.w8(par["E"]).astype(np.float64)
    W *= (par["E.e"].astype(np.float64) / 2.0 ** 32)[:, None]
    if getattr(cfg, "NG", 0):
        G = IH.w8(par["grp"]).astype(np.float64) * (par["grp.e"].astype(np.float64) / 2.0 ** 32)[:, None]
        groups = np.asarray(cfg.groups)
        for g in range(cfg.NG):
            W[groups == g] += G[g]
    return W


# ------------------------------------------------------------------ transcoders

def _tc_of(transcoders, l):
    if not transcoders:
        return None
    return transcoders.get(l, transcoders.get(f"ffn.{l}"))


def load_transcoders(model_path):
    """{layer: transcoder} of the FFN transcoders (sites "ffn.{l}") found for a model by lens/dictionaries.py."""
    from . import dictionaries as Dm  # lazy: another module's (lens/dictionaries.py)
    found = Dm.find(model_path)
    items = found.items() if isinstance(found, dict) else ((None, f) for f in (found or []))
    out = {}
    for key, f in items:
        d = f if hasattr(f, "encode") else Dm.Dictionary.load(f, model=model_path)
        site = getattr(d, "site", None) or (key if isinstance(key, str) else None)
        kind = getattr(d, "kind", "transcoder")
        if site and site.startswith("ffn.") and kind in (None, "transcoder"):
            out[int(site.split(".")[1])] = d
    return out


class Unsupported(ValueError):
    """A transcoder an attribution graph cannot trace through (sae/transcoder.py's tc-sparse and tc-dense)."""


def unsupported_reason(tc, layer):
    """Why a transcoder cannot be traced (None if it can): a graph needs an encoder linear in the residual given a
    frozen gate. tc-sparse: with its codes frozen (selection, signs, gains, the per-token scale) the cube's output is
    a constant of the prompt, with no linear path from the residual stream (its sources would be bilinear in two code
    families with no frozen-gate linearization); tc-dense: no sparse features at all."""
    if getattr(tc, "graphable", True):
        return None
    what = getattr(tc, "arch", None) or getattr(tc, "code", "transcoder")
    why = ("its frozen codes make the FFN a constant of the prompt (no linear path from the residual stream)"
           if getattr(tc, "tc", None) == "sparse" else "it has no sparse features")
    return (f"the transcoder ffn.{layer} is a {what}: attribution graphs trace TopK-MLP transcoders only (tc-mlp, or "
            f"lens.dictionaries' topk); {why}")


# ------------------------------------------------------------------ attribution

class Attribution:
    """The graph over all nodes: features [0, nF), errors [nF, nF + L T) (index nF + l T + t), embeddings (T), the
    logit (last). rows (n_targets, n): direct effects on each target (row 0: the logit, then the features in
    feat_rows order); values[r]: the sum of row r (the logit target; a feature's activation less c times its encoder
    constant b_enc - pre_bias . w_enc). A feature's frozen gate c = activation / pre-activation (1 for TopK-ReLU codes;
    s z / pre for signed ternary codes s z): its targets' directions are c w_enc, so its in-edges are contributions to
    its activation. attn_res=False leaves the attention gaps out: the targets are then the linearized model's own."""

    def __init__(self, lin, transcoders, target, attn_res=True, max_feature_nodes=None, batch=None,
                 on_unsupported="raise"):
        self.lin = lin
        X = lin
        L, T = lin.n_layers, len(lin.ids)
        D = lin.x[0].shape[1]
        self.L, self.T, self.D, self.pos, self.target = L, T, D, T - 1, int(target)
        # sources
        fl, fp, ff, fa, fc, fg, fpre, enc, dec = [], [], [], [], [], [], [], [], []
        self.err_ffn, self.err_attn = [], []
        self.tcs, self.notes = [], []
        for l in range(L):
            out = X.x[l + 1] - X.mid[l]
            tc = _tc_of(transcoders, l)
            why = None if tc is None else unsupported_reason(tc, l)
            if why:
                if on_unsupported == "raise":
                    raise Unsupported(why)
                self.notes.append(why + ": its FFN output is in the error nodes")
                tc = None
            self.tcs.append(tc)
            if tc is None:
                self.err_ffn.append(out)
            else:
                acts = np.asarray(tc.encode(X.mid[l]), np.float64)
                W_enc, W_dec = np.asarray(tc.W_enc, np.float64), np.asarray(tc.W_dec, np.float64)
                const = np.asarray(tc.b_enc, np.float64) - np.asarray(tc.pre_bias, np.float64) @ W_enc
                # the input transform h = (mid * in_gain) * in_scale(mid) (identity for lens.dictionaries' own):
                # in_gain folded into the encoder, the per-row in_scale s frozen like the gate
                g_in = np.asarray(getattr(tc, "in_gain", np.ones(D)), np.float64)
                s_in = np.asarray(tc.in_scale(X.mid[l]) if hasattr(tc, "in_scale") else np.ones(T), np.float64)
                W_eff = W_enc * g_in[:, None]
                t, f = np.nonzero(acts)
                pre = s_in[t] * (X.mid[l][t] * W_eff[:, f].T).sum(-1) + const[f]
                # the frozen gate: activation = c pre (TopK-ReLU: c = 1, up to the input's int8 rounding for a
                # transcoder reading the hybrid's quantized FFN input; signed codes s z: c = s z / pre)
                c = np.where(pre != 0, acts[t, f] / np.where(pre != 0, pre, 1), 0.0)
                fl.append(np.full(len(t), l)), fp.append(t), ff.append(f), fa.append(acts[t, f])
                fc.append(c * const[f]), fg.append(c * s_in[t]), fpre.append(pre)
                enc.append(W_eff), dec.append(W_dec)
                self.err_ffn.append(out - acts @ W_dec)          # b_dec and the transcoder's error
            self.err_attn.append(X.attn_res[l] if attn_res else np.zeros((T, D)))
        cat = lambda a, dt: np.concatenate(a).astype(dt) if a else np.zeros(0, dt)
        self.f_layer, self.f_pos, self.f_feat = cat(fl, np.int64), cat(fp, np.int64), cat(ff, np.int64)
        self.f_act, self.f_const = cat(fa, np.float64), cat(fc, np.float64)
        self.f_gain, self.f_pre = cat(fg, np.float64), cat(fpre, np.float64)
        self.enc = {l: e for l, e in zip([l for l in range(L) if self.tcs[l] is not None], enc)}
        self.dec = {l: d for l, d in zip([l for l in range(L) if self.tcs[l] is not None], dec)}
        nF = len(self.f_act)
        self.nF, self.nE = nF, L * T
        self.emb0 = nF + L * T
        self.n = self.emb0 + T + 1
        self.logit_node = self.n - 1
        # per layer: the active features at each position (indices into the feature list)
        self.by_lp = {}
        for i in range(nF):
            self.by_lp.setdefault((int(self.f_layer[i]), int(self.f_pos[i])), []).append(i)
        self.by_lp = {k: np.asarray(v) for k, v in self.by_lp.items()}
        self.batch = batch or int(max(1, min(512, (1 << 22) // max(1, T * D))))
        # targets
        w = lin.readout(self.target, self.pos)
        G = np.zeros((1, T, D))
        G[0, self.pos] = w
        cap = nF if max_feature_nodes is None else min(nF, int(max_feature_nodes))
        if max_feature_nodes is None:                       # memory: at most 2^24 float64 entries per matrix
            cap = min(cap, max(1, (1 << 24) // self.n - 1))
        self.rows = np.zeros((cap + 1, self.n))             # direct effects; norm: rows of |.| summing to 1
        self.norm = np.zeros((cap + 1, self.n))
        self.feat_rows = []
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
                G[np.arange(len(sel)), self.f_pos[sel]] = self.enc[l][:, self.f_feat[sel]].T * self.f_gain[sel, None]
                self._put(len(self.feat_rows) + 1, self._rows(l, G))
                self.feat_rows.extend(sel.tolist())
            visited[cand] = True
        nr = len(self.feat_rows) + 1
        self.rows, self.norm = self.rows[:nr], self.norm[:nr]
        self.values = self.rows.sum(1)
        self.feat_rows = np.asarray(self.feat_rows, np.int64)

    def _put(self, i, r):
        self.rows[i:i + len(r)] = r
        self.norm[i:i + len(r)] = self._normalize(r)

    def err(self, l, t):
        return self.nF + l * self.T + t

    def _target_nodes(self):
        return np.concatenate([[self.logit_node], np.asarray(self.feat_rows, np.int64)]).astype(np.int64)

    def _rows(self, lt, G):
        """Direct effects of every source on targets read at mid[lt] (lt < L: features of layer lt) or at x[L]
        (lt = L: the logit), G (B, T, D) their directions: the gradient propagated down through frozen attention."""
        B, T = G.shape[0], self.T
        rows = np.zeros((B, self.n))
        errs = self.nF + np.arange(T)
        if lt < self.L:
            rows[:, errs + lt * T] += (G * self.err_attn[lt]).sum(-1)
            Gx = G + self.lin.layers[lt].vjp(G)
        else:
            Gx = G
        for l in range(lt - 1, -1, -1):
            # Gx: the gradient at x[l + 1], where layer l's FFN writes: its features and error
            if self.tcs[l] is not None:
                W = self.dec[l]
                for t in range(T):
                    idx = self.by_lp.get((l, t))
                    if idx is not None:
                        rows[:, idx] = (Gx[:, t] @ W[self.f_feat[idx]].T) * self.f_act[idx]
            rows[:, errs + l * T] = (Gx * self.err_ffn[l]).sum(-1) + (Gx * self.err_attn[l]).sum(-1)
            Gx = Gx + self.lin.layers[l].vjp(Gx)
        rows[:, self.emb0:self.emb0 + T] = (Gx * self.lin.x[0]).sum(-1)
        return rows

    @staticmethod
    def _normalize(rows):
        a = np.abs(rows)
        return a / np.maximum(a.sum(1, keepdims=True), 1e-10)

    def _influence(self, rows, tnodes, normalized=False):
        """Influence of every node on the logit: w (A + A^2 + ...) over the row-normalized |direct effects|, A's
        nonzero rows being the targets (tnodes); w = 1 on the logit."""
        A = rows if normalized else self._normalize(rows)
        cur = A[0].copy()
        infl = cur.copy()
        for _ in range(1000):
            cur = cur[tnodes] @ A
            if not cur.any():
                break
            infl += cur
        return infl

    def scores(self):
        """(replacement score, completeness score) as circuit-tracer's compute_graph_scores."""
        A = self.norm
        tn = self._target_nodes()
        infl = self._influence(A, tn, normalized=True)
        tok = infl[self.emb0:self.emb0 + self.T].sum()
        err = infl[self.nF:self.emb0].sum()
        repl = tok / (tok + err) if tok + err > 0 else 1.0
        out = infl.copy()
        out[self.logit_node] += 1
        nonerr = np.ones(self.n)
        nonerr[tn] = 1 - A[:, self.nF:self.emb0].sum(1)
        nonerr[tn[A.sum(1) == 0]] = 1
        return float(repl), float((nonerr * out).sum() / out.sum())

    def prune(self, node_threshold=0.8, edge_threshold=0.98, max_nodes=200):
        """(node mask (n,), edge mask (n_targets, n)) as circuit-tracer's prune_graph, with a cap on the nodes."""
        tn = self._target_nodes()
        infl = self._influence(self.norm, tn, normalized=True)
        keep = infl >= _threshold(infl, node_threshold)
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
        P = self.rows * keep[tn][:, None] * keep[None, :]
        An = self._normalize(P)
        pin = self._influence(An, tn, normalized=True)
        w = pin[tn]
        w[0] += 1
        es = An * w[:, None]
        emask = es >= _threshold(es.ravel(), edge_threshold)
        emask &= P != 0
        tpos = np.full(self.n, -1)
        tpos[tn] = np.arange(len(tn))
        while True:
            old = keep.copy()
            emask &= keep[tn][:, None] & keep[None, :]
            out_any = emask.any(0)
            keep[:self.emb0] &= out_any[:self.emb0]
            inc = np.zeros(self.n, bool)
            inc[tn] = emask.any(1)
            keep[:self.nF] &= inc[:self.nF]
            if np.array_equal(keep, old):
                break
        return keep, emask


def _threshold(scores, frac):
    s = np.asarray(scores).ravel()
    s = np.sort(s[s > 0])[::-1]
    tot = s.sum()
    if not len(s) or tot <= 0:
        return np.inf
    i = min(int(np.searchsorted(np.cumsum(s) / tot, frac)), len(s) - 1)
    return s[i]


# ------------------------------------------------------------------ the API

def graph(backend, ids, transcoders, pos=-1, target=None, node_threshold=0.8, edge_threshold=0.98, max_nodes=200,
          pieces=None, max_feature_nodes=None, on_unsupported="raise"):
    """The pruned attribution graph of the logit of target (default: the model's top token) at position pos of
    the context ids, as JSON-serializable dict (docs/attribution.md). A transcoder it cannot trace through
    (unsupported_reason: tc-sparse, tc-dense): on_unsupported "raise" raises Unsupported (a ValueError) with the
    reason; "error" puts that layer's FFN in its error nodes, as without a transcoder, and says so in "notes"."""
    if on_unsupported == "raise":
        for l, tc in sorted((transcoders or {}).items(), key=lambda kv: str(kv[0])):
            why = unsupported_reason(tc, int(str(l).split(".")[-1]))
            if why:
                raise Unsupported(why)
    ids = [int(t) for t in ids][-int(backend.info["max_len"]):]
    if not ids:
        raise ValueError("no tokens to attribute")
    T0 = len(ids)
    pos = int(pos) % T0 if -T0 <= int(pos) < T0 else None
    if pos is None:
        raise IndexError(f"position out of the context ({T0} tokens)")
    lin = linearize(backend, ids[:pos + 1])
    return graph_of(lin, transcoders, target, node_threshold, edge_threshold, max_nodes, pieces, max_feature_nodes,
                    tokens=ids, on_unsupported=on_unsupported)


def graph_of(lin, transcoders, target=None, node_threshold=0.8, edge_threshold=0.98, max_nodes=200, pieces=None,
             max_feature_nodes=None, tokens=None, on_unsupported="raise"):
    pos = len(lin.ids) - 1
    true = np.asarray(lin.trace.logits[pos], np.float64)      # (a two-level head: log p(v))
    sc = np.asarray(getattr(lin.trace, "scores", lin.trace.logits)[pos], np.float64)   # the linear scores
    target = int(np.argmax(true)) if target is None else int(target)
    if not 0 <= target < len(true):
        raise IndexError(f"target {target} outside the vocabulary ({len(true)})")
    at = Attribution(lin, transcoders, target, max_feature_nodes=max_feature_nodes, on_unsupported=on_unsupported)
    repl, compl = at.scores()
    keep, emask = at.prune(node_threshold, edge_threshold, max_nodes)
    tn = at._target_nodes()
    tn_infl = at._influence(at.norm, tn, normalized=True)
    p = np.exp(true - true.max())
    p /= p.sum()
    piece = (lambda i: pieces([i])[0]) if pieces else (lambda i: str(i))
    L, T = at.L, at.T
    nid, nodes = {}, []

    def add(i, d):
        nid[i] = d["id"]
        nodes.append(d)

    for i in np.flatnonzero(keep):
        i = int(i)
        if i < at.nF:
            l, t, f = int(at.f_layer[i]), int(at.f_pos[i]), int(at.f_feat[i])
            add(i, {"id": f"f.{l}.{t}.{f}", "type": "feature", "layer": l, "pos": t, "feature": f,
                    "activation": float(at.f_act[i]), "pre": float(at.f_pre[i]), "influence": float(tn_infl[i]),
                    "label": f"L{l}/{f}"})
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
        s, d = int(c), int(tn[r])
        if s in nid and d in nid:
            edges.append({"source": nid[s], "target": nid[d], "weight": float(at.rows[r, c])})
    edges.sort(key=lambda e: -abs(e["weight"]))
    lin_val = float(at.values[0])
    true_val = float(sc[target] - sc.mean())
    stats = {"features": int(at.nF), "feature_rows": len(at.feat_rows),
             "linear_value": lin_val, "true_value": true_val, "head_gap": lin_val - true_val,
             "attn_gap": [float(np.linalg.norm(at.err_attn[l]) / max(np.linalg.norm(lin.mid[l] - lin.x[l]), 1e-300))
                          for l in range(L)],
             "ffn_error": [float(np.linalg.norm(at.err_ffn[l]) / max(np.linalg.norm(lin.x[l + 1] - lin.mid[l]), 1e-300))
                           for l in range(L)]}
    return {"pos": pos, "target": {"id": target, "logit": float(true[target]), "prob": float(p[target]),
                                   "value": true_val, "head": getattr(lin.trace, "head", "flat")},
            "tokens": list(tokens if tokens is not None else lin.ids), "n_layers": L, "kind": lin.kind,
            "nodes": nodes, "edges": edges, "replacement_score": repl, "completeness": compl, "stats": stats,
            "notes": list(at.notes)}
