"""The triadic FFN as a bilinear form: M_u from the weights, its SVD, the global spectra of C, the exact integer pair
attribution of one token, and the exact integer forward with hooks (docs/bilinear.md).

Real units (tern/intref_hybrid.py): C_real = C8 e / 2^32 (D, F^2), the codes' real values a^ = c8x acx / 2^32 and
b^ = c8y acy / 2^32 (unit vectors up to the int8 rounding: the l2-normalized code halves), and the FFN's output

    y = sqrt(D0) C_real (a^ (x) b^)          (pair k = i F + j: a^_i b^_j)

before the cube's output rounding (y is Q16: rshr(acc mult, 22) with acc = xy16 C8^T and mult = rshr(a' e, 34)).
For a residual direction u: u . y = sqrt(D0) a^T M_u b^, M_u = reshape(u^T C_real, F, F) = sum_s sigma_s a_s b_s^T.
"""

import math
from functools import cached_property
from pathlib import Path

import numpy as np

from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern import intref_train as RT

I64 = np.int64
Q16 = 65536.0
U_BITS = 20             # an integer direction for the exact attribution: u scaled to max |u_int| = 2^20
LO = 23                 # the exact attribution's limb split of u_d mult_d (|.| < 2^46)


def tokenizer_path(ckpt):
    """The checkpoint's run's tokenizer.json, else data/mix's (as edit/model.py)."""
    for p in (Path(ckpt) / "tokenizer.json", Path(ckpt).parent / "tokenizer.json", Path("data/mix/tokenizer.json")):
        if p.exists():
            return p
    raise FileNotFoundError("tokenizer.json")


def load_cfg(ckpt):
    """The checkpoint's Cfg: its run's cfg.npy (RUN/step_N), or its own (a copied checkpoint directory)."""
    p = Path(ckpt)
    return IH.Cfg.load(str(p if (p / "cfg.npy").exists() else p.parent))


class Model:
    """An integer hybrid checkpoint (read-only) with the int8 copies and the real matrices it reads."""

    def __init__(self, cfg, par, tok=None):
        self.cfg, self.par, self.tok = cfg, par, tok
        self.ckpt = None
        self.D, self.F, self.NL, self.D0 = cfg.D, cfg.F, cfg.NL, cfg.D0
        self.sqd = math.sqrt(cfg.D0)
        self.W8 = {n: IH.w8(par[n]) for n, _, _ in IH.mat_names(cfg)}
        self.e = {n: np.asarray(par[n + ".e"], I64) for n, _, _ in IH.mat_names(cfg)}
        self.g = {n: np.asarray(par[n], I64).reshape(-1) for n in IH.gain_names(cfg)}
        self._rope = {}

    @classmethod
    def load(cls, ckpt, tokenizer=True):
        cfg, par = HD.load_params(str(ckpt), load_cfg(ckpt))
        tok = None
        if tokenizer:
            from ternary.tokens import Tokenizer
            try:
                tok = Tokenizer(tokenizer_path(ckpt))
            except FileNotFoundError:
                tok = None
        m = cls(cfg, par, tok)
        m.ckpt = str(ckpt)
        return m

    # -------------------------------------------------------------- real weights
    def real(self, n):
        return self.W8[n].astype(np.float64) * (self.e[n][:, None] / 2.0 ** 32)

    def C(self, l):
        """C_real of layer l (D, F^2)."""
        return self.real(f"{l}.C")

    def gain(self, n):
        return self.g[n].astype(np.float64) / Q16

    @cached_property
    def E(self):
        """The tied embedding / head rows, real (V, D) float32."""
        return self.real("E").astype(np.float32)

    @cached_property
    def E_mean(self):
        return self.E.astype(np.float64).mean(axis=0)

    @cached_property
    def E_unit(self):
        n = np.linalg.norm(self.E, axis=1, keepdims=True)
        return self.E / np.maximum(n, 1e-12)

    def piece(self, i):
        return self.tok.decode([int(i)]) if self.tok is not None else str(int(i))

    def token_id(self, t):
        """A token id from an int, a numeric string, or a text that encodes to one token (" Paris")."""
        if isinstance(t, (int, np.integer)):
            return int(t)
        if isinstance(t, str) and t.lstrip("-").isdigit():
            return int(t)
        if self.tok is None:
            raise ValueError(f"no tokenizer to encode {t!r}")
        ids = self.tok.encode(t)
        if len(ids) != 1:
            raise ValueError(f"{t!r} is {len(ids)} tokens {ids}: give a single token (or its id)")
        return ids[0]

    def encode(self, text, bos=True):
        return ([0] if bos else []) + self.tok.encode(text)

    # -------------------------------------------------------------- directions
    def logit_direction(self, token, center=True):
        """The residual direction whose dot with the final state (over its RMS) is the token's logit (centered: minus
        the mean logit): (E_v - mean_w E_w) * gf, real (D,). The final norm's int8 rounding is ignored (lens/dla.py)."""
        w = self.E[self.token_id(token)].astype(np.float64)
        if center:
            w = w - self.E_mean
        return w * self.gain("gf")

    def labels(self, r, n=5):
        """The tokens whose embeddings align best with direction r (cosine): (top positive, top negative)."""
        r = np.asarray(r, np.float64)
        c = self.E_unit @ (r / max(np.linalg.norm(r), 1e-300)).astype(np.float32)
        hi, lo = np.argsort(-c)[:n], np.argsort(c)[:n]
        f = lambda ix: [{"id": int(i), "piece": self.piece(i), "cos": round(float(c[i]), 4)} for i in ix]  # noqa: E731
        return f(hi), f(lo)

    def code_input(self, l, half, v):
        """The residual direction that drives code direction v (F,) of half 0 (a) / 1 (b) of layer l: the gradient
        of v . p wrt the normed input's numerator, gm * (Wxy_half^T v) (the norm's 1 / rms and the code's own
        l2 normalization are per-token scalars)."""
        F = self.F
        W = self.real(f"{l}.xy")[half * F:(half + 1) * F]
        return self.gain(f"{l}.gm") * (W.T @ np.asarray(v, np.float64))

    # -------------------------------------------------------------- forward
    def rope(self, T):
        if T not in self._rope:
            self._rope[T] = IH.ckpt_tables(self.cfg, T)
        return self._rope[T]

    def forward(self, ids, hooks=None, keep=False, rows=None, xy_hook=None):
        """tern/intref_hybrid.py's training forward (B = 1), bit for bit, with optional hooks {l: fn(l, L) -> dy
        (T, D) Q16 int or None} added to layer l's FFN output (x = clamp(xm + clamp(y + dy))). L: the layer's tape
        (xm, c8, ac, xy, axy, acc, mult, y). xy_hook(l, c8, ac, xy, axy) -> xy: replaces the pair codes before the
        cube (bilinear/sparsity.py's zeroed pairs). keep: return the tapes too. rows: the positions whose logits to
        return (default all). Returns (logits Q16 int64 (len(rows), V), tapes or None, final x)."""
        cfg = self.cfg
        T = len(ids)
        c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0)
        table, tableq = self.rope(T)
        D = c.D
        hooks = hooks or {}
        x = IH.embed(self.W8["E"], self.e["E"], np.asarray(ids, I64))
        tapes = []
        for l in range(c.NL):
            hq, ha, _ = RT.inorm(x, self.g[f"{l}.ga"], c.D0)
            qkv = IH.lin(hq, ha, self.W8[f"{l}.qkv"], self.e[f"{l}.qkv"], 20, IH.QKV_MAX)
            tk, tq = IH.ckpt_layer_tables(cfg, T, l, (table, tableq))   # (rope_glob: its global heads')
            q = IH.rope(qkv[:, :D], c, tq)
            k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tk), c)
            v = IH.kv_quant(qkv[:, 2 * D:], c)
            o8, ao = IH.quant(IH.gate_of(self.W8.get(f"{l}.g"), self.e.get(f"{l}.g"), hq, ha, IH.attend(q, k, v, c), c.H))
            xm = IH.lin(o8, ao, self.W8[f"{l}.o"], self.e[f"{l}.o"], 16, IH.I32MAX, res=x)
            mq, ma, _ = RT.inorm(xm, self.g[f"{l}.gm"], c.D0)
            p = IH.lin(mq, ma, self.W8[f"{l}.xy"], self.e[f"{l}.xy"], 16, IH.P_MAX)
            c8, ac, _ = IH.codes(p, c)
            xy, axy = IH.pair(c8, ac, c)
            if xy_hook is not None:
                xy = np.asarray(xy_hook(l, c8, ac, xy, axy), I64)
            # IH.cube, its parts kept
            acc = IH.mm(xy, self.W8[f"{l}.C"].T)
            a2 = IH.rshr(axy * IH.sqd(c.D0), 14)
            mult = IH.rshr(a2[:, None] * self.e[f"{l}.C"][None, :], 34)
            y = IH.clampc(IH.rshr(acc * mult, 22), IH.I32MAX)
            L = {"xm": xm, "c8": c8, "ac": ac, "xy": xy, "axy": axy, "acc": acc, "mult": mult, "y": y}
            if l in hooks:
                dy = hooks[l](l, L)
                if dy is not None:
                    y = IH.clampc(y + np.asarray(dy, I64), IH.I32MAX)
            x = IH.clampc(xm + y, IH.I32MAX)
            if keep:
                tapes.append(L)
        rows = np.arange(T) if rows is None else np.atleast_1d(np.asarray(rows))
        fq, fa, _ = RT.inorm(x[rows], self.g["gf"], c.D0)
        logits = IH.lin(fq, fa, self.W8["E"], self.e["E"], 16, IH.I32MAX)
        return logits, (tapes if keep else None), x

    def code_values(self, L, t=None):
        """(a^, b^) real (T, F) each (or one row t): c8 ac / 2^32 per half."""
        F = self.F
        c8 = L["c8"] if t is None else L["c8"][t:t + 1]
        ac = L["ac"] if t is None else L["ac"][t:t + 1]
        a = c8[:, :F] * (ac[:, 0:1] / 2.0 ** 32)
        b = c8[:, F:] * (ac[:, 1:2] / 2.0 ** 32)
        return (a, b) if t is None else (a[0], b[0])


# ------------------------------------------------------------------ weight-based analysis

def M_u(m, l, u, C=None):
    """reshape(u^T C_real, F, F): u . y = sqrt(D0) a^T M_u b^."""
    C = m.C(l) if C is None else C
    return (np.asarray(u, np.float64) @ C).reshape(m.F, m.F)


def spectrum_stats(s2):
    """Statistics of a spectrum of energies s2 = sigma^2 (descending): effective rank exp(H(p)) (p = s2 / sum),
    participation ratio (sum s2)^2 / sum s2^2, and the energy fraction of the top k."""
    s2 = np.clip(np.sort(np.asarray(s2, np.float64))[::-1], 0, None)
    tot = s2.sum()
    if tot <= 0:
        return {"eff_rank": 0.0, "participation": 0.0, "energy_top": {}, "n": len(s2)}
    p = s2 / tot
    nz = p[p > 0]
    cum = np.cumsum(p)
    ks = [k for k in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if k < len(s2)]
    return {"eff_rank": float(np.exp(-(nz * np.log(nz)).sum())), "participation": float(tot ** 2 / (s2 ** 2).sum()),
            "energy_top": {str(k): float(cum[k - 1]) for k in ks},
            "rank50": int(np.searchsorted(cum, 0.5) + 1), "rank90": int(np.searchsorted(cum, 0.9) + 1),
            "rank99": int(np.searchsorted(cum, 0.99) + 1), "n": len(s2)}


def svd_pairs(m, l, u, top=4, n_labels=5, C=None):
    """M_u's SVD at layer l: the spectrum, the strength, the top singular pairs (code directions a_s, b_s, their
    residual input directions and token labels)."""
    M = M_u(m, l, u, C)
    U, S, Vt = np.linalg.svd(M)
    st = spectrum_stats(S ** 2)
    pairs = []
    for s in range(min(top, len(S))):
        a, b = U[:, s], Vt[s]
        ra, rb = m.code_input(l, 0, a), m.code_input(l, 1, b)
        la, lb = m.labels(ra, n_labels), m.labels(rb, n_labels)
        pairs.append({"s": s, "sigma": float(S[s]), "max_push": float(S[s] * m.sqd),
                      "a_units": top_units(a), "b_units": top_units(b),
                      "a_tokens": {"+": la[0], "-": la[1]}, "b_tokens": {"+": lb[0], "-": lb[1]}})
    return {"layer": l, "fro": float(np.linalg.norm(M)), "sigma1": float(S[0]), "max_push": float(S[0] * m.sqd),
            "sigma": [float(v) for v in S], "stats": st, "pairs": pairs, "U": U, "S": S, "Vt": Vt}


def top_units(v, n=4):
    ix = np.argsort(-np.abs(v))[:n]
    return [[int(i), round(float(v[i]), 3)] for i in ix]


def weight_analysis(m, u, layers=None, top=4, n_labels=5):
    """svd_pairs at every layer (default all), without the matrices (JSON-ready)."""
    out = []
    for l in (range(m.NL) if layers is None else layers):
        r = svd_pairs(m, l, u, top, n_labels)
        for k in ("U", "S", "Vt"):
            r.pop(k)
        out.append(r)
    return out


# ------------------------------------------------------------------ global structure of C

def global_structure(m, l, C=None):
    """The spectra of C_real (D, F^2) at layer l and of the (D, F, F) tensor's unfoldings: mode d (the matrix itself:
    output directions), mode a ((F, D F): the x-half's code directions), mode b. Through Gram matrices (D x D, F x F):
    no D F^2 x D F^2 object."""
    C = m.C(l) if C is None else C
    F, D = m.F, m.D
    T = C.reshape(D, F, F)
    s_d = np.linalg.eigvalsh(C @ C.T)
    s_a = np.linalg.eigvalsh(np.einsum("dij,dkj->ik", T, T))
    s_b = np.linalg.eigvalsh(np.einsum("dij,dik->jk", T, T))
    return {"layer": l, "fro": float(np.linalg.norm(C)), "mode_d": spectrum_stats(s_d), "mode_a": spectrum_stats(s_a),
            "mode_b": spectrum_stats(s_b)}


def random_baseline(D, F, seed=0):
    """spectrum_stats of a Gaussian matrix of C's shape (D, F^2) and of its mode-a unfolding: what full rank looks
    like at this aspect ratio (Marchenko-Pastur)."""
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((D, F * F))
    T = G.reshape(D, F, F)
    return {"mode_d": spectrum_stats(np.linalg.eigvalsh(G @ G.T)),
            "mode_a": spectrum_stats(np.linalg.eigvalsh(np.einsum("dij,dkj->ik", T, T)))}


# ------------------------------------------------------------------ exact pair attribution

def int_direction(u):
    """An integer direction u_int = rint(u 2^20 / max |u|) and its scale (u_int ~ u scale)."""
    u = np.asarray(u, np.float64)
    scale = (1 << U_BITS) / max(np.abs(u).max(), 1e-300)
    return np.rint(u * scale).astype(I64), scale


def pair_attribution(m, L, t, u_int):
    """The exact split of u_int . (layer output at position t) into the F^2 pair contributions (Python ints, units of
    2^-38: Q16 y times 2^22):

        pair k:   c_k = xy16_k W_k,  W_k = sum_d u_d mult_d C8[d, k]          (exact, no rounding)
        sum_k c_k = P = sum_d u_d acc_d mult_d                                 (asserted: bit for bit)
        rounding  R = sum_d u_d (y_d 2^22 - acc_d mult_d)                      (the cube's rshr(., 22) per entry,
                                                                                and its clamp: |R| <= 2^21 sum |u|)
        actual    A = sum_d u_d y_d:  A 2^22 = P + R                           (asserted: bit for bit)

    Returns (c (F^2,) object array of ints, P, R, A)."""
    u = np.asarray(u_int, I64)
    assert np.abs(u).max() <= 1 << 30
    xy = np.asarray(L["xy"][t], I64)
    mult = np.asarray(L["mult"][t], I64)
    acc = np.asarray(L["acc"][t], I64)
    y = np.asarray(L["y"][t], I64)
    C8 = m.W8[f"{L['layer']}.C"]                         # L: a tape with its layer
    w = u * mult                                        # |.| < 2^30 2^26
    hi, lo = w >> LO, w & ((1 << LO) - 1)               # w = hi 2^23 + lo, 0 <= lo < 2^23
    C8f = C8.astype(np.float64)
    # every partial sum below 2^53: |lo C8| < 2^30, |hi C8| < 2^40, 1024 rows at most
    assert int(np.abs(hi).max()) * 127 * len(w) < 1 << 53
    s_lo = (lo.astype(np.float64) @ C8f).astype(I64).astype(object)
    s_hi = (hi.astype(np.float64) @ C8f).astype(I64).astype(object)
    W = s_hi * (1 << LO) + s_lo
    c = xy.astype(object) * W
    P = int(sum(c))
    prod = [int(a) * int(b) for a, b in zip(acc, mult)]          # acc mult < 2^60 (the forward's own bound)
    P_ref = sum(int(ud) * pd for ud, pd in zip(u, prod))
    assert P == P_ref, (P, P_ref)
    R = sum(int(ud) * ((int(yd) << 22) - pd) for ud, yd, pd in zip(u, y, prod))
    A = sum(int(ud) * int(yd) for ud, yd in zip(u, y))
    assert A * (1 << 22) == P + R
    assert abs(R) <= (1 << 21) * int(np.abs(u).sum()) or np.abs(y).max() >= IH.I32MAX
    return c, P, R, A


def concentration(c, total=None):
    """How many pairs carry the contribution: by |c| mass (n50, n90 of sum |c|) and of the net (the fewest top
    pairs, largest first, whose partial sum reaches 50 / 90% of the net total; None if never)."""
    v = np.array([float(x) for x in c])
    tot = float(sum(c)) if total is None else float(total)
    a = np.sort(np.abs(v))[::-1]
    ca = np.cumsum(a) / max(a.sum(), 1e-300)
    out = {"abs_n50": int(np.searchsorted(ca, 0.5) + 1), "abs_n90": int(np.searchsorted(ca, 0.9) + 1),
           "n_nonzero": int(np.count_nonzero(v))}
    sgn = 1.0 if tot >= 0 else -1.0
    sv = np.sort(v * sgn)[::-1]
    cs = np.cumsum(sv)
    for f in (0.5, 0.9):
        hit = np.nonzero(cs >= f * abs(tot))[0] if tot != 0 else []
        out[f"net_n{int(f * 100)}"] = int(hit[0] + 1) if len(hit) else None
    out["cancel"] = float(np.abs(v).sum() / max(abs(tot), 1e-300))     # sum |c| / |net|: 1 = no cancellation
    return out


def attribute(m, ids, layer, u, pos=-1, top=12, tapes=None):
    """The exact pair attribution of direction u (real, (D,)) at a layer and position of a prompt, with the singular
    components' view of the same value. Real units: u . y (u's units times the residual's)."""
    if tapes is None:
        _, tapes, _ = m.forward(ids, keep=True, rows=[len(ids) - 1])
    L = dict(tapes[layer], layer=layer)
    t = pos % len(ids)
    ui, scale = int_direction(u)
    c, P, R, A = pair_attribution(m, L, t, ui)
    unit = 2.0 ** 38 * scale                                     # c / unit: real u . y
    F = m.F
    cv = np.array([float(x) for x in c]) / unit
    order = np.argsort(-np.abs(cv))[:top]
    ah, bh = m.code_values(L, t)
    pairs = [{"k": int(k), "i": int(k // F), "j": int(k % F), "value": float(cv[k]),
              "frac": float(cv[k] / (P / unit)) if P else 0.0, "a_i": float(ah[k // F]), "b_j": float(bh[k % F])}
             for k in order]
    # the weight-based view: sqrt(D0) sum_s sigma_s (a^ . a_s)(b^ . b_s) = sqrt(D0) a^T M_u b^
    sv = svd_pairs(m, layer, u, top=0)
    comp = m.sqd * sv["S"] * (sv["U"].T @ ah) * (sv["Vt"] @ bh)
    co = np.argsort(-np.abs(comp))[:top]
    return {"layer": layer, "pos": t, "value": P / unit, "actual": A / (2.0 ** 16 * scale),
            "rounding": R / unit, "exact": True, "pairs": pairs, "concentration": concentration(c, P),
            "row_marginal": [float(v) for v in cv.reshape(F, F).sum(axis=1)],
            "col_marginal": [float(v) for v in cv.reshape(F, F).sum(axis=0)],
            "svd_view": {"total": float(comp.sum()),
                         "components": [{"s": int(s), "value": float(comp[s]), "sigma": float(sv["S"][s])}
                                        for s in co],
                         "top1_frac": float(comp[0] / comp.sum()) if comp.sum() else 0.0,
                         "top4_frac": float(comp[:4].sum() / comp.sum()) if comp.sum() else 0.0}}

