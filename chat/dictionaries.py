"""Sparse dictionaries of the integer models' activations (docs/dictionaries.md): TopK sparse autoencoders (Gao et al.
2024) on the residual stream and TopK transcoders (Dunefsky et al. 2024) of the FFNs, trained in numpy on activations
of the numpy references (chat/inspector.py trace), with their dashboards (what each feature reads from the text and
writes to the logits) and a splicing forward that measures what a dictionary costs the model.

Sites:
    resid.{l}  an SAE of the residual stream after layer l (Trace.x[l + 1])
    ffn.{l}    a transcoder of layer l's FFN: input Trace.mid[l] (the residual after attention), target the FFN's
               output Trace.x[l + 1] - Trace.mid[l]
in the traces' real units (the Q16 integers / 2^16).

A dictionary: pre = (x - pre_bias) W_enc + b_enc, acts = the k largest of ReLU(pre) (the others 0),
reconstruction = acts W_dec + b_dec. Files: <model dir>/dictionaries/<site>.npz (the arrays) and <site>.json (metrics,
features); <model dir> is the model's path if it is a directory (a hybrid checkpoint), else its parent.

    uv run python -m chat.dictionaries train --model m.npz --text story.txt --sites all --width 512 --k 16
"""

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from tern import intref as R

from . import inspector as I

Q16 = 65536.0
N_LOGITS = 10
N_EXAMPLES = 8
CTX_BEFORE = 19            # an example's context: up to 24 tokens, ending a few after the max
CTX_AFTER = 4
AUX_COEF = 1 / 32


# ------------------------------------------------------------------ sites and files

def parse_site(site):
    """(kind of site "resid" | "ffn", layer)."""
    a, _, l = site.partition(".")
    if a not in ("resid", "ffn") or not l.isdigit():
        raise ValueError(f"bad site {site!r}: resid.L or ffn.L")
    return a, int(l)


def all_sites(n_layers):
    return [f"{a}.{l}" for l in range(n_layers) for a in ("resid", "ffn")]


def model_dir(model_path):
    p = Path(model_path)
    return p if p.is_dir() else p.parent


def dict_dir(model_path):
    return model_dir(model_path) / "dictionaries"


def find(model_path):
    """{site: path of its .npz} of the dictionaries saved for a model ({} if none)."""
    d = dict_dir(model_path)
    if not d.is_dir():
        return {}
    out = {}
    for f in sorted(d.glob("*.npz")):
        try:
            parse_site(f.stem)
        except ValueError:
            continue
        out[f.stem] = f
    return dict(sorted(out.items(), key=lambda kv: (parse_site(kv[0])[1], parse_site(kv[0])[0] != "resid")))


# ------------------------------------------------------------------ the dictionary

def topk_relu(pre, k):
    """The k largest of ReLU(pre) per row, the others 0."""
    pre = np.maximum(pre, 0)
    if k >= pre.shape[1]:
        return pre
    idx = np.argpartition(-pre, k - 1, axis=1)[:, :k]
    out = np.zeros_like(pre)
    rows = np.arange(pre.shape[0])[:, None]
    out[rows, idx] = pre[rows, idx]
    return out


class Dictionary:
    """A TopK SAE (kind "sae") or transcoder ("transcoder") of one site."""

    def __init__(self, site, kind, k, W_enc, b_enc, W_dec, b_dec, pre_bias, meta=None):
        self.site, self.kind, self.k = site, kind, int(k)
        self.layer = parse_site(site)[1] if site else None
        self.W_enc, self.b_enc = np.asarray(W_enc, np.float32), np.asarray(b_enc, np.float32)
        self.W_dec, self.b_dec = np.asarray(W_dec, np.float32), np.asarray(b_dec, np.float32)
        self.pre_bias = np.asarray(pre_bias, np.float32)
        self.d_in, self.F = self.W_enc.shape
        self.d_out = self.W_dec.shape[1]
        assert self.W_dec.shape[0] == self.F and self.b_enc.shape == (self.F,)
        assert self.b_dec.shape == (self.d_out,) and self.pre_bias.shape == (self.d_in,)
        self.meta = meta if meta is not None else {}

    def pre(self, x):
        return (np.asarray(x, np.float32) - self.pre_bias) @ self.W_enc + self.b_enc

    def encode(self, x):
        """acts (T, F): exactly the top k of ReLU(pre) (fewer nonzeros only where fewer are positive)."""
        return topk_relu(self.pre(x), self.k)

    def decode(self, acts):
        return np.asarray(acts, np.float32) @ self.W_dec + self.b_dec

    def __call__(self, x):
        return self.decode(self.encode(x))

    def save(self, path):
        """path: <site>.npz (the .json next to it: the meta, if any)."""
        path = Path(path)
        _with_site(self)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, W_enc=self.W_enc, b_enc=self.b_enc, W_dec=self.W_dec, b_dec=self.b_dec,
                 pre_bias=self.pre_bias, k=np.array(self.k), kind=np.array(self.kind), site=np.array(self.site))
        if self.meta:
            meta = {"site": self.site, "kind": self.kind, "layer": self.layer, "d_in": self.d_in, "d_out": self.d_out,
                    "F": self.F, "k": self.k, **self.meta}
            path.with_suffix(".json").write_text(json.dumps(meta, separators=(",", ":")))
        return path

    @classmethod
    def load(cls, path):
        path = Path(path)
        z = np.load(path)
        j = path.with_suffix(".json")
        meta = json.loads(j.read_text()) if j.exists() else {}
        return cls(str(z["site"]), str(z["kind"]), int(z["k"]), z["W_enc"], z["b_enc"], z["W_dec"], z["b_dec"],
                   z["pre_bias"], meta)


# ------------------------------------------------------------------ models: parameters, traces, splicing

def _int_model(backend):
    if hasattr(backend, "M"):
        return backend.M
    M = getattr(backend, "_dict_M", None)
    if M is None:
        M = backend._dict_M = R.IntModel(dict(np.load(backend.model_path)))
    return M


def _hybrid(backend):
    if hasattr(backend, "par"):
        return backend.cfg, backend.par
    cp = getattr(backend, "_dict_cp", None)
    if cp is None:
        cp = backend._dict_cp = I._hybrid_params(backend.model_path)
    return cp


def _kind(backend):
    k = I.kind_of(backend)
    if k not in ("int", "hybrid"):
        raise ValueError(f"dictionaries need a numpy reference of the model: {backend.info.get('model')} "
                         f"({backend.name}) has none (the integer transformer and the integer hybrid have)")
    return k


def n_layers(backend):
    return int(backend.info["layers"])


def unembed(backend):
    """(V, D) float64: the real-valued tied embedding rows (the head's rows; logit ~ row . normed residual)."""
    if _kind(backend) == "int":
        M = _int_model(backend)
        return M.E8.astype(np.float64) * (M.Escale.astype(np.float64) / 2.0 ** R.F_E)[:, None]
    from tern import intref_hybrid as IH
    _, par = _hybrid(backend)
    return IH.w8(par["E"]).astype(np.float64) * (par["E.e"].astype(np.float64) / 2.0 ** 32)[:, None]


def trace(backend, ids):
    """inspector.trace with the backend's parameters loaded once."""
    ids = [int(t) for t in ids][-int(backend.info["max_len"]):]
    if _kind(backend) == "int":
        return I.trace_int(_int_model(backend), ids)
    return I.trace_hybrid(*_hybrid(backend), ids)


def site_io(tr, site):
    """(inputs (T, d_in), targets (T, d_out)) of a site in a Trace."""
    a, l = parse_site(site)
    if l >= tr.n_layers:
        raise ValueError(f"site {site}: the model has {tr.n_layers} layers")
    if a == "resid":
        return tr.x[l + 1], tr.x[l + 1]
    return tr.mid[l], tr.x[l + 1] - tr.mid[l]


def _to_q16(v):
    return np.rint(np.asarray(v, np.float64) * Q16).astype(np.int64)


def spliced_logits(backend, ids, site, fn, with_target=False):
    """Real logits (T, V) of the reference forward with the activation at site replaced: resid.l: the residual after
    layer l becomes fn(it); ffn.l: layer l's FFN output becomes fn(the FFN's input, the residual after attention)
    (with_target: fn(input, the clean output)). fn works in real units, (T, d) -> (T, d), so fn = dictionary.__call__
    splices a dictionary in either case; its result is rounded to the residual's Q16 integers (identity: the clean
    logits exactly)."""
    a, l = parse_site(site)
    ids = [int(t) for t in ids][-int(backend.info["max_len"]):]

    def hook(where, x, mid=None, clean=None):
        if where != a:
            return clean if where == "ffn" else x
        if a == "resid":
            return _to_q16(fn(x / Q16))
        out = fn(mid / Q16, clean / Q16) if with_target else fn(mid / Q16)
        return _to_q16(out)

    if _kind(backend) == "int":
        return _int_forward(_int_model(backend), ids, l, hook) / Q16
    cfg, par = _hybrid(backend)
    return _hybrid_forward(cfg, par, ids, l, hook) / Q16


def _int_forward(M, ids, layer, hook):
    """tern/intref.py forward_seq; at layer `layer` the FFN output and the residual after it pass through hook."""
    tokens = np.asarray(ids)
    T = len(tokens)
    pos = np.arange(T)
    x = R.iembed(M.E8, M.Escale, tokens)
    for i in range(M.n_layers):
        pre = f"layers.{i}."
        q8, a = R.inorm(x, M[pre + "attn_norm"])
        Q = R.irope(M.linear(i, "q", q8, a), pos, M.n_heads, M["rope"])
        K = R.irope(M.linear(i, "k", q8, a), pos, M.n_heads, M["rope"])
        V = M.linear(i, "v", q8, a)
        att = R.iattend_seq(Q, K, V, M.n_heads)
        x = R.iadd(x, M.linear(i, "o", *R.inorm(att, M[pre + "attn_subln"])))
        q8, a = R.inorm(x, M[pre + "mlp_norm"])
        g = R.imul(R.isilu(M.linear(i, "gate", q8, a), M["silu"]), M.linear(i, "up", q8, a), R.MUL_SHIFT)
        y = M.linear(i, "down", *R.inorm(g, M[pre + "mlp_subln"]))
        if i == layer:
            y = R.sat(hook("ffn", None, x, np.asarray(y, np.int64)), 32)
        x = R.iadd(x, y)
        if i == layer:
            x = R.sat(hook("resid", x), 32)
    return R.ihead(M.E8, M.Escale, *R.inorm(x, M["norm"]))


@lru_cache(maxsize=8)
def _rope_table(T, DH):
    from tern import intref_hybrid as IH
    return IH.rope_table(T, DH)


def _hybrid_forward(cfg, par, ids, layer, hook):
    """tern/intref_hybrid.py Trainer.forward on one window (B = 1) with the hook at `layer`."""
    from tern import intref_hybrid as IH
    from tern import intref_train as RT
    T = len(ids)
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ)
    table = _rope_table(T, c.DH)
    def W8(n):
        return IH.w8(par[n])

    D = c.D
    x = IH.embed(W8("E"), par["E.e"], np.asarray(ids, np.int64))
    for l in range(c.NL):
        hq, ha, _ = RT.inorm(x, par[f"{l}.ga"].reshape(-1))
        qkv = IH.lin(hq, ha, W8(f"{l}.qkv"), par[f"{l}.qkv.e"], 20, IH.QKV_MAX)
        q = IH.rope(qkv[:, :D], c, table)
        k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, table), c)
        v = IH.kv_quant(qkv[:, 2 * D:], c)
        o8, ao = IH.quant(IH.attend(q, k, v, c))
        xm = IH.lin(o8, ao, W8(f"{l}.o"), par[f"{l}.o.e"], 16, IH.I32MAX, res=x)
        mq, ma, _ = RT.inorm(xm, par[f"{l}.gm"].reshape(-1))
        p = IH.lin(mq, ma, W8(f"{l}.xy"), par[f"{l}.xy.e"], 16, IH.P_MAX)
        c8, ac, _ = IH.codes(p, c)
        xy, axy = IH.pair(c8, ac, c)
        x = IH.cube(xy, axy, W8(f"{l}.C"), par[f"{l}.C.e"], xm, c)
        if l == layer:
            y = hook("ffn", None, xm, x - xm)
            x = IH.clampc(xm + IH.clampc(y, IH.I32MAX), IH.I32MAX)
            x = IH.clampc(hook("resid", x), IH.I32MAX)
    fq, fa, _ = RT.inorm(x, par["gf"].reshape(-1))
    return IH.lin(fq, fa, W8("E"), par["E.e"], 16, IH.I32MAX)


def nll(logits, ids):
    """Mean next-token negative log-likelihood (nats) of real logits (T, V) on ids."""
    lg = np.asarray(logits, np.float64)[:-1]
    tgt = np.asarray(ids[1:])
    m = lg.max(-1)
    lse = m + np.log(np.exp(lg - m[:, None]).sum(-1))
    return float((lse - lg[np.arange(len(tgt)), tgt]).mean()) if len(tgt) else 0.0


# ------------------------------------------------------------------ collecting, training, evaluating

def collect(backend, windows, sites):
    """{site: (inputs (N, d_in), targets (N, d_out))} float32 over every token of the windows (in order)."""
    sites = list(sites)
    acc = {s: ([], []) for s in sites}
    for w in windows:
        tr = trace(backend, w)
        for s in sites:
            x, y = site_io(tr, s)
            acc[s][0].append(np.asarray(x, np.float32))
            acc[s][1].append(np.asarray(y, np.float32))
    return {s: (np.concatenate(a), np.concatenate(b)) for s, (a, b) in acc.items()}


CHUNK = 4096               # rows encoded at a time (the dense (rows, F) acts stay small)


def encode_sparse(dictionary, X):
    """(rows, feats, vals): the nonzero acts of dictionary.encode(X), row-major, encoded in chunks."""
    out = ([], [], [])
    for i in range(0, len(X), CHUNK):
        a = dictionary.encode(X[i:i + CHUNK])
        r, f = np.nonzero(a)
        out[0].append(r + i)
        out[1].append(f)
        out[2].append(a[r, f])
    if not out[0]:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32)
    return tuple(np.concatenate(v) for v in out)


def fvu(dictionary, inputs, targets):
    """The fraction of the targets' variance the reconstruction leaves unexplained."""
    y = np.asarray(targets, np.float64)
    err = sum(float(((y[i:i + CHUNK] - dictionary(inputs[i:i + CHUNK])) ** 2).sum()) for i in range(0, len(y), CHUNK))
    var = ((y - y.mean(0)) ** 2).sum()
    return float(err / max(var, 1e-30))


def logit_effects(backend, dictionary, n=N_LOGITS):
    """(top, bottom) (F, n) token ids and their values (F, n) each: W_dec's rows (residual space) dotted with the
    real embedding rows (unembed), largest / smallest first: ((top_ids, top_vals), (bottom_ids, bottom_vals))."""
    U = unembed(backend)
    n = min(n, U.shape[0])
    W = dictionary.W_dec.astype(np.float64)
    ti, tv, bi, bv = [], [], [], []
    for i in range(0, len(W), 1024):
        eff = W[i:i + 1024] @ U.T
        r = np.arange(len(eff))[:, None]
        for sign, ids_, vals_ in ((1, ti, tv), (-1, bi, bv)):
            part = np.argpartition(-sign * eff, n - 1, axis=1)[:, :n]
            o = np.argsort(-sign * eff[r, part], axis=1, kind="stable")
            ids_.append(part[r, o])
            vals_.append(eff[r, part[r, o]])
    return (np.concatenate(ti), np.concatenate(tv)), (np.concatenate(bi), np.concatenate(bv))


class _Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {n: np.zeros_like(p) for n, p in params.items()}
        self.v = {n: np.zeros_like(p) for n, p in params.items()}

    def step(self, params, grads, lr):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for n, g in grads.items():
            self.m[n] = self.b1 * self.m[n] + (1 - self.b1) * g
            self.v[n] = self.b2 * self.v[n] + (1 - self.b2) * g * g
            params[n] -= (lr * (self.m[n] / c1) / (np.sqrt(self.v[n] / c2) + self.eps)).astype(params[n].dtype)


def train(inputs, targets, kind, F, k, steps, lr=1e-3, batch=256, seed=0, site=None, aux_k=None,
          dead_steps=50, log=None):
    """A TopK dictionary (kind "sae": targets are the inputs; "transcoder") trained with Adam on the normalized
    mean squared error (the FVU of a batch), decoder rows kept at unit norm (the gradient's component along each row
    removed, then renormalized), W_enc initialized to W_dec^T, and the AuxK loss (1/32 of how well the aux_k largest
    pre-activations of the dead latents, unfired for dead_steps steps, reconstruct the error) reviving dead latents.
    Trained on inputs and targets scaled to unit mean squared norm per dimension; the scales are folded into the
    saved encoder and biases, so acts are in the targets' units and W_dec's rows stay unit vectors. Deterministic per
    seed. site: the dictionary's (set it, or dictionary.site / .layer, before evaluate, dashboards or save).
    log: called as log(step, fvu, dead fraction) every 100 steps."""
    if kind not in ("sae", "transcoder"):
        raise ValueError(f"kind {kind!r}: sae or transcoder")
    X = np.asarray(inputs, np.float32)
    Y = X if kind == "sae" else np.asarray(targets, np.float32)
    N, d_in = X.shape
    d_out = Y.shape[1]
    k = int(min(k, F))
    aux_k = int(aux_k or max(1, min(d_out // 2, F // 2)))
    rng = np.random.default_rng(seed)

    mx, my = X.mean(0), Y.mean(0)
    sx = float(np.sqrt(((X - mx) ** 2).mean())) or 1.0
    sy = sx if kind == "sae" else (float(np.sqrt(((Y - my) ** 2).mean())) or 1.0)
    Xn, Yn = X / sx, Y / sy
    W_dec = rng.normal(0, 1, (F, d_out)).astype(np.float32)
    W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True)
    if kind == "sae":
        W_enc = W_dec.T.copy()
    else:   # the encoder reads the input space: W_dec's rows mapped through a random projection if the sizes differ
        W_enc = (W_dec.T.copy() if d_in == d_out else
                 rng.normal(0, d_in ** -0.5, (d_in, F)).astype(np.float32))
    P = {"W_enc": W_enc, "b_enc": np.zeros(F, np.float32), "W_dec": W_dec, "b_dec": (my / sy).astype(np.float32)}
    pre_bias_fixed = (mx / sx).astype(np.float32)          # a transcoder's (an SAE's is b_dec)
    var = float(((Yn - Yn.mean(0)) ** 2).sum(1).mean()) or 1.0
    opt = _Adam(P, lr)
    since = np.zeros(F, np.int64)                          # steps since each latent fired
    B = min(batch, N)
    perm, at = rng.permutation(N), 0
    for step in range(steps):
        if at + B > N:
            perm, at = rng.permutation(N), 0
        idx = perm[at:at + B]
        at += B
        x, y = Xn[idx], Yn[idx]
        pb = P["b_dec"] if kind == "sae" else pre_bias_fixed
        xc = x - pb
        pre = xc @ P["W_enc"] + P["b_enc"]
        acts = topk_relu(pre, k)
        recon = acts @ P["W_dec"] + P["b_dec"]
        err = recon - y
        g_rec = (2.0 / (B * var)) * err                     # d loss / d recon
        g_dec = acts.T @ g_rec
        g_bdec = g_rec.sum(0)
        g_acts = g_rec @ P["W_dec"].T
        g_pre = g_acts * (acts > 0)
        fired = (acts > 0).any(0)
        since = np.where(fired, 0, since + 1)
        dead = np.flatnonzero(since >= dead_steps)
        if len(dead):
            # AuxK: the dead latents' top aux_k reconstruct the main error (held fixed)
            ka = min(aux_k, len(dead))
            pre_d = pre[:, dead]
            acts_d = topk_relu(pre_d, ka)
            e = -err                                        # y - recon
            aux = acts_d @ P["W_dec"][dead]
            ev = float((e ** 2).sum(1).mean()) or 1.0
            g_aux = (AUX_COEF * 2.0 / (B * ev)) * (aux - e)
            g_dec[dead] += acts_d.T @ g_aux
            g_pre[:, dead] += (g_aux @ P["W_dec"][dead].T) * (acts_d > 0)
        g_enc = xc.T @ g_pre
        g_benc = g_pre.sum(0)
        if kind == "sae":                                  # b_dec is also the pre-bias
            g_bdec = g_bdec - (g_pre @ P["W_enc"].T).sum(0)
        # keep decoder rows unit: remove the gradient's radial component
        g_dec -= (g_dec * P["W_dec"]).sum(1, keepdims=True) * P["W_dec"]
        lr_t = lr * min(1.0, (steps - step) / max(1, steps // 5))   # linear decay over the last fifth
        opt.step(P, {"W_enc": g_enc, "b_enc": g_benc, "W_dec": g_dec, "b_dec": g_bdec}, lr_t)
        P["W_dec"] /= np.maximum(np.linalg.norm(P["W_dec"], axis=1, keepdims=True), 1e-12)
        if log and (step % 100 == 0 or step == steps - 1):
            log(step, float((err ** 2).sum(1).mean() / var), float((since >= dead_steps).mean()))
    # fold the scales: acts' = sy acts, recon' = sy recon
    pre_bias = (P["b_dec"] if kind == "sae" else pre_bias_fixed)
    d = Dictionary(site, kind, k, P["W_enc"] * (sy / sx), P["b_enc"] * sy, P["W_dec"], P["b_dec"] * sy,
                   pre_bias * sx)
    return d


def _with_site(d):
    if not d.site:
        raise ValueError("the dictionary has no site (train(..., site=...))")
    return d


def evaluate(backend, dictionary, windows, data=None):
    """{fvu, l0, dead_frac, delta_nll, nll, tokens}: the fraction of the targets' variance unexplained, the mean
    number of active latents per token, the share of latents never active, and the mean next-token NLL with the
    site spliced (spliced_logits with the dictionary) minus the clean NLL, over the windows. data: their collected
    (inputs, targets), if at hand."""
    d = _with_site(dictionary)
    if data is None:
        data = collect(backend, windows, [d.site])[d.site]
    X, Y = data
    rows, feats, _ = encode_sparse(d, X)
    clean, spliced = [], []
    for w in windows:
        w = [int(t) for t in w][-int(backend.info["max_len"]):]
        if len(w) < 2:
            continue
        clean.append(nll(trace(backend, w).logits, w))
        spliced.append(nll(spliced_logits(backend, w, d.site, d), w))
    nc = float(np.mean(clean)) if clean else 0.0
    ns = float(np.mean(spliced)) if spliced else 0.0
    return {"fvu": fvu(d, X, Y), "l0": len(rows) / max(1, len(X)),
            "dead_frac": float((np.bincount(feats, minlength=d.F) == 0).mean()),
            "delta_nll": ns - nc, "nll": nc, "tokens": len(X)}


# ------------------------------------------------------------------ dashboards

def dashboards(backend, dictionary, windows, data=None, n_examples=N_EXAMPLES):
    """dictionary.meta["features"]: per feature its density (share of tokens it is active on), mean activation (when
    active), max activation, the tokens whose logits its decoder row raises / lowers most (top_logits / bottom_logits:
    [token id, W_dec row . the token's real embedding row]) and its top-activating contexts (examples: ids, the
    feature's act per token, max_pos). Returns the list."""
    d = _with_site(dictionary)
    windows = [[int(t) for t in w][-int(backend.info["max_len"]):] for w in windows]
    if data is None:
        data = collect(backend, windows, [d.site])[d.site]
    X = data[0]
    starts = np.cumsum([0] + [len(w) for w in windows])
    rows, feats, vals = encode_sparse(d, X)                   # k nonzeros a row
    N = len(X)
    count = np.bincount(feats, minlength=d.F)
    total = np.bincount(feats, weights=vals, minlength=d.F)
    mx = np.zeros(d.F)
    np.maximum.at(mx, feats, vals)
    (ti, tv), (bi, bv) = logit_effects(backend, d)
    order = np.lexsort((-vals, feats))                         # by feature, then largest act first
    bounds = np.searchsorted(feats[order], np.arange(d.F + 1))
    win_of = np.searchsorted(starts, np.arange(N), side="right") - 1
    out = []
    for f in range(d.F):
        ex, taken = [], []
        mine = order[bounds[f]:bounds[f + 1]]
        act_at = dict(zip(rows[mine].tolist(), vals[mine].tolist()))
        for j in mine:
            r = rows[j]
            w, p = int(win_of[r]), int(r - starts[win_of[r]])
            if any(w == w2 and abs(p - p2) < CTX_AFTER for w2, p2 in taken):
                continue
            taken.append((w, p))
            s, e = max(0, p - CTX_BEFORE), min(len(windows[w]), p + CTX_AFTER + 1)
            seg = [act_at.get(int(starts[w]) + i, 0.0) for i in range(s, e)]
            ex.append({"ids": windows[w][s:e], "acts": [round(float(v), 5) for v in seg], "max_pos": p - s})
            if len(ex) == n_examples:
                break
        out.append({"id": f, "density": float(count[f] / max(N, 1)),
                    "mean_act": float(total[f] / count[f]) if count[f] else 0.0, "max_act": float(mx[f]),
                    "top_logits": [[int(t), round(float(v), 5)] for t, v in zip(ti[f], tv[f])],
                    "bottom_logits": [[int(t), round(float(v), 5)] for t, v in zip(bi[f], bv[f])],
                    "examples": ex})
    d.meta["features"] = out
    return out


# ------------------------------------------------------------------ the CLI

def text_windows(ids, n, T):
    """n windows of T tokens from a token list: consecutive, overlapping evenly when there are too few tokens."""
    ids = list(ids)
    if len(ids) <= T:
        return [ids] if len(ids) >= 2 else []
    stride = max(1, min(T, (len(ids) - T) // max(1, n - 1))) if n > 1 else T
    starts = list(range(0, len(ids) - T + 1, stride))[:n]
    return [ids[s:s + T] for s in starts]


def corpus_windows(corpus, n, T, seed=0, split="valid"):
    """n random windows of T tokens of a prepared corpus (phase0/data.py's layout: data/ for tinystories, else
    data/<corpus>/; uint16 {split}.bin). phase0.data itself imports MLX, so its layout is read here."""
    from .prompts import ROOT
    d = ROOT / "data" if corpus == "tinystories" else ROOT / "data" / corpus
    f = d / f"{split}.bin"
    if not f.exists():
        raise SystemExit(f"corpus {corpus!r}: {f} missing (prepare it: phase0/data.py, phase0/web_data.py)")
    tok = np.memmap(f, dtype=np.uint16, mode="r")
    starts = np.random.default_rng(seed).integers(0, len(tok) - T - 1, size=n)
    return [tok[s:s + T].astype(np.int64).tolist() for s in starts], d / "tokenizer.json"


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m chat.dictionaries", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="collect activations, train, evaluate, build dashboards, save")
    t.add_argument("--model", required=True, help="an integer model .npz or an integer hybrid checkpoint RUN/step_N")
    t.add_argument("--tokenizer", default=None, help="for --text (default: the run's / corpus's / data/tokenizer.json)")
    src = t.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="a text file: its tokens, cut into windows")
    src.add_argument("--corpus", help="a prepared corpus (tinystories, data/<name>): random windows of valid.bin")
    t.add_argument("--sites", default="all", help="resid.0,ffn.1,... or all")
    t.add_argument("--kind", default=None, choices=["sae", "transcoder"],
                   help="default: sae for resid sites, transcoder for ffn sites")
    t.add_argument("--width", type=int, default=None, help="latents F (default 8 x the model's width)")
    t.add_argument("--k", type=int, default=32, help="active latents per token (TopK)")
    t.add_argument("--windows", type=int, default=64, help="windows to collect (an eighth, at least one, held out "
                   "for evaluation and dashboards)")
    t.add_argument("--len", type=int, default=None, help="window length (default: min(128, the context))")
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default=None, help="default: <model dir>/dictionaries")
    a = p.parse_args(argv)

    from .engine import open_backend, run_tokenizer
    from .prompts import BOS, ROOT, Tokenizer
    backend = open_backend("ref", a.model)
    _kind(backend)
    L = n_layers(backend)
    T = a.len or min(128, int(backend.info["max_len"]))
    T = min(T, int(backend.info["max_len"]))
    if a.text:
        tokp = a.tokenizer or run_tokenizer(a.model) or ROOT / "data" / "tokenizer.json"
        tok = Tokenizer(tokp)
        ids = [BOS] + tok.encode(Path(a.text).read_text())
        windows = text_windows(ids, a.windows, T)
    else:
        windows, _ = corpus_windows(a.corpus, a.windows, T, a.seed)
    if not windows:
        raise SystemExit("no windows: the text is too short")
    vocab = int(backend.info["vocab"])
    if max(max(w) for w in windows) >= vocab:
        raise SystemExit(f"token ids past the model's vocabulary ({vocab}): the wrong --tokenizer?")
    n_eval = max(1, len(windows) // 8) if len(windows) > 1 else 0
    train_w, eval_w = windows[:len(windows) - n_eval], (windows[len(windows) - n_eval:] or windows)
    sites = all_sites(L) if a.sites == "all" else [s.strip() for s in a.sites.split(",") if s.strip()]
    for s in sites:
        if parse_site(s)[1] >= L:
            raise SystemExit(f"site {s}: the model has {L} layers")
    out = Path(a.out) if a.out else dict_dir(a.model)
    D = int(backend.info["dim"])
    F = a.width or 8 * D
    print(f"collecting {len(train_w)} + {len(eval_w)} windows of {T} tokens, sites {', '.join(sites)}", flush=True)
    tr_data, ev_data = collect(backend, train_w, sites), collect(backend, eval_w, sites)
    for s in sites:
        kind = a.kind or ("sae" if s.startswith("resid") else "transcoder")
        X, Y = tr_data[s]

        def log(step, f, dead, s=s):
            print(f"  {s} step {step:5d}  fvu {f:.4f}  dead {dead:.3f}", flush=True)

        d = train(X, Y, kind, F, a.k, a.steps, lr=a.lr, batch=a.batch, seed=a.seed, site=s, log=log)
        m = evaluate(backend, d, eval_w, data=ev_data[s])
        d.meta = {"tokens_trained": a.steps * min(a.batch, len(X)), "tokens_collected": len(X),
                  "metrics": {k_: m[k_] for k_ in ("fvu", "l0", "dead_frac", "delta_nll")}, "nll": m["nll"]}
        dashboards(backend, d, eval_w + train_w, data=(np.concatenate([ev_data[s][0], X]), None))
        path = d.save(out / f"{s}.npz")
        print(f"{s} ({kind}, F {d.F}, k {d.k}): fvu {m['fvu']:.4f}  l0 {m['l0']:.1f}  dead {m['dead_frac']:.3f}  "
              f"delta nll {m['delta_nll']:+.4f} (clean {m['nll']:.4f})  -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
