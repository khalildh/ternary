"""Causal interventions for the chat inspector (docs/chat.md, Inspector: Interventions): ablation, activation patching
and a Patchscopes-lite, on a hookable copy of the integer reference forward.

The forward mirrors the layer loops of tern/intref.py forward_seq (the integer transformer) and tern/intref_hybrid.py
Trainer.forward (the integer hybrid) op for op, on a batch of rows (B, T): with no edits its logits are the
reference's bit for bit (tests/test_patching.py). Sites, all (B, T, D) integer arrays in the residual's Q16 format:

    embed          the embedding's output (the residual entering layer 0)
    L.heads        layer L's attention output, the heads side by side (head h: columns h dh .. (h + 1) dh): the
                   integer transformer's before its sub-layer norm and o_proj, the hybrid's before its int8
                   quantization and o
    L.attn         what layer L's attention adds to the residual (o_proj's output)
    L.mid          the residual after that add
    L.ffn          what layer L's FFN adds (the MLP's down projection, the hybrid's cube)
    L.resid        the residual after layer L

Also, recorded only when asked for by name (`keep`): L.hidden, layer L's FFN hidden units before the down projection
(the integer transformer's SiLU(gate) * up (B, T, F) in Q16, the hybrid's codes x, y (B, T, 2F)); an edit there (e.g.
zeroing units, lens/explain.py's ablations) flows through the sub-layer norm / pair products like any other.

An edit sets a site's values at some positions (and columns: one head) of one row of the batch; the values are
integers in the site's own format, so every intervention stays in the integer domain: zero is 0, a patch copies
another run's integers, and a mean over positions is rounded back to the site's format (round half up:
floor((2 sum + n) / (2 n))). Downstream everything is the reference's integer arithmetic (norms, saturations).

Interventions (each returns a JSON-serializable dict; log-probabilities and logit differences are measured in float64
from the Q16 logits):

    ablate(backend, ids, site, positions=None, mode="zero", pos=-1, target=None)
    patch_sweep(backend, clean_ids, corrupt_ids, answer=None, wrong=None, kinds=("resid", "attn", "ffn", "head"))
    patchscope(backend, src_ids, layer, pos, target_ids, target_pos, target_layer=None, n=8)

Activation patching (Meng et al. 2022; Heimersheim & Nanda 2024): the clean run's activation at one site and one
position is written into the corrupted run; the metric is the normalized logit difference at the last position,
(LD_patched - LD_corrupt) / (LD_clean - LD_corrupt) with LD = logit[answer] - logit[wrong]: 1 = the patch restores the
clean behaviour, 0 = no effect. A sweep starts each patched forward at the patched layer from the corrupted run's
recorded residual (the layers before it are unchanged) and batches the positions (or heads) of one layer.

Engines (reference(backend, engine); docs/lens_tern.md, Engines in the tools): the classes here (IntRef, HybridRef) are
the numpy oracle; by default the tools run on the tern forward of lens/tern_forward.py (TernHybridRef; TernIntRef for
the integer transformer), the same integers bit for bit, several times faster. LENS_ENGINE=numpy|tern,
a backend's lens_engine attribute or the engine argument chooses. Edits are patching's tuple form with values arrays
(the tern forward converts them, tern_forward.from_patching); a callable value runs on numpy only.
"""

import os
import threading
import time

import numpy as np

from tern import intref as R

I64 = np.int64
Q16 = 65536.0
SWEEP_MAX_T = 64          # the longest context a patching sweep takes
ROWS = 2048               # batch rows x tokens per forward (memory)
TOP = 5


# ------------------------------------------------------------------ sites and edits

BLOCKS = {"embed": "embed", "heads": "heads", "head": "heads", "attn": "attn", "attention": "attn", "mid": "mid",
          "ffn": "ffn", "mlp": "ffn", "resid": "resid"}


def parse_site(site, n_layers=None, n_heads=None):
    """(block, layer, head) of "embed", "L.attn", "L.ffn", "L.mid", "L.resid", "L.heads", "L.head.H" or a dict
    {block, layer, head}; head is None but for one head."""
    if isinstance(site, dict):
        blk, layer, head = site.get("block"), site.get("layer"), site.get("head")
    else:
        parts = str(site).split(".")
        if parts == ["embed"]:
            blk, layer, head = "embed", None, None
        elif len(parts) in (2, 3) and parts[0].lstrip("-").isdigit():
            layer, blk = int(parts[0]), parts[1]
            head = int(parts[2]) if len(parts) == 3 else None
        else:
            raise ValueError(f"site {site!r}: embed, L.attn, L.ffn, L.mid, L.resid, L.heads or L.head.H")
    if blk not in BLOCKS:
        raise ValueError(f"block {blk!r}: one of {', '.join(sorted(set(BLOCKS.values())))}")
    blk = BLOCKS[blk]
    if blk == "embed":
        return "embed", None, None
    layer = int(layer)
    if n_layers is not None and not 0 <= layer < n_layers:
        raise ValueError(f"layer {layer}: the model has {n_layers}")
    if head is not None:
        head = int(head)
        if n_heads is not None and not 0 <= head < n_heads:
            raise ValueError(f"head {head}: the model has {n_heads}")
        blk = "heads"
    return blk, layer, head


def site_key(blk, layer):
    return "embed" if blk == "embed" else f"{layer}.{blk}"


def site_name(blk, layer, head=None):
    return f"{layer}.head.{head}" if head is not None else site_key(blk, layer)


def apply_edits(key, arr, edits):
    """arr (B, T, D) with the edits of site key: (row, positions, columns, values), the values integers or a function
    of the current ones (e.g. a unit scaled up: lambda v: np.clip(2 * v, -127, 127))."""
    es = edits.get(key) if edits else None
    if not es:
        return arr
    arr = np.array(arr, dtype=I64)
    for b, pos, cols, val in es:
        arr[b, pos, cols] = val(arr[b, pos, cols]) if callable(val) else val
    return arr


def round_mean(a, axis):
    """The mean of integers along axis, rounded half up to an integer."""
    a = np.asarray(a, I64)
    n = a.shape[axis]
    return (2 * a.sum(axis=axis) + n) // (2 * n)


# ------------------------------------------------------------------ the hookable forwards

class IntRef:
    """tern/intref.py forward_seq on (B, T) tokens with edits."""
    kind = "int"

    def __init__(self, M, max_len):
        self.M, self.max_len = M, max_len
        self.n_layers, self.n_heads, self.dim = M.n_layers, M.n_heads, M.D
        self.head_dim, self.vocab = M.D // M.n_heads, M.E8.shape[0]

    def forward(self, toks, edits=None, start=0, x0=None, want=None, record=False, keep=()):
        """Logits (B, T or len(want), V) Q16 and, with record, {site: (B, T, D)} (and the sites named in keep, e.g.
        "L.hidden"). start > 0: begin at layer start with x0 (B, T, D) the residual entering it (toks only gives the
        shape)."""
        M, H = self.M, self.n_heads
        toks = np.asarray(toks)
        B, T = toks.shape
        pos = np.arange(T)
        rec = {}

        def hook(key, v):
            v = apply_edits(key, v, edits)
            if record or key in keep:
                rec[key] = v
            return v

        def hidden(key, v):                # the FFN's hidden units: recorded only when named in keep
            v = apply_edits(key, v, edits)
            if key in keep:
                rec[key] = v
            return v

        if start == 0:
            x = hook("embed", R.iembed(M.E8, M.Escale, toks))
        else:
            x = np.asarray(x0, I64)
        mask = np.tril(np.ones((T, T), dtype=bool))

        def lin(i, k, q8, a):              # M.linear on the rows of all the contexts at once (one 2-D product)
            y = M.linear(i, k, q8.reshape(B * T, -1), a.reshape(B * T))
            return y.reshape(B, T, -1)

        for i in range(start, M.n_layers):
            L = lambda k: M[f"layers.{i}.{k}"]  # noqa: E731
            q8, a = R.inorm(x, L("attn_norm"))
            Q = R.irope(lin(i, "q", q8, a), pos, H, M["rope"])
            K = R.irope(lin(i, "k", q8, a), pos, H, M["rope"])
            V = lin(i, "v", q8, a)
            # R.iattend_seq on a batch of rows
            qh, kh, vh = (np.ascontiguousarray(z.reshape(B, T, H, self.head_dim).transpose(0, 2, 1, 3)) for z in (Q, K, V))
            p = R.isoftmax(R.iscores(qh, kh, self.head_dim), mask)
            o = R._mm(p, vh)
            att = R.sat(R.rshr(o, R.F_P + R.F_H - R.F_X), 32).transpose(0, 2, 1, 3).reshape(B, T, self.dim)
            att = hook(f"{i}.heads", att)
            y = hook(f"{i}.attn", lin(i, "o", *R.inorm(att, L("attn_subln"))))
            x = hook(f"{i}.mid", R.iadd(x, y))
            q8, a = R.inorm(x, L("mlp_norm"))
            g = R.imul(R.isilu(lin(i, "gate", q8, a), M["silu"]), lin(i, "up", q8, a), R.MUL_SHIFT)
            g = hidden(f"{i}.hidden", g)
            y = hook(f"{i}.ffn", lin(i, "down", *R.inorm(g, L("mlp_subln"))))
            x = hook(f"{i}.resid", R.iadd(x, y))
        if want is not None:
            x = x[:, want]
        n = x.shape[1]
        lg = R.ihead(M.E8, M.Escale, *R.inorm(x.reshape(B * n, -1), M["norm"]))
        return lg.reshape(B, n, -1), rec


class HybridRef:
    """tern/intref_hybrid.py Trainer.forward (no loss) on (B, T) tokens with edits."""
    kind = "hybrid"

    def __init__(self, cfg, par):
        from tern import intref_hybrid as IH
        from tern import intref_train as RT
        self.IH, self.RT, self.cfg = IH, RT, cfg
        self.n_layers, self.n_heads, self.dim = cfg.NL, cfg.H, cfg.D
        self.head_dim, self.vocab, self.max_len = cfg.DH, cfg.V, cfg.T
        self.W = {n: IH.w8(par[n]) for n, _, _ in IH.mat_names(cfg)}
        self.e = {n: np.asarray(par[n + ".e"], I64) for n, _, _ in IH.mat_names(cfg)}
        self.g = {n: np.asarray(par[n], I64).reshape(-1) for n in IH.gain_names(cfg)}
        self.table, self.tableq = IH.ckpt_tables(cfg, cfg.T)
        self.qlevels = getattr(cfg, "qlevels", 0)        # quantized queries (IH.q_quant after RoPE, Trainer.forward)

    def q(self, qkv, c, l=0):
        """The queries as Trainer.forward computes them: RoPE (q's table; layer l's: rope_glob on its global heads),
        then q_quant at the checkpoint's qlevels."""
        IH = self.IH
        tq = IH.ckpt_layer_tables(self.cfg, self.cfg.T, l, (self.table, self.tableq))[1]
        return IH.q_quant(IH.rope(qkv[:, :c.D], c, tq), c, self.qlevels)

    def head(self, fq, fa):
        """The head's logits (Q16; a two-level head: log p(v), lens/inspector.py hybrid_head)."""
        from . import inspector as I
        return I.hybrid_head(self.cfg, fq, fa, self.W.__getitem__, self.e.__getitem__)["logits"]

    def forward(self, toks, edits=None, start=0, x0=None, want=None, record=False, keep=()):
        IH, RT, c0 = self.IH, self.RT, self.cfg
        toks = np.asarray(toks)
        B, T = toks.shape
        c = IH.Cfg(c0.V, c0.D, c0.NL, c0.H, c0.F, c0.KVQ, B, T, c0.CQ, D0=c0.D0, NG=getattr(c0, "NG", 0))
        D, N = c.D, B * T
        W, e, gn = self.W, self.e, self.g
        rec = {}

        def hook(key, v):                      # v (N, D)
            v = apply_edits(key, v.reshape(B, T, D), edits)
            if record or key in keep:
                rec[key] = v
            return v.reshape(N, D)

        def hidden(key, v):                    # v (N, 2F): the codes, recorded only when named in keep
            v = apply_edits(key, v.reshape(B, T, -1), edits)
            if key in keep:
                rec[key] = v
            return v.reshape(N, -1)

        if start == 0:
            x = hook("embed", IH.embed(W["E"], e["E"], toks.reshape(-1)))
        else:
            x = np.asarray(x0, I64).reshape(N, D)
        for l in range(start, c.NL):
            hq, ha, _ = RT.inorm(x, gn[f"{l}.ga"], c.D0)
            qkv = IH.lin(hq, ha, W[f"{l}.qkv"], e[f"{l}.qkv"], 20, IH.QKV_MAX)
            q = self.q(qkv, c, l)
            tk = IH.ckpt_layer_tables(c0, c0.T, l, (self.table, self.tableq))[0]
            k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tk), c)
            v = IH.kv_quant(qkv[:, 2 * D:], c)
            O = hook(f"{l}.heads", IH.gate_of(W.get(f"{l}.g"), e.get(f"{l}.g"), hq, ha,
                                              IH.attend(q, k, v, IH.ckpt_lcfg(c0, c, l)), c.H))
            o8, ao = IH.quant(O)
            y = hook(f"{l}.attn", IH.lin(o8, ao, W[f"{l}.o"], e[f"{l}.o"], 16, IH.I32MAX))
            xm = hook(f"{l}.mid", IH.clampc(x + y, IH.I32MAX))          # = lin(..., res=x)
            mq, ma, _ = RT.inorm(xm, gn[f"{l}.gm"], c.D0)
            p = IH.lin(mq, ma, W[f"{l}.xy"], e[f"{l}.xy"], 16, IH.P_MAX)
            c8, ac, _ = IH.codes(p, c)
            c8 = hidden(f"{l}.hidden", c8)
            xy, axy = IH.pair(c8, ac, c)
            # IH.cube with its addition split off
            acc = IH.mm(xy, np.asarray(W[f"{l}.C"]).T)
            a2 = IH.rshr(axy * IH.sqd(c.D0), 14)
            mult = IH.rshr(a2[:, None] * e[f"{l}.C"][None, :], 34)
            y = hook(f"{l}.ffn", IH.clampc(IH.rshr(acc * mult, 22), IH.I32MAX))
            x = hook(f"{l}.resid", IH.clampc(xm + y, IH.I32MAX))
        x = x.reshape(B, T, D)
        if want is not None:
            x = x[:, want]
        x = x.reshape(-1, D)
        fq, fa, _ = RT.inorm(x, gn["gf"], c.D0)
        return self.head(fq, fa).reshape(B, -1, c.V), rec


ENGINES = ("numpy", "tern")
_REFS_LOCK = threading.Lock()


def engine_of(backend=None, engine=None):
    """The engine asked for: the argument, else the backend's lens_engine attribute, else $LENS_ENGINE, else "auto"
    (the tern forward where there is one for the model, else numpy)."""
    e = engine or getattr(backend, "lens_engine", None) or os.environ.get("LENS_ENGINE") or "auto"
    e = str(e).strip().lower()
    if e not in ENGINES + ("auto",):
        raise ValueError(f"engine {e!r}: numpy, tern or auto (LENS_ENGINE)")
    return e


def _path(backend):
    return getattr(backend, "model_path", None) or backend.info.get("path")


def _int_model(backend):
    return backend.M if hasattr(backend, "M") else R.IntModel(dict(np.load(_path(backend))))


def _numpy_reference(backend, kind):
    from . import inspector as I
    if kind == "int":
        return IntRef(_int_model(backend), int(backend.info["max_len"]))
    cfg, par = (backend.cfg, backend.par) if hasattr(backend, "par") else I._hybrid_params(_path(backend))
    return HybridRef(cfg, par)


def _tern_reference(backend, kind):
    """The tern forward (lens/tern_forward.py; docs/lens_tern.md) of the model, or None where there is none: the
    hybrid's TernHybridRef (compiled, else in the interpreter), the integer transformer's TernIntRef (if the class
    exists). Its server process (serve=FIFO) lives as long as the backend keeps it (close_references stops it; atexit
    too)."""
    from . import tern_forward as TF
    cls = TF.TernHybridRef if kind == "hybrid" else getattr(TF, "TernIntRef", None)
    if cls is None:
        return None
    ref = cls(_path(backend)) if kind == "hybrid" else cls(backend)     # TernIntRef: the backend's model, max_len
    if kind == "int" and getattr(backend, "M", None) is not None:
        ref._M = backend.M                   # TernIntRef.M (lens/explain.py reads the MLP's weights): the backend's
    return ref


def reference(backend, engine=None):
    """The hookable forward of a backend's model (kept on the backend, one per engine). engine (else the backend's
    lens_engine, else $LENS_ENGINE): "numpy" (IntRef / HybridRef, the oracle), "tern" (lens/tern_forward.py: the same
    integers, bit for bit, several times faster), or "auto" (default): tern where the model has a tern forward (the
    hybrid always; the integer transformer, TernIntRef), else numpy. A model without a
    tern forward runs on numpy under "tern" too; ref.engine says which ran."""
    from . import inspector as I
    k = I.kind_of(backend)
    if k not in ("int", "hybrid"):
        raise ValueError(f"interventions need a hookable reference of the model: {backend.info.get('model')} "
                         f"({backend.name}) has none (the integer transformer and the integer hybrid have)")
    key = "numpy" if engine_of(backend, engine) == "numpy" else "tern"         # (auto is tern)
    with _REFS_LOCK:                   # (the chat server's threads: one reference, one tern server per model)
        refs = backend.__dict__.setdefault("_patching_refs", {})
        if key not in refs:
            ref = _tern_reference(backend, k) if key == "tern" else None
            if ref is not None:
                ref.engine = "tern"
            else:                      # numpy asked for, or no tern forward for the model (shares numpy's)
                ref = refs.get("numpy") or _numpy_reference(backend, k)
                ref.engine = "numpy"
                refs["numpy"] = ref
            refs[key] = ref
        return refs[key]


def close_references(backend):
    """Stop the tern servers of a backend's references (a later reference(...) starts them again)."""
    for ref in getattr(backend, "_patching_refs", {}).values():
        if hasattr(ref, "close"):
            ref.close()


def run(ref, ids, edits=None, record=False, want=None):
    """One context (T,): logits (T or len(want), V) Q16 and the recorded sites (T, D)."""
    lg, rec = ref.forward(np.asarray(ids)[None], edits, want=want, record=record)
    return lg[0], {k: v[0] for k, v in rec.items()}


# ------------------------------------------------------------------ measures

def log_softmax(lg):
    z = np.asarray(lg, np.float64) / Q16
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def top(lp, k=TOP):
    i = np.argsort(-lp, kind="stable")[:k]
    return [[int(j), round(float(np.exp(lp[j])), 6)] for j in i]


def _ids(ids, ref, cap=None):
    ids = [int(t) for t in ids]
    if not ids:
        raise ValueError("no tokens")
    if any(not 0 <= t < ref.vocab for t in ids):
        raise ValueError("a token id is out of the vocabulary")
    cap = min(cap or ref.max_len, ref.max_len)
    if len(ids) > cap:
        raise ValueError(f"{len(ids)} tokens: this takes at most {cap}")
    return ids


def _pos(p, T):
    p = int(p)
    p = p + T if p < 0 else p
    if not 0 <= p < T:
        raise ValueError(f"position {p} of {T}")
    return p


# ------------------------------------------------------------------ ablation

def ablate(backend, ids, site, positions=None, mode="zero", pos=-1, target=None):
    """Zero (or replace by its mean over the context's positions) a head / the attention block / the FFN block (or a
    residual site) at the given positions (default all) -> the change at position pos: the target token's log-prob
    (default: the token that came next, at the last position the model's top-1), the new top-5, the KL divergence,
    and the change in log-prob of the actual next token at every position."""
    t0 = time.perf_counter()
    ref = reference(backend)
    ids = _ids(ids, ref)
    T = len(ids)
    blk, layer, head = parse_site(site, ref.n_layers, ref.n_heads)
    if mode not in ("zero", "mean"):
        raise ValueError(f"mode {mode!r}: zero or mean")
    pos = _pos(pos, T)
    P = list(range(T)) if positions is None else sorted({_pos(p, T) for p in positions})
    key = site_key(blk, layer)
    base, rec = run(ref, ids, record=True)
    cols = slice(None) if head is None else slice(head * ref.head_dim, (head + 1) * ref.head_dim)
    edits = {}
    if P:
        act = rec[key][:, cols]
        val = np.zeros((len(P), act.shape[1]), I64) if mode == "zero" else np.tile(round_mean(act, 0), (len(P), 1))
        edits = {key: [(0, np.array(P), cols, val)]}
    new, _ = run(ref, ids, edits)
    lb, ln = log_softmax(base), log_softmax(new)
    if target is None:
        target = ids[pos + 1] if pos + 1 < T else int(np.argmax(lb[pos]))
    target = int(target)
    if not 0 <= target < ref.vocab:
        raise ValueError(f"target {target} is out of the vocabulary")
    pb = np.exp(lb[pos])

    def at(lp):
        return {"logp": float(lp[pos, target]), "p": float(np.exp(lp[pos, target])),
                "rank": int((lp[pos] > lp[pos, target]).sum()), "top": top(lp[pos])}

    nxt = [float(ln[t, ids[t + 1]] - lb[t, ids[t + 1]]) for t in range(T - 1)] + [None]
    return {"site": site_name(blk, layer, head), "mode": mode, "positions": P if positions is not None else "all",
            "pos": pos, "target": target, "base": at(lb), "new": at(ln),
            "delta_logp": float(ln[pos, target] - lb[pos, target]),
            "kl": float((pb * (lb[pos] - ln[pos])).sum()), "changed": bool(np.any(new != base)),
            "next_delta": nxt, "tokens": ids, "ms": round((time.perf_counter() - t0) * 1000, 1)}


# ------------------------------------------------------------------ activation patching

def _ld(lg, a, w):
    return (np.asarray(lg[..., a], np.float64) - np.asarray(lg[..., w], np.float64)) / Q16


def patch_sweep(backend, clean_ids, corrupt_ids, answer=None, wrong=None, kinds=("resid", "attn", "ffn", "head")):
    """Patch the clean run into the corrupted one, one site and position at a time -> heatmaps of the normalized
    logit difference at the last position: resid ((L + 1) x T: the embedding, then the residual after each layer),
    attn and ffn (L x T: what the block adds), head (L x H: one head's output at every position). answer / wrong:
    token ids (default: the clean run's top-1 and the corrupted run's top-1, else its best other token)."""
    t0 = time.perf_counter()
    ref = reference(backend)
    clean, corrupt = _ids(clean_ids, ref, SWEEP_MAX_T), _ids(corrupt_ids, ref, SWEEP_MAX_T)
    if len(clean) != len(corrupt):
        raise ValueError(f"the clean context has {len(clean)} tokens and the corrupted one {len(corrupt)}: "
                         "they must have the same number")
    bad = [k for k in kinds if k not in ("resid", "attn", "ffn", "head")]
    if bad:
        raise ValueError(f"kinds {bad}: resid, attn, ffn, head")
    T, NL, H, D = len(clean), ref.n_layers, ref.n_heads, ref.dim
    lc, rc = run(ref, clean, record=True)
    lx, rx = run(ref, corrupt, record=True)
    if answer is None:
        answer = int(np.argmax(lc[-1]))
    if wrong is None:
        order = np.argsort(-lx[-1], kind="stable")
        wrong = int(order[0] if order[0] != answer else order[1])
    answer, wrong = int(answer), int(wrong)
    for t in (answer, wrong):
        if not 0 <= t < ref.vocab:
            raise ValueError(f"token {t} is out of the vocabulary")
    ld_c, ld_x = float(_ld(lc[-1], answer, wrong)), float(_ld(lx[-1], answer, wrong))
    den = ld_c - ld_x
    forwards = [2]

    def norm(lg):
        v = (_ld(lg, answer, wrong) - ld_x) / den if den != 0 else np.full(np.shape(lg)[:-1], np.nan)
        return [None if not np.isfinite(z) else round(float(z), 5) for z in np.ravel(v)]

    def resid_in(layer):
        return rx["embed"] if layer == 0 else rx[f"{layer - 1}.resid"]

    def batch(layer, variants):
        """variants: per row a list of (site key, positions, columns, values); rows start at layer `layer` from the
        corrupted run's residual entering it. -> the normalized metric per row."""
        out = []
        step = max(1, ROWS // T)
        for s in range(0, len(variants), step):
            vs = variants[s:s + step]
            edits = {}
            for b, v in enumerate(vs):
                for key, p, cols, val in v:
                    edits.setdefault(key, []).append((b, p, cols, val))
            x0 = np.broadcast_to(resid_in(layer), (len(vs), T, D)) if layer > 0 else None
            lg, _ = ref.forward(np.broadcast_to(np.asarray(corrupt), (len(vs), T)), edits, start=layer, x0=x0,
                                want=[T - 1])
            forwards[0] += len(vs)
            out += norm(lg[:, 0])
        return out

    def by_pos(key, layer):
        src = rc[key]
        return batch(layer, [[(key, np.array([t]), slice(None), src[t:t + 1])] for t in range(T)])

    maps = {}
    if "resid" in kinds:
        rows = [by_pos("embed", 0)] + [by_pos(f"{l}.resid", l) for l in range(NL)]
        maps["resid"] = {"rows": ["embed"] + [f"L{l}" for l in range(NL)], "data": rows}
    for kind in ("attn", "ffn"):
        if kind in kinds:
            maps[kind] = {"rows": [f"L{l}" for l in range(NL)],
                          "data": [by_pos(f"{l}.{kind}", l) for l in range(NL)]}
    if "head" in kinds:
        hd, data = ref.head_dim, []
        for l in range(NL):
            src = rc[f"{l}.heads"]
            data.append(batch(l, [[(f"{l}.heads", np.arange(T), slice(h * hd, (h + 1) * hd),
                                    src[:, h * hd:(h + 1) * hd])] for h in range(H)]))
        maps["head"] = {"rows": [f"L{l}" for l in range(NL)], "cols": [f"h{h}" for h in range(H)], "data": data}
    lpc, lpx = log_softmax(lc[-1]), log_softmax(lx[-1])
    return {"clean": clean, "corrupt": corrupt, "T": T, "n_layers": NL, "heads": H, "answer": answer, "wrong": wrong,
            "clean_ld": ld_c, "corrupt_ld": ld_x, "degenerate": den == 0,
            "clean_top": top(lpc), "corrupt_top": top(lpx), "maps": maps, "forwards": forwards[0],
            "ms": round((time.perf_counter() - t0) * 1000, 1)}


# ------------------------------------------------------------------ Patchscopes-lite

def patchscope(backend, src_ids, layer, pos, target_ids, target_pos, target_layer=None, n=8):
    """Take the residual after `layer` (-1: the embedding) at position pos of the source context, write it into the
    target prompt at target_pos after target_layer (default: layer), and decode n tokens greedily with the
    reference forward (the injected residual stays in place at every step) -> the tokens, and those the target
    prompt decodes to without the injection."""
    t0 = time.perf_counter()
    ref = reference(backend)
    src, tgt = _ids(src_ids, ref), _ids(target_ids, ref)
    layer = int(layer)
    target_layer = layer if target_layer is None else int(target_layer)
    for l in (layer, target_layer):
        if not -1 <= l < ref.n_layers:
            raise ValueError(f"layer {l}: -1 (the embedding) to {ref.n_layers - 1}")
    pos, target_pos = _pos(pos, len(src)), _pos(target_pos, len(tgt))
    n = max(1, min(int(n), 64, ref.max_len - len(tgt)))
    if n < 1 or len(tgt) >= ref.max_len:
        raise ValueError("the target prompt fills the context")
    key = lambda l: "embed" if l < 0 else f"{l}.resid"            # noqa: E731
    _, rec = run(ref, src, record=True)
    vec = rec[key(layer)][pos]
    edits = {key(target_layer): [(0, np.array([target_pos]), slice(None), vec[None])]}

    def decode(ed):
        ctx, out = list(tgt), []
        for _ in range(n):
            lg, _ = run(ref, ctx, ed, want=[len(ctx) - 1])
            lp = log_softmax(lg[0])
            t = int(np.argmax(lp))
            out.append([t, round(float(np.exp(lp[t])), 6)])
            ctx.append(t)
        return out

    return {"src": src, "layer": layer, "pos": pos, "target": tgt, "target_pos": target_pos,
            "target_layer": target_layer, "tokens": decode(edits), "plain": decode(None),
            "ms": round((time.perf_counter() - t0) * 1000, 1)}


# ------------------------------------------------------------------ the server's requests

def _context(chat, v, what):
    from ternary.tokens import BOS
    if isinstance(v, list):
        return [int(t) for t in v]
    if not isinstance(v, str):
        raise ValueError(f"{what}: text or token ids")
    return [BOS] + chat.tok.encode(v)


def _token(chat, v, what):
    """A token id, or text that is one token."""
    if v is None or v == "":
        return None
    if isinstance(v, int):
        return v
    s = str(v)
    if s.startswith("#") and s[1:].isdigit():
        return int(s[1:])
    ids = chat.tok.encode(s)
    if len(ids) != 1:
        raise ValueError(f"{what} {s!r} is {len(ids)} tokens: give one token (or its id)")
    return ids[0]


def _pieces(chat, out, ids):
    ids = sorted({int(i) for i in ids})
    out["pieces"] = dict(zip(map(str, ids), chat.tok.pieces(ids)))
    return out


def api(chat, path, body):
    """POST /api/patch/ablate | sweep | scope (chat/server.py) -> a JSON-serializable dict; ValueError: a bad request."""
    backend = chat.get(body.get("model") or None)
    if path == "/api/patch/ablate":
        ids = _context(chat, body.get("ids") or body.get("text", ""), "ids")
        out = ablate(backend, ids, body.get("site", "0.attn"), body.get("positions"), body.get("mode", "zero"),
                     int(body.get("pos", -1)), _token(chat, body.get("target"), "target"))
        return _pieces(chat, out, ids + [out["target"]] + [i for k in ("base", "new") for i, _ in out[k]["top"]])
    if path == "/api/patch/sweep":
        clean = _context(chat, body.get("clean", ""), "clean")
        corrupt = _context(chat, body.get("corrupt", ""), "corrupt")
        if len(clean) != len(corrupt):
            raise ValueError(f"the clean text is {len(clean)} tokens and the corrupted {len(corrupt)}: they must "
                             "have the same number of tokens")
        out = patch_sweep(backend, clean, corrupt, _token(chat, body.get("answer"), "answer"),
                          _token(chat, body.get("wrong"), "wrong"),
                          tuple(body.get("kinds") or ("resid", "attn", "ffn", "head")))
        return _pieces(chat, out, clean + corrupt + [out["answer"], out["wrong"]] +
                       [i for k in ("clean_top", "corrupt_top") for i, _ in out[k]])
    if path == "/api/patch/scope":
        src = _context(chat, body.get("src") if body.get("src") is not None else body.get("text", ""), "src")
        tgt, tpos = body.get("target_ids"), body.get("target_pos")
        if tgt is None:
            text = body.get("target") or "cat -> cat; 1135 -> 1135; hello -> hello; {x} ->"
            if text.count("{x}") != 1:
                raise ValueError("the target prompt needs one {x} (the placeholder the residual is written into)")
            pre, post = text.split("{x}")
            from ternary.tokens import BOS
            space = pre.endswith(" ")                 # the placeholder takes the space: " x" (one token, usually)
            head = [BOS] + chat.tok.encode(pre[:-1] if space else pre)
            x = chat.tok.encode(" x" if space else "x")
            tgt, tpos = head + x + chat.tok.encode(post), len(head) + len(x) - 1
        out = patchscope(backend, src, int(body.get("layer", 0)), int(body.get("pos", -1)), tgt,
                         int(tpos if tpos is not None else -1), body.get("target_layer"), int(body.get("n", 8)))
        toks = [t for t, _ in out["tokens"]]
        out["text"] = chat.tok.decode(toks)
        out["plain_text"] = chat.tok.decode([t for t, _ in out["plain"]])
        return _pieces(chat, out, src + out["target"] + toks + [t for t, _ in out["plain"]])
    raise KeyError(f"no endpoint {path}")
