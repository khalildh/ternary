"""Model inspection for the chat harness (docs/chat.md, Inspect): a model's architecture and weights, and the
activations of a context.

- architecture(backend): the model's blocks in order (embedding, layers, final norm, head), each with its tensors:
  shape, kind (ternary / int8 / gain / float), parameter count and value statistics (a ternary matrix: its shares of
  -1, 0, +1). Every backend has one: its model's tensors are read from the model file (or the MLX model).
- weights(backend, name): one matrix, strided down to at most 256 x 256, as int8 (scaled to +-127) for a heatmap.
- trace(backend, ids): the activations of a context, the served model's integers: from the lens's tern forward
  (lens/tern_forward.py: its record-only sites L.probs, L.lens, scores; docs/lens_tern.md "The trace") or from the
  numpy reference it is tested against bit for bit (tern/intref.py for the integer transformer, tern/intref_hybrid.py
  for the integer hybrid), by lens/patching.py's engine choice (LENS_ENGINE=numpy|tern|auto; tern by default). The
  Trace is the same in every field under both. A Trace has a summary (per position: the predictions; per layer and position: the
  residual stream's RMS, the sizes of what attention and the FFN add, the FFN's sparsity, the logit lens' top
  token) and the details a view asks for: one layer's attention probabilities, one position's vectors.

Attention runs of triadic/train_memory.py (AttnBackend, MLXRunBackend) have an architecture but no trace: they have
no numpy reference.
"""

import base64
import re
from pathlib import Path

import numpy as np

from tern import intref as R

Q16 = 65536.0
LENS_TOP = 5


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def q8(v):
    """Rows of a float array as int8 scaled to +-127 and the scale of each row (value = int8 * scale / 127)."""
    v = np.asarray(v, dtype=np.float64)
    m = np.abs(v).max(axis=-1, keepdims=True)
    q = np.where(m > 0, np.rint(v / np.maximum(m, 1e-300) * 127), 0).astype(np.int8)
    return q, m[..., 0]


def softmax(lg):
    lg = np.asarray(lg, dtype=np.float64)
    e = np.exp(lg - lg.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def rms(x):
    x = np.asarray(x, dtype=np.float64)
    return np.sqrt((x * x).mean(-1))


# ------------------------------------------------------------------ tensors and architecture

def kind_of(backend):
    """int (the integer transformer .npz), hybrid (an integer hybrid checkpoint), attn (a train_memory.py or tern
    attention run)."""
    from chat import engine as E
    if isinstance(backend, (E.HybridBackend, E.HybridRefBackend)):
        return "hybrid"
    if isinstance(backend, (E.AttnBackend, E.MLXRunBackend)):
        return "attn"
    if isinstance(backend, (E.RefBackend, E.TernBackend)):
        return "int"
    return None


def tensors(backend):
    """{name: array} of a backend's model."""
    from chat import engine as E
    k = kind_of(backend)
    if isinstance(backend, E.RefBackend):
        return backend.M.m
    if k == "hybrid":
        from tern import intref_hybrid as IH
        cfg, par = (backend.cfg, backend.par) if hasattr(backend, "par") else _hybrid_params(backend.model_path)
        out = {"cfg": cfg.vec()}
        for n, _, _ in IH.mat_names(cfg):
            out[n], out[n + ".e"] = IH.w8(par[n]), par[n + ".e"]
        for n in IH.gain_names(cfg):
            out[n] = par[n]
        return out
    if isinstance(backend, E.MLXRunBackend):
        from mlx.utils import tree_flatten
        return {n: np.array(v.astype(backend.mx.float32)) for n, v in tree_flatten(backend.m.parameters())}
    p = Path(backend.model_path)
    if p.is_dir():                                            # a tern run: its .npy files
        return {f.stem: np.load(f, mmap_mode="r") for f in sorted(p.glob("*.npy"))}
    return dict(np.load(p))


_PARAMS = {}


def _hybrid_params(path):
    """intref_hybrid_decode.load_params of a checkpoint, kept (the latest one; the lens's modules share it: a d768 3^11
    model's int64 parameters are ~2 GB). Callers must not modify the arrays."""
    from tern import intref_hybrid_decode as HD
    p = Path(path).resolve()
    key = (str(p), p.stat().st_mtime_ns if p.exists() else 0)
    if key not in _PARAMS:
        _PARAMS.clear()
        _PARAMS[key] = HD.load_params(str(path))
    return _PARAMS[key]


def unit_of(kind, name):
    """The fixed-point unit of a tensor stored as integers (gains, scales): its real value is the integer / unit."""
    if kind == "int":
        if re.search(r"(^norm$|_norm$|_subln$)", name):
            return 2 ** R.F_G
        if name == "embed.scale":
            return 2 ** R.F_E
    if kind == "hybrid":
        if re.search(r"(^gf$|\.g[am]$)", name):
            return 2 ** 16
        if name.endswith(".e"):
            return 2 ** 32
    return None


def tensor_stats(name, a, unit=None):
    a = np.asarray(a)
    out = {"name": name, "shape": list(a.shape), "dtype": str(a.dtype), "size": int(a.size)}
    if a.size == 0:
        return {**out, "kind": "empty"}
    if unit:
        f = a.astype(np.float64) / unit
        out.update(kind="fixed", unit=f"Q{int(round(np.log2(unit)))}", min=float(f.min()), max=float(f.max()),
                   mean=float(f.mean()), std=float(f.std()), zero=float((a == 0).sum() / a.size))
        if a.size > 1:
            h, edges = np.histogram(f, bins=24)
            out["hist"], out["edges"] = h.tolist(), [float(edges[0]), float(edges[-1])]
        return out
    if np.issubdtype(a.dtype, np.integer) and a.ndim >= 1 and a.size > 1 and a.min() >= -1 and a.max() <= 1:
        n = a.size
        out.update(kind="ternary", neg=float((a == -1).sum() / n), zero=float((a == 0).sum() / n),
                   pos=float((a == 1).sum() / n))
        return out
    f = a.astype(np.float64)
    out.update(kind="int" if np.issubdtype(a.dtype, np.integer) else "float", min=float(f.min()), max=float(f.max()),
               mean=float(f.mean()), std=float(f.std()), zero=float((a == 0).sum() / a.size))
    if a.size > 1:
        h, edges = np.histogram(f, bins=24)
        out["hist"], out["edges"] = h.tolist(), [float(edges[0]), float(edges[-1])]
    return out


def _layer_of(name):
    """(layer index, the rest of the name) of a parameter name, or (None, name)."""
    m = re.match(r"^(?:.*?\.)?(?:layers|blocks|h)\.(\d+)\.(.+)$", name) or re.match(r"^(\d+)\.(.+)$", name)
    return (int(m.group(1)), m.group(2)) if m else (None, name)


# the integer transformer's layer: (tensor, block, role) in forward order
INT_LAYER = [("attn_norm", "attention", "RMSNorm gain + int8 quantization of the input"),
             ("q.codes", "attention", "query projection (ternary BitLinear), RoPE"),
             ("k.codes", "attention", "key projection (ternary BitLinear), RoPE"),
             ("v.codes", "attention", "value projection (ternary BitLinear)"),
             ("attn_subln", "attention", "sub-layer norm of the heads' output"),
             ("o.codes", "attention", "output projection (ternary BitLinear), added to the residual"),
             ("mlp_norm", "mlp", "RMSNorm gain of the MLP input"),
             ("gate.codes", "mlp", "gate projection (ternary), SiLU"),
             ("up.codes", "mlp", "up projection (ternary), times SiLU(gate)"),
             ("mlp_subln", "mlp", "sub-layer norm of the hidden units"),
             ("down.codes", "mlp", "down projection (ternary), added to the residual")]
HYBRID_LAYER = [("ga", "attention", "RMSNorm gain of the attention input"),
                ("qkv", "attention", "q, k, v projection (int8); keys and values quantized per head (ternary or "
                                     "levels) into the cache"),
                ("o", "attention", "output projection (int8), added to the residual"),
                ("gm", "ffn", "RMSNorm gain of the FFN input"),
                ("xy", "ffn", "two code projections x, y (F each), quantized"),
                ("C", "ffn", "the cube: the F x F pair codes x_i y_j -> D (int8), added to the residual")]


def architecture(backend):
    """{model, kind, dims, params, blocks: [{name, kind, tensors: [stats], ops}], layers: [{index, blocks}]}."""
    info = backend.info
    k = kind_of(backend)
    T = tensors(backend)
    used = set()

    def stats(names, roles=None):
        out = []
        for n in names:
            if n in T:
                used.add(n)
                s = tensor_stats(n, T[n], unit_of(k, n))
                if roles and n in roles:
                    s["role"] = roles[n]
                out.append(s)
        return out

    head, layers, tail = [], [], []
    if k == "int":
        nl = int(np.asarray(T["n_layers"]))
        used.update(("n_layers", "n_heads", "rope", "silu"))
        head.append({"name": "embedding", "kind": "embed", "ops": "int8 rows times a per-row scale; tied to the head",
                     "tensors": stats(["embed.q", "embed.scale"])})
        for i in range(nl):
            blocks = {}
            for t, blk, role in INT_LAYER:
                n = f"layers.{i}.{t}"
                for extra in (".scale", ".shift", ".bits"):
                    used.add(n.replace(".codes", "") + extra)
                blocks.setdefault(blk, []).extend(stats([n], {n: role}))
            layers.append({"index": i, "blocks": [{"name": b, "kind": b, "tensors": ts} for b, ts in blocks.items()]})
        tail.append({"name": "final norm", "kind": "norm", "ops": "RMSNorm gain", "tensors": stats(["norm"])})
        tail.append({"name": "head", "kind": "head", "ops": "logits = the embedding's int8 rows . the normed state "
                     "(tied)", "tensors": []})
    elif k == "hybrid":
        cfg = [int(x) for x in np.asarray(T["cfg"])]
        nl = cfg[2]
        used.add("cfg")
        head.append({"name": "embedding", "kind": "embed", "ops": "int8 rows times a per-row scale; tied to the head",
                     "tensors": stats(["E", "E.e"])})
        for i in range(nl):
            blocks = {}
            for t, blk, role in HYBRID_LAYER:
                n = f"{i}.{t}"
                blocks.setdefault(blk, []).extend(stats([n, n + ".e"], {n: role}))
            layers.append({"index": i, "blocks": [{"name": b, "kind": b, "tensors": ts} for b, ts in blocks.items()]})
        tail.append({"name": "final norm", "kind": "norm", "ops": "RMSNorm gain", "tensors": stats(["gf"])})
        tail.append({"name": "head", "kind": "head", "ops": "logits = the embedding's rows . the normed state (tied)",
                     "tensors": []})
    else:
        by_layer = {}
        for n in T:
            i, rest = _layer_of(n)
            if i is not None:
                by_layer.setdefault(i, []).append(n)
        for i in sorted(by_layer):
            blocks = {}
            for n in by_layer[i]:
                _, rest = _layer_of(n)
                blk = rest.split(".")[0]
                blocks.setdefault(blk, []).extend(stats([n]))
            layers.append({"index": i, "blocks": [{"name": b, "kind": _block_kind(b), "tensors": ts}
                                                  for b, ts in blocks.items()]})
    rest = [n for n in T if n not in used]
    if rest:
        # what is not in a layer: the embedding, norms, the head (generic models), else nothing named above
        ex = stats(rest)
        if ex:
            head.append({"name": "other tensors", "kind": "other", "tensors": ex})
    params = sum(s["size"] for b in head + tail for s in b["tensors"]) + \
        sum(s["size"] for L in layers for b in L["blocks"] for s in b["tensors"])
    return {"model": info.get("model"), "kind": k or "unknown", "path": info.get("path"), "vocab": info.get("vocab"),
            "dim": info.get("dim"), "n_layers": info.get("layers"), "heads": info.get("heads"),
            "max_len": info.get("max_len"), "params": info.get("params"), "tensor_params": int(params),
            "embedding": head, "layers": layers, "final": tail, "traceable": k in ("int", "hybrid")}


def _block_kind(name):
    n = name.lower()
    if "attn" in n or "mix" in n:
        return "attention"
    if "ffn" in n or "mlp" in n or "tri" in n:
        return "mlp"
    if "norm" in n:
        return "norm"
    return "other"


def weights(backend, name, size=256):
    """A matrix of the model (a vector: one row) strided to at most size x size: {name, shape, rows, cols,
    stride, data: base64 int8 scaled to +-127, scale}."""
    T = tensors(backend)
    if name not in T:
        raise KeyError(f"no tensor {name!r}")
    a = np.asarray(T[name]) / (unit_of(kind_of(backend), name) or 1)
    if a.ndim == 0:
        a = a.reshape(1, 1)
    a = a.reshape(1, -1) if a.ndim == 1 else a.reshape(a.shape[0], -1)
    sr, sc = max(1, -(-a.shape[0] // size)), max(1, -(-a.shape[1] // size))
    s = np.asarray(a[::sr, ::sc], dtype=np.float64)
    m = float(np.abs(s).max()) if s.size else 0.0
    q = np.rint(s / m * 127).astype(np.int8) if m > 0 else np.zeros(s.shape, np.int8)
    return {"name": name, "shape": list(np.asarray(T[name]).shape), "rows": int(s.shape[0]), "cols": int(s.shape[1]),
            "stride": [sr, sc], "scale": m, "data": b64(q)}


# ------------------------------------------------------------------ traces

def trace_engine(backend, engine=None):
    """"tern" or "numpy": the engine a trace of the backend runs on (lens/patching.py engine_of: the argument, the
    backend's lens_engine, $LENS_ENGINE; auto is tern; a model with no tern forward: numpy)."""
    from . import patching as P
    if kind_of(backend) not in ("int", "hybrid") or P.engine_of(backend, engine) == "numpy":
        return "numpy"
    if kind_of(backend) == "int" and int(backend.info.get("layers") or 0) == 0:
        return "numpy"                        # (no layers: nothing for the forward's sites to record)
    return P.reference(backend, "tern").engine


def trace(backend, ids, engine=None):
    """The activations of the context ids (the model's own context: at most max_len tokens, the end kept), on the
    engine of trace_engine (the same Trace either way)."""
    k = kind_of(backend)
    ids = [int(t) for t in ids][-int(backend.info["max_len"]):]
    if not ids:
        raise ValueError("no tokens to inspect")
    if k in ("int", "hybrid") and trace_engine(backend, engine) == "tern":
        from . import patching as P
        return trace_ref(P.reference(backend, "tern"), ids)
    if k == "int":
        M = backend.M if hasattr(backend, "M") else R.IntModel(dict(np.load(backend.model_path)))
        return trace_int(M, ids)
    if k == "hybrid":
        cfg, par = (backend.cfg, backend.par) if hasattr(backend, "par") else _hybrid_params(backend.model_path)
        return trace_hybrid(cfg, par, ids)
    raise ValueError(f"activations need a numpy reference of the model: {backend.info.get('model')} "
                     f"({backend.name}) has none (the integer transformer and the integer hybrid have)")


class Trace:
    """Activations of one context, as floats (the integers' real values). Per layer l: x[l] the residual stream
    entering layer l (x[L]: the final one), mid[l] after attention, attn[l] (H, T, T) probabilities, ffn[l] (T, n)
    the FFN's hidden units (the MLP's gate * up, the hybrid's codes), lens[l] (T, V) the logits read from x[l + 1];
    logits (T, V) the model's."""

    def __init__(self, ids, x, mid, attn, ffn, lens, logits, ffn_name, kv=None):
        self.ids, self.x, self.mid, self.attn, self.ffn = list(ids), x, mid, attn, ffn
        self.lens, self.logits, self.ffn_name, self.kv = lens, logits, ffn_name, kv
        # the linear head scores the attributions decompose (a two-level head: s_v, hybrid_head), the head's kind,
        # the queries' levels (0: not quantized)
        self.scores, self.head, self.qlevels = logits, "flat", 0

    @property
    def n_layers(self):
        return len(self.attn)

    def summary(self, pieces):
        """Per position and per layer: everything a heatmap or token strip shows (no full vectors)."""
        T, L = len(self.ids), self.n_layers
        P = softmax(self.logits)
        nxt = self.ids[1:] + [None]
        positions = []
        for t in range(T):
            top = np.argsort(-P[t], kind="stable")[:LENS_TOP]
            d = {"top": [[int(i), float(P[t, i])] for i in top],
                 "entropy": float(-(P[t] * np.log(np.maximum(P[t], 1e-300))).sum())}
            if nxt[t] is not None:
                n = nxt[t]
                d["next_p"] = float(P[t, n])
                d["next_rank"] = int((P[t] > P[t, n]).sum())
            positions.append(d)
        layers = []
        for l in range(L):
            lp = softmax(self.lens[l])
            top1 = lp.argmax(-1)
            ent = self.attn[l] * np.log(np.maximum(self.attn[l], 1e-300))
            f = self.ffn[l]
            fm = np.abs(f).max(-1, keepdims=True)
            layers.append({
                "resid_in": rms(self.x[l]).tolist(), "resid_mid": rms(self.mid[l]).tolist(),
                "resid_out": rms(self.x[l + 1]).tolist(),
                "attn_out": rms(self.mid[l] - self.x[l]).tolist(), "ffn_out": rms(self.x[l + 1] - self.mid[l]).tolist(),
                "ffn_active": (np.abs(f) > 0.1 * np.maximum(fm, 1e-300)).mean(-1).tolist(),
                "lens_top": top1.tolist(), "lens_p": lp[np.arange(T), top1].tolist(),
                "lens_next_p": [float(lp[t, nxt[t]]) if nxt[t] is not None else None for t in range(T)],
                "head_entropy": (-ent.sum(-1)).T.tolist(),                     # (T, H)
            })
        ids_shown = {i for p in positions for i, _ in p["top"]} | {t for L_ in layers for t in L_["lens_top"]}
        ids_shown |= set(self.ids)
        return {"tokens": self.ids, "pieces": dict(zip(map(str, sorted(ids_shown)), pieces(sorted(ids_shown)))),
                "n_layers": L, "heads": int(self.attn[0].shape[0]), "ffn_name": self.ffn_name,
                "ffn_width": int(self.ffn[0].shape[-1]), "dim": int(self.x[0].shape[-1]), "kv": self.kv,
                "head": self.head, "qlevels": self.qlevels,
                "positions": positions, "layers": layers}

    def attention(self, layer):
        """One layer's probabilities: (H, T, T) as uint8 (p * 255, rounded), base64."""
        if not 0 <= layer < self.n_layers:
            raise IndexError(f"layer {layer} of {self.n_layers}")
        a = self.attn[layer]
        return {"layer": layer, "heads": int(a.shape[0]), "T": int(a.shape[1]),
                "data": b64(np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8))}

    def position(self, t, pieces):
        """One position's vectors across the layers (int8-scaled rows) and the logit lens' top tokens per layer."""
        T = len(self.ids)
        if not 0 <= t < T:
            raise IndexError(f"position {t} of {T}")
        resid, rs = q8(np.stack([x[t] for x in self.x]))
        ffn, fs = q8(np.stack([f[t] for f in self.ffn]))
        lens = []
        for l in range(self.n_layers):
            p = softmax(self.lens[l][t])
            top = np.argsort(-p, kind="stable")[:8]
            lens.append([[int(i), float(p[i])] for i in top])
        ids = sorted({i for row in lens for i, _ in row})
        return {"pos": t, "resid": b64(resid), "resid_scale": rs.tolist(), "ffn": b64(ffn), "ffn_scale": fs.tolist(),
                "dim": int(resid.shape[1]), "ffn_width": int(ffn.shape[1]), "lens": lens,
                "pieces": dict(zip(map(str, ids), pieces(ids)))}


def trace_sites(ref):
    """The sites a Trace reads off a tern forward (lens/tern_forward.py TernHybridRef / TernIntRef): the embedding, per
    layer the residuals after attention and after the layer, the FFN's units, the attention probabilities, the logit
    lens of every layer but the last (the last is the logits), and a two-level head's linear scores."""
    NL = ref.n_layers
    keep = ["embed"] + [f"{l}.{s}" for l in range(NL) for s in ("mid", "hidden", "probs", "resid")]
    keep += [f"{l}.lens" for l in range(NL - 1)]
    if ref.kind == "hybrid" and getattr(ref.cfg, "NG", 0):
        keep.append("scores")
    return keep


def trace_ref(ref, ids):
    """trace_int / trace_hybrid's Trace from one forward of a tern reference (its record-only sites L.probs, L.lens,
    scores and the residual sites): the same integers, and every float derived from them as those compute it."""
    ids = [int(t) for t in ids]
    lg, rec = ref.forward(np.asarray([ids], np.int64), keep=trace_sites(ref), mmap=True)
    r = {k: v[0] for k, v in rec.items()}
    lg = lg[0]
    NL = ref.n_layers
    xs = [r["embed"]] + [r[f"{l}.resid"] for l in range(NL)]
    if ref.kind == "int":
        real = lambda z: z / 2.0 ** R.F_X                           # noqa: E731
        lens = [r[f"{l}.lens"] / Q16 for l in range(NL - 1)] + [lg / Q16]
        logits = lens[-1] * Q16
        return Trace(ids, [real(z) for z in xs], [real(r[f"{l}.mid"]) for l in range(NL)],
                     [r[f"{l}.probs"] / 2.0 ** R.F_P for l in range(NL)],
                     [r[f"{l}.hidden"] / 2.0 ** R.F_X for l in range(NL)], lens, logits / Q16,
                     "MLP hidden: SiLU(gate) * up")
    cfg = ref.cfg
    kv = "ternary" if cfg.KVQ == 1 else f"{2 * cfg.KVQ + 1}-level"
    lens = [r[f"{l}.lens"] / Q16 for l in range(NL - 1)] + [lg / Q16]
    t = Trace(ids, [x / Q16 for x in xs], [r[f"{l}.mid"] / Q16 for l in range(NL)],
              [r[f"{l}.probs"] / 2.0 ** 15 for l in range(NL)], [r[f"{l}.hidden"] / float(cfg.CQ) for l in range(NL)],
              lens, lg / Q16, "triadic codes x, y (F each)", kv)
    t.scores = (r["scores"] if "scores" in r else lg) / Q16
    t.head, t.qlevels = head_kind(cfg), ref.qlevels
    return t


def trace_int(M, ids):
    """tern/intref.py forward_seq with every intermediate kept (its logits are forward_seq's: tests/test_chat.py)."""
    tokens = np.asarray(ids)
    T = len(tokens)
    pos = np.arange(T)
    H = M.n_heads
    x = R.iembed(M.E8, M.Escale, tokens)
    xs, mids, attn, ffn, lens = [x], [], [], [], []
    head = lambda z: R.ihead(M.E8, M.Escale, *R.inorm(z, M["norm"]))     # noqa: E731
    for i in range(M.n_layers):
        L = lambda k: M[f"layers.{i}.{k}"]  # noqa: E731
        q8_, a = R.inorm(x, L("attn_norm"))
        Q = R.irope(M.linear(i, "q", q8_, a), pos, H, M["rope"])
        K = R.irope(M.linear(i, "k", q8_, a), pos, H, M["rope"])
        V = M.linear(i, "v", q8_, a)
        hd = M.D // H
        qh, kh = (z.reshape(T, H, hd).transpose(1, 0, 2) for z in (Q, K))
        attn.append(R.isoftmax(R.iscores(qh, kh, hd), np.tril(np.ones((T, T), dtype=bool))) / 2.0 ** R.F_P)
        att = R.iattend_seq(Q, K, V, H)
        x = R.iadd(x, M.linear(i, "o", *R.inorm(att, L("attn_subln"))))
        mids.append(x)
        q8_, a = R.inorm(x, L("mlp_norm"))
        g = R.imul(R.isilu(M.linear(i, "gate", q8_, a), M["silu"]), M.linear(i, "up", q8_, a), R.MUL_SHIFT)
        ffn.append(g / 2.0 ** R.F_X)
        x = R.iadd(x, M.linear(i, "down", *R.inorm(g, L("mlp_subln"))))
        xs.append(x)
        lens.append(head(x) / Q16)
    logits = lens[-1] * Q16
    real = lambda z: z / 2.0 ** R.F_X                               # noqa: E731
    return Trace(ids, [real(z) for z in xs], [real(z) for z in mids], attn, ffn, lens, logits / Q16,
                 "MLP hidden: SiLU(gate) * up")


def hybrid_head(cfg, fq, fa, W8, e):
    """The hybrid's head on final-norm rows (fq int8, fa Q24), all Q16 integers (N, V): {logits: what the lens reads as
    logits (the flat head's logits; a two-level head's log p(v) = H2.logprobs, the exact two-level distribution: its
    softmax is p), flat: E's logits l_v, gl: the group scores (N, NG) or None, scores: the linear scores the
    attributions decompose (flat: l_v; two-level: s_v = gl_g(v) + l_v, H2.scores)}. W8, e: name -> int8 rows / Q32
    row scales."""
    from tern import intref_hybrid as IH
    flat = IH.lin(fq, fa, W8("E"), e("E"), 16, IH.I32MAX)
    if not getattr(cfg, "NG", 0):
        return {"logits": flat, "flat": flat, "gl": None, "scores": flat}
    from tern import intref_head2 as H2
    gl = H2.group_logits(fq, fa, W8("grp"), e("grp"))
    return {"logits": H2.logprobs(gl, flat, cfg.groups), "flat": flat, "gl": gl,
            "scores": H2.scores(gl, flat, cfg.groups)}


def head_kind(cfg):
    """How the lens reads the hybrid's output: "flat" or "two-level" (log p(v) = log p(g) + log p(v | g))."""
    return "two-level" if getattr(cfg, "NG", 0) else "flat"


def trace_hybrid(cfg, par, ids):
    """The integer hybrid's training forward (tern/intref_hybrid.py Trainer.forward, whose logits are the decoder's
    position by position) on one window, with its tape. A two-level head (cfg.NG): the trace's logits and logit lens
    are log p(v) of the exact two-level distribution (hybrid_head), its scores the linear s_v."""
    from tern import intref_hybrid as IH
    from tern import intref_train as RT
    T = len(ids)
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0, NG=getattr(cfg, "NG", 0))
    tr = IH.Trainer(c, par, **IH.ckpt_kw(cfg, c.T))
    tok = np.asarray(ids, np.int64)
    f = tr.forward(tok, np.zeros(T, np.int64))
    xs = [Ly["x"] for Ly in f["layers"]] + [f["x"]]
    attn = [IH.probs(Ly["q"], Ly["k"], IH.ckpt_lcfg(cfg, c, l))[0] / 2.0 ** 15 for l, Ly in enumerate(f["layers"])]

    W8 = {n: tr.W8(n) for n in ("E", "grp") if n in tr.st}       # (once: E's int8 copy is V x D)

    def head(x):
        fq, fa, _ = RT.inorm(x, tr.g("gf"), c.D0)
        return hybrid_head(cfg, fq, fa, W8.__getitem__, tr.e)

    kv = "ternary" if cfg.KVQ == 1 else f"{2 * cfg.KVQ + 1}-level"
    lens = [head(x)["logits"] / Q16 for x in xs[1:-1]]
    h = head(xs[-1])                   # (the forward's own final logits: h["flat"] == f["logits"])
    lens.append(h["logits"] / Q16)
    t = Trace(ids, [x / Q16 for x in xs], [Ly["xm"] / Q16 for Ly in f["layers"]], attn,
              [Ly["c8"] / float(cfg.CQ) for Ly in f["layers"]], lens, h["logits"] / Q16,
              "triadic codes x, y (F each)", kv)
    t.scores, t.head, t.qlevels = h["scores"] / Q16, head_kind(cfg), getattr(cfg, "qlevels", 0)
    return t
