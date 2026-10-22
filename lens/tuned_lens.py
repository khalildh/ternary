"""The tuned lens (Belrose et al. 2023, "Eliciting Latent Predictions from Transformers with the Tuned Lens") for the
chat inspector (docs/tuned_lens.md).

The logit lens reads a layer's residual stream h with the model's own final norm and tied head. The tuned lens first
applies a per-layer affine translator h' = A_l h + b_l (trained; A = I, b = 0 is the logit lens), then the same final
norm and head, here in float64 from the model's integer weights (Readout):

    logits = W (g * h' / sqrt(mean(h'^2) + eps)),   W[v] = the embedding's int8 row v times its scale (tied head)

The translators are trained to minimise KL(the model's final distribution || the lens' distribution), averaged over
the positions of token windows traced by lens/inspector.py (Adam in numpy; the gradient through the norm and head is
derived in loss_grad and checked against finite differences in tests/test_tuned_lens.py). The translator acts on
x[l + 1], the residual after layer l: the same states as the inspector's logit lens (Trace.lens[l]).

Translators: full (A = I + M, M a D x D matrix), low-rank (A = I + U V^T, rank r: for big D) or diagonal
(A = diag(1 + d)); b always. Stored as dense A (L, D, D) and b (L, D) in <model dir>/tuned_lens.npz (model dir: the
model path if a directory, else its parent) with the metadata (the model's file name, tokens trained, steps, the
held-out KL per layer of the logit lens and the tuned lens).

    uv run python -m lens.tuned_lens train --model m.npz --text story.txt --windows 64 --len 128 --steps 300
    uv run python -m lens.tuned_lens train --model m.npz --corpus tinystories --windows 256 --len 128
    uv run python -m lens.tuned_lens show --model m.npz

The server (chat/server.py) calls annotate() / annotate_position() after a trace: when the traced model has a tuned
lens, the summary's layers get tuned_top / tuned_p / tuned_next_p and the position its `tuned` top 8 per layer;
GET /api/tuned serves table().
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from tern import intref as R
from ternary.corpus import read_tokens

FILE = "tuned_lens.npz"
POS_TOP = 8


# ------------------------------------------------------------------ the float readout (final norm + tied head)

def log_softmax(z):
    z = np.asarray(z, dtype=np.float64)
    m = z.max(-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(-1, keepdims=True))


class Readout:
    """The model's final RMSNorm (gain g, epsilon eps) and tied head W (V, D), in real units, float64. A two-level head
    (tern/intref_head2.py; G (NG, D) the group scorer's rows, groups (V,) the map): logits(h) are the two-level
    log-probabilities log softmax(G u)[g(v)] + log softmax over v's group of (W u)_v, so softmax(logits) is the
    two-level distribution."""

    def __init__(self, gain, W, eps=R.EPS, G=None, groups=None):
        self.g = np.asarray(gain, dtype=np.float64).reshape(-1)
        self.W = np.asarray(W, dtype=np.float64)
        self.eps = float(eps)
        self.V, self.D = self.W.shape
        self.G = None if G is None else np.asarray(G, dtype=np.float64)
        if self.G is not None:
            self.groups = np.asarray(groups, np.int64)
            self.members = [np.flatnonzero(self.groups == k) for k in range(len(self.G))]

    def head(self, u):
        """log q (N, V) of the normed rows u (u * g read by the head)."""
        z = (u * self.g) @ self.W.T
        if self.G is None:
            return log_softmax(z)
        lg = log_softmax((u * self.g) @ self.G.T)
        for k, m in enumerate(self.members):
            z[:, m] = log_softmax(z[:, m]) + lg[:, k:k + 1]
        return z

    def dhead(self, lq, p):
        """d KL(p || q) / d u (N, D) times N, from log q and p (N, V): flat dz = q - p; two-level dz_v = q(v | g) P_g -
        p_v on W's rows and q_g - P_g on G's, P_g = sum of p over the group g."""
        q = np.exp(lq)
        if self.G is None:
            return ((q - p) @ self.W) * self.g
        dz = np.empty_like(q)
        Pg = np.empty((len(q), len(self.G)))
        for k, m in enumerate(self.members):
            Pg[:, k] = p[:, m].sum(-1)
            qg = q[:, m].sum(-1, keepdims=True)
            dz[:, m] = q[:, m] / np.maximum(qg, 1e-300) * Pg[:, k:k + 1] - p[:, m]
        Qg = np.stack([q[:, m].sum(-1) for m in self.members], -1)
        return (dz @ self.W + (Qg - Pg) @ self.G) * self.g

    def logits(self, h):
        h = np.asarray(h, dtype=np.float64)
        r = np.sqrt((h * h).mean(-1, keepdims=True) + self.eps)
        if self.G is not None:
            return self.head(h / r)
        return (h / r * self.g) @ self.W.T

    def fingerprint(self):
        f = float(np.abs(self.W).sum() + np.abs(self.g).sum())
        return f if self.G is None else f + float(np.abs(self.G).sum())


def readout(backend):
    """The Readout of a traceable backend (the integer transformer, the integer hybrid): its final gain and its
    embedding rows times their scales, from the same tensors lens/inspector.py reads."""
    from . import inspector as I
    k, T = I.kind_of(backend), I.tensors(backend)
    if k == "int":
        g = np.asarray(T["norm"], np.float64) / 2.0 ** R.F_G
        W = np.asarray(T["embed.q"], np.float64) * (np.asarray(T["embed.scale"], np.float64) / 2.0 ** R.F_E)[:, None]
    elif k == "hybrid":
        g = np.asarray(T["gf"], np.float64).reshape(-1) / 2.0 ** 16
        W = np.asarray(T["E"], np.float64) * (np.asarray(T["E.e"], np.float64).reshape(-1) / 2.0 ** 32)[:, None]
        if "grp" in T:                            # a two-level head: its group scorer and map
            cfg = backend.cfg if hasattr(backend, "par") else I._hybrid_params(backend.model_path)[0]
            G = np.asarray(T["grp"], np.float64) * (np.asarray(T["grp.e"], np.float64) / 2.0 ** 32)[:, None]
            return Readout(g, W, G=G, groups=cfg.groups)
    else:
        raise ValueError(f"no tuned lens for {backend.info.get('model')}: it has no numpy trace")
    return Readout(g, W)


# ------------------------------------------------------------------ loss and gradient

def loss_grad(ro, h2, logp):
    """Mean over the rows of KL(p || q), q = softmax(ro.logits(h2)), p = exp(logp); and its gradient with respect to
    h2 (N, D). With u = h2 / r, r = sqrt(mean(h2^2) + eps), z = W (g * u):
        dz = (q - p) / N,   du = g * (dz W),   dh2 = du / r - h2 (du . h2) / (D r^3)."""
    h2 = np.asarray(h2, dtype=np.float64)
    N, D = h2.shape
    r = np.sqrt((h2 * h2).mean(-1, keepdims=True) + ro.eps)
    u = h2 / r
    lq = ro.head(u)
    p = np.exp(logp)
    loss = float((p * (logp - lq)).sum() / N)
    du = ro.dhead(lq, p) / N
    dh = du / r - h2 * (du * h2).sum(-1, keepdims=True) / (D * r ** 3)
    return loss, dh


def kl_rows(logp, z):
    """KL(p || softmax(z)) per row."""
    return (np.exp(logp) * (logp - log_softmax(z))).sum(-1)


# ------------------------------------------------------------------ translators

class Translator:
    """h' = A h + s b~ (s: the layer's residual RMS, so b~ trains at the scale of A); A = I + M (full),
    I + U V^T (rank r) or diag(1 + d)."""

    def __init__(self, D, kind="full", rank=0, scale=1.0, rng=None):
        self.kind, self.D, self.s = kind, D, float(scale)
        self.p = {"b": np.zeros(D)}
        if kind == "full":
            self.p["M"] = np.zeros((D, D))
        elif kind == "diag":
            self.p["d"] = np.zeros(D)
        elif kind == "lowrank":
            rng = rng or np.random.default_rng(0)
            self.p["U"] = np.zeros((D, rank))
            self.p["V"] = rng.normal(0, D ** -0.5, (D, rank))
        else:
            raise ValueError(f"unknown translator {kind!r}")

    def __call__(self, h):
        p = self.p
        if self.kind == "full":
            out = h + h @ p["M"].T
        elif self.kind == "diag":
            out = h * (1 + p["d"])
        else:
            out = h + (h @ p["V"]) @ p["U"].T
        return out + self.s * p["b"]

    def grads(self, h, g):
        """Gradients of the parameters from dL/dh' = g (N, D) at inputs h (N, D)."""
        p, out = self.p, {"b": self.s * g.sum(0)}
        if self.kind == "full":
            out["M"] = g.T @ h
        elif self.kind == "diag":
            out["d"] = (g * h).sum(0)
        else:
            out["U"] = g.T @ (h @ p["V"])
            out["V"] = h.T @ (g @ p["U"])
        return out

    def A(self):
        p, I_ = self.p, np.eye(self.D)
        if self.kind == "full":
            return I_ + p["M"]
        if self.kind == "diag":
            return np.diag(1 + p["d"])
        return I_ + p["U"] @ p["V"].T

    def b(self):
        return self.s * self.p["b"]


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads, lr):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh, vh = self.m[k] / (1 - self.b1 ** self.t), self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= lr * mh / (np.sqrt(vh) + self.eps)


# ------------------------------------------------------------------ the lens

class TunedLens:
    """Per-layer translators A (L, D, D), b (L, D) over a Readout; meta: the metadata stored with them."""

    def __init__(self, A, b, ro, meta=None):
        self.A, self.b, self.ro = np.asarray(A, np.float64), np.asarray(b, np.float64), ro
        self.meta = dict(meta or {})

    @classmethod
    def identity(cls, n_layers, ro):
        return cls(np.repeat(np.eye(ro.D)[None], n_layers, 0), np.zeros((n_layers, ro.D)), ro)

    @property
    def n_layers(self):
        return len(self.A)

    def translate(self, layer, h):
        return np.asarray(h, np.float64) @ self.A[layer].T + self.b[layer]

    def logits(self, layer, h):
        """(T, V) logits of the residual h (T, D) after layer `layer`."""
        return self.ro.logits(self.translate(layer, h))

    def save(self, path):
        meta = {**self.meta, "fingerprint": self.ro.fingerprint()}
        np.savez(path, A=self.A.astype(np.float32), b=self.b.astype(np.float32), meta=np.array(json.dumps(meta)))


def model_dir(model_path):
    p = Path(model_path)
    return p if p.is_dir() else p.parent


def lens_path(model_path):
    return model_dir(model_path) / FILE


def load(model_path, backend=None):
    """The tuned lens trained for the model at model_path (None: there is none, or it is another model's).
    backend: the model opened (else it is opened with the numpy reference)."""
    f = lens_path(model_path)
    if not f.exists():
        return None
    z = np.load(f)
    meta = json.loads(str(z["meta"]))
    if meta.get("model") not in (None, Path(model_path).name):
        return None
    if backend is None:
        from chat.engine import open_backend
        backend = open_backend("ref", str(model_path))
    ro = readout(backend)
    A = z["A"]
    if A.shape[1:] != (ro.D, ro.D) or len(A) != backend.info.get("layers", len(A)):
        return None
    if "fingerprint" in meta and not math.isclose(meta["fingerprint"], ro.fingerprint(), rel_tol=1e-6):
        return None                                   # the model was retrained since
    return TunedLens(A, z["b"], ro, meta)


_cache = {}


def for_backend(backend):
    """load() for a backend, cached per model path and lens file time (None: no tuned lens)."""
    path = backend.info.get("path")
    if not path:
        return None
    f = lens_path(path)
    try:
        key = (str(path), f.stat().st_mtime_ns)
    except OSError:
        return None
    if _cache.get(str(path), (None,))[0] != key:
        try:
            lens = load(path, backend)
        except (ValueError, KeyError, OSError):
            lens = None
        _cache[str(path)] = (key, lens)
    return _cache[str(path)][1]


# ------------------------------------------------------------------ data and training

def collect(backend, windows):
    """Trace the windows: X (L, N, D) float32 the residuals after each layer, Z (N, V) float32 the model's logits,
    and the logit lens' (the inspector's integer one) KL to the final distribution per layer, summed (L,)."""
    from . import inspector as I
    xs, zs, lens_kl = [], [], None
    for ids in windows:
        tr = I.trace(backend, ids)
        lp = log_softmax(tr.logits)
        k = np.array([kl_rows(lp, z).sum() for z in tr.lens])
        lens_kl = k if lens_kl is None else lens_kl + k
        xs.append(np.stack([x for x in tr.x[1:]]).astype(np.float32))
        zs.append(tr.logits.astype(np.float32))
    return np.concatenate(xs, 1), np.concatenate(zs, 0), lens_kl


def evaluate(lens, X, Z, chunk=512):
    """Mean KL(final || tuned lens) per layer over the rows of X (L, N, D), Z (N, V)."""
    out = np.zeros(lens.n_layers)
    for i in range(0, Z.shape[0], chunk):
        lp = log_softmax(Z[i:i + chunk])
        for l in range(lens.n_layers):
            out[l] += kl_rows(lp, lens.logits(l, X[l, i:i + chunk])).sum()
    return out / max(1, Z.shape[0])


def train(ro, X, Z, steps=300, lr=1e-3, batch=256, seed=0, kind="full", rank=0, log=None):
    """Translators for every layer, trained jointly on minibatches of the rows of X (L, N, D) against the final
    logits Z (N, V); deterministic for a seed. Returns a TunedLens."""
    L, N, D = X.shape
    rng = np.random.default_rng(seed)
    scale = [float(np.sqrt((X[l].astype(np.float64) ** 2).mean())) or 1.0 for l in range(L)]
    tr = [Translator(D, kind, rank, scale[l], rng) for l in range(L)]
    opt = [Adam(t.p, lr) for t in tr]
    B = min(batch, N)
    for step in range(steps):
        idx = np.sort(rng.choice(N, B, replace=False)) if B < N else np.arange(N)
        logp = log_softmax(Z[idx])
        a = lr * (0.1 + 0.45 * (1 + math.cos(math.pi * step / max(1, steps))))      # cosine to lr / 10
        losses = []
        for l in range(L):
            h = X[l, idx].astype(np.float64)
            loss, g = loss_grad(ro, tr[l](h), logp)
            opt[l].step(tr[l].p, tr[l].grads(h, g), a)
            losses.append(loss)
        if log and (step % max(1, steps // 10) == 0 or step == steps - 1):
            log(step, losses)
    return TunedLens(np.stack([t.A() for t in tr]), np.stack([t.b() for t in tr]), ro,
                     {"kind": kind, "rank": rank if kind == "lowrank" else None, "steps": steps, "lr": lr,
                      "batch": B, "seed": seed})


# ------------------------------------------------------------------ the inspector

def _top(p, k):
    return np.argsort(-p, kind="stable")[:k]


def annotate(summary, trace, lens, pieces=None):
    """Add the tuned lens to an inspector summary (Trace.summary): per layer tuned_top, tuned_p, tuned_next_p, and
    `tuned_lens` (its metadata); the trace remembers the lens for annotate_position. No lens: nothing."""
    if lens is None or lens.n_layers != trace.n_layers:
        return summary
    trace.tuned_lens = lens
    T = len(trace.ids)
    nxt = trace.ids[1:] + [None]
    new = set()
    for l, Ly in enumerate(summary["layers"]):
        p = np.exp(log_softmax(lens.logits(l, trace.x[l + 1])))
        top = p.argmax(-1)
        Ly["tuned_top"] = top.tolist()
        Ly["tuned_p"] = p[np.arange(T), top].tolist()
        Ly["tuned_next_p"] = [float(p[t, nxt[t]]) if nxt[t] is not None else None for t in range(T)]
        new.update(int(i) for i in top)
    _pieces(summary, new, pieces)
    m = lens.meta
    summary["tuned_lens"] = {k: m.get(k) for k in ("kind", "rank", "tokens", "steps", "kl_logit", "kl_tuned")}
    return summary


def annotate_position(out, trace, pieces=None):
    """Add `tuned`: the tuned lens' top 8 [id, p] per layer to an inspector position (Trace.position)."""
    lens = getattr(trace, "tuned_lens", None)
    if lens is None:
        return out
    t = out["pos"]
    rows = []
    for l in range(trace.n_layers):
        p = np.exp(log_softmax(lens.logits(l, trace.x[l + 1][t:t + 1])[0]))
        rows.append([[int(i), float(p[i])] for i in _top(p, POS_TOP)])
    out["tuned"] = rows
    _pieces(out, {i for row in rows for i, _ in row}, pieces)
    return out


def _pieces(d, ids, pieces):
    if pieces is None:
        return
    miss = sorted(i for i in ids if str(i) not in d.setdefault("pieces", {}))
    d["pieces"].update(zip(map(str, miss), pieces(miss)))


def table(backend):
    """GET /api/tuned: {available, layers: [{layer, logit_kl, tuned_kl}], and the metadata} (available false: no
    tuned lens for this model, with the command that trains one)."""
    path = backend.info.get("path")
    lens = for_backend(backend)
    if lens is None:
        return {"available": False, "path": str(lens_path(path)) if path else None,
                "train": f"uv run python -m lens.tuned_lens train --model {path} --text FILE" if path else None}
    m = lens.meta
    kl, kt = m.get("kl_logit") or [], m.get("kl_tuned") or []
    return {"available": True, "path": str(lens_path(path)),
            **{k: m.get(k) for k in ("kind", "rank", "tokens", "heldout_tokens", "steps", "source", "trained")},
            "layers": [{"layer": l, "logit_kl": kl[l] if l < len(kl) else None,
                        "tuned_kl": kt[l] if l < len(kt) else None} for l in range(lens.n_layers)]}


# ------------------------------------------------------------------ CLI

def windows_of(stream, n, T, rng):
    """n windows of T tokens of a token array, at random starts (overlapping when the stream is short)."""
    stream = np.asarray(stream)
    if len(stream) < 2:
        raise SystemExit("not enough tokens for a window")
    T = min(T, len(stream))
    starts = rng.integers(0, len(stream) - T + 1, size=n)
    return [[int(t) for t in stream[s:s + T]] for s in starts]


def corpus_tokens(corpus, split):
    """A prepared corpus' token file (phase0/data.py layout: data/ or data/<name>/, uint16)."""
    try:
        from ternary.corpus import TokenStream                    # needs MLX
        return TokenStream(split, corpus).tokens
    except ImportError:
        d = Path(__file__).resolve().parent.parent / "data"
        d = d if corpus == "tinystories" else d / corpus
        f = d / f"{split}.bin"
        if not f.exists():
            raise SystemExit(f"corpus {corpus!r}: {f} missing (prepare it: see docs/web_data.md)")
        return read_tokens(f)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m lens.tuned_lens", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train a tuned lens and save it to <model dir>/tuned_lens.npz")
    t.add_argument("--model", required=True, help="an integer model .npz or an integer hybrid checkpoint")
    src = t.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="a text file: training windows from its first 80%%, held-out from the rest")
    src.add_argument("--corpus", help="a prepared corpus (tinystories, data/<name>): train.bin and valid.bin")
    t.add_argument("--tokenizer", help="default: the model's run tokenizer, else data/tokenizer.json")
    t.add_argument("--windows", type=int, default=64, help="training windows (default 64)")
    t.add_argument("--heldout", type=int, default=None, help="held-out windows (default windows / 4, at least 1)")
    t.add_argument("--len", type=int, default=128, help="tokens per window (at most the model's context)")
    t.add_argument("--steps", type=int, default=300)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--batch", type=int, default=256, help="positions per step")
    t.add_argument("--rank", type=int, default=0, help="low-rank translators A = I + U V^T of this rank (0: full)")
    t.add_argument("--diag", action="store_true", help="diagonal translators A = diag(1 + d)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", help="default: <model dir>/tuned_lens.npz")
    s = sub.add_parser("show", help="print a model's tuned lens table")
    s.add_argument("--model", required=True)
    a = ap.parse_args(argv)

    from chat.engine import open_backend
    backend = open_backend("ref", a.model)
    if a.cmd == "show":
        print(json.dumps(table(backend), indent=1))
        return 0

    from chat.engine import run_tokenizer
    from ternary.tokens import BOS, Tokenizer
    T = min(a.len, int(backend.info["max_len"]))
    rng = np.random.default_rng(a.seed)
    nh = a.heldout if a.heldout is not None else max(1, a.windows // 4)
    if a.text:
        tok = Tokenizer(a.tokenizer or run_tokenizer(a.model) or Path(__file__).resolve().parent.parent / "data" /
                        "tokenizer.json")
        ids = np.array([BOS] + tok.encode(Path(a.text).read_text()), dtype=np.int64)
        cut = int(len(ids) * 0.8)
        if len(ids) - cut < max(8, T // 4):
            print(f"note: {len(ids)} tokens: the held-out windows overlap the training text", file=sys.stderr)
            train_ids, held_ids = ids, ids
        else:
            train_ids, held_ids = ids[:cut], ids[cut:]
        source = f"text {Path(a.text).name}"
    else:
        train_ids, held_ids = corpus_tokens(a.corpus, "train"), corpus_tokens(a.corpus, "valid")
        source = f"corpus {a.corpus}"
    tw, hw = windows_of(train_ids, a.windows, T, rng), windows_of(held_ids, nh, T, rng)
    if max(max(w) for w in tw + hw) >= backend.info["vocab"]:
        raise SystemExit("token ids beyond the model's vocabulary: wrong --tokenizer?")
    ro = readout(backend)
    t0 = time.perf_counter()
    X, Z, _ = collect(backend, tw)
    Xh, Zh, lens_kl = collect(backend, hw)
    print(f"traced {X.shape[1]} training and {Xh.shape[1]} held-out positions ({len(tw)} + {len(hw)} windows of {T})"
          f" in {time.perf_counter() - t0:.1f}s", file=sys.stderr)
    kind = "diag" if a.diag else "lowrank" if a.rank > 0 else "full"

    def log(step, losses):
        print(f"step {step:5d}  train KL per layer " + " ".join(f"{v:.4f}" for v in losses), file=sys.stderr)

    lens = train(ro, X, Z, a.steps, a.lr, a.batch, a.seed, kind, a.rank, log)
    kl_logit = (lens_kl / Xh.shape[1]).tolist()
    kl_tuned = evaluate(lens, Xh, Zh).tolist()
    lens.meta.update(model=Path(a.model).name, tokens=int(X.shape[1]), heldout_tokens=int(Xh.shape[1]),
                     window=T, source=source, kl_logit=kl_logit, kl_tuned=kl_tuned,
                     trained=time.strftime("%Y-%m-%d %H:%M"))
    print("\nheld-out KL(final || lens), nats per token\nlayer  logit lens  tuned lens")
    for l, (x, y) in enumerate(zip(kl_logit, kl_tuned)):
        print(f"{l:5d}  {x:10.4f}  {y:10.4f}")
    out = Path(a.out) if a.out else lens_path(a.model)
    lens.save(out)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
