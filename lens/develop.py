"""Neuron development across training checkpoints (docs/neuron_development.md; Cammarata 2026, "Neural Networks Are
Already Clean", https://already-clean.goodfire.com/): follow one FFN unit through a training run and see what it comes
to respond to, step by step.

The essay's "recursive generalization": a neuron that looks polysemantic at the end of training mostly grew outward
from one narrow meaning into related territory ("iy" -> "diy" -> "do it yourself"). Seen by following the neuron
across checkpoints: its top contexts at each step, grouped into facets, with each facet's share of the top-k per step
(the essay's grey bands).

A series of checkpoints of one training run:
    hybrid      RUN/step_NNNNN directories (examples/hybrid_int_train.tern) with RUN/cfg.npy; the unit is a triadic
                code unit x_i (i < F) or y_i (index F + i), signed: the code times its half's scale (chat/weak.py
                scaled: p_i / |p_half|, since every token's codes reach +-CQ in each half, c8 alone ties at the top)
    int         integer-transformer .npz files (several exports): given as a list, or the .npz files next to one
                (those of the same shape); the unit is an MLP hidden unit SiLU(gate) * up, signed, g / 2^16
A unit keeps its index across the checkpoints: the hybrid trainer never permutes, resamples or reinitializes code
units (docs/integer_hybrid.md: the update is a per-weight rule on fixed tensors), so unit i at step s is unit i at
step s'. That breaks only for checkpoints of different runs (e.g. a merge of runs whose units were not aligned).

Per checkpoint (or every K-th, the last always kept), over a fixed set of token windows:
    top      both poles' top-k contexts (the k largest and the k smallest activations, (window, position))
    max/min  the largest and smallest activation; rate: the share of tokens with |a| >= 10% of the step's max |a|
    drift    against the previous checkpoint kept: the overlap of the top-k (window, position) sets (|A & B| / k, per
             pole) and the Pearson correlation of the activations over all tokens (1 for identical checkpoints)
    facets   the union of every step's top contexts clustered by the tokens around the max (the token there, the two
             before, the one after: cosine >= FACET_SIM to a facet's centroid joins it), at most MAX_FACETS (the rest
             in "other"), ordered by when they first appear; per step each facet's share of the top-k (sums to 1)

find: rank a layer's units by how much they broaden over training: the entropy (bits) of their facet shares at the last
checkpoint minus at the first (facets clustered per unit over those two steps' top contexts, each pole; a unit's score
is its larger pole's).

The activations of every checkpoint at a layer are computed once per window set and cached in RUN/develop/<key>/
(<step>.L<l>.npz: the units' integers, (tokens, units); find's rankings as find.L<l>.*.json); RUN/develop/latest names the last window set built (the
server uses it).

    uv run python -m chat.develop --run runs/hyb --layer 3 --unit x17 --text story.txt [--every 2]
    uv run python -m chat.develop find --run runs/hyb --layer 3 --text story.txt
    uv run python -m chat.develop --run a.npz b.npz c.npz --layer 1 --unit 40 --corpus tinystories
"""

import argparse
import hashlib
import json
import math
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

from tern import intref as R

from . import weak as W

TOP_K = 20
CTX_BEFORE, CTX_AFTER = 12, 3
RATE_FRAC = 0.1
FACET_SIM = 0.5
MAX_FACETS = 8
WINDOWS, WINDOW_LEN = 32, 64
FACET_W = {0: 1.0, -1: 0.5, -2: 0.25, 1: 0.25}     # offset from the max -> weight of that token
ROWS = 4096
CACHE_VERSION = b"act-1"           # what a cached activation is (chat/weak.py's "L.act" site): part of the cache key


# ------------------------------------------------------------------ checkpoints

def _step_of(name, i):
    m = re.findall(r"\d+", name)
    return int(m[-1]) if m else i


def _natural(p):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", Path(p).name)]


def _int_sig(path):
    """The shapes of an integer model's tensors (siblings of the same shape form a series)."""
    with np.load(path) as z:
        return tuple(sorted((k, z[k].shape) for k in z.files))


class Series:
    """The checkpoints of one run: kind (int | hybrid), paths, names, steps, root (the cache's parent)."""

    def __init__(self, kind, paths, root):
        self.kind, self.paths, self.root = kind, [Path(p) for p in paths], Path(root)
        self.names = [Path(p).name if kind == "hybrid" else Path(p).stem for p in self.paths]
        self.steps = [_step_of(n, i) for i, n in enumerate(self.names)]
        self._ref = (None, None)
        r = self.ref(len(self.paths) - 1)
        self.n_layers, self.units, self.max_len, self.vocab = r.n_layers, W.n_units(r), r.max_len, r.vocab
        self.scale = W.unit_scale(r)
        self.F = int(r.cfg.F) if kind == "hybrid" else None

    @classmethod
    def of(cls, path):
        """A series from a run directory, a hybrid checkpoint (its run's steps), an .npz (it and its siblings of the
        same shape) or a list of .npz files."""
        from chat.engine import is_hybrid
        if isinstance(path, (list, tuple)):
            paths = [Path(p) for p in path]
            if len(paths) == 1:
                return cls.of(paths[0])
            if all(is_hybrid(p) for p in paths):
                return cls("hybrid", paths, paths[0].parent)
            return cls("int", paths, paths[0].parent)
        p = Path(path)
        if is_hybrid(p):
            p = p.parent
        if p.is_dir():
            steps = sorted((d for d in p.glob("step_*") if is_hybrid(d)), key=_natural)
            if steps:
                return cls("hybrid", steps, p)
            npz = sorted(p.glob("*.npz"), key=_natural)
            if not npz:
                raise ValueError(f"{p}: no checkpoints (RUN/step_NNNNN directories or .npz files)")
            sig = _int_sig(npz[-1])
            return cls("int", [f for f in npz if _int_sig(f) == sig], p)
        if p.suffix == ".npz":
            sig = _int_sig(p)
            sib = [f for f in sorted(p.parent.glob("*.npz"), key=_natural) if f == p or _int_sig(f) == sig]
            return cls("int", sib, p.parent)
        raise ValueError(f"{p}: not a checkpoint")

    def __len__(self):
        return len(self.paths)

    def ref(self, i):
        """The hookable forward of checkpoint i (the last one loaded is kept)."""
        if self._ref[0] == i:
            return self._ref[1]
        if self.kind == "int":
            r = W.ref_of_int(R.IntModel(dict(np.load(self.paths[i]))))
        else:
            from tern import intref_hybrid_decode as HD
            r = W.HybridRefH(*HD.load_params(str(self.paths[i])))
        self._ref = (i, r)
        return r

    def unit_name(self, u):
        if self.kind == "hybrid":
            return f"x{u}" if u < self.F else f"y{u - self.F}"
        return str(u)

    def parse_unit(self, u):
        s = str(u).strip()
        if self.kind == "hybrid" and s[:1] in "xy" and s[1:].isdigit():
            v = int(s[1:]) + (self.F if s[0] == "y" else 0)
            if int(s[1:]) >= self.F:
                raise ValueError(f"unit {s}: the codes have {self.F} units per side")
        elif s.lstrip("-").isdigit():
            v = int(s)
        else:
            raise ValueError(f"unit {u!r}: an index" + (" or x<i> / y<i>" if self.kind == "hybrid" else ""))
        if not 0 <= v < self.units:
            raise ValueError(f"unit {v}: the layer has {self.units}")
        return v

    def check_layer(self, layer):
        layer = int(layer)
        if not 0 <= layer < self.n_layers:
            raise ValueError(f"layer {layer}: the model has {self.n_layers}")
        return layer

    def subsample(self, every=1):
        every = max(1, int(every or 1))
        idx = list(range(0, len(self), every))
        if idx[-1] != len(self) - 1:
            idx.append(len(self) - 1)
        return idx

    def info(self):
        return {"kind": self.kind, "checkpoints": [{"name": n, "step": s} for n, s in zip(self.names, self.steps)],
                "n_layers": self.n_layers, "units": self.units, "F": self.F, "root": str(self.root),
                "unit_kind": "triadic code unit x_i / y_i (code x its scale: p_i / |p|)" if self.kind == "hybrid"
                else "MLP hidden unit SiLU(gate) * up (/ 2^16)"}


# ------------------------------------------------------------------ windows and the cache

class Windows:
    """A fixed set of token windows; key: a hash of their ids (the cache's directory name)."""

    def __init__(self, windows):
        self.windows = [[int(t) for t in w] for w in windows if len(w) >= 1]
        if not self.windows:
            raise ValueError("no windows")
        self.lengths = np.array([len(w) for w in self.windows])
        self.starts = np.concatenate([[0], np.cumsum(self.lengths)])
        self.flat = np.concatenate([np.asarray(w, np.int64) for w in self.windows])
        h = hashlib.sha1(CACHE_VERSION + self.lengths.astype(np.int64).tobytes() + self.flat.tobytes()).hexdigest()
        self.key = h[:12]

    @property
    def n_tokens(self):
        return int(self.starts[-1])

    def locate(self, r):
        """(window, position) of a flat token index."""
        w = int(np.searchsorted(self.starts, r, side="right") - 1)
        return w, int(r - self.starts[w])

    def save(self, d):
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "windows.npz", flat=self.flat, lengths=self.lengths)

    @classmethod
    def load(cls, d):
        z = np.load(Path(d) / "windows.npz")
        st = np.concatenate([[0], np.cumsum(z["lengths"])])
        return cls([z["flat"][st[i]:st[i + 1]].tolist() for i in range(len(z["lengths"]))])


def cache_dir(series, wset):
    return series.root / "develop" / wset.key


def register(series, wset):
    """Save the window set and mark it the latest (the server's default)."""
    d = cache_dir(series, wset)
    if not (d / "windows.npz").exists():
        wset.save(d)
    (series.root / "develop" / "latest").write_text(wset.key)
    return d


def latest(series):
    f = series.root / "develop" / "latest"
    if not f.exists():
        return None
    d = series.root / "develop" / f.read_text().strip()
    return Windows.load(d) if (d / "windows.npz").exists() else None


def _small(a):
    a = np.asarray(a, np.int64)
    m = int(np.abs(a).max()) if a.size else 0
    for t in (np.int8, np.int16, np.int32):
        if m <= np.iinfo(t).max:
            return a.astype(t)
    return a


def compute(ref, wset, layer):
    """(tokens, units) int64: the layer's hidden units over every token of the windows (windows of one length are
    batched)."""
    out = np.zeros((wset.n_tokens, W.n_units(ref)), np.int64)
    by_len = {}
    for i, w in enumerate(wset.windows):
        by_len.setdefault(len(w), []).append(i)
    key = f"{layer}.act"
    for T, idx in by_len.items():
        step = max(1, ROWS // T)
        for s in range(0, len(idx), step):
            part = idx[s:s + step]
            _, rec = ref.forward(np.array([wset.windows[i] for i in part]), record={key}, stop=layer)
            for j, i in enumerate(part):
                out[wset.starts[i]:wset.starts[i + 1]] = rec[key][j]
    return out


def acts(series, i, layer, wset, cache=True):
    """Checkpoint i's activations at layer (tokens, units) as integers, from the cache or computed (and cached)."""
    f = cache_dir(series, wset) / f"{series.names[i]}.L{layer}.npz"
    if cache and f.exists():
        return np.load(f)["a"].astype(np.int64)
    a = compute(series.ref(i), wset, layer)
    if cache:
        register(series, wset)
        tmp = f.with_name(f.stem + ".tmp.npz")
        np.savez_compressed(tmp, a=_small(a))
        tmp.replace(f)
    return a


def build(series, wset, layers=None, every=1, log=None):
    """Fill the cache: every (kept) checkpoint at the layers (default all)."""
    layers = range(series.n_layers) if layers is None else layers
    register(series, wset)
    for i in series.subsample(every):
        for l in layers:
            t0 = time.perf_counter()
            acts(series, i, l, wset)
            if log:
                log(f"{series.names[i]} L{l}: {time.perf_counter() - t0:.2f} s")


# ------------------------------------------------------------------ one unit

def topk(a, k, sign=1):
    """Flat token indices of the k largest sign * a (stable: earlier first on ties)."""
    k = min(k, len(a))
    return np.argsort(-sign * np.asarray(a, np.float64), kind="stable")[:k]


def context(wset, r, a=None, scale=1.0):
    w, p = wset.locate(int(r))
    win = wset.windows[w]
    s, e = max(0, p - CTX_BEFORE), min(len(win), p + CTX_AFTER + 1)
    out = {"w": w, "p": p, "ids": win[s:e], "max_pos": p - s}
    if a is not None:
        st = int(wset.starts[w])
        out["acts"] = [round(float(a[st + i]) / scale, 5) for i in range(s, e)]
        out["act"] = round(float(a[r]) / scale, 5)
    return out


def facet_vec(wset, r):
    w, p = wset.locate(int(r))
    win = wset.windows[w]
    v = {}
    for off, wt in FACET_W.items():
        if 0 <= p + off < len(win):
            t = win[p + off]
            v[(off == 0, t)] = v.get((off == 0, t), 0.0) + wt       # the max's token apart from its neighbours
    return v


def _cos(a, b):
    num = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return num / (na * nb) if na and nb else 0.0


def cluster(wset, groups):
    """groups: per step a list of flat token indices (its top-k) -> (facets, shares per step, the facet of each
    context per step). Greedy, in step order: a context joins the facet whose centroid it is closest to (cosine >=
    FACET_SIM), else starts one; facets beyond MAX_FACETS (the smallest by count) merge into "other" (id -1)."""
    cents, members = [], []
    assign = []
    vecs = {}
    for g in groups:
        row = []
        for r in g:
            r = int(r)
            if r not in vecs:
                vecs[r] = facet_vec(wset, r)
            v = vecs[r]
            best, bs = -1, FACET_SIM
            for j, c in enumerate(cents):
                s = _cos(v, c)
                if s >= bs:
                    best, bs = j, s
            if best < 0:
                cents.append(dict(v))
                members.append([r])
                best = len(cents) - 1
            else:
                members[best].append(r)
                c = cents[best]
                for k_, x in v.items():
                    c[k_] = c.get(k_, 0.0) + x
            row.append(best)
        assign.append(row)
    n = len(cents)
    count = [len(m) for m in members]
    keep = sorted(range(n), key=lambda j: -count[j])[:MAX_FACETS]
    if n > MAX_FACETS:
        keep = keep[:MAX_FACETS - 1]
    keep = sorted(keep)                                       # = the order of first appearance
    remap = {j: i for i, j in enumerate(keep)}
    other = n > len(keep)
    nf = len(keep) + (1 if other else 0)
    first = {}
    for s, row in enumerate(assign):
        for f in row:
            first.setdefault(remap.get(f, nf - 1), s)
    facets = []
    for i in range(nf):
        ms = [r for j in range(n) if remap.get(j, nf - 1) == i for r in members[j]]
        tok, prev = {}, {}
        for r in ms:
            w, p = wset.locate(r)
            tok[wset.windows[w][p]] = tok.get(wset.windows[w][p], 0) + 1
            if p > 0:
                prev[wset.windows[w][p - 1]] = prev.get(wset.windows[w][p - 1], 0) + 1
        top = lambda d: sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:5]  # noqa: E731
        facets.append({"id": -1 if other and i == nf - 1 else i, "size": len(ms), "first": first.get(i),
                       "tokens": [[int(t), c] for t, c in top(tok)], "prev": [[int(t), c] for t, c in top(prev)]})
    shares, labels = [], []
    for row in assign:
        cnt = np.zeros(nf)
        lab = [remap.get(f, nf - 1) for f in row]
        for f in lab:
            cnt[f] += 1
        shares.append((cnt / max(len(row), 1)).tolist())
        labels.append([facets[f]["id"] for f in lab])
    return facets, shares, labels


def entropy(shares):
    s = np.asarray(shares, np.float64)
    s = s[s > 0]
    return float(-(s * np.log2(s)).sum()) if s.size else 0.0


def _rate(a):
    m = np.abs(a).max() if a.size else 0
    return float((np.abs(a) >= RATE_FRAC * m).mean()) if m > 0 else 0.0


def _corr(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if np.array_equal(a, b):
        return 1.0
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return 0.0
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


def develop(series, layer, unit, wset, every=1, k=TOP_K, n_examples=None):
    """One unit across the checkpoints: per step the poles' top-k contexts, max / min / rate, drift against the step
    before, and the facets with their shares per step (docs/neuron_development.md)."""
    t0 = time.perf_counter()
    layer, u = series.check_layer(layer), series.parse_unit(unit)
    idx = series.subsample(every)
    k = min(int(k), wset.n_tokens)
    sc = series.scale
    cols = []
    for i in idx:
        cols.append(acts(series, i, layer, wset)[:, u])
    out = {"kind": series.kind, "layer": layer, "unit": u, "unit_name": series.unit_name(u), "k": k,
           "scale": sc, "windows": len(wset.windows), "tokens": wset.n_tokens, "window_key": wset.key,
           "steps": [{"name": series.names[i], "step": series.steps[i], "index": i} for i in idx],
           "max": [], "min": [], "rate": [], "rate_pos": [], "rate_neg": [], "mean": [],
           "drift": [], "top": {"pos": [], "neg": []}, "facets": {}}
    tops = {"pos": [], "neg": []}
    for s, a in enumerate(cols):
        af = a.astype(np.float64)
        out["max"].append(float(af.max()) / sc)
        out["min"].append(float(af.min()) / sc)
        out["mean"].append(float(af.mean()) / sc)
        out["rate"].append(_rate(af))
        m = np.abs(af).max()
        out["rate_pos"].append(float((af >= RATE_FRAC * m).mean()) if m > 0 else 0.0)
        out["rate_neg"].append(float((-af >= RATE_FRAC * m).mean()) if m > 0 else 0.0)
        for pole, sign in (("pos", 1), ("neg", -1)):
            t = topk(af, k, sign)
            tops[pole].append(t)
            ne = len(t) if n_examples is None else n_examples
            out["top"][pole].append([context(wset, r, a, sc) for r in t[:ne]])
        if s == 0:
            out["drift"].append(None)
        else:
            out["drift"].append({"overlap_pos": len(set(tops["pos"][s].tolist()) & set(tops["pos"][s - 1].tolist())) / max(k, 1),
                                 "overlap_neg": len(set(tops["neg"][s].tolist()) & set(tops["neg"][s - 1].tolist())) / max(k, 1),
                                 "corr": _corr(cols[s], cols[s - 1])})
    for pole in ("pos", "neg"):
        facets, shares, labels = cluster(wset, tops[pole])
        out["facets"][pole] = {"facets": facets, "shares": shares, "entropy": [entropy(s) for s in shares]}
        for s, lab in enumerate(labels):
            for ex, f in zip(out["top"][pole][s], lab):
                ex["facet"] = f
    out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


# ------------------------------------------------------------------ find: units that broaden

def broadening(wset, first, last, k):
    """first, last: (tokens,) activations of one unit at two steps -> per pole (H_first, H_last, facets first, last)."""
    out = {}
    for pole, sign in (("pos", 1), ("neg", -1)):
        g = [topk(first, k, sign), topk(last, k, sign)]
        _, shares, _ = cluster(wset, g)
        out[pole] = (entropy(shares[0]), entropy(shares[1]), int(np.count_nonzero(shares[0])),
                     int(np.count_nonzero(shares[1])))
    return out


def find(series, layer, wset, every=1, k=TOP_K, top=20, first=None, last=None):
    """A layer's units ranked by broadening: the entropy (bits) of the facet shares of their top-k at the last
    checkpoint kept minus at the first (each pole; a unit's score is its larger one's)."""
    t0 = time.perf_counter()
    layer = series.check_layer(layer)
    idx = series.subsample(every)
    i0 = idx[0] if first is None else int(first)
    i1 = idx[-1] if last is None else int(last)
    if i0 == i1:
        raise ValueError("find needs two checkpoints (the first and the last)")
    k = min(int(k), wset.n_tokens)
    A0 = acts(series, i0, layer, wset).astype(np.float64)
    A1 = acts(series, i1, layer, wset).astype(np.float64)
    d = cache_dir(series, wset)
    memo = d / f"find.L{layer}.{series.names[i0]}-{series.names[i1]}.k{k}.json"
    src = [d / f"{series.names[i]}.L{layer}.npz" for i in (i0, i1)]
    if memo.exists() and all(f.exists() and memo.stat().st_mtime >= f.stat().st_mtime for f in src):
        out = json.loads(memo.read_text())
        return {**out, "units": out["units"][:top], "ms": round((time.perf_counter() - t0) * 1000, 1)}
    rows = []
    for u in range(A0.shape[1]):
        b = broadening(wset, A0[:, u], A1[:, u], k)
        pole = max(b, key=lambda p: (b[p][1] - b[p][0], p == "pos"))
        h0, h1, f0, f1 = b[pole]
        rows.append({"unit": u, "unit_name": series.unit_name(u), "pole": pole, "score": round(h1 - h0, 5),
                     "entropy_first": round(h0, 5), "entropy_last": round(h1, 5), "facets_first": f0,
                     "facets_last": f1, "max_first": float(A0[:, u].max()) / series.scale,
                     "max_last": float(A1[:, u].max()) / series.scale,
                     "corr": round(_corr(A0[:, u], A1[:, u]), 5)})
    rows.sort(key=lambda r: (-r["score"], r["unit"]))
    out = {"kind": series.kind, "layer": layer, "k": k, "first": {"name": series.names[i0], "step": series.steps[i0]},
           "last": {"name": series.names[i1], "step": series.steps[i1]}, "units": rows, "n_units": len(rows),
           "window_key": wset.key}
    if all(f.exists() for f in src):                          # computed from the cache: remember the ranking
        memo.write_text(json.dumps(out))
    return {**out, "units": rows[:top], "ms": round((time.perf_counter() - t0) * 1000, 1)}


# ------------------------------------------------------------------ the server's requests

HINT = ("Point the chat at a checkpoint of a run with several: an integer hybrid checkpoint RUN/step_NNNNN (the "
        "run's other step_* directories are its series: examples/hybrid_int_train.tern saves one every 10% of "
        "training) or an integer model .npz next to other exports of the same shape, e.g. "
        "`uv run python -m chat --model runs/hyb/step_02000`. Then build the activations once: "
        "`uv run python -m chat.develop build --run RUN --text FILE`.")


def _series(chat, name):
    backend = chat.get(name or None)
    s = getattr(backend, "_develop_series", None)
    if s is None:
        from . import inspector as I
        if I.kind_of(backend) not in ("int", "hybrid"):
            raise ValueError("neuron development needs the integer transformer or the integer hybrid")
        s = Series.of(backend.info["path"])
        backend._develop_series = s
    return s


def _wset(chat, s, q):
    if q.get("ids"):
        return Windows([[int(v) for v in q["ids"].split(",") if v.strip()][-s.max_len:]])
    if q.get("text"):
        from ternary.tokens import BOS
        return Windows([([BOS] + chat.tok.encode(q["text"]))[-s.max_len:]])
    return latest(s)


def _pieces(chat, out, ids):
    ids = sorted({int(i) for i in ids})
    out["pieces"] = dict(zip(map(str, ids), chat.tok.pieces(ids)))
    return out


LOCK = threading.Lock()


def api(chat, path, q):
    """GET /api/develop[?model&layer&unit&every&k&ids|text] and /api/develop/find?model&layer -> a JSON dict (one
    request at a time: a series keeps one checkpoint loaded)."""
    with LOCK:
        return _api(chat, path, q)


def _api(chat, path, q):
    s = _series(chat, q.get("model"))
    base = {"available": len(s) > 1, **s.info()}
    if len(s) < 2:
        return {**base, "hint": HINT}
    w = _wset(chat, s, q)
    if w is None:
        return {**base, "need_windows": True,
                "hint": "No window set built for this run yet: build one (`uv run python -m chat.develop build --run "
                        f"{s.root} --text FILE` or `--corpus NAME`), or use the inspected context."}
    base["windows"], base["tokens"], base["window_key"] = len(w.windows), w.n_tokens, w.key
    every = int(q.get("every") or 1)
    if path == "/api/develop/find":
        if q.get("layer") in (None, ""):
            return base
        out = find(s, int(q["layer"]), w, every, int(q.get("k") or TOP_K), int(q.get("top") or 20))
        return {**base, **out}
    if q.get("layer") in (None, "") or q.get("unit") in (None, ""):
        return base
    out = develop(s, int(q["layer"]), q["unit"], w, every, int(q.get("k") or TOP_K),
                  int(q.get("examples") or 5))
    ids = [t for pole in out["top"].values() for st in pole for ex in st for t in ex["ids"]]
    ids += [t for pole in out["facets"].values() for f in pole["facets"] for t, _ in f["tokens"] + f["prev"]]
    return _pieces(chat, {**base, **out}, ids)


# ------------------------------------------------------------------ the CLI

def _windows(a, series):
    from .dictionaries import corpus_windows, text_windows
    from chat.engine import run_tokenizer
    from ternary.paths import ROOT
    from ternary.tokens import BOS, Tokenizer
    T = min(a.len or WINDOW_LEN, series.max_len)
    tokp = a.tokenizer or run_tokenizer(series.paths[-1]) or ROOT / "data" / "tokenizer.json"
    if a.text:
        tok = Tokenizer(tokp)
        windows = text_windows([BOS] + tok.encode(Path(a.text).read_text()), a.windows, T)
    else:
        windows, tokp = corpus_windows(a.corpus, a.windows, T, a.seed)
        tok = Tokenizer(tokp) if Path(tokp).exists() else None
    if not windows:
        raise SystemExit("no windows: the text is too short")
    if max(max(w) for w in windows) >= series.vocab:
        raise SystemExit(f"token ids past the model's vocabulary ({series.vocab}): the wrong --tokenizer?")
    return Windows(windows), tok


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv.pop(0) if argv and argv[0] in ("find", "build", "show") else "show"
    ap = argparse.ArgumentParser(prog=f"python -m chat.develop {cmd}", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", required=True, help="a run directory, a checkpoint in it, or .npz files")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="a text file: its tokens, cut into windows")
    src.add_argument("--corpus", help="a prepared corpus (tinystories, data/<name>): random windows of valid.bin")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--windows", type=int, default=WINDOWS)
    ap.add_argument("--len", type=int, default=None, help=f"window length (default {WINDOW_LEN})")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--unit", default=None, help="an index (hybrid: also x<i> / y<i>)")
    ap.add_argument("--every", type=int, default=1, help="every K-th checkpoint (the last always)")
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--top", type=int, default=20, help="find: units to list")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    s = Series.of(a.run if len(a.run) > 1 else a.run[0])
    w, tok = _windows(a, s)
    pc = (lambda ids: tok.pieces(ids)) if tok else (lambda ids: [f"#{i}" for i in ids])
    print(f"{len(s)} checkpoints ({s.kind}: {s.names[0]} .. {s.names[-1]}), {len(w.windows)} windows, "
          f"{w.n_tokens} tokens -> {cache_dir(s, w)}", file=sys.stderr)
    if cmd == "build":
        build(s, w, None if a.layer is None else [a.layer], a.every, log=lambda m: print(m, file=sys.stderr))
        return 0
    if a.layer is None:
        raise SystemExit("--layer is needed")
    if cmd == "find":
        out = find(s, a.layer, w, a.every, a.k, a.top)
        if a.json:
            print(json.dumps(out))
            return 0
        print(f"layer {a.layer}: units that broaden from {out['first']['name']} to {out['last']['name']} "
              f"(facet-share entropy, bits)")
        for r in out["units"]:
            print(f"  {r['unit_name']:>6} {r['pole']}  {r['entropy_first']:.2f} -> {r['entropy_last']:.2f}  "
                  f"(+{r['score']:.2f})  facets {r['facets_first']} -> {r['facets_last']}  corr {r['corr']:+.2f}")
        return 0
    if a.unit is None:
        raise SystemExit("--unit is needed")
    out = develop(s, a.layer, a.unit, w, a.every, a.k)
    if a.json:
        print(json.dumps(out))
        return 0
    show = lambda ids: "".join(pc(ids)).replace("\n", "\\n")  # noqa: E731
    fl = out["facets"]["pos"]["facets"]
    print(f"layer {a.layer} unit {out['unit_name']}: facets of the + pole")
    for f in fl:
        print(f"  [{f['id']}] {' '.join(repr(p) for p in pc([t for t, _ in f['tokens'][:3]]))}  "
              f"(after {' '.join(repr(p) for p in pc([t for t, _ in f['prev'][:3]]))}; first at step {f['first']})")
    for s_, st in enumerate(out["steps"]):
        d = out["drift"][s_]
        dr = "" if d is None else f"  overlap {d['overlap_pos']:.2f}  corr {d['corr']:+.3f}"
        sh = " ".join(f"{v:.2f}" for v in out["facets"]["pos"]["shares"][s_])
        print(f"{st['name']}: max {out['max'][s_]:+.3f} min {out['min'][s_]:+.3f} rate {out['rate'][s_]:.3f}{dr}  "
              f"facets [{sh}]")
        for ex in out["top"]["pos"][s_][:3]:
            ids, m = ex["ids"], ex["max_pos"]
            print(f"    {ex['act']:+.3f}  {show(ids[:m])}[[{show(ids[m:m + 1])}]]{show(ids[m + 1:])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
