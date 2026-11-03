"""Explanations that can lose (docs/explanations.md): test an explanation of one unit of a model the way Cammarata 2026,
"Neural Networks Are Already Clean" (https://already-clean.goodfire.com/) does, with agent loops or by hand.

    uv run python -m lens.explain scan  --model m.npz --text story.txt            # the per-model scan file
    uv run python -m lens.explain audit --model m.npz --unit mlp.1.17 --pole + --text story.txt [--tests t.json]

A unit is one string:
    mlp.L.U          the integer transformer's MLP hidden unit U of layer L: SiLU(gate) * up (before the sub-layer
                     norm and the down projection), in real units
    codes.L.xI       the integer hybrid's FFN code unit I of layer L (codes.L.yI: the second family), code / CQ
    dict:SITE:F      feature F of the model's sparse dictionary SITE (lens/dictionaries.py), e.g. dict:resid.0:12
with an optional pole suffix (mlp.1.17+, codes.0.x3-) or a separate pole: + (the unit's large positive values) or -
(its large negative values: every activation is multiplied by -1 first).

Everything is measured in the integer reference forward (lens/patching.py's hookable copy of tern/intref.py and
tern/intref_hybrid.py, bit for bit the served model's), on batches of texts. A text gets BOS in front and position 0
(BOS) never counts. A text's score on a pole is its largest pole-signed activation; its share is that over the unit's
reference maximum, the top of a corpus scan:
  - the scan cached in this process (from an earlier scan of the server's windows or of the scan file),
  - else the per-model scan file (<model dir>/<model>.explain_scan.npz, `scan` below writes it),
  - else a quick scan of the windows the server was started with (--text FILE / --corpus NAME).
Every answer says which (`reference.source`).

The tests (the essay's protocol): positives and near misses written from the explanation alone, before scoring;
distant controls about the most unrelated concept; the blind maximum (a text written from the explanation only,
meant to drive the unit as hard as possible). "Strong" means at least STRONG (30%) of the reference maximum. The
verdict: wins when the positives beat the near misses (separation, the share of (positive, near miss) pairs the
positive wins, at least WIN_SEPARATION and the positives' strong rate at least WIN_POS_RATE and above the near
misses'), loses when they do not (separation at most LOSE_SEPARATION, the positives no stronger than the near
misses, or fewer than LOSE_POS_RATE of them strong), ties in between; untested without near misses.

Bundles: the direct-effect edges from earlier layers' FFN units into the unit's pre-activation (as lens/attribution.py
linearizes: attention patterns and norms frozen, the unit's gate frozen at its value: SiLU(gate) for an MLP unit, the
row scale CQ / max|p| for a code), at the unit's strongest corpus context, clustered by which upstream units act
together (cosine of their |edge| profiles over the positions of the top contexts) into 2-4 bundles. Scoring with
`ablate` zeroes units (FFN hidden units / codes, through patching.py's L.hidden hook) to test one bundle alone.
"""

import argparse
import json
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import patching
from ternary.tokens import BOS

STRONG = 0.30                 # "strong": at least this share of the reference maximum
WIN_SEPARATION = 0.80         # verdict thresholds (module docstring)
WIN_POS_RATE = 0.50
LOSE_SEPARATION = 0.60
LOSE_POS_RATE = 0.25
DISTANT_WARN = 0.10           # distant controls firing strongly more often than this: arbitrary packing?
SCAN_K = 32                   # contexts kept per unit and pole in a scan
ROWS = 1024                   # batch rows x tokens per forward
WINDOWS, WINDOW_LEN = 128, 64  # the server's default windows (--explain-windows, --explain-len)
MAX_TEXTS = 64
NOTES = "explanations.jsonl"
Q16 = 65536.0
SCAN_SUFFIX = ".explain_scan.npz"


# ------------------------------------------------------------------ units

@dataclass(frozen=True)
class Unit:
    kind: str                 # mlp | codes | dict
    layer: int
    index: int                # mlp: U; codes: the column of the codes (x: I, y: F + I, known once F is); dict: F
    family: str = ""          # codes: x or y
    site: str = ""            # dict: the dictionary's site

    @property
    def name(self):
        if self.kind == "mlp":
            return f"mlp.{self.layer}.{self.index}"
        if self.kind == "codes":
            return f"codes.{self.layer}.{self.family}{self.index}"
        return f"dict:{self.site}:{self.index}"


UNIT_RES = (re.compile(r"^mlp\.(\d+)\.(\d+)([+-])?$"), re.compile(r"^codes\.(\d+)\.([xy])(\d+)([+-])?$"),
            re.compile(r"^dict:([A-Za-z_]+\.\d+):(\d+)([+-])?$"))
POLES = {"+": 1, "pos": 1, "positive": 1, "1": 1, "+1": 1, "-": -1, "−": -1, "neg": -1, "negative": -1, "-1": -1}


def parse_pole(p, default=1):
    if p is None or p == "":
        return default
    s = str(p).strip().lower()
    if s not in POLES:
        raise ValueError(f"pole {p!r}: + or -")
    return POLES[s]


def pole_str(s):
    return "+" if s > 0 else "-"


def parse_unit(spec, pole=None):
    """(Unit, pole +1 / -1) of a unit spec ('mlp.1.17', 'mlp.1.17-', 'codes.0.x3', 'dict:resid.0:12'). An explicit
    pole argument wins over the spec's suffix; the default is +."""
    s = str(spec or "").strip().replace("−", "-")
    m = UNIT_RES[0].match(s)
    if m:
        u, suf = Unit("mlp", int(m.group(1)), int(m.group(2))), m.group(3)
    elif (m := UNIT_RES[1].match(s)):
        u, suf = Unit("codes", int(m.group(1)), int(m.group(3)), family=m.group(2)), m.group(4)
    elif (m := UNIT_RES[2].match(s)):
        site = m.group(1)
        u, suf = Unit("dict", int(site.split(".")[1]), int(m.group(2)), site=site), m.group(3)
    else:
        raise ValueError(f"unit {spec!r}: mlp.L.U (an MLP hidden unit), codes.L.xI / codes.L.yI (a hybrid code unit) "
                         "or dict:SITE:F (a dictionary feature), optionally followed by + or -")
    return u, parse_pole(pole, parse_pole(suf, 1))


def unit_spec(u, pole=None):
    return u.name + ("" if pole is None else pole_str(pole))


def hidden_units(ref):
    """(kind, width) of the FFN hidden units of a reference forward: mlp (F) or codes (2F)."""
    if ref.kind == "int":
        return "mlp", int(ref.M["layers.0.gate.codes"].shape[0]) if ref.n_layers else 0
    return "codes", 2 * int(ref.cfg.F)


def column(ref, u):
    """The unit's column in the layer's hidden units (a ValueError if the unit does not fit the model)."""
    kind, width = hidden_units(ref)
    if u.kind == "dict":
        raise ValueError("a dictionary feature has no hidden-unit column")
    if u.kind != kind:
        want = "mlp.L.U (an integer transformer)" if kind == "mlp" else "codes.L.xI / codes.L.yI (an integer hybrid)"
        raise ValueError(f"unit {u.name}: this model's FFN units are {want}")
    if not 0 <= u.layer < ref.n_layers:
        raise ValueError(f"unit {u.name}: layer {u.layer}, the model has {ref.n_layers}")
    if kind == "mlp":
        if not 0 <= u.index < width:
            raise ValueError(f"unit {u.name}: the MLP has {width} hidden units")
        return u.index
    F = width // 2
    if not 0 <= u.index < F:
        raise ValueError(f"unit {u.name}: each code family has {F} units")
    return u.index + (F if u.family == "y" else 0)


def unit_of_column(ref, layer, col):
    kind, width = hidden_units(ref)
    if kind == "mlp":
        return Unit("mlp", layer, int(col))
    F = width // 2
    return Unit("codes", layer, int(col % F), family="x" if col < F else "y")


# ------------------------------------------------------------------ activations in the reference forward

class Explainer:
    """The explanation tests over a chat.server.Chat (its models, tokenizer and dictionaries): windows for the quick
    scan (set by configure), the scans and their caches."""

    def __init__(self, chat, windows=None, source=None):
        self.chat, self.windows, self.source = chat, windows, source
        self.scans = {}               # model name -> Scan (FFN units, all layers)
        self.unit_scans = {}          # (model, unit name) -> Scan of one dictionary feature
        self.lock = threading.Lock()

    # ---- models
    def backend(self, model):
        return self.chat.get(model or None)

    def ref(self, model):
        return patching.reference(self.backend(model))

    def model_name(self, model):
        return model or self.chat.default

    def model_path(self, model):
        return self.backend(model).info.get("path")

    def check(self, model, u):
        ref = self.ref(model)
        if u.kind == "dict":
            d = self.chat.dictionary(self.model_name(model), u.site)
            if not 0 <= u.index < int(d.F):
                raise ValueError(f"unit {u.name}: the dictionary has {d.F} features")
            if not 0 <= int(d.layer) < ref.n_layers:
                raise ValueError(f"unit {u.name}: the dictionary is for layer {d.layer}")
            return None
        return column(ref, u)

    # ---- token windows
    def encode(self, model, text):
        ref = self.ref(model)
        ids = [BOS] + self.chat.tok.encode(str(text))
        if any(not 0 <= t < ref.vocab for t in ids):
            raise ValueError("a token id is out of the model's vocabulary (the wrong tokenizer?)")
        return ids[:ref.max_len]

    def acts(self, model, u, rows, ablate=(), extra=False):
        """The unit's activation (raw, real units) at every position of every row of token ids: a list of (T_i,)
        float64 arrays. ablate: units (FFN hidden units or codes) zeroed at every position. extra: also the MLP's
        gate and up pre-activations (lists of (T_i,) arrays) for an mlp unit."""
        ref = self.ref(model)
        col = self.check(model, u)
        edits_cols = {}
        for a in ablate or ():
            au = a if isinstance(a, Unit) else parse_unit(a)[0]
            if au.kind == "dict":
                raise ValueError(f"ablate {au.name}: only FFN units (mlp.L.U / codes.L.xI) can be ablated")
            edits_cols.setdefault(au.layer, set()).add(column(ref, au))
        d = None
        if u.kind == "dict":
            d = self.chat.dictionary(self.model_name(model), u.site)
            key = f"{int(d.layer)}.resid" if u.site.startswith("resid.") else f"{int(d.layer)}.mid"
        else:
            key = f"{u.layer}.hidden"
        keep = {key} | ({f"{u.layer}.mid"} if extra and u.kind == "mlp" else set())
        out, gates, ups = [None] * len(rows), [None] * len(rows), [None] * len(rows)
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        i = 0
        while i < len(order):
            j = i + 1                                  # sorted by length: a batch of j - i rows of the last's length
            while j < len(order) and (j - i + 1) * len(rows[order[j]]) <= ROWS:
                j += 1
            idx = order[i:j]
            T = len(rows[idx[-1]])
            toks = np.zeros((len(idx), T), np.int64)
            for b, k in enumerate(idx):
                toks[b, :len(rows[k])] = rows[k]                  # padded at the end: causal, the rest is unchanged
            edits = {f"{l}.hidden": [(b, slice(None), np.array(sorted(cs)), 0) for b in range(len(idx))]
                     for l, cs in edits_cols.items()}
            _, rec = ref.forward(toks, edits or None, want=[0], keep=keep)
            v = rec[key]
            if d is not None:
                x = np.asarray(v, np.float64) / 65536.0
                a = np.asarray(d.encode(x.reshape(-1, x.shape[-1])), np.float64)[:, u.index].reshape(len(idx), T)
            elif ref.kind == "int":
                a = v[:, :, col] / 65536.0
            else:
                a = v[:, :, col] / float(ref.cfg.CQ)
            if extra and u.kind == "mlp":
                g, up = mlp_pre(ref, u.layer, rec[f"{u.layer}.mid"], col)
            for b, k in enumerate(idx):
                out[k] = np.asarray(a[b, :len(rows[k])], np.float64)
                if extra and u.kind == "mlp":
                    gates[k], ups[k] = g[b, :len(rows[k])], up[b, :len(rows[k])]
            i = j
        return (out, gates, ups) if extra else out

    # ---- scans
    def scan_file(self, model):
        p = self.model_path(model)
        if not p:
            return None
        p = Path(p)
        return (p / ("explain_scan.npz")) if p.is_dir() else p.with_name(p.stem + SCAN_SUFFIX)

    def scan(self, model, u, build=True):
        """The scan the unit's reference comes from (None when there is none and build is False or impossible)."""
        name = self.model_name(model)
        with self.lock:
            if u.kind == "dict":
                key = (name, u.name)
                if key not in self.unit_scans and build and self.windows:
                    self.unit_scans[key] = self.build_unit_scan(model, u)
                return self.unit_scans.get(key)
            if name not in self.scans:
                f = self.scan_file(model)
                if f is not None and f.exists():
                    self.scans[name] = Scan.load(f, self.ref(model))
                elif build and self.windows:
                    self.scans[name] = self.build_scan(model)
            return self.scans.get(name)

    def model_windows(self, model):
        ref = self.ref(model)
        ws = [w[:ref.max_len] for w in self.windows or []]
        if any(t >= ref.vocab for w in ws for t in w):
            raise ValueError("the scan windows have token ids past the model's vocabulary (the wrong tokenizer?)")
        return ws

    def build_scan(self, model, k=SCAN_K):
        """One pass over the windows recording every layer's FFN hidden units: per unit and pole the top-k windows."""
        t0 = time.perf_counter()
        ref, ws = self.ref(model), self.model_windows(model)
        _, width = hidden_units(ref)
        scale = 65536.0 if ref.kind == "int" else float(ref.cfg.CQ)
        N, L = len(ws), ref.n_layers
        best = {(l, s): (np.full((N, width), -np.inf), np.zeros((N, width), np.int32)) for l in range(L) for s in (1, -1)}
        keep = {f"{l}.hidden" for l in range(L)}
        T = max(len(w) for w in ws)
        step = max(1, ROWS // T)
        for s0 in range(0, N, step):
            chunk = ws[s0:s0 + step]
            toks = np.zeros((len(chunk), T), np.int64)
            valid = np.zeros((len(chunk), T), bool)
            for b, w in enumerate(chunk):
                toks[b, :len(w)] = w
                valid[b, 1:len(w)] = True                          # position 0 (BOS) never counts
            _, rec = ref.forward(toks, want=[0], keep=keep)
            for l in range(L):
                h = rec[f"{l}.hidden"] / scale
                for s in (1, -1):
                    v = np.where(valid[:, :, None], s * h, -np.inf)
                    am = v.argmax(1)
                    best[(l, s)][0][s0:s0 + len(chunk)] = np.take_along_axis(v, am[:, None, :], 1)[:, 0]
                    best[(l, s)][1][s0:s0 + len(chunk)] = am
        return Scan.from_best(best, ws, self.source, k, ms=(time.perf_counter() - t0) * 1000)

    def build_unit_scan(self, model, u, k=SCAN_K):
        t0 = time.perf_counter()
        ws = self.model_windows(model)
        a = self.acts(model, u, ws)
        T = max(len(w) for w in ws)
        best = {}
        for s in (1, -1):
            v = np.full((len(ws), T), -np.inf)
            for i, x in enumerate(a):
                v[i, 1:len(x)] = s * x[1:]
            am = v.argmax(1)
            best[(u.layer, s)] = (v[np.arange(len(ws)), am][:, None], am.astype(np.int32)[:, None])
        sc = Scan.from_best(best, ws, self.source, k, ms=(time.perf_counter() - t0) * 1000)
        sc.single = u.index
        return sc

    def reference(self, model, u, pole, build=True):
        """{max, source, kind, windows, context: {window, pos}} of the unit's pole, or a dict with max None and a note
        when there is no reference."""
        sc = self.scan(model, u, build=build)
        if sc is None:
            return {"max": None, "source": None,
                    "note": "no reference: start the chat server with --text FILE or --corpus NAME (a quick scan of "
                            "its windows), or write the model's scan file with `python -m lens.explain scan`"}
        top = sc.top(u, pole, 1)
        if not top:
            return {"max": None, "source": sc.describe(), "note": "the scan has no contexts"}
        v, w, p = top[0]
        out = {"max": float(v), "source": sc.describe(), "kind": sc.kind, "windows": len(sc.windows),
               "context": {"window": int(w), "pos": int(p)}}
        if v <= 0:
            out["note"] = f"the unit never goes {'above' if pole > 0 else 'below'} 0 in the reference: no shares"
        return out

    # ---- the API's operations
    def pieces(self, ids):
        return self.chat.tok.pieces(ids)

    def score(self, model, unit, pole=None, texts=(), ablate=(), detail=True):
        u, s = parse_unit(unit, pole)
        texts = list(texts or [])
        if not texts:
            raise ValueError("no texts to score")
        if len(texts) > MAX_TEXTS:
            raise ValueError(f"at most {MAX_TEXTS} texts at once")
        t0 = time.perf_counter()
        rows = [self.encode(model, t) for t in texts]
        if any(len(r) < 2 for r in rows):
            raise ValueError("an empty text: every text needs at least one token")
        acts, gates, ups = self.acts(model, u, rows, ablate, extra=True)
        ref = self.reference(model, u, s)
        out = []
        for text, ids, a, g, up in zip(texts, rows, acts, gates, ups):
            sv = s * a[1:]
            p = int(np.argmax(sv)) + 1
            r = {"text": text, "max": float(s * a[p]), "raw": float(a[p]), "pos": p,
                 "token": self.pieces([ids[p]])[0], "share": share(s * a[p], ref["max"])}
            r["strong"] = r["share"] is not None and r["share"] >= STRONG
            if g is not None:
                r["gate"], r["up"] = float(g[p]), float(up[p])
                r["regime"] = regime(g[p], up[p], a[p])
            if detail:
                r["tokens"] = [[pc, round(float(x), 5)] for pc, x in zip(self.pieces(ids), a)]
            if len(ids) == self.ref(model).max_len:
                r["note"] = "cut to the model's context"
            out.append(r)
        return {"model": self.model_name(model), "unit": unit_spec(u, s), "pole": pole_str(s), "reference": ref,
                "ablate": [unit_spec(parse_unit(a)[0]) if not isinstance(a, Unit) else a.name for a in ablate or ()],
                "strong_at": STRONG, "results": out, "ms": round((time.perf_counter() - t0) * 1000, 1),
                "note": "max / share: the largest pole-signed activation (BOS excluded) and its share of the reference "
                        "max; tokens: [piece, raw activation] per position"}

    def contexts(self, model, u, s, sc, k, before=24, after=8):
        top = sc.top(u, s, k)
        ws = sc.windows
        uniq = sorted({w for _, w, _ in top})
        rows = [list(ws[w]) for w in uniq]
        acts = dict(zip(uniq, self.acts(model, u, rows))) if rows else {}
        mx = top[0][0] if top else None
        out = []
        for rank, (v, w, p) in enumerate(top):
            ids, a = list(ws[w]), acts[w]
            lo, hi = max(1, p - before), min(len(ids), p + after + 1)
            pcs = self.pieces(ids[lo:hi])
            out.append({"rank": rank, "act": float(v), "share": share(v, mx), "window": int(w), "pos": int(p),
                        "token": pcs[p - lo], "text": "".join(pcs[:p - lo + 1]), "after": "".join(pcs[p - lo + 1:]),
                        "tokens": [[pc, round(float(x), 5)] for pc, x in zip(pcs, a[lo:hi])]})
        return out

    def scan_api(self, model, unit, pole=None, k=8):
        u, s = parse_unit(unit, pole)
        self.check(model, u)
        k = max(1, min(int(k or 8), SCAN_K))
        sc = self.scan(model, u)
        if sc is None:
            raise ValueError(self.reference(model, u, s, build=False)["note"])
        ref = self.reference(model, u, s)
        return {"model": self.model_name(model), "unit": unit_spec(u, s), "pole": pole_str(s), "reference": ref,
                "contexts": self.contexts(model, u, s, sc, k),
                "note": "the corpus top-k contexts (one per window): text up to and including the max token, `after` "
                        "the next tokens; tokens: [piece, raw activation]. The top is the reference max."}

    def test(self, model, unit, pole=None, explanation="", positives=(), near_misses=(), distant=(), blind=None,
             ablate=()):
        groups = {"positives": list(positives or []), "near_misses": list(near_misses or []),
                  "distant": list(distant or [])}
        if isinstance(blind, str) and blind.strip():
            groups["blind"] = [blind]
        elif isinstance(blind, list) and blind:
            groups["blind"] = list(blind)
        texts = [t for g in groups.values() for t in g]
        if not texts:
            raise ValueError("nothing to test: give positives, near_misses, distant and / or blind")
        sc = self.score(model, unit, pole, texts, ablate)
        res, i, by = sc["results"], 0, {}
        for g, ts in groups.items():
            by[g] = res[i:i + len(ts)]
            i += len(ts)
        rep = report({g: [r["share"] for r in rs] for g, rs in by.items()}, sc["reference"]["max"])
        if "blind" in by:
            b = max(by["blind"], key=lambda r: r["max"])
            rep["blind"] = {"text": b["text"], "max": b["max"], "share": b["share"], "token": b["token"],
                            "ratio_to_corpus_max": b["share"], "strong": b["strong"]}
        return {"model": sc["model"], "unit": sc["unit"], "pole": sc["pole"], "explanation": explanation,
                "reference": sc["reference"], "ablate": sc["ablate"], **rep,
                "results": {g: rs for g, rs in by.items()}, "ms": sc["ms"]}

    def bundles(self, model, unit, pole=None, text=None, pos=None, top=16, contexts=6, k=None):
        u, s = parse_unit(unit, pole)
        if u.kind == "dict":
            raise ValueError("bundles are for FFN units (mlp.L.U / codes.L.xI); a dictionary feature has no single "
                             "pre-activation")
        col = self.check(model, u)
        if u.layer == 0:
            raise ValueError(f"unit {u.name} is in layer 0: no earlier FFN units feed it")
        backend = self.backend(model)
        ctxs, primary = [], None
        if text is not None and text != "":
            ids = self.encode(model, text) if isinstance(text, str) else [int(t) for t in text]
            a = self.acts(model, u, [ids])[0]
            p = int(np.argmax(s * a[1:])) + 1 if pos in (None, "") else int(pos)
            if not 0 < p < len(ids):
                raise ValueError(f"position {p} of {len(ids)} (position 0 is BOS)")
            primary = {"source": "text", "pos": p, "act": float(a[p])}
            ctxs.append(ids[:p + 1])
        sc = self.scan(model, u)
        if sc is not None:
            for v, w, p in sc.top(u, s, max(1, int(contexts))):
                if primary is None:
                    primary = {"source": f"corpus top context (window {w})", "pos": int(p), "act": float(s * v)}
                ctxs.append(list(sc.windows[w][:p + 1]))
        if not ctxs:
            raise ValueError("no context: give `text` (and `pos`), or start the server with --text / --corpus")
        ids0 = ctxs[0]
        primary.update(token=self.pieces([ids0[-1]])[0], text=self.chat.tok.decode(ids0[1:]))
        edges = [unit_edges(backend, c, u.layer, col, s) for c in ctxs]          # each (L_up, T, width)
        E0 = edges[0]
        tot = E0.sum(1)                                                           # (layer, unit) over positions
        flat = np.abs(tot).ravel()
        n = int(min(max(2, int(top)), np.count_nonzero(flat)))
        if n < 2:
            raise ValueError("fewer than two upstream units with an edge into this unit here")
        sel = np.argsort(-flat, kind="stable")[:n]
        width = E0.shape[2]
        lu = [(int(i // width), int(i % width)) for i in sel]
        prof = np.concatenate([np.abs(E[[l for l, _ in lu], :, [c for _, c in lu]]) for E in edges], axis=1)
        labels = cluster(prof, k)
        ref = self.ref(model)
        total_abs = float(np.abs(tot).sum())
        groups = []
        for g in sorted(set(labels)):
            mem = [(lu[i], float(tot[lu[i]])) for i in range(n) if labels[i] == g]
            mem.sort(key=lambda m: -abs(m[1]))
            units = []
            for (l, c), e in mem:
                row = E0[l, :, c]
                tp = np.argsort(-np.abs(row), kind="stable")[:3]
                units.append({"unit": unit_of_column(ref, l, c).name, "edge": e,
                              "share": e / total_abs if total_abs else None,
                              "positions": [[int(t), self.pieces([ids0[t]])[0], float(row[t])] for t in tp if row[t]]})
            groups.append({"units": units, "edge": float(sum(e for _, e in mem)),
                           "share": float(sum(abs(e) for _, e in mem)) / total_abs if total_abs else None})
        groups.sort(key=lambda g: -abs(g["edge"]))
        for i, g in enumerate(groups):
            g["bundle"] = i
            g["ablate"] = [x["unit"] for j, h in enumerate(groups) if j != i for x in h["units"]]
        return {"model": self.model_name(model), "unit": unit_spec(u, s), "pole": pole_str(s), "context": primary,
                "contexts": len(ctxs), "top_units": n, "coverage": min(1.0, float(flat[sel].sum() / total_abs)) if total_abs else None,
                "bundles": groups,
                "note": "edges: direct effects of earlier FFN units on the unit's pole-signed activation (attention and "
                        "norms frozen, the unit's gate frozen), summed over positions of the primary context; "
                        "bundles cluster the top units by their |edge| profiles over the positions of the top contexts. "
                        "To test one bundle: explain_score with ablate = that bundle's `ablate` (the other bundles)."}

    # ---- notes
    def notes_file(self, model):
        p = self.model_path(model)
        if not p:
            raise ValueError("this model has no path: notes are stored next to the model file")
        p = Path(p)
        return (p if p.is_dir() else p.parent) / NOTES

    def add_note(self, model, unit, pole=None, explanation="", results=None, author=None):
        u, s = parse_unit(unit, pole)
        if not isinstance(explanation, str) or not explanation.strip():
            raise ValueError("no explanation")
        if len(explanation) > 20000:
            raise ValueError("the explanation is too long")
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": self.model_name(model), "unit": u.name,
               "pole": pole_str(s), "explanation": explanation.strip(), "results": results}
        if author:
            rec["author"] = str(author)[:80]
        line = json.dumps(rec, ensure_ascii=False)
        if len(line) > 2_000_000:
            raise ValueError("the results are too large to store")
        f = self.notes_file(model)
        with self.lock, open(f, "a") as fh:
            fh.write(line + "\n")
        return {"stored": True, "file": str(f), "note": rec}

    def notes(self, model, unit=None, pole=None, limit=50):
        f = self.notes_file(model)
        u = parse_unit(unit)[0] if unit else None
        s = parse_pole(pole, None) if pole not in (None, "") else (parse_unit(unit)[1] if unit and
                                                                    str(unit).strip()[-1:] in "+-" else None)
        out = []
        if f.exists():
            for line in f.read_text().splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if u and r.get("unit") != u.name or s and r.get("pole") != pole_str(s):
                    continue
                out.append(r)
        limit = max(1, min(int(limit or 50), 500))
        return {"model": self.model_name(model), "file": str(f), "total": len(out), "notes": out[-limit:]}


def share(v, mx):
    return float(v) / float(mx) if mx is not None and mx > 0 else None


def regime(g, up, out):
    """Which signs make an MLP unit's output: SiLU(gate) * up. A positive output from gate < 0 and up < 0 (SiLU of a
    negative gate is small and negative) is a double-negative echo: it reads the negative direction of up."""
    r = f"gate{'+' if g >= 0 else '-'} up{'+' if up >= 0 else '-'}"
    if g < 0 and up < 0 and out > 0:
        r += " (double-negative echo)"
    return r


def mlp_pre(ref, layer, mid, col):
    """The gate and up pre-activations (real units, F_H) of one MLP unit from the residual mid (B, T, D) Q16."""
    from tern import intref as R
    M = ref.M
    B, T, D = mid.shape
    q8, a = R.inorm(np.asarray(mid, np.int64).reshape(B * T, D), M[f"layers.{layer}.mlp_norm"])
    g = M.linear(layer, "gate", q8, a)[:, col].reshape(B, T) / 2.0 ** R.F_H
    up = M.linear(layer, "up", q8, a)[:, col].reshape(B, T) / 2.0 ** R.F_H
    return g, up


def rate(shares):
    xs = [x for x in shares if x is not None]
    return sum(x >= STRONG for x in xs) / len(xs) if xs else None


def separation(pos, neg):
    """The share of (positive, near miss) pairs in which the positive's share is larger (ties count half)."""
    p, n = [x for x in pos if x is not None], [x for x in neg if x is not None]
    if not p or not n:
        return None
    return sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in p for b in n) / (len(p) * len(n))


def verdict(pos_rate, near_rate, sep):
    """wins / ties / loses (module docstring), or untested without positives and near misses."""
    if pos_rate is None or near_rate is None or sep is None:
        return "untested"
    if sep <= LOSE_SEPARATION or pos_rate <= near_rate or pos_rate < LOSE_POS_RATE:
        return "loses"
    if sep >= WIN_SEPARATION and pos_rate >= WIN_POS_RATE:
        return "wins"
    return "ties"


def report(shares, ref_max):
    """The test's numbers from each group's shares ({positives, near_misses, distant, blind}: [share or None])."""
    pr, nr, dr = (rate(shares.get(g, [])) for g in ("positives", "near_misses", "distant"))
    sep = separation(shares.get("positives", []), shares.get("near_misses", []))
    v = verdict(pr, nr, sep)
    out = {"strong_at": STRONG, "reference_max": ref_max,
           "strong_rate": {"positives": pr, "near_misses": nr, "distant": dr},
           "mean_share": {g: (float(np.mean([x for x in xs if x is not None])) if any(x is not None for x in xs)
                              else None) for g, xs in shares.items() if g != "blind"},
           "separation": sep, "verdict": v,
           "rule": f"wins: separation >= {WIN_SEPARATION} and positives strong >= {WIN_POS_RATE:.0%} and above the near "
                   f"misses'; loses: separation <= {LOSE_SEPARATION}, positives no stronger than the near misses or under "
                   f"{LOSE_POS_RATE:.0%} of them strong; "
                   f"else ties. Strong: share >= {STRONG:.0%} of the reference max. Essay: positives 76% strong, near "
                   "misses 11%, distant controls about 1%."}
    warn = []
    if ref_max is None or ref_max <= 0:
        warn.append("no usable reference max: shares and the verdict are undefined")
    if dr is not None and dr > DISTANT_WARN:
        warn.append(f"distant controls fire strongly {dr:.0%} of the time: the unit may pack unrelated things")
    if nr is not None and nr >= 0.5:
        warn.append("most near misses fire strongly: the explanation is too broad")
    if pr is not None and pr < WIN_POS_RATE:
        warn.append("most positives do not fire strongly: the explanation is wrong or too narrow")
    if warn:
        out["warnings"] = warn
    return out


# ------------------------------------------------------------------ scans

class Scan:
    """Per layer and pole the top-k (value, window, position) of every FFN unit (or of one dictionary feature), and
    the windows (token ids) they index."""

    def __init__(self, top, windows, source, kind, path=None, ms=None):
        self.top_, self.windows, self.source, self.kind, self.path, self.ms = top, windows, source, kind, path, ms
        self.single = None

    @classmethod
    def from_best(cls, best, windows, source, k, ms=None):
        top = {}
        for (l, s), (v, am) in best.items():
            kk = min(k, v.shape[0])
            order = np.argsort(-v, axis=0, kind="stable")[:kk]                    # (k, width)
            vals = np.take_along_axis(v, order, 0)
            pos = np.take_along_axis(am, order, 0)
            top[(l, s)] = (vals.T.astype(np.float32), order.T.astype(np.int32), pos.T.astype(np.int32))
        return cls(top, [list(map(int, w)) for w in windows], source, "quick scan", ms=ms)

    def top(self, u, pole, k):
        key = (u.layer, pole)
        if key not in self.top_:
            return []
        vals, win, pos = self.top_[key]
        c = 0 if self.single is not None else None
        if c is None:
            c = u.index if u.kind == "mlp" else (u.index + (vals.shape[0] // 2 if u.family == "y" else 0))
        return [(float(vals[c, i]), int(win[c, i]), int(pos[c, i])) for i in range(min(k, vals.shape[1]))
                if np.isfinite(vals[c, i])]

    def describe(self):
        n = len(self.windows)
        T = max(len(w) for w in self.windows) if self.windows else 0
        where = f"scan file {self.path}" if self.path else "quick scan (cached in this process)"
        return f"{where}: {n} windows of up to {T} tokens from {self.source or 'an unknown source'}"

    def save(self, path, meta=None):
        T = max(len(w) for w in self.windows)
        W = np.full((len(self.windows), T), -1, np.int32)
        for i, w in enumerate(self.windows):
            W[i, :len(w)] = w
        arrs = {"windows": W, "meta": np.array(json.dumps({"source": self.source, **(meta or {})}))}
        for (l, s), (v, w, p) in self.top_.items():
            tag = f"{l}.{'pos' if s > 0 else 'neg'}"
            arrs[f"val.{tag}"], arrs[f"win.{tag}"], arrs[f"pos.{tag}"] = v, w, p
        np.savez_compressed(path, **arrs)

    @classmethod
    def load(cls, path, ref=None):
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        top = {}
        for name in z.files:
            if name.startswith("val."):
                tag = name[4:]
                l, s = tag.split(".")
                top[(int(l), 1 if s == "pos" else -1)] = (z[name], z["win." + tag], z["pos." + tag])
        if ref is not None:
            _, width = hidden_units(ref)
            if len({k[0] for k in top}) != ref.n_layers or any(v[0].shape[0] != width for v in top.values()):
                raise ValueError(f"the scan file {path} does not fit the model (layers or units): rebuild it with "
                                 "`python -m lens.explain scan`")
        windows = [[int(t) for t in row if t >= 0] for row in z["windows"]]
        return cls(top, windows, meta.get("source"), "scan file", path=str(path))


# ------------------------------------------------------------------ bundles: direct effects of upstream FFN units

def unit_edges(backend, ids, layer, col, pole):
    """(layer, T, width) direct effects of every earlier FFN unit at every position on the unit's pole-signed
    activation at the last position of ids, through the frozen linear model of lens/attribution.py (attention
    patterns and norms frozen, the unit's gate frozen at its value)."""
    from . import attribution as A
    from . import inspector as I
    lin = A.linearize(backend, ids)
    tr, T = lin.trace, len(ids)
    ref = patching.reference(backend, "numpy")             # (the weights only)
    t = T - 1
    mid = lin.mid[layer]
    rms_t = np.sqrt((mid[t] ** 2).mean() + A.EPS)
    if lin.kind == "int":
        from tern import intref as R
        M = ref.M
        real = lambda n: M[f"{n}.codes"].astype(np.float64) * (float(M[f"{n}.scale"]) / 2.0 ** R.F_W)
        w = M[f"layers.{layer}.mlp_norm"] / 2.0 ** R.F_G / rms_t * real(f"layers.{layer}.up")[col]
    else:
        from tern import intref_hybrid as IH
        par = backend.par if hasattr(backend, "par") else I._hybrid_params(backend.model_path)[1]
        Wxy = IH.w8(par[f"{layer}.xy"]).astype(np.float64) * (par[f"{layer}.xy.e"].astype(np.float64) / 2.0 ** 32)[:, None]
        w = par[f"{layer}.gm"] / Q16 / rms_t * Wxy[col]
    pre = float(mid[t] @ w)
    act = float(tr.ffn[layer][t, col])
    c = act / pre if pre != 0 else 0.0                                   # the frozen gate
    G = np.zeros((1, T, mid.shape[1]))
    G[0, t] = pole * c * w                                               # d(pole * act) / d mid[layer]
    width = tr.ffn[0].shape[-1]
    out = np.zeros((layer, T, width))
    Gx = G + lin.layers[layer].vjp(G)                                    # the gradient at x[layer]
    for l in range(layer - 1, -1, -1):
        out[l] = ffn_edges(backend, lin, l, Gx[0])                       # x[l + 1] = mid[l] + ffn[l]
        Gx = Gx + lin.layers[l].vjp(Gx)                                  # at x[l] (direct paths: FFNs skipped)
    return out


def ffn_edges(backend, lin, l, G):
    """(T, width) direct effects of layer l's FFN units given G (T, D), the gradient at the residual after layer l:
    each unit's share of the FFN output (the sub-layer norm's scale per position fitted to the trace's actual output),
    dotted with G."""
    from . import inspector as I
    tr = lin.trace
    h = np.asarray(tr.ffn[l], np.float64)                                 # (T, width)
    y = lin.x[l + 1] - lin.mid[l]                                         # the FFN's actual output (T, D)
    if lin.kind == "int":
        from tern import intref as R
        M = patching.reference(backend, "numpy").M
        Wd = M[f"layers.{l}.down.codes"].astype(np.float64) * (float(M[f"layers.{l}.down.scale"]) / 2.0 ** R.F_W)
        gain = M[f"layers.{l}.mlp_subln"] / 2.0 ** R.F_G
        z = h * gain                                                     # (T, F)
        v = z @ Wd.T                                                     # (T, D)
        k = fit(y, v)
        return (G @ Wd) * z * k[:, None]
    from tern import intref_hybrid as IH
    cfg, par = (backend.cfg, backend.par) if hasattr(backend, "par") else I._hybrid_params(backend.model_path)
    F = int(cfg.F)
    C = IH.w8(par[f"{l}.C"]).astype(np.float64) * (par[f"{l}.C.e"].astype(np.float64) / 2.0 ** 32)[:, None]  # (D, F F)
    x, yy = h[:, :F], h[:, F:]
    xy = (x[:, :, None] * yy[:, None, :]).reshape(len(h), F * F)
    k = fit(y, xy @ C.T)
    Mg = (G @ C).reshape(len(h), F, F) * k[:, None, None]                # d / d(x_i y_j)
    ex = 0.5 * x * np.einsum("tij,tj->ti", Mg, yy)                       # a pair's effect split half and half
    ey = 0.5 * yy * np.einsum("tij,ti->tj", Mg, x)
    return np.concatenate([ex, ey], axis=1)


def fit(y, v):
    """Per row the least-squares scale k with y ~ k v."""
    den = (v * v).sum(-1)
    return np.where(den > 0, (y * v).sum(-1) / np.where(den > 0, den, 1), 0.0)


def cluster(P, k=None):
    """Labels of the rows of P (units x features, nonnegative) in 2-4 clusters: average-linkage agglomeration on cosine
    distance, the number of clusters by the best silhouette (k fixes it)."""
    n = len(P)
    nrm = np.linalg.norm(P, axis=1, keepdims=True)
    U = np.where(nrm > 0, P / np.where(nrm > 0, nrm, 1), 0)
    Dm = np.clip(1 - U @ U.T, 0, 2)
    np.fill_diagonal(Dm, 0)
    clusters = [[i] for i in range(n)]
    found = {}
    lo = 2 if n >= 2 else 1
    while len(clusters) > lo:
        best, bi, bj = None, 0, 1
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = Dm[np.ix_(clusters[i], clusters[j])].mean()
                if best is None or d < best:
                    best, bi, bj = d, i, j
        clusters[bi] = clusters[bi] + clusters[bj]
        del clusters[bj]
        if len(clusters) <= 4:
            lab = np.zeros(n, int)
            for c, mem in enumerate(clusters):
                lab[mem] = c
            found[len(clusters)] = lab
    if not found:                                                         # n <= 2
        return np.arange(n) % max(1, min(n, 2))
    if k is not None and int(k) in found:
        return found[int(k)]
    scores = {kk: silhouette(Dm, lab) for kk, lab in found.items()}
    return found[max(sorted(scores), key=lambda kk: (scores[kk], -kk))]


def silhouette(Dm, lab):
    n, s = len(lab), []
    for i in range(n):
        same = (lab == lab[i])
        same[i] = False
        if not same.any():
            s.append(0.0)
            continue
        a = Dm[i, same].mean()
        b = min(Dm[i, lab == c].mean() for c in set(lab.tolist()) if c != lab[i])
        s.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(s))


# ------------------------------------------------------------------ windows

def text_windows(ids, n, T):
    """Up to n windows of BOS + T - 1 consecutive tokens of a token list (evenly spread, overlapping when short)."""
    ids, L = list(ids), T - 1
    if len(ids) <= L:
        return [[BOS] + ids] if ids else []
    stride = max(1, min(L, (len(ids) - L) // max(1, n - 1))) if n > 1 else L
    return [[BOS] + ids[s:s + L] for s in list(range(0, len(ids) - L + 1, stride))[:n]]


def make_windows(tok, text=None, corpus=None, n=WINDOWS, T=WINDOW_LEN, seed=0):
    """(windows, source) from a text file or a prepared corpus (lens/dictionaries.py's corpus_windows), each window
    BOS + T - 1 tokens."""
    if text:
        ws = text_windows(tok.encode(Path(text).read_text(errors="replace")), n, T)
        return ws, f"--text {text}"
    if corpus:
        from .dictionaries import corpus_windows
        ws, _ = corpus_windows(corpus, n, T - 1, seed)
        return [[BOS] + w for w in ws], f"--corpus {corpus}"
    return None, None


def configure(chat, text=None, corpus=None, windows=WINDOWS, length=WINDOW_LEN, seed=0):
    """The chat server's explainer, with the windows of --text / --corpus for quick scans."""
    ws, src = make_windows(chat.tok, text, corpus, windows, length, seed)
    if (text or corpus) and not ws:
        raise ValueError("no windows: the text is too short")
    chat.explainer = Explainer(chat, ws, src)
    return chat.explainer


def of(chat):
    ex = getattr(chat, "explainer", None)
    if ex is None:
        ex = chat.explainer = Explainer(chat)
    return ex


# ------------------------------------------------------------------ the server's requests

def _texts(v, what):
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    if not isinstance(v, list) or not all(isinstance(t, str) for t in v):
        raise ValueError(f"{what}: a list of texts")
    return v


def _ablate(v):
    if v in (None, ""):
        return []
    if isinstance(v, str):
        v = [x for x in re.split(r"[\s,]+", v) if x]
    if not isinstance(v, list):
        raise ValueError("ablate: a list of unit specs")
    return v


def api(chat, path, body):
    """POST /api/explain/score | scan | test | bundles | notes (chat/server.py) -> a JSON-serializable dict;
    ValueError / KeyError / IndexError: a bad request (400)."""
    ex, b = of(chat), body or {}
    model = b.get("model") or None
    op = path.rsplit("/", 1)[-1]
    if op != "notes" and not b.get("unit"):
        raise ValueError("no unit: mlp.L.U, codes.L.xI / codes.L.yI or dict:SITE:F")
    if op == "score":
        return ex.score(model, b["unit"], b.get("pole"), _texts(b.get("texts", b.get("text")), "texts"),
                        _ablate(b.get("ablate")), detail=b.get("detail", True) is not False)
    if op == "scan":
        return ex.scan_api(model, b["unit"], b.get("pole"), b.get("k") or 8)
    if op == "test":
        return ex.test(model, b["unit"], b.get("pole"), str(b.get("explanation") or ""),
                       _texts(b.get("positives"), "positives"), _texts(b.get("near_misses"), "near_misses"),
                       _texts(b.get("distant"), "distant"), b.get("blind"), _ablate(b.get("ablate")))
    if op == "bundles":
        return ex.bundles(model, b["unit"], b.get("pole"), b.get("text"), b.get("pos"), int(b.get("top") or 16),
                          int(b.get("contexts") or 6), b.get("k"))
    if op == "notes":
        if b.get("explanation"):
            if not b.get("unit"):
                raise ValueError("no unit")
            return ex.add_note(model, b["unit"], b.get("pole"), b["explanation"], b.get("results"), b.get("author"))
        return ex.notes(model, b.get("unit"), b.get("pole"), b.get("limit") or 50)
    raise KeyError(f"no endpoint {path}")


def api_get(chat, path, q):
    """GET /api/explain/notes?model=&unit=&pole=&limit="""
    if path.rsplit("/", 1)[-1] != "notes":
        raise KeyError(f"no endpoint {path}")
    return of(chat).notes(q.get("model") or None, q.get("unit") or None, q.get("pole") or None, q.get("limit") or 50)


# ------------------------------------------------------------------ the CLI (no LLM: an explanation from a file)

def fmt_tokens(toks, mark=None, width=100):
    s = "".join(f"[{p}]" if i == mark else p for i, (p, _) in enumerate(toks))
    return s.replace("\n", "\\n")[-width:]


def print_scan(out, f=None):
    f = f or sys.stdout
    r = out["reference"]
    print(f"{out['unit']} on {out['model']}: reference max {r['max']:.4g} ({r['source']})", file=f)
    for c in out["contexts"]:
        ctx = (c["text"][:-len(c["token"])] if c["token"] and c["text"].endswith(c["token"]) else c["text"])
        line = (ctx[-70:] + "[" + c["token"] + "]" + c["after"][:20]).replace("\n", "\\n")
        print(f"  #{c['rank']:<2} {c['act']:>9.4g}  {line}", file=f)


def print_report(rep, f=None):
    f = f or sys.stdout
    print(f"\nexplanation: {rep['explanation']}", file=f)
    pct = lambda x: "-" if x is None else f"{x:.0%}"
    for g, rs in rep["results"].items():
        print(f"{g}:", file=f)
        for r in rs:
            sh = "-" if r["share"] is None else f"{r['share']:.2f}"
            print(f"  {'*' if r['strong'] else ' '} share {sh:>5}  max {r['max']:>9.4g} at {r['token']!r:12}  "
                  f"{r['text'][:60]!r}" + (f"  {r['regime']}" if "echo" in r.get("regime", "") else ""), file=f)
    sr = rep["strong_rate"]
    print(f"\nstrong (>= {rep['strong_at']:.0%} of the reference max): positives {pct(sr['positives'])}, near misses "
          f"{pct(sr['near_misses'])}, distant {pct(sr['distant'])}", file=f)
    if rep.get("blind"):
        b = rep["blind"]
        ratio = "-" if b["share"] is None else f"{b['share']:.2f}"
        print(f"blind maximum: {b['max']:.4g} = {ratio} of the corpus max ({b['text'][:60]!r})", file=f)
    sep = rep["separation"]
    print(f"separation {'-' if sep is None else f'{sep:.2f}'}: verdict {rep['verdict'].upper()}", file=f)
    for w in rep.get("warnings", []):
        print(f"warning: {w}", file=f)


TEMPLATE = {"explanation": "fires on ...", "positives": ["..."] * 5, "near_misses": ["..."] * 5,
            "distant": ["..."] * 3, "blind": "..."}


def _chat_of(a):
    from chat.engine import open_backend, run_tokenizer
    from ternary.paths import ROOT
    from ternary.tokens import Tokenizer
    from chat.server import Chat
    tokp = a.tokenizer or run_tokenizer(a.model) or ROOT / "data" / "tokenizer.json"
    return Chat(open_backend("ref", a.model), Tokenizer(tokp))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, h in (("scan", "scan windows of a text / corpus and write the model's scan file"),
                    ("audit", "scan, print a unit's top contexts, then test an explanation from a JSON file")):
        s = sub.add_parser(name, help=h)
        s.add_argument("--model", required=True)
        s.add_argument("--tokenizer", default=None)
        s.add_argument("--text", help="a text file: windows of its tokens")
        s.add_argument("--corpus", help="a prepared corpus (tinystories, data/<name>)")
        s.add_argument("--windows", type=int, default=WINDOWS)
        s.add_argument("--len", type=int, default=WINDOW_LEN, help="tokens per window (BOS included)")
        s.add_argument("--seed", type=int, default=0)
    s = sub.choices["scan"]
    s.add_argument("--out", default=None, help="default: next to the model (<model>.explain_scan.npz)")
    s = sub.choices["audit"]
    s.add_argument("--unit", required=True, help="mlp.L.U, codes.L.xI / codes.L.yI or dict:SITE:F")
    s.add_argument("--pole", default=None, help="+ or - (default: the unit's suffix, else +)")
    s.add_argument("--k", type=int, default=8, help="top contexts to print")
    s.add_argument("--tests", help="a JSON file {explanation, positives, near_misses, distant, blind}")
    s.add_argument("--ablate", default="", help="units to zero, comma separated")
    s.add_argument("--note", action="store_true", help="store the explanation and its results in the model's notes")
    s.add_argument("--json", action="store_true", help="print the test report as JSON")
    a = p.parse_args(argv)
    chat = _chat_of(a)
    ex = configure(chat, a.text, a.corpus, a.windows, a.len, a.seed)
    if a.cmd == "scan":
        if not ex.windows:
            sys.exit("give --text FILE or --corpus NAME")
        sc = ex.build_scan(None)
        out = Path(a.out) if a.out else ex.scan_file(None)
        sc.save(out, {"model": str(a.model)})
        print(f"{len(sc.windows)} windows ({sc.ms / 1000:.1f} s) -> {out}")
        return
    if not ex.windows:
        f = ex.scan_file(None)
        if not (f and f.exists()):
            sys.exit("give --text FILE or --corpus NAME (or write the scan file first: python -m lens.explain scan)")
    print_scan(ex.scan_api(None, a.unit, a.pole, a.k))
    if not a.tests:
        print("\nwrite the explanation and its tests (before scoring!) in a JSON file and pass --tests FILE:")
        print(json.dumps(TEMPLATE, indent=1))
        return
    spec = json.loads(Path(a.tests).read_text())
    rep = ex.test(None, a.unit, a.pole, spec.get("explanation", ""), spec.get("positives"), spec.get("near_misses"),
                  spec.get("distant"), spec.get("blind"), _ablate(a.ablate))
    if a.json:
        print(json.dumps(rep, indent=1, ensure_ascii=False))
    else:
        print_report(rep)
    if a.note:
        res = {k: rep[k] for k in ("strong_rate", "separation", "verdict", "blind", "reference_max") if k in rep}
        print(ex.add_note(None, a.unit, a.pole, rep["explanation"] or "(none)", res, "chat.explain audit")["file"])


if __name__ == "__main__":
    main()
