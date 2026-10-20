"""NLA-lite: natural language autoencoders of the residual stream for the chat inspector (docs/nla.md).

After Anthropic's Natural Language Autoencoders (2026, https://transformer-circuits.pub/2026/nla/): an activation
verbalizer (AV) turns a residual activation into text, an activation reconstructor (AR) turns the text back into the
activation, and the fraction of variance explained (FVE) of the reconstruction measures how much of the activation the
text carries. Our models are too small to verbalize themselves, so here:

  - the AV is a prompted capable LLM (Claude Code, `claude -p`, as chat/claude.py runs it) that sees only VIEWS of the
    activation (views(): logit / tuned lens, neuron poles, dictionary features, the norm; never the context text), or
    offline a template that writes the views out (template_text());
  - the AR is trained here, in numpy: the explanation is read by the target model itself (BOS + the text, traced), its
    residuals pooled into phi(text), and a ridge regression (closed form) or a 2-layer MLP (Adam) maps phi -> a;
  - best-of-n sampling, scored by the fixed AR, replaces the paper's RL;
  - a grounding check (the cheap "flip audit" of arXiv 2607.20379): each claim of an explanation is flipped in a
    minimally edited variant and the FVE drop measured; claims whose flip costs nothing are ungrounded.

CONTRACT (shared with lens/nla_train.py):
  target       a = the residual stream after layer L (Trace.x[L + 1]) at position t of a context; real units, (D,)
  files        <model dir>/nla/ (model dir: the model path if a directory, else its parent):
               explanations.jsonl  one JSON object per line: {"ids": [context ids up to and including t], "pos": t,
                                   "layer": L, "explanation": str, "fve": float | null, "source": "claude" |
                                   "template" | "nla_train" | "human" | ..., "views": optional, "time": unix}
                                   (optional extension: "best": true on the kept sample of a best-of-n draw)
               stats.L{L}.npz       the layer's mean activation (load_stats)
               reconstructor.L{L}.npz, reconstructor.npz (the latest fit, any layer), eval.L{L}.json
  fve(a_hat, a, mean)                     1 - |a - a_hat|^2 / |a - mean|^2 per row, averaged
  load_stats(model_path, layer)           {"mean": (D,), "var": float, "n": int}
  collect_targets(backend, windows, layer, positions="all" | "sample:k")   (ids_list, pos, A)

    uv run python -m lens.nla bootstrap --model m.npz --layer 1 --text story.txt
    uv run python -m lens.nla verbalize --model m.npz --layer 1 --text story.txt --n 4 --count 8 [--offline]
    uv run python -m lens.nla eval --model m.npz --layer 1 --text story.txt
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import dictionaries as D
from ternary.tokens import BOS

NLA_DIR = "nla"
EXPLANATIONS = "explanations.jsonl"
MAX_WORDS = 60
GROUND_MIN = 0.02          # a claim is grounded when flipping it costs at least this much FVE (mean over its flips)
GROUND_REL = 0.1           # and at least this share of the explanation's |FVE| (NLA.ground)
NULL_K = 0                 # null edits for a noise floor (off by default: docs/nla.md, Grounding)
FILLERS = ("note", "aside", "also", "indeed", "overall", "simply", "notably", "plainly", "briefly", "in short")
HELDOUT_MOD = 5            # targets whose context key hashes to 0 mod this are held out (20%)
SPLIT_KEY = 4              # the context key: the first ids of the context (a window's positions share it)
LENS_K = 5
NEURONS_K = 6
FEATURES_K = 6
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


# ------------------------------------------------------------------ paths and files

def model_dir(model_path):
    return D.model_dir(model_path)


def nla_dir(model_path, make=False):
    d = model_dir(model_path) / NLA_DIR
    if make:
        d.mkdir(parents=True, exist_ok=True)
    return d


def stats_path(model_path, layer):
    return nla_dir(model_path) / f"stats.L{int(layer)}.npz"


def recon_path(model_path, layer=None):
    return nla_dir(model_path) / ("reconstructor.npz" if layer is None else f"reconstructor.L{int(layer)}.npz")


def eval_path(model_path, layer):
    return nla_dir(model_path) / f"eval.L{int(layer)}.json"


def is_heldout(ids):
    """Whether a target (its context ids) is in the held-out split: a hash of the context's first SPLIT_KEY ids, so
    the positions of one window go together."""
    key = ",".join(str(int(i)) for i in list(ids)[:SPLIT_KEY])
    return zlib.crc32(key.encode()) % HELDOUT_MOD == 0


# ------------------------------------------------------------------ FVE and statistics

def fve_rows(a_hat, a, mean):
    """1 - |a - a_hat|^2 / |a - mean|^2 for every row (arrays (N, D) or (D,); mean (D,))."""
    a = np.atleast_2d(np.asarray(a, np.float64))
    a_hat = np.broadcast_to(np.atleast_2d(np.asarray(a_hat, np.float64)), a.shape)
    mean = np.asarray(mean, np.float64).reshape(-1)
    num = ((a - a_hat) ** 2).sum(-1)
    den = ((a - mean) ** 2).sum(-1)
    return 1.0 - num / np.maximum(den, 1e-30)


def fve(a_hat, a, mean, rows=False):
    """The fraction of variance explained, per row and averaged (rows=True: the per-row array)."""
    r = fve_rows(a_hat, a, mean)
    return r if rows else float(r.mean())


def fve_pooled(a_hat, a, mean):
    """1 - sum |a - a_hat|^2 / sum |a - mean|^2 (the ratio of sums: less noisy than the per-row mean)."""
    a = np.atleast_2d(np.asarray(a, np.float64))
    return float(1.0 - ((a - a_hat) ** 2).sum() / max(((a - np.asarray(mean)) ** 2).sum(), 1e-30))


def _positions(T, positions, rng, skip0):
    lo = 1 if skip0 else 0
    ts = list(range(lo, T))
    if positions in (None, "all"):
        return ts
    if isinstance(positions, str) and positions.startswith("sample:"):
        k = int(positions.split(":", 1)[1])
        return sorted(rng.choice(ts, size=min(k, len(ts)), replace=False).tolist()) if ts else []
    raise ValueError(f"positions: 'all' or 'sample:k', not {positions!r}")


def iter_targets(backend, windows, layer, positions="all", seed=0):
    """(window ids, Trace, t) for the chosen positions of every window (position 0 left out when it is BOS: its
    activation is the same in every window)."""
    rng = np.random.default_rng(seed)
    check_layer(backend, layer)
    for w in windows:
        w = [int(t) for t in w][-int(backend.info["max_len"]):]
        if len(w) < 2:
            continue
        tr = D.trace(backend, w)
        for t in _positions(len(w), positions, rng, w[0] == BOS):
            yield w, tr, t


def collect_targets(backend, windows, layer, positions="all", seed=0):
    """(ids_list: the context ids up to and including t, pos (N,), A (N, D) float64 = Trace.x[layer + 1][t])."""
    ids, pos, A = [], [], []
    for w, tr, t in iter_targets(backend, windows, layer, positions, seed):
        ids.append(w[:t + 1])
        pos.append(t)
        A.append(np.asarray(tr.x[layer + 1][t], np.float64))
    if not A:
        raise ValueError("no targets: the windows are too short")
    return ids, np.asarray(pos, np.int64), np.stack(A)


def check_layer(backend, layer):
    n = int(backend.info["layers"])
    if not 0 <= int(layer) < n:
        raise ValueError(f"layer {layer}: the model has layers 0..{n - 1}")
    return int(layer)


def rms(v):
    v = np.asarray(v, np.float64)
    return np.sqrt((v * v).mean(-1))


def compute_stats(A):
    """{mean (D,), var: mean |a - mean|^2 (the total variance, a scalar), n, rms_q: the 0, 5, ..., 100th percentiles
    of the rows' RMS}."""
    A = np.asarray(A, np.float64)
    mean = A.mean(0)
    return {"mean": mean, "var": float(((A - mean) ** 2).sum(-1).mean()), "n": len(A),
            "rms_q": np.percentile(rms(A), np.arange(0, 101, 5))}


def save_stats(model_path, layer, st, meta=None):
    p = stats_path(model_path, layer)
    nla_dir(model_path, make=True)
    m = {"model": Path(model_path).name, "layer": int(layer), "time": time.time(), **(meta or {})}
    np.savez(p, mean=st["mean"], var=np.array(st["var"]), n=np.array(st["n"]), rms_q=st["rms_q"],
             meta=np.array(json.dumps(m)))
    return p


def load_stats(model_path, layer):
    """{"mean": (D,), "var": float, "n": int, "rms_q": (21,), "meta"} of a layer (FileNotFoundError: none yet; write
    them with `python -m lens.nla stats`)."""
    p = stats_path(model_path, layer)
    if not p.exists():
        raise FileNotFoundError(f"no NLA statistics for layer {layer}: {p} (run `python -m lens.nla stats`)")
    with np.load(p) as z:
        return {"mean": z["mean"].astype(np.float64), "var": float(z["var"]), "n": int(z["n"]),
                "rms_q": z["rms_q"].astype(np.float64), "meta": json.loads(str(z["meta"]))}


# ------------------------------------------------------------------ views: what the verbalizer sees

def _softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


def _top(p, k, pieces):
    ids = [int(i) for i in np.argsort(-p, kind="stable")[:k]]
    names = pieces(ids) if pieces else [f"#{i}" for i in ids]
    return [[str(s), round(float(p[i]), 4)] for s, i in zip(names, ids)]


_dicts, _notes, _sites, _cache_lock = {}, {}, {}, threading.Lock()


def _resid_dictionary(backend, layer):
    """The model's resid.L SAE (lens/dictionaries.py), loaded once (None: there is none)."""
    path = backend.info.get("path")
    if not path:
        return None
    key = (str(path), int(layer))
    with _cache_lock:
        if key not in _dicts:
            d = None
            try:
                f = D.find(path).get(f"resid.{int(layer)}")
                if f is not None:
                    d = D.Dictionary.load(f, model=path)
            except Exception:            # noqa: BLE001 - a dictionary that does not load is left out of the views
                d = None
            _dicts[key] = d
        return _dicts[key]


def _built_sites(backend):
    """{site: lens.neurons.Site} of a model's built neuron dashboards (loaded once)."""
    from . import neurons as N
    path = backend.info.get("path")
    if not path:
        return {}
    with _cache_lock:
        if str(path) not in _sites:
            try:
                _sites[str(path)] = {s: N.Site(p) for s, p in N.find(path).items()}
            except (OSError, ValueError):
                _sites[str(path)] = {}
        return _sites[str(path)]


def _unit_notes(backend):
    """{(unit, pole): the latest explanation} of lens/explain.py's notes (<model dir>/explanations.jsonl)."""
    path = backend.info.get("path")
    if not path:
        return {}
    f = model_dir(path) / "explanations.jsonl"
    try:
        key = (str(f), f.stat().st_mtime_ns)
    except OSError:
        return {}
    if _notes.get(str(f), (None,))[0] != key:
        out = {}
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("unit") and r.get("explanation"):
                verdict = (r.get("results") or {}).get("verdict") if isinstance(r.get("results"), dict) else None
                out[(r["unit"], r.get("pole", "+"))] = r["explanation"][:120] + (f" [{verdict}]" if verdict else "")
        _notes[str(f)] = (key, out)
    return _notes[str(f)][1]


def _mlp_promotes(backend, l, units, sign, pieces, n=3):
    """The direct-path top tokens of MLP units of layer l (the down projection's columns through the final norm's
    gain and the tied head), signed by the pole: from the weights, no dashboards needed."""
    from . import neurons as N
    M = D._int_model(backend)
    dirs = N.mlp_directions(M, l)[units] * np.asarray(sign, np.float64)[:, None]
    U = D.unembed(backend)
    eff = (dirs * N.head_gain(backend)[None, :]) @ U.T
    out = []
    for row in eff:
        ids = [int(i) for i in np.argsort(-row, kind="stable")[:n]]
        out.append([str(s) for s in (pieces(ids) if pieces else [f"#{i}" for i in ids])])
    return out


def views(backend, trace, layer, pos, pieces=None, *, stats=None, lens_k=LENS_K, neurons=True, n_neurons=NEURONS_K,
          features=True, n_features=FEATURES_K, attention=False):
    """A compact JSON of what the activation a = trace.x[layer + 1][pos] determines, for the verbalizer. NO context
    text: no token of the context (not even the one at pos) and no ids appear, except as what the lens, the
    dictionary features and the neurons' dashboards themselves name (their `top` lists, `note`s and `explanation`s).

      logit_lens  {top: [[token, p]], entropy}: the final norm and head on a (a function of a)
      tuned_lens  the same through the layer's trained translator, when the model has a tuned lens (a function of a)
      norm        {rms, of_median, percentile, distance}: a's RMS against the layer's typical RMS (stats), and
                  |a - mean|^2 / var (a function of a)
      features    the resid.L dictionary's top features {site, items: [{id, act, top, explanation?}]} (a function of a)
      neurons     the strongest FFN unit poles at this position at layers <= L: [{unit (mlp.l.u+ / codes.l.x3-), act,
                  of_max?, regime?, top: the tokens the pole promotes, note?}]. NOT a function of a: the hidden units
                  of the same position's earlier computation (they read the context), shown by unit names only
      attention   (attention=True) per layer <= L and head the two keys pos attends to most, as relative offsets
                  ([back, p]: 0 = itself, 1 = the previous token): where it reads, never what
    """
    L = check_layer(backend, layer)
    a = np.asarray(trace.x[L + 1][pos], np.float64)
    p = _softmax(trace.lens[L][pos])
    v = {"layer": L, "n_layers": int(trace.n_layers), "dim": int(a.shape[0]),
         "logit_lens": {"top": _top(p, lens_k, pieces), "entropy": round(float(-(p * np.log(np.maximum(p, 1e-300))).sum()), 3)}}
    from . import tuned_lens as TL
    lens = TL.for_backend(backend)
    if lens is not None and lens.n_layers == trace.n_layers:
        v["tuned_lens"] = {"top": _top(_softmax(lens.logits(L, a[None])[0]), lens_k, pieces)}
    r = float(rms(a))
    norm = {"rms": round(r, 4)}
    if stats is not None:
        q = np.asarray(stats["rms_q"])
        norm["of_median"] = round(r / max(float(q[10]), 1e-30), 3)
        norm["percentile"] = round(float(np.interp(r, q, np.arange(0, 101, 5))))
        norm["distance"] = round(float(((a - stats["mean"]) ** 2).sum() / max(stats["var"], 1e-30)), 3)
    v["norm"] = norm
    if features:
        d = _resid_dictionary(backend, L)
        if d is not None:
            act = np.asarray(d.encode(a[None]), np.float64)[0]
            fs = {int(f["id"]): f for f in (d.meta or {}).get("features", [])}
            items = []
            for i in np.argsort(-np.abs(act), kind="stable")[:n_features]:
                if act[i] == 0:
                    break
                f = fs.get(int(i), {})
                e = {"id": int(i), "act": round(float(act[i]), 4),
                     "top": [str(s) for s in (pieces([t for t, _ in (f.get("top_logits") or [])[:3]]) if pieces else [])]}
                if isinstance(f.get("explanation"), str):
                    e["explanation"] = f["explanation"][:120]
                items.append(e)
            v["features"] = {"site": f"resid.{L}", "items": items}
    if neurons:
        v["neurons"] = _neuron_view(backend, trace, L, pos, pieces, n_neurons)
    if attention:
        v["attention"] = []
        for l in range(L + 1):
            heads = []
            for h in range(trace.attn[l].shape[0]):
                row = trace.attn[l][h, pos, :pos + 1]
                top = np.argsort(-row, kind="stable")[:2]
                heads.append([[int(pos - j), round(float(row[j]), 3)] for j in top if row[j] >= 0.05])
            v["attention"].append({"layer": l, "heads": heads})
    return v


def _neuron_view(backend, trace, L, pos, pieces, n):
    from . import neurons as N
    kind = N.kind_of(backend)
    prefix = N.site_prefix(kind)
    cache = trace.__dict__.setdefault("_nla_acts", {})
    built, notes = _built_sites(backend), _unit_notes(backend)
    cand = []
    for l in range(L + 1):
        site = f"{prefix}.{l}"
        if site not in cache:
            cache[site] = N.site_acts(backend, trace, site)
        s = cache[site]
        row = s["act"][pos]
        width = row.shape[0]
        for u in np.argsort(-np.abs(row), kind="stable")[:n]:
            if row[u] == 0:
                break
            cand.append((l, int(u), float(row[u]), s, width))
    # rank across layers: by the share of the pole's max when dashboards exist, else by |act| over the layer's RMS
    def strength(c):
        l, u, x, s, _ = c
        S = built.get(f"{prefix}.{l}")
        if S is not None:
            m = S.units[u]["pos" if x > 0 else "neg"]["max"]
            if m > 0:
                return abs(x) / m
        return abs(x) / max(float(rms(s["act"][pos])), 1e-30) / 10.0
    cand.sort(key=strength, reverse=True)
    out = []
    for l, u, x, s, w in cand[:n]:
        pole = "+" if x > 0 else "-"
        name = f"mlp.{l}.{u}" if kind == "int" else f"codes.{l}.{N.unit_name(kind, u, w)}"
        e = {"unit": name + pole, "act": round(x, 4)}
        S = built.get(f"{prefix}.{l}")
        if S is not None:
            P = S.units[u]["pos" if x > 0 else "neg"]
            if P["max"] > 0:
                e["of_max"] = round(abs(x) / P["max"], 3)
            ids = [t for t, _ in P["top_logits"][:3]]
            e["top"] = [str(t) for t in (pieces(ids) if pieces else ids)]
        elif kind == "int":
            e["top"] = _mlp_promotes(backend, l, [u], [1.0 if x > 0 else -1.0], pieces)[0]
        if s.get("reg") is not None:
            e["regime"] = N.REGIMES[int(s["reg"][pos, u])]
        note = notes.get((name, pole))
        if note:
            e["note"] = note
        out.append(e)
    return out


TOKEN_KEYS = ("top", "note", "explanation")       # the only fields of the views that name tokens


def strip_tokens(v):
    """The views without the fields that name tokens (the lens' and the dashboards' top tokens): what remains must
    not contain any of the context's tokens (tests/test_nla.py)."""
    if isinstance(v, dict):
        return {k: strip_tokens(x) for k, x in v.items() if k not in TOKEN_KEYS}
    if isinstance(v, list):
        return [strip_tokens(x) for x in v]
    return v


# ------------------------------------------------------------------ template explanations (no LLM)

def q(s):
    return json.dumps(str(s), ensure_ascii=False)


KINDS = ("lens", "tuned", "neuron", "feature", "norm", "attention")


def template_claims(v, fields=KINDS, n_lens=3, n_neurons=3, n_features=3):
    """The atomic claims of the template explanation of views v: [{kind, ...fields, text}]."""
    out = []
    if "lens" in fields:
        for tok, p in v["logit_lens"]["top"][:n_lens]:
            out.append({"kind": "lens", "token": tok, "p": p})
    if "tuned" in fields and v.get("tuned_lens"):
        for tok, p in v["tuned_lens"]["top"][:2]:
            out.append({"kind": "tuned", "token": tok, "p": p})
    if "neuron" in fields:
        for n in v.get("neurons", [])[:n_neurons]:
            out.append({"kind": "neuron", "unit": n["unit"], "top": (n.get("top") or [None])[0], "of_max": n.get("of_max")})
    if "feature" in fields and v.get("features"):
        for f in v["features"]["items"][:n_features]:
            out.append({"kind": "feature", "site": v["features"]["site"], "id": f["id"], "top": (f.get("top") or [None])[0]})
    if "norm" in fields and "of_median" in v["norm"]:
        r = v["norm"]["of_median"]
        out.append({"kind": "norm", "level": "high" if r > 1.25 else "low" if r < 0.8 else "typical", "ratio": r})
    if "attention" in fields and v.get("attention"):
        offs = {}
        for Ly in v["attention"]:
            for h in Ly["heads"]:
                for off, p in h[:1]:
                    offs[off] = offs.get(off, 0) + p
        for off, _ in sorted(offs.items(), key=lambda kv: -kv[1])[:2]:
            out.append({"kind": "attention", "back": off})
    for c in out:
        c["text"] = claim_text(c)
    return out


def claim_text(c):
    k = c["kind"]
    if k == "lens":
        return f"predicts {q(c['token'])} ({c['p']:.0%})"
    if k == "tuned":
        return f"tuned lens says {q(c['token'])}"
    if k == "neuron":
        s = c["unit"] + (f" at {c['of_max']:.0%} of its max" if c.get("of_max") is not None else "")
        return s + (f", promoting {q(c['top'])}" if c.get("top") is not None else "")
    if k == "feature":
        return f"feature {c['site']}:{c['id']}" + (f" ({q(c['top'])})" if c.get("top") is not None else "")
    if k == "norm":
        return f"norm {c['level']} ({c['ratio']:.2f}x typical)"
    if k == "attention":
        b = c["back"]
        return "attends to itself" if b == 0 else "attends to the previous token" if b == 1 else f"attends {b} tokens back"
    raise ValueError(k)


HEADS = {"lens": "Next token: ", "tuned": "Tuned: ", "neuron": "Units: ", "feature": "Features: ", "norm": "",
         "attention": ""}


def prose_text(c):
    """A claim as a phrase of the prose style."""
    k = c["kind"]
    if k == "lens":
        return f"it is about to write {q(c['token'])}"
    if k == "tuned":
        return f"the tuned lens points to {q(c['token'])}"
    if k == "neuron":
        return f"unit {c['unit']} fires" + (f", pushing toward {q(c['top'])}" if c.get("top") is not None else "")
    if k == "feature":
        return f"feature {c['id']} is active" + (f" (it writes {q(c['top'])})" if c.get("top") is not None else "")
    if k == "norm":
        return {"high": "its norm is unusually large", "low": "its norm is unusually small"}.get(c["level"], "its norm is ordinary")
    return claim_text(c)


def terse_text(c):
    k = c["kind"]
    if k in ("lens", "tuned"):
        return q(c["token"])
    if k in ("neuron", "feature"):
        name = c["unit"] if k == "neuron" else f"f{c['id']}"
        return name + (f" -> {q(c['top'])}" if c.get("top") is not None else "")
    if k == "norm":
        return f"norm {c['level']}"
    return claim_text(c)


STYLES = ("list", "prose", "terse")


def render(claims, layer=None, style="list"):
    """The template explanation of a list of claims. list: one sentence per kind ("Next token: predicts ..."); prose:
    one sentence of phrases ("This activation ...: it is about to write ..."); terse: the specifics only. The styles
    give the AR texts of more than one form to learn from (a verbalizer's prose is not a template)."""
    if style == "prose":
        ph = [prose_text(c) for k in KINDS for c in claims if c["kind"] == k]
        lead = "This activation" + (f" after layer {layer}" if layer is not None else "") + ": "
        return lead + ("; ".join(ph) if ph else "nothing specific") + "."
    if style == "terse":
        return " | ".join(terse_text(c) for k in KINDS for c in claims if c["kind"] == k)
    parts = [] if layer is None else [f"Layer {layer} state."]
    for k in KINDS:
        cs = [c for c in claims if c["kind"] == k]
        if cs:
            s = HEADS[k] + "; ".join(c["text"] for c in cs) + "."
            parts.append(s[0].upper() + s[1:])
    return " ".join(parts)


def template_text(v, fields=KINDS, **kw):
    return render(template_claims(v, fields, **kw), v["layer"])


def lens_text(v, k=LENS_K):
    """The "logit lens only" baseline: the lens' top-k tokens and nothing else."""
    return render(template_claims(v, ("lens",), n_lens=k), v["layer"])


def template_draws(v, n, rng):
    """n template explanations of the views [(text, claims, style)] for best-of-n without an LLM: the full template,
    then random subsets of its fields (always with the lens) in random styles."""
    cl = template_claims(v)
    out = [(render(cl, v["layer"]), cl, "list")]
    opt = [k for k in KINDS if k != "lens"]
    while len(out) < n:
        keep = ["lens"] + [k for k in opt if rng.random() < 0.5]
        cl = template_claims(v, keep, n_lens=int(rng.integers(1, LENS_K + 1)), n_neurons=int(rng.integers(1, 4)))
        style = STYLES[int(rng.integers(0, len(STYLES)))]
        out.append((render(cl, v["layer"], style), cl, style))
    return out[:n]


def template_samples(v, n, rng):
    return [t for t, _, _ in template_draws(v, n, rng)]


def flip_claim(c, rng, random_token, n_units=None):
    """A minimally changed, contradicting version of one claim (the template's flip)."""
    c = dict(c)
    k = c["kind"]
    if k in ("lens", "tuned"):
        c["token"] = random_token(exclude={c["token"]})
    elif k == "neuron":
        head, _, u = c["unit"][:-1].rpartition(".")
        pole = c["unit"][-1]
        if u[:1] in "xy":
            c["unit"] = f"{head}.{u[0]}{int(rng.integers(0, 64))}{pole}"
        else:
            c["unit"] = f"{head}.{(int(u) + int(rng.integers(1, max(2, n_units or 64)))) % max(2, n_units or 64)}{pole}"
        if c.get("top") is not None:
            c["top"] = random_token(exclude={c["top"]})
    elif k == "feature":
        c["id"] = int(c["id"]) + int(rng.integers(1, 64))
        if c.get("top") is not None:
            c["top"] = random_token(exclude={c["top"]})
    elif k == "norm":
        c["level"] = {"high": "low", "low": "high", "typical": "high"}[c["level"]]
        c["ratio"] = 0.5 if c["level"] == "low" else 2.0
    elif k == "attention":
        c["back"] = int(c["back"]) + int(rng.integers(2, 6))
    c["text"] = claim_text(c)
    return c


def token_sampler(pieces, vocab, rng):
    def random_token(exclude=()):
        for _ in range(100):
            s = str(pieces([int(rng.integers(0, vocab))])[0]) if pieces else f"#{int(rng.integers(0, vocab))}"
            if s not in exclude and s.strip():
                return s
        return "zzz"
    return random_token


def template_flips(claims, layer, pieces, vocab, k=3, seed=0, n_units=None, style="list"):
    """[{claim, variants: k full explanations with that claim flipped}] for the grounding check (offline)."""
    rng = np.random.default_rng(seed)
    rt = token_sampler(pieces, vocab, rng)
    out = []
    for i, c in enumerate(claims):
        variants = []
        for _ in range(k):
            cs = list(claims)
            cs[i] = flip_claim(c, rng, rt, n_units)
            variants.append(render(cs, layer, style))
        out.append({"claim": c["text"], "kind": c["kind"], "variants": variants})
    return out


# ------------------------------------------------------------------ the reconstructor

def ridge(X, Y, lam):
    """argmin_W |Y - X W|^2 + lam N |W|^2 (X centered, no intercept) in closed form: the primal (X'X + lam N I)^-1 X'Y
    when X has fewer columns than rows, else the dual X' (X X' + lam N I)^-1 Y (the same W)."""
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    N, F = X.shape
    r = lam * N
    if F <= N:
        return np.linalg.solve(X.T @ X + r * np.eye(F), X.T @ Y)
    return X.T @ np.linalg.solve(X @ X.T + r * np.eye(N), Y)


class _Adam:
    def __init__(self, params, lr):
        self.lr, self.t = lr, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            params[k] -= self.lr * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)


def mlp_fit(X, Y, Xv=None, Yv=None, hidden=256, steps=2000, lr=1e-3, wd=1e-4, batch=128, seed=0):
    """A 2-layer ReLU MLP X -> Y (MSE, Adam, weight decay), early-stopped on (Xv, Yv) when given."""
    rng = np.random.default_rng(seed)
    F, Do = X.shape[1], Y.shape[1]
    P = {"W1": rng.normal(0, F ** -0.5, (F, hidden)), "b1": np.zeros(hidden),
         "W2": rng.normal(0, hidden ** -0.5, (hidden, Do)) * 0.1, "b2": np.zeros(Do)}
    opt = _Adam(P, lr)
    best, best_P = math.inf, {k: v.copy() for k, v in P.items()}
    for s in range(steps):
        idx = rng.integers(0, len(X), size=min(batch, len(X)))
        x, y = X[idx], Y[idx]
        h = np.maximum(x @ P["W1"] + P["b1"], 0)
        e = (h @ P["W2"] + P["b2"] - y) / len(x)
        gh = (e @ P["W2"].T) * (h > 0)
        opt.step(P, {"W2": h.T @ e + wd * P["W2"], "b2": e.sum(0), "W1": x.T @ gh + wd * P["W1"], "b1": gh.sum(0)})
        if Xv is not None and len(Xv) and (s % 50 == 49 or s == steps - 1):
            err = float(((mlp_apply(P, Xv) - Yv) ** 2).sum())
            if err < best:
                best, best_P = err, {k: v.copy() for k, v in P.items()}
    return best_P if Xv is not None and len(Xv) else P


def mlp_apply(P, X):
    return np.maximum(X @ P["W1"] + P["b1"], 0) @ P["W2"] + P["b2"]


class Reconstructor:
    """The AR: text -> phi(text) -> a. phi: BOS + the text's tokens (at most the model's context) traced by the target
    model; the means over the text's positions of the final residual x[n_layers] and of x[L + 1], and both at the
    last position (4 D features), standardized. Then ridge (closed form, lambda chosen on a validation split) or a
    2-layer MLP. Oracle mode: phi of the true context's ids (the cheating upper bound)."""

    def __init__(self, backend, tok, layer, kind="ridge"):
        self.backend, self.tok, self.layer, self.kind = backend, tok, check_layer(backend, layer), kind
        self.params, self.meta = None, {}
        self._phi = backend.__dict__.setdefault("_nla_phi", {})        # shared by the backend's reconstructors

    def ids_of(self, text):
        n = int(self.backend.info["max_len"])
        return [BOS] + self.tok.encode(str(text))[:n - 1]

    def phi_ids(self, ids):
        key = (self.layer, tuple(int(i) for i in ids))
        if key not in self._phi:
            tr = D.trace(self.backend, list(key[1]))
            xf, xl = np.asarray(tr.x[-1], np.float64), np.asarray(tr.x[self.layer + 1], np.float64)
            body = slice(1, None) if len(key[1]) > 1 else slice(0, None)
            self._phi[key] = np.concatenate([xf[body].mean(0), xl[body].mean(0), xf[-1], xl[-1]])
            if len(self._phi) > 20000:
                self._phi.clear()
        return self._phi[key]

    def phi(self, texts=None, ids_list=None):
        rows = [self.phi_ids(self.ids_of(t)) for t in texts] if texts is not None else [self.phi_ids(i) for i in ids_list]
        return np.stack(rows)

    def _std(self, Phi):
        return (Phi - self.params["mu"]) / self.params["sd"]

    def fit(self, Phi, A, groups=None, lam=None, seed=0, **mlp_kw):
        """Fit on features Phi (N, F) and targets A (N, D); groups: a held-out-for-validation mask (else a random
        fifth) for lambda / early stopping. Returns self (meta: lam, val_fve, n)."""
        Phi, A = np.asarray(Phi, np.float64), np.asarray(A, np.float64)
        # centered, and scaled per block of D features (one scale per pooled residual), not per feature: a feature
        # that barely varies in training (e.g. the last position, mostly the same token) would otherwise be blown up
        # and make the AR fragile to any text unlike its training texts
        mu = Phi.mean(0)
        nb = max(1, Phi.shape[1] // max(1, int(self.backend.info["dim"]))) if hasattr(self, "backend") else 1
        sd = np.concatenate([np.full(len(c), np.sqrt((c ** 2).mean()) + 1e-6)
                             for c in np.array_split((Phi - mu).T, nb)])
        a_mu = A.mean(0)
        self.params = {"mu": mu, "sd": sd, "a_mu": a_mu}
        X, Y = (Phi - mu) / sd, A - a_mu
        val = np.asarray(groups, bool) if groups is not None else np.random.default_rng(seed).random(len(X)) < 0.2
        if val.all() or not val.any() or len(X) < 10:
            val = np.zeros(len(X), bool)
        tr = ~val
        if self.kind == "ridge":
            if lam is None and val.any():
                scores = {}
                for l in LAMBDAS:
                    W = ridge(X[tr] - X[tr].mean(0), Y[tr] - Y[tr].mean(0), l)
                    pred = (X[val] - X[tr].mean(0)) @ W + Y[tr].mean(0)
                    scores[l] = fve(pred + a_mu, A[val], a_mu)
                lam = max(scores, key=scores.get)
                self.meta["val_fve"] = scores[lam]
                self.meta["lambdas"] = {str(k): v for k, v in scores.items()}
            lam = 1.0 if lam is None else float(lam)
            self.params["W"] = ridge(X, Y, lam)
            self.meta["lam"] = lam
        elif self.kind == "mlp":
            s = float(np.sqrt((Y ** 2).mean())) or 1.0
            P = mlp_fit(X[tr], Y[tr] / s, X[val], Y[val] / s, seed=seed, **mlp_kw)
            if val.any():
                self.meta["val_fve"] = fve(mlp_apply(P, X[val]) * s + a_mu, A[val], a_mu)
            self.params.update({k: v for k, v in P.items()}, y_scale=np.array(s))
        else:
            raise ValueError(f"kind: ridge or mlp, not {self.kind!r}")
        self.meta.update(n=len(X), kind=self.kind, layer=self.layer, features=int(X.shape[1]))
        return self

    def predict_phi(self, Phi):
        X = self._std(np.atleast_2d(Phi))
        if self.kind == "ridge":
            return X @ self.params["W"] + self.params["a_mu"]
        P = {k: self.params[k] for k in ("W1", "b1", "W2", "b2")}
        return mlp_apply(P, X) * float(self.params["y_scale"]) + self.params["a_mu"]

    def predict(self, texts):
        return self.predict_phi(self.phi(texts))

    def score(self, texts, a, mean):
        """Per text the FVE of its reconstruction of a ((D,): the same target for every text, or (N, D))."""
        A = np.asarray(a, np.float64)
        A = np.broadcast_to(A, (len(texts), A.shape[-1])) if A.ndim == 1 else A
        return fve(self.predict(texts), A, mean, rows=True)

    def save(self, model_path, extra=None):
        nla_dir(model_path, make=True)
        meta = {**self.meta, **(extra or {}), "model": Path(model_path).name, "time": time.time()}
        arrays = {k: np.asarray(v) for k, v in self.params.items()}
        p = recon_path(model_path, self.layer)
        np.savez(p, meta=np.array(json.dumps(meta)), **arrays)
        shutil.copyfile(p, recon_path(model_path))
        self.meta = meta
        return p

    @classmethod
    def load(cls, model_path, layer, backend, tok):
        """The saved AR of a layer (None: there is none)."""
        for p in (recon_path(model_path, layer), recon_path(model_path)):
            if p.exists():
                with np.load(p) as z:
                    meta = json.loads(str(z["meta"]))
                    if int(meta.get("layer", -1)) != int(layer):
                        continue
                    r = cls(backend, tok, layer, meta.get("kind", "ridge"))
                    r.params = {k: z[k] for k in z.files if k != "meta"}
                    r.meta = meta
                    return r
        return None


# ------------------------------------------------------------------ explanations.jsonl

def explanation_row(ids, pos, layer, explanation, fve_value, source, views_=None, best=None):
    r = {"ids": [int(i) for i in ids], "pos": int(pos), "layer": int(layer), "explanation": str(explanation),
         "fve": None if fve_value is None or not math.isfinite(fve_value) else float(fve_value),
         "source": str(source), "time": time.time()}
    if views_ is not None:
        r["views"] = views_
    if best is not None:
        r["best"] = bool(best)
    return r


_file_lock = threading.Lock()


def append_explanations(model_path, rows):
    f = nla_dir(model_path, make=True) / EXPLANATIONS
    with _file_lock, open(f, "a") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return f


def read_explanations(model_path, layer=None, source=None):
    f = nla_dir(model_path) / EXPLANATIONS
    out = []
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not isinstance(r, dict) or "ids" not in r or "explanation" not in r:
                continue
            if layer is not None and int(r.get("layer", -1)) != int(layer):
                continue
            if source is not None and r.get("source") not in ((source,) if isinstance(source, str) else source):
                continue
            out.append(r)
    return out


class Targets:
    """The activations of explanations.jsonl's rows, traced once per context (a = trace(ids).x[L + 1][pos]: the
    model is causal, so the context up to t gives the window's own activation)."""

    def __init__(self, backend, layer):
        self.backend, self.layer, self.cache = backend, layer, {}

    def __call__(self, ids, pos):
        key = (tuple(int(i) for i in ids), int(pos))
        if key not in self.cache:
            tr = D.trace(self.backend, list(key[0]))
            self.cache[key] = np.asarray(tr.x[self.layer + 1][key[1]], np.float64)
        return self.cache[key]


# ------------------------------------------------------------------ the verbalizer (prompted, best-of-n)

SYSTEM = ("You are the activation verbalizer of a natural language autoencoder for a small ternary transformer. You see "
          "only views of ONE residual-stream activation (never the text the model was reading). A separate "
          "reconstructor will read your explanation and try to rebuild the activation from it, so be specific and "
          "concrete: name the tokens, units and features you rely on. Do not use tools unless a view is missing.")
PROMPT = """Here are views of one activation: the residual stream after layer {layer} (of {n_layers}) at one position.

<activation_views>
{views}
</activation_views>

Fields: logit_lens / tuned_lens = the next-token distribution read from this activation; norm = its size vs the layer's \
typical (of_median, percentile) and its distance from the layer mean in units of the variance; features = sparse \
dictionary features of this activation; neurons = the strongest FFN unit poles at this position at layers <= {layer} \
(unit mlp.L.U+ / -, the tokens the pole promotes, its share of its maximum); attention (if present) = how many tokens \
back each head looks (offsets only).

In at most {words} words, explain what this activation represents and what the model is about to do. Say only what \
these views support: name the tokens, units and features they show, and do not guess at the surrounding text or topic \
(no "likely completing ..." or "the context is ..." unless a view says so); each claim will be tested by flipping it. \
Plain text, one paragraph, no preamble."""
FLIP_PROMPT = """An explanation of one activation of a small transformer:

<explanation_under_audit>
{explanation}
</explanation_under_audit>

Split it into its atomic, checkable claims (at most {k}). For each claim write a variant of the WHOLE explanation \
with a minimal edit that makes that one claim false (swap the specific token, unit, number or direction for a \
different specific one) and leaves every other word unchanged. Answer with JSON only: \
{{"claims": [{{"claim": "...", "variant": "..."}}]}}"""


def clip_words(text, n=MAX_WORDS):
    w = str(text).strip().split()
    return " ".join(w[:n]) + ("…" if len(w) > n else "")


class Verbalizer:
    """`claude -p` (as chat/claude.py runs it): argv list, no shell, only the inspector's MCP tools allowed (and here
    rarely needed), `--permission-mode dontAsk`. url: a chat server whose inspector tools to attach (else no MCP
    server at all). n samples run in parallel (at most `parallel` processes)."""

    def __init__(self, command=None, model=None, timeout=180.0, url=None, parallel=4):
        from chat import claude as C
        self.C = C
        self.command = list(command or [shutil.which("claude") or "claude"])
        self.model, self.timeout, self.url, self.parallel = model, timeout, url, parallel
        self.dir = Path(tempfile.mkdtemp(prefix="ternchat-nla-"))
        servers = {}
        if url:
            servers[C.SERVER] = {"command": sys.executable, "args": ["-m", "lens.mcp_server", "--url", url],
                                 "env": {"PYTHONPATH": str(C.ROOT)}}
        self.mcp_config = self.dir / "mcp.json"
        self.mcp_config.write_text(json.dumps({"mcpServers": servers}))

    def argv(self, prompt):
        C = self.C
        a = [*self.command, "-p", prompt, "--output-format", "stream-json", "--verbose",
             "--mcp-config", str(self.mcp_config), "--strict-mcp-config", "--tools", "", "--allowedTools", C.ALLOWED,
             "--disallowedTools", ",".join(C.DENIED), "--permission-mode", "dontAsk", "--append-system-prompt", SYSTEM]
        return a + (["--model", self.model] if self.model else [])

    def ask(self, prompt):
        """One run: the result's text (RuntimeError on failure or timeout)."""
        env = {k: v for k, v in os.environ.items() if k not in self.C.PARENT_SESSION_ENV}
        if self.url:
            env["TERNCHAT_URL"] = self.url
        try:
            p = subprocess.run(self.argv(prompt), stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
                               cwd=self.dir, env=env, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"claude timed out after {self.timeout:.0f} s") from None
        except OSError as e:
            raise RuntimeError(f"could not start {self.command[0]}: {e}") from None
        result, texts = None, []
        for line in p.stdout.splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("type") == "result":
                result = ev
            elif ev.get("type") == "assistant":
                texts += [b.get("text", "") for b in (ev.get("message") or {}).get("content") or [] if b.get("type") == "text"]
        if p.returncode or (result and result.get("is_error")):
            raise RuntimeError(f"claude failed (code {p.returncode}): {(result or {}).get('result') or p.stderr[-400:]}")
        text = (result or {}).get("result") or (texts[-1] if texts else "")
        if not text.strip():
            raise RuntimeError("claude gave no answer")
        return text.strip()

    def sample(self, v, n):
        prompt = PROMPT.format(layer=v["layer"], n_layers=v["n_layers"], views=json.dumps(v, ensure_ascii=False),
                               words=MAX_WORDS)
        with ThreadPoolExecutor(max_workers=max(1, min(n, self.parallel))) as ex:
            return [clip_words(t) for t in ex.map(lambda _: self.ask(prompt), range(n))]

    def flips(self, explanation, k=6):
        """[{claim, variants: [one variant]}] from Claude (the online grounding check)."""
        text = self.ask(FLIP_PROMPT.format(explanation=explanation, k=k))
        s, e = text.find("{"), text.rfind("}")
        try:
            claims = json.loads(text[s:e + 1])["claims"]
        except (ValueError, KeyError, TypeError):
            raise RuntimeError(f"the flip answer is not JSON: {text[:200]!r}") from None
        return [{"claim": str(c["claim"]), "kind": "claim", "variants": [str(c["variant"])]}
                for c in claims[:k] if isinstance(c, dict) and c.get("claim") and c.get("variant")]


# ------------------------------------------------------------------ the NLA of one model and layer

class NLA:
    """A model's NLA at one layer: its statistics, its AR, the views, verbalizing and grounding."""

    def __init__(self, backend, tok, layer, model_path=None):
        self.backend, self.tok, self.layer = backend, tok, check_layer(backend, layer)
        self.path = model_path or backend.info.get("path")
        if not self.path:
            raise ValueError("the model has no path: the NLA files live next to it")
        self.vocab = int(backend.info["vocab"])
        self._recon, self._stats, self._key = None, None, None
        self.verbalizer = None              # a Verbalizer, else templates (offline)

    def reload(self):
        """The statistics and the AR from disk, reread when their files change."""
        files = (stats_path(self.path, self.layer), recon_path(self.path, self.layer), recon_path(self.path))
        key = tuple(f.stat().st_mtime_ns if f.exists() else None for f in files)
        if key != self._key:
            self._key = key
            try:
                self._stats = load_stats(self.path, self.layer)
            except FileNotFoundError:
                self._stats = None
            self._recon = Reconstructor.load(self.path, self.layer, self.backend, self.tok)
        return self

    @property
    def stats(self):
        return self.reload()._stats

    @property
    def recon(self):
        return self.reload()._recon

    def views(self, trace, pos, **kw):
        return views(self.backend, trace, self.layer, pos, self.tok.pieces, stats=self.stats, **kw)

    def n_units(self):
        from . import neurons as N
        return N.width(self.backend)

    def score(self, texts, a):
        r, st = self.recon, self.stats
        if r is None or st is None:
            return [None] * len(texts)
        return [float(x) for x in r.score(texts, a, st["mean"])]

    def noise_floor(self, explanation, a, k=NULL_K):
        """The FVE spread of null edits: k copies of the explanation with a different filler word in front
        ("(note) ...", "(aside) ...": in front, so the text's last position, which the AR reads, stays the same),
        which no claim is about. Its standard deviation is how much the AR's score moves when an irrelevant word
        changes."""
        f = self.score([f"({w}) {explanation}" for w in FILLERS[:k]], a)
        return float(np.std(f, ddof=1)) if k > 1 else 0.0

    def ground(self, explanation, a, claims, threshold=None, null_k=NULL_K):
        """The flip audit: per claim the FVE of its variants and the drop (the explanation's FVE minus their mean);
        grounded when the drop is at least the threshold: by default max(GROUND_MIN, GROUND_REL |FVE|), and with
        null_k > 1 also 2 sigma sqrt(1 + 1/k), sigma the noise floor of null_k null edits (noise_floor), k the claim's
        variants. {fve, sigma, claims: [...], grounded_fraction} (None without an AR)."""
        if self.recon is None or self.stats is None or not claims:
            return None
        texts = [explanation] + [t for c in claims for t in c["variants"]]
        f = self.score(texts, a)
        sigma = self.noise_floor(explanation, a, null_k) if threshold is None and null_k > 1 else 0.0
        f0, i, out = f[0], 1, []
        for c in claims:
            fs = f[i:i + len(c["variants"])]
            i += len(c["variants"])
            drop = f0 - float(np.mean(fs))
            th = threshold if threshold is not None else \
                max(GROUND_MIN, GROUND_REL * abs(f0), 2 * sigma * math.sqrt(1 + 1 / len(fs)))
            out.append({"claim": c["claim"], "kind": c.get("kind"), "variants": c["variants"],
                        "fve_flipped": [round(x, 5) for x in fs], "drop": round(drop, 5), "threshold": round(th, 5),
                        "grounded": drop >= th})
        return {"fve": f0, "sigma": sigma, "threshold": max(c["threshold"] for c in out), "claims": out,
                "grounded_fraction": sum(c["grounded"] for c in out) / len(out)}

    def template_grounding(self, v, a, k=3, seed=0, claims=None, threshold=None, style="list"):
        claims = claims if claims is not None else template_claims(v)
        text = render(claims, v["layer"], style)
        fl = template_flips(claims, v["layer"], self.tok.pieces, self.vocab, k, seed, self.n_units(), style)
        return self.ground(text, a, fl, threshold)

    def explain(self, trace, pos, n=4, offline=None, append=True, ground=True, seed=None, attention=False):
        """Verbalize the activation at pos (n samples: Claude, or templates offline), score each by the AR, keep the
        best, append all to explanations.jsonl; with ground, the flip audit of the best. -> a JSON-able dict."""
        offline = self.verbalizer is None if offline is None else offline
        v = self.views(trace, pos, attention=attention)
        a = np.asarray(trace.x[self.layer + 1][pos], np.float64)
        rng = np.random.default_rng(seed if seed is not None else int(time.time() * 1000) % (1 << 31))
        t0 = time.time()
        draws = template_draws(v, n, rng) if offline else None
        texts = [t for t, _, _ in draws] if offline else self.verbalizer.sample(v, n)
        fs = self.score(texts, a)
        best = int(np.argmax([-math.inf if f is None else f for f in fs])) if texts else None
        source = "template" if offline else "claude"
        if append:
            ids = list(trace.ids[:pos + 1])
            append_explanations(self.path, [explanation_row(ids, pos, self.layer, t, f, source, v, i == best)
                                            for i, (t, f) in enumerate(zip(texts, fs))])
        out = {"layer": self.layer, "pos": int(pos), "mode": source, "views": v,
               "explanations": [{"text": t, "fve": f} for t, f in zip(texts, fs)], "best": best,
               "ms": int((time.time() - t0) * 1000), "reconstructor": self.recon.meta if self.recon else None}
        if self.recon is None or self.stats is None:
            out["hint"] = (f"no reconstructor for layer {self.layer} yet: `uv run python -m lens.nla bootstrap --model "
                           f"{self.path} --layer {self.layer} --text FILE` (FVE needs it)")
        if ground and best is not None and self.recon is not None:
            if offline:
                # the best template's own claims in its own style, each flipped 3 ways
                _, cl, style = draws[best]
                g = self.template_grounding(v, a, seed=int(rng.integers(1 << 30)), claims=cl, style=style)
            else:
                try:
                    g = self.ground(texts[best], a, self.verbalizer.flips(texts[best]))
                except RuntimeError as e:
                    g = {"error": str(e)}
            out["grounding"] = g
        return out


def verbalize(backend, trace, layer, pos, n=4, *, tok, verbalizer=None, offline=None, append=True, ground=False,
              seed=None):
    """verbalize(model, trace, layer, pos, n): n explanations of the activation (Claude when a Verbalizer is given,
    else templates), each scored by the model's AR, the best kept and all appended to explanations.jsonl."""
    N = NLA(backend, tok, layer)
    N.verbalizer = verbalizer
    return N.explain(trace, pos, n, offline=offline, append=append, ground=ground, seed=seed)


# ------------------------------------------------------------------ bootstrap, fit, evaluate

def bootstrap(N, windows, positions="sample:8", variants=2, kind="ridge", seed=0, log=print):
    """Statistics over every position of the windows, template explanations of sampled positions appended to
    explanations.jsonl (source "template"), and the AR fit on the training split. -> the fit's report."""
    _, _, A = collect_targets(N.backend, windows, N.layer, "all")
    save_stats(N.path, N.layer, compute_stats(A), {"windows": len(windows)})
    log(f"stats: layer {N.layer}, {len(A)} activations, var {compute_stats(A)['var']:.4g}")
    rng = np.random.default_rng(seed)
    have = {(tuple(r["ids"]), r["explanation"]) for r in read_explanations(N.path, N.layer, "template")}
    rows = []
    for w, tr, t in iter_targets(N.backend, windows, N.layer, positions, seed):
        v = N.views(tr, t)
        for text in template_samples(v, variants, rng):
            if (tuple(w[:t + 1]), text) not in have:
                rows.append(explanation_row(w[:t + 1], t, N.layer, text, None, "template"))
    append_explanations(N.path, rows)
    log(f"templates: {len(rows)} explanations appended")
    return fit(N, kind=kind, seed=seed, log=log)


def fit(N, kind="ridge", sources=None, seed=0, log=print):
    """Refit the AR on every explanation of the layer in the training split (all sources, or `sources`)."""
    rows = [r for r in read_explanations(N.path, N.layer, sources) if not is_heldout(r["ids"])]
    if len(rows) < 4:
        raise ValueError(f"only {len(rows)} training explanations for layer {N.layer}: bootstrap first")
    tg = Targets(N.backend, N.layer)
    R = Reconstructor(N.backend, N.tok, N.layer, kind)
    Phi = R.phi([r["explanation"] for r in rows])
    A = np.stack([tg(r["ids"], r["pos"]) for r in rows])
    val = np.array([zlib.crc32(",".join(map(str, r["ids"][:SPLIT_KEY])).encode()) % HELDOUT_MOD == 1 for r in rows])
    R.fit(Phi, A, groups=val, seed=seed)
    src = {}
    for r in rows:
        src[r.get("source")] = src.get(r.get("source"), 0) + 1
    p = R.save(N.path, {"sources": src})
    N._key = None
    log(f"reconstructor ({kind}, layer {N.layer}): {len(rows)} training explanations {src}, "
        f"validation FVE {R.meta.get('val_fve', float('nan')):.3f} -> {p}")
    return R.meta


def _views_of(N, ids, pos, cache):
    key = (tuple(ids), int(pos))
    if key not in cache:
        tr = D.trace(N.backend, list(ids))
        cache[key] = (N.views(tr, pos), np.asarray(tr.x[N.layer + 1][pos], np.float64))
    return cache[key]


def evaluate(N, ground_n=16, verbalizer=None, seed=0, log=print, save=True):
    """Held-out FVE of the AR per explanation source, with baselines fit on the same training targets:
    mean (0), logit lens only, template-from-views and the oracle (phi of the TRUE context: cheating, the leak
    upper bound); Claude's numbers on the targets it verbalized, with the other methods on the same targets; and the
    grounded-claim fraction of held-out template explanations (and of Claude's best, with a verbalizer)."""
    st = N.stats
    R = N.recon
    if st is None or R is None:
        raise ValueError("no statistics / reconstructor: bootstrap first")
    rows = read_explanations(N.path, N.layer)
    train_t = {(tuple(r["ids"]), r["pos"]) for r in rows if not is_heldout(r["ids"])}
    held_t = sorted({(tuple(r["ids"]), r["pos"]) for r in rows if is_heldout(r["ids"])})
    if not held_t:
        raise ValueError("no held-out targets: bootstrap with more windows")
    cache = {}
    vv = lambda k: _views_of(N, k[0], k[1], cache)
    mean = st["mean"]
    A_held = np.stack([vv(k)[1] for k in held_t])
    train_l = sorted(train_t)
    A_train = np.stack([vv(k)[1] for k in train_l])
    out = {"model": Path(N.path).name, "layer": N.layer, "n_train_targets": len(train_l), "n_heldout": len(held_t),
           "reconstructor": R.meta, "time": time.time(), "fve": {}, "fve_pooled": {}}

    def report(name, pred, A=A_held):
        out["fve"][name] = fve(pred, A, mean)
        out["fve_pooled"][name] = fve_pooled(pred, A, mean)
        log(f"  {name:<34} FVE {out['fve'][name]:7.3f}   pooled {out['fve_pooled'][name]:7.3f}")

    log(f"layer {N.layer}: {len(train_l)} training targets, {len(held_t)} held-out")
    report("mean", np.broadcast_to(mean, A_held.shape))
    for name, text_of in (("logit lens only", lens_text), ("template (own AR)", template_text)):
        B = Reconstructor(N.backend, N.tok, N.layer)
        B.fit(B.phi([text_of(vv(k)[0]) for k in train_l]), A_train)
        report(name, B.predict([text_of(vv(k)[0]) for k in held_t]))
    O = Reconstructor(N.backend, N.tok, N.layer)
    O.fit(O.phi(ids_list=[k[0] for k in train_l]), A_train)
    report("oracle: true context (cheating)", O.predict_phi(O.phi(ids_list=[k[0] for k in held_t])))
    # the AR itself on the stored explanations of held-out targets, per source
    by = {}
    for r in rows:
        if is_heldout(r["ids"]):
            by.setdefault(r.get("source"), {}).setdefault((tuple(r["ids"]), r["pos"]), []).append(r)
    for src, groups in sorted(by.items(), key=lambda kv: str(kv[0])):
        keys = sorted(groups)
        A = np.stack([vv(k)[1] for k in keys])
        texts = [[r["explanation"] for r in groups[k]] for k in keys]
        F = [R.score(ts, A[i], mean) for i, ts in enumerate(texts)]
        allf = np.concatenate(F)
        out["fve"][f"AR: {src} (every sample)"] = float(allf.mean())
        out["fve"][f"AR: {src} (best of n)"] = float(np.mean([f.max() for f in F]))
        out.setdefault("counts", {})[str(src)] = {"targets": len(keys), "explanations": len(allf)}
        log(f"  AR: {src:<29} FVE {allf.mean():7.3f} (every sample), {np.mean([f.max() for f in F]):.3f} "
            f"(best of n) over {len(keys)} targets, {len(allf)} explanations")
        if src not in ("template", None) and len(keys):
            sub = {}
            sub["template (AR)"] = fve(R.predict([template_text(vv(k)[0]) for k in keys]), A, mean)
            sub["oracle (cheating)"] = fve(O.predict_phi(O.phi(ids_list=[k[0] for k in keys])), A, mean)
            sub[f"{src} (every sample)"] = float(allf.mean())
            sub[f"{src} (best of n)"] = float(np.mean([f.max() for f in F]))
            out.setdefault("same_targets", {})[str(src)] = sub
            log(f"    on the same {len(keys)} targets: " + ", ".join(f"{k} {v:.3f}" for k, v in sub.items()))
    # grounding: held-out template explanations (offline flips), and Claude's best with a verbalizer
    rng = np.random.default_rng(seed)
    pick = [held_t[i] for i in rng.permutation(len(held_t))[:ground_n]]
    G, kinds = [], {}
    for k in pick:
        v, a = vv(k)
        g = N.template_grounding(v, a, seed=int(rng.integers(1 << 30)))
        if g:
            G.append(g["grounded_fraction"])
            for c in g["claims"]:
                kinds.setdefault(c["kind"], []).append(c["grounded"])
    if G:
        out["grounding"] = {"template": {"explanations": len(G), "grounded_fraction": float(np.mean(G)),
                                         "by_kind": {k: float(np.mean(x)) for k, x in kinds.items()},
                                         "threshold": f"max({GROUND_MIN}, {GROUND_REL} |FVE|)"}}
        log(f"  grounding (template, {len(G)} held-out): grounded fraction {np.mean(G):.2f}; by kind " +
            ", ".join(f"{k} {np.mean(x):.2f}" for k, x in kinds.items()))
    if verbalizer is not None and "claude" in by:
        CG = []
        for k in sorted(by["claude"])[:ground_n]:
            rs = by["claude"][k]
            best = max(rs, key=lambda r: -math.inf if r.get("fve") is None else r["fve"])
            try:
                g = N.ground(best["explanation"], vv(k)[1], verbalizer.flips(best["explanation"]))
            except RuntimeError as e:
                log(f"  grounding (claude): {e}")
                continue
            if g:
                CG.append(g)
        if CG:
            out.setdefault("grounding", {})["claude"] = {
                "explanations": len(CG), "grounded_fraction": float(np.mean([g["grounded_fraction"] for g in CG])),
                "examples": [{"claims": [(c["claim"], c["drop"], c["grounded"]) for c in g["claims"]]} for g in CG[:3]]}
            log(f"  grounding (claude, {len(CG)} best-of-n): grounded fraction "
                f"{out['grounding']['claude']['grounded_fraction']:.2f}")
    if save:
        eval_path(N.path, N.layer).write_text(json.dumps(out, indent=1))
    return out


def load_eval(model_path, layer):
    p = eval_path(model_path, layer)
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ the server (chat/server.py)

def of(chat, model, layer):
    """The chat server's NLA of a model and layer (one per pair, kept)."""
    name = model or chat.default
    backend = chat.get(name)
    with _cache_lock:
        store = chat.__dict__.setdefault("_nla", {})
        key = (name, int(layer))
        if key not in store:
            store[key] = NLA(backend, chat.tok, int(layer))
        N = store[key]
    if chat.claude is not None and N.verbalizer is None:
        N.verbalizer = Verbalizer(chat.claude.command, chat.claude.model, url=chat.claude.url)
    return N


_busy = threading.Lock()


def api_explain(chat, body):
    """POST /api/nla/explain {trace, pos, layer, n, offline?}: explanations, their FVE, the best, its grounding."""
    rec = chat.traced(str(body.get("trace", "")))
    tr = rec["trace"]
    layer = body.get("layer")
    layer = tr.n_layers - 1 if layer in (None, "") else int(layer)
    pos = int(body.get("pos", len(tr.ids) - 1))
    if not 0 <= pos < len(tr.ids):
        raise IndexError(f"position {pos} of {len(tr.ids)}")
    n = max(1, min(int(body.get("n") or 4), 8))
    N = of(chat, rec["model"], layer)
    offline = bool(body.get("offline")) or N.verbalizer is None
    if not offline and not _busy.acquire(blocking=False):
        raise ValueError("the verbalizer is busy with another activation: wait")
    try:
        out = N.explain(tr, pos, n, offline=offline, ground=body.get("ground", True) is not False,
                        attention=bool(body.get("attention")))
    except RuntimeError as e:
        raise ValueError(str(e)) from None
    finally:
        if not offline:
            _busy.release()
    out["trace"] = rec.get("trace_id") or body.get("trace")
    out["model"] = rec["model"]
    ev = load_eval(N.path, layer)
    out["baselines"] = {k: ev["fve"][k] for k in ev["fve"]} if ev else None
    return out


def api_status(chat, q):
    """GET /api/nla?model&layer: per layer what exists (statistics, the AR and its fit, the evaluation), and the
    explanations stored by source."""
    name = q.get("model") or chat.default
    backend = chat.get(name)
    path = backend.info.get("path")
    n = int(backend.info["layers"])
    rows = read_explanations(path) if path else []
    layers = []
    for l in range(n):
        st = stats_path(path, l).exists() if path else False
        r = None
        if path and recon_path(path, l).exists():
            with np.load(recon_path(path, l)) as z:
                r = json.loads(str(z["meta"]))
        cnt = {}
        for x in rows:
            if int(x.get("layer", -1)) == l:
                cnt[x.get("source")] = cnt.get(x.get("source"), 0) + 1
        layers.append({"layer": l, "stats": st, "reconstructor": r, "explanations": cnt,
                       "eval": load_eval(path, l) if path else None})
    want = q.get("layer")
    out = {"model": name, "path": str(nla_dir(path)) if path else None, "n_layers": n, "claude": chat.claude is not None,
           "layers": layers if want in (None, "") else [layers[check_layer(backend, int(want))]]}
    if not any(L["reconstructor"] for L in layers):
        out["hint"] = (f"no reconstructor yet: `uv run python -m lens.nla bootstrap --model {path} --layer L --text FILE`")
    return out


# ------------------------------------------------------------------ the CLI

def _setup(a):
    from chat.engine import open_backend, run_tokenizer
    from .explain import make_windows
    from ternary.paths import ROOT
    from ternary.tokens import Tokenizer
    backend = open_backend("ref", a.model)
    tok = Tokenizer(a.tokenizer or run_tokenizer(a.model) or ROOT / "data" / "tokenizer.json")
    T = min(a.len, int(backend.info["max_len"]))
    windows, src = make_windows(tok, a.text, a.corpus, a.windows, T, a.seed)
    layer = a.layer if a.layer is not None else int(backend.info["layers"]) - 1
    return NLA(backend, tok, layer, a.model), windows, src


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m lens.nla", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    cmds = {"stats": "the layer's mean activation and variance (nla/stats.L{L}.npz)",
            "collect": "the targets of the windows (nla/targets.L{L}.npz: ids, pos, A)",
            "bootstrap": "stats + template explanations + fit the AR",
            "verbalize": "explain a batch of held-out positions (Claude, or --offline templates), best of --n",
            "fit": "refit the AR on every stored explanation of the layer (training split)",
            "eval": "held-out FVE with baselines, and the grounded-claim fraction"}
    for c, h in cmds.items():
        s = sub.add_parser(c, help=h)
        s.add_argument("--model", required=True)
        s.add_argument("--layer", type=int, default=None, help="default: the last layer")
        s.add_argument("--tokenizer", default=None)
        s.add_argument("--text", help="a text file: windows of its tokens")
        s.add_argument("--corpus", help="a prepared corpus (tinystories, data/<name>)")
        s.add_argument("--windows", type=int, default=64)
        s.add_argument("--len", type=int, default=64, help="tokens per window (BOS included)")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--kind", default="ridge", choices=["ridge", "mlp"], help="the AR")
    sub.choices["collect"].add_argument("--positions", default="all", help="all or sample:k (per window)")
    sub.choices["bootstrap"].add_argument("--positions", default="sample:8", help="explained positions per window")
    sub.choices["bootstrap"].add_argument("--variants", type=int, default=2, help="template explanations per position")
    v = sub.choices["verbalize"]
    v.add_argument("--n", type=int, default=4, help="samples per position (best of n)")
    v.add_argument("--count", type=int, default=8, help="positions")
    v.add_argument("--offline", action="store_true", help="templates instead of Claude")
    v.add_argument("--split", default="heldout", choices=["heldout", "train", "any"])
    for c in ("verbalize", "eval"):
        sub.choices[c].add_argument("--claude-model", default=None)
        sub.choices[c].add_argument("--claude-cmd", default=None, help="the claude executable (default: on PATH)")
    sub.choices["eval"].add_argument("--ground", type=int, default=16, help="held-out explanations to flip-audit")
    sub.choices["eval"].add_argument("--claude", action="store_true", help="flip-audit Claude's explanations with Claude")
    a = p.parse_args(argv)
    N, windows, src = _setup(a)
    need = a.cmd in ("stats", "collect", "bootstrap", "verbalize")
    if need and not windows:
        sys.exit("give --text FILE or --corpus NAME")
    if a.cmd == "stats":
        _, _, A = collect_targets(N.backend, windows, N.layer, "all")
        st = compute_stats(A)
        print(f"layer {N.layer}: n {st['n']}, var {st['var']:.6g}, |mean| {np.linalg.norm(st['mean']):.4g} -> "
              f"{save_stats(N.path, N.layer, st, {'windows': len(windows), 'source': src})}")
    elif a.cmd == "collect":
        ids, pos, A = collect_targets(N.backend, windows, N.layer, a.positions, a.seed)
        T = max(len(i) for i in ids)
        I = np.full((len(ids), T), -1, np.int64)
        for k, i in enumerate(ids):
            I[k, :len(i)] = i
        f = nla_dir(N.path, make=True) / f"targets.L{N.layer}.npz"
        np.savez(f, ids=I, pos=pos, A=A.astype(np.float32), layer=np.array(N.layer))
        print(f"{len(ids)} targets -> {f}")
    elif a.cmd == "bootstrap":
        bootstrap(N, windows, a.positions, a.variants, a.kind, a.seed)
        evaluate(N, ground_n=8)
    elif a.cmd == "fit":
        fit(N, a.kind, seed=a.seed)
    elif a.cmd == "verbalize":
        if not a.offline:
            N.verbalizer = Verbalizer([a.claude_cmd] if a.claude_cmd else None, a.claude_model)
        rng = np.random.default_rng(a.seed + 1)
        cand = [(w, t) for w in windows for t in range(1, len(w))
                if a.split == "any" or is_heldout(w[:t + 1]) == (a.split == "heldout")]
        if not cand:
            sys.exit(f"no {a.split} positions in these windows")
        for i in rng.permutation(len(cand))[:a.count]:
            w, t = cand[i]
            tr = D.trace(N.backend, w)
            r = N.explain(tr, t, a.n, offline=a.offline, ground=False, seed=int(rng.integers(1 << 30)))
            fs = [e["fve"] for e in r["explanations"]]
            b = r["explanations"][r["best"]]
            print(f"pos {t:>3}  FVE " + " ".join("-" if f is None else f"{f:.3f}" for f in fs) +
                  f"  best: {b['text'][:150]!r}")
    elif a.cmd == "eval":
        vb = Verbalizer([a.claude_cmd] if a.claude_cmd else None, a.claude_model) if a.claude else None
        evaluate(N, ground_n=a.ground, verbalizer=vb, seed=a.seed)


if __name__ == "__main__":
    main()
