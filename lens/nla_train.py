"""Trained, cross-model natural language autoencoders (NLA) for the integer models (docs/nla_train.md).

After Anthropic's Natural Language Autoencoders (2026, https://transformer-circuits.pub/2026/nla/): an activation
verbalizer (AV) maps a target model's residual activation to a text explanation, an activation reconstructor (AR) maps
the text back to the activation; the AV is trained with GRPO on the AR's reconstruction (the fraction of variance
explained, FVE), the AR by regression, both warm-started. Our targets (integer ternary transformers / hybrids, d ~
64-768) are too small to verbalize themselves, so this is the cross-model version (as "Universal Activation
Verbalizer", arXiv 2605.25903, and "One Adapter Pair per Model", arXiv 2608.09521): a small open instruct LLM (the
reader, default Qwen2.5-0.5B-Instruct) with

    AV = reader + LoRA_av + an injection adapter: the normalized activation z (D) -> k soft tokens in the reader's
         embedding space (linear, or a 2-layer MLP), put at a placeholder in a fixed prompt; it writes the explanation
    AR = reader + LoRA_ar (one base model, two LoRA sets) reading the explanation; the mean (or last) final hidden
         state -> a linear head -> z_hat (D), denormalized to a_hat

The target a is the residual after layer L at position t (Trace.x[L + 1][t]), in real units. Files live in
<model dir>/nla/ (explanations.jsonl: the NLA-lite records of lens/nla.py, the SFT warm start) and the trained weights
in <model dir>/nla/trained/ (config.json, the LoRA sets, the adapter, the AR head, stats.npz, log.jsonl).

Stages (`python -m lens.nla_train train`):
  1. SFT warm start: AV on (activation -> explanation) cross-entropy, AR on (explanation -> z) MSE. Pairs: the
     explanations.jsonl records of the layer (source "claude" preferred, then the highest fve), topped up with template
     explanations (lens/nla.py's if it has them, else a logit-lens template here).
  2. GRPO on the AV: G samples per activation, reward = FVE(AR(text)) - length penalty - beta * KL(AV || SFT AV),
     group-normalized advantages, the clipped policy-gradient loss on LoRA_av + adapter; the AR keeps regressing on
     the sampled explanations every m steps at a lower rate (the paper's joint optimization) unless --freeze-ar (the
     mitigation of "Train the Model, Not the Reader", arXiv 2607.20379, against private codes).
  3. Evaluation on held-out windows: the AV -> AR round trip's FVE against the mean, template and NLA-lite (Claude)
     baselines, the claim-flip grounding audit, diversity and the degenerate-output rate; to log.jsonl.

    uv run python -m lens.nla_train train --model RUN/step_NNNNN --corpus fineweb-edu --reader Qwen/Qwen2.5-0.5B-Instruct
    uv run python -m lens.nla_train explain --model RUN/step_NNNNN --layer 6 --text "Once upon a time" --pos 3 --n 4

This module holds the pure numpy parts (FVE, GRPO advantages, the clipped objective, the KL estimators, batching, the
adapter's shapes, claim flips, diversity) and the data; the MLX model (nla/mlx_nla.py, with mlx-lm) is a thin layer
on top: the objective functions take `xp` (numpy or mlx.core) and are the ones the trainer differentiates.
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

from ternary.paths import ROOT

NLA_DIR = "nla"
TRAINED = "trained"
NOTES = "explanations.jsonl"
LOG = "log.jsonl"


def nla_dir(model_path):
    p = Path(model_path)
    return (p if p.is_dir() else p.parent) / NLA_DIR


def trained_dir(model_path):
    return nla_dir(model_path) / TRAINED


def mlx_available():
    """MLX and mlx-lm import (Apple Silicon; or `mlx[cpu]` on Linux)."""
    try:
        import mlx.core  # noqa: F401
        import mlx_lm  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


def _nla_lite(name):
    """A function of lens/nla.py (NLA-lite) if that module exists and has it, else None."""
    try:
        from . import nla
    except ImportError:
        return None
    return getattr(nla, name, None)


# ------------------------------------------------------------------ FVE (the contract: lens/nla.py's definition)

def fve_rows(a_hat, a, mean):
    """Per row: 1 - |a - a_hat|^2 / |a - mean|^2 (rows of a, a_hat: (N, D); mean: (D,))."""
    a, a_hat, mean = (np.asarray(v, np.float64) for v in (a, a_hat, mean))
    num = ((a - a_hat) ** 2).sum(-1)
    den = ((a - mean) ** 2).sum(-1)
    return 1.0 - num / np.maximum(den, 1e-30)


def _fve_local(a_hat, a, mean):
    """1 - sum |a - a_hat|^2 / sum |a - mean|^2 over all rows (one vector: the same per vector)."""
    a, a_hat, mean = (np.asarray(v, np.float64) for v in (a, a_hat, mean))
    return float(1.0 - ((a - a_hat) ** 2).sum() / max(((a - mean) ** 2).sum(), 1e-30))


def fve(a_hat, a, mean):
    """The fraction of variance explained over a batch, pooled (ratio of sums): lens/nla.py's fve_pooled when it exists,
    else local. One vector: the same as lens/nla.py's per-row fve."""
    ext = _nla_lite("fve_pooled")
    if ext is not None:
        try:
            r = ext(a_hat, a, mean)
            if np.ndim(r) == 0:
                return float(r)
        except Exception:                                       # noqa: BLE001 - fall back to the definition
            pass
    return _fve_local(a_hat, a, mean)


# ------------------------------------------------------------------ GRPO pieces (xp: numpy or mlx.core)

def grpo_advantages(rewards, eps=1e-6):
    """Group-normalized advantages of rewards (B, G): (r - mean of its group) / (std of its group + eps); a group with
    equal rewards gets 0 everywhere."""
    r = np.asarray(rewards, np.float64)
    m = r.mean(-1, keepdims=True)
    s = r.std(-1, keepdims=True)
    return np.where(s > 1e-12, (r - m) / (s + eps), 0.0)


def clipped_pg_loss(logp, logp_old, adv, mask, clip=0.2, xp=np):
    """The PPO / GRPO clipped surrogate, to minimize: -sum_t min(rho A, clip(rho, 1 - c, 1 + c) A) mask / sum mask,
    rho = exp(logp - logp_old) per token. logp, logp_old, mask: (N, T); adv: (N,) one advantage per sequence."""
    ratio = xp.exp(logp - logp_old)
    A = adv[:, None]
    obj = xp.minimum(ratio * A, xp.clip(ratio, 1.0 - clip, 1.0 + clip) * A)
    return -(obj * mask).sum() / xp.maximum(mask.sum(), 1.0)


def kl_estimate(logp, logp_ref, mask, kind="k3", xp=np):
    """Per sequence, the KL(policy || reference) estimate from the policy's own samples, summed over its tokens:
    k1 = logp - logp_ref (unbiased, can be negative), k3 = exp(d) - d - 1 with d = logp_ref - logp (Schulman's
    estimator: unbiased, always >= 0). Shapes (N, T) -> (N,)."""
    if kind == "k1":
        k = logp - logp_ref
    elif kind == "k3":
        d = logp_ref - logp
        k = xp.exp(d) - d - 1.0
    else:
        raise ValueError(f"unknown KL estimator {kind!r} (k1, k3)")
    return (k * mask).sum(-1)


def rewards(fve_r, lengths, kl, max_new, len_penalty=0.0, beta=0.0, floor=-1.0):
    """The AV's reward per sample: FVE (clipped below at `floor`: one bad reconstruction should not dominate a group)
    - len_penalty * length / max_new - beta * KL to the SFT AV."""
    f = np.clip(np.asarray(fve_r, np.float64), floor, 1.0)
    return f - len_penalty * np.asarray(lengths, np.float64) / max(1, max_new) - beta * np.asarray(kl, np.float64)


# ------------------------------------------------------------------ batching

def minibatches(n, size, rng):
    """Index arrays of `size` rows forever: shuffled epochs over range(n) (a last short batch is topped up from the
    next epoch, so every batch has min(size, n) rows)."""
    size = min(size, n)
    buf = np.zeros(0, np.int64)
    while True:
        while len(buf) < size:
            buf = np.concatenate([buf, rng.permutation(n)])
        yield buf[:size]
        buf = buf[size:]


def pad(seqs, pad_id=0, length=None):
    """Token lists -> ids (N, T) int32 right-padded with pad_id and mask (N, T) float32 (1 on real tokens)."""
    T = max([len(s) for s in seqs] + [1]) if length is None else length
    ids = np.full((len(seqs), T), pad_id, np.int32)
    mask = np.zeros((len(seqs), T), np.float32)
    for i, s in enumerate(seqs):
        s = list(s)[:T]
        ids[i, :len(s)] = s
        mask[i, :len(s)] = 1
    return ids, mask


def truncate_at_eos(seq, eos_ids):
    """A sampled token list cut after its first end token (kept: the policy chose to stop)."""
    out = []
    for t in seq:
        out.append(int(t))
        if int(t) in eos_ids:
            break
    return out


# ------------------------------------------------------------------ the injection adapter (shapes; numpy reference)

def adapter_shapes(kind, D, E, k, hidden=None):
    """{name: shape} of the adapter z (D) -> k soft tokens of width E: linear (W: D x kE, b) or mlp (D -> hidden ->
    kE, GELU)."""
    if kind == "linear":
        return {"w": (D, k * E), "b": (k * E,)}
    if kind == "mlp":
        h = int(hidden or max(256, 2 * D))
        return {"w1": (D, h), "b1": (h,), "w2": (h, k * E), "b2": (k * E,)}
    raise ValueError(f"unknown adapter {kind!r} (linear, mlp)")


def adapter_init(shapes, rng):
    """Weights N(0, 1 / fan_in) (each output has unit variance on unit-variance z), biases 0; float32."""
    return {n: (rng.normal(0, 1 / math.sqrt(s[0]), s) if len(s) == 2 else np.zeros(s)).astype(np.float32)
            for n, s in shapes.items()}


def gelu(x, xp=np):
    return 0.5 * x * (1.0 + xp.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def adapter_apply(p, z, k, emb_rms=1.0, xp=np):
    """z (B, D) -> soft tokens (B, k, E), scaled by emb_rms: the reader's token embeddings' RMS, so the soft tokens
    start at the size of real ones."""
    if "w" in p:
        y = z @ p["w"] + p["b"]
    else:
        y = gelu(z @ p["w1"] + p["b1"], xp) @ p["w2"] + p["b2"]
    return (y * emb_rms).reshape(z.shape[0], k, -1)


def normalize(a, mean, std):
    return (np.asarray(a, np.float64) - mean) / std


def denormalize(z, mean, std):
    return np.asarray(z, np.float64) * std + mean


def std_floor(std):
    """Per-dimension std with a floor (1e-3 of the mean std): a constant dimension must not blow up z."""
    std = np.asarray(std, np.float64)
    return np.maximum(std, 1e-3 * max(float(std.mean()), 1e-12))


# ------------------------------------------------------------------ explanations: templates, claim flips, diversity

def piece(s):
    """A token piece as it is quoted in an explanation (whitespace shown, quotes escaped)."""
    return "'" + s.replace("\n", "\\n").replace("'", "`") + "'"


def template_explanation(cur, prev, lens_top):
    """A logit-lens template explanation of a residual: the current and previous token pieces, the logit lens' top
    next-token pieces."""
    nxt = ", ".join(piece(p) for p in lens_top)
    before = f" after {piece(prev)}" if prev is not None else ""
    return f"The current token is {piece(cur)}{before}. At this layer the state already predicts {nxt} as the next token."


ANTONYMS = [("positive", "negative"), ("high", "low"), ("start", "end"), ("beginning", "end"), ("first", "last"),
            ("before", "after"), ("past", "future"), ("singular", "plural"), ("noun", "verb"), ("open", "close"),
            ("male", "female"), ("happy", "sad"), ("big", "small"), ("inside", "outside"), ("early", "late"),
            ("question", "answer"), ("subject", "object"), ("present", "absent"), ("strong", "weak"),
            ("increase", "decrease"), ("more", "less"), ("true", "false"), ("always", "never")]
_ANT = {**{a: b for a, b in ANTONYMS}, **{b: a for a, b in ANTONYMS}}
_QUOTE = re.compile(r"'([^']{1,32})'")
_NEG = [(r"\bis not\b", "is"), (r"\bare not\b", "are"), (r"\bdoes not\b", "does"), (r"\bis\b", "is not"),
        (r"\bare\b", "are not"), (r"\bwas\b", "was not"), (r"\bpredicts\b", "does not predict")]


def flip_claim(text, pool=(), rng=None):
    """Negate one specific claim of an explanation by rule: replace its first quoted token with another one from
    `pool` (quoted strings of other explanations), else swap the first antonym, else insert / remove a negation.
    Returns (flipped text, rule) or (None, None) when no rule applies."""
    rng = rng or np.random.default_rng(0)
    m = _QUOTE.search(text)
    if m:
        others = sorted({q for q in pool if q != m.group(1)})
        if others:
            q = others[int(rng.integers(len(others)))]
            return text[:m.start(1)] + q + text[m.end(1):], "quote"
    for m in re.finditer(r"[A-Za-z]+", text):
        w = m.group(0)
        if w.lower() in _ANT:
            r = _ANT[w.lower()]
            r = r.capitalize() if w[0].isupper() else r
            return text[:m.start()] + r + text[m.end():], "antonym"
    for pat, rep in _NEG:
        m = re.search(pat, text)
        if m:
            return text[:m.start()] + rep + text[m.end():], "negation"
    return None, None


def quoted(texts):
    return [q for t in texts for q in _QUOTE.findall(t)]


def is_degenerate(text):
    """Empty or near-empty, one word repeated for most of it, or mostly a repeated trigram."""
    w = text.split()
    if len(w) < 3:
        return True
    _, counts = np.unique(w, return_counts=True)
    if counts.max() / len(w) > 0.5:
        return True
    tri = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return len(tri) >= 4 and len(set(tri)) / len(tri) < 0.5


def diversity(texts):
    """unique: share of distinct texts; distinct1 / distinct2: distinct words / word bigrams over all; degenerate:
    share of degenerate texts (is_degenerate)."""
    words = [t.split() for t in texts]
    uni = [w for ws in words for w in ws]
    bi = [tuple(ws[i:i + 2]) for ws in words for i in range(len(ws) - 1)]
    n = max(1, len(texts))
    return {"n": len(texts), "unique": len(set(texts)) / n, "distinct1": len(set(uni)) / max(1, len(uni)),
            "distinct2": len(set(bi)) / max(1, len(bi)), "degenerate": sum(map(is_degenerate, texts)) / n,
            "mean_words": float(np.mean([len(w) for w in words])) if words else 0.0}


def grounding(fve_orig, fve_flip, thresh=0.02):
    """The claim-flip audit: an explanation is grounded when negating one claim lowers its reconstruction's FVE by at
    least `thresh`. fve_flip: None where no claim could be flipped."""
    pairs = [(o, f) for o, f in zip(fve_orig, fve_flip) if f is not None]
    drops = np.array([o - f for o, f in pairs])
    return {"n": len(fve_orig), "flippable": len(pairs), "thresh": thresh,
            "grounded": float((drops >= thresh).mean()) if len(pairs) else None,
            "mean_drop": float(drops.mean()) if len(pairs) else None,
            "median_drop": float(np.median(drops)) if len(pairs) else None}


# ------------------------------------------------------------------ explanations.jsonl (NLA-lite's records)

def read_notes(model_path, layer):
    """The layer's explanations.jsonl records."""
    f = nla_dir(model_path) / NOTES
    out = []
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("layer") == layer and r.get("explanation") and "ids" in r and "pos" in r:
                out.append(r)
    return out


def best_notes(records):
    """One record per (ids, pos): source "claude" first, then the highest fve."""
    best = {}
    for r in records:
        key = (tuple(int(t) for t in r["ids"]), int(r["pos"]))
        score = (r.get("source") == "claude", r.get("fve") if r.get("fve") is not None else -1e9)
        if key not in best or score > best[key][0]:
            best[key] = (score, r)
    return [r for _, r in best.values()]


def split_key(ids, pos, frac):
    """True for the held-out share frac, by a hash of the context (stable across runs)."""
    h = hashlib.sha1(f"{list(map(int, ids))}:{int(pos)}".encode()).digest()
    return int.from_bytes(h[:4], "little") / 2 ** 32 < frac


# ------------------------------------------------------------------ targets

def collect_targets(backend, windows, layer, positions):
    """lens/nla.py's collect_targets when it exists (with the same arguments), else the local one: the residual after
    layer `layer` (Trace.x[layer + 1]) at positions[i] (a list per window) of each window, (N, D) float64."""
    ext = _nla_lite("collect_targets")
    if ext is not None:
        try:
            A = np.asarray(ext(backend, windows, layer, positions), np.float64)
            if A.ndim == 2 and len(A) == sum(len(p) for p in positions):
                return A
        except Exception:                                       # noqa: BLE001 - the local definition below
            pass
    return trace_targets(backend, windows, layer, positions)["A"]


def trace_targets(backend, windows, layer, positions, lens_k=3):
    """The local target collection, with what a template needs: {"A": (N, D), "ids": [window], "pos": [t],
    "lens": [the logit lens' top lens_k token ids at layer]}."""
    from . import inspector as I
    A, ids, pos, lens = [], [], [], []
    for w, ps in zip(windows, positions):
        tr = I.trace(backend, w)
        for t in ps:
            A.append(tr.x[layer + 1][t])
            ids.append(list(tr.ids))
            pos.append(int(t))
            lens.append([int(i) for i in np.argsort(-tr.lens[layer][t], kind="stable")[:lens_k]])
    D = backend.info.get("dim", 0)
    return {"A": np.asarray(A, np.float64).reshape(len(A), -1) if A else np.zeros((0, D)), "ids": ids, "pos": pos,
            "lens": lens}


def load_stats(model_path, layer):
    """lens/nla.py's (mean, std) of the layer's residual when it has them, else None."""
    ext = _nla_lite("load_stats")
    if ext is None:
        return None
    try:
        s = ext(model_path, layer)
    except Exception:                                           # noqa: BLE001
        return None
    if s is None:
        return None
    if isinstance(s, dict):
        return np.asarray(s["mean"], np.float64), np.asarray(s["std"], np.float64)
    return np.asarray(s[0], np.float64), np.asarray(s[1], np.float64)


def templates_for(data, pieces, layer):
    """Template explanations of trace_targets' rows: lens/nla.py's template_explanation(ids, pos, layer, ...) when it
    exists, else template_explanation here."""
    ext = _nla_lite("template_explanation")
    out = []
    for ids, t, lens in zip(data["ids"], data["pos"], data["lens"]):
        s = None
        if ext is not None:
            try:
                s = ext(ids, t, layer)
            except Exception:                                   # noqa: BLE001
                s = None
        if not isinstance(s, str) or not s:
            prev = pieces([ids[t - 1]])[0] if t > 0 else None
            s = template_explanation(pieces([ids[t]])[0], prev, pieces(lens))
        out.append(s)
    return out


def sample_positions(windows, n, rng):
    """n positions per window from 1 .. len - 1 (position 0 is BOS), without repeats."""
    out = []
    for w in windows:
        cand = np.arange(1, len(w))
        out.append(sorted(int(t) for t in rng.choice(cand, size=min(n, len(cand)), replace=False)))
    return out


# ------------------------------------------------------------------ the trained NLA (loading; MLX in nla/mlx_nla.py)

def find_trained(model_path, layer=None):
    """The directory of trained weights for the model (and layer): <model dir>/nla/trained/ or a subdirectory of it
    with config.json; None if none."""
    base = trained_dir(model_path)
    for d in [base, *sorted(p for p in base.glob("*") if p.is_dir())] if base.exists() else []:
        f = d / "config.json"
        if f.exists():
            cfg = json.loads(f.read_text())
            if layer is None or cfg.get("layer") == layer:
                return d
    return None


class Trained:
    """A trained AV / AR pair in real units: verbalize(a, n, temperature) -> [str]; reconstruct(texts) -> (n, D)."""

    def __init__(self, nla, path):
        self.nla, self.path = nla, Path(path)
        self.cfg = nla.cfg
        self.layer, self.D = self.cfg["layer"], self.cfg["D"]
        self.mean, self.std = nla.mean, nla.std
        self.lock = threading.Lock()

    def verbalize(self, a, n=1, temperature=1.0, max_new=None):
        a = np.asarray(a, np.float64).reshape(1, -1)
        z = normalize(a, self.mean, self.std)
        with self.lock:
            return self.nla.verbalize(z, n, temperature, max_new or self.cfg["max_new"])[0]

    def reconstruct(self, texts):
        with self.lock:
            return denormalize(self.nla.reconstruct(list(texts)), self.mean, self.std)

    def fve(self, texts, a):
        """Per text, the FVE of its reconstruction of a (D,)."""
        return fve_rows(self.reconstruct(texts), np.asarray(a)[None], self.mean)


_trained_cache = {}


def load_trained(model_path, layer):
    """The trained NLA of a model's layer (Trained) or None when there is none; cached per directory and config time."""
    d = find_trained(model_path, layer)
    if d is None:
        return None
    key = (str(d), (d / "config.json").stat().st_mtime_ns)
    if _trained_cache.get(str(d), (None,))[0] != key:
        from nla.mlx_nla import NLA
        _trained_cache[str(d)] = (key, Trained(NLA.load(d), d))
    return _trained_cache[str(d)][1]


def api_trained_explain(chat, body):
    """POST /api/nla/trained_explain {trace, pos, layer, n, temperature}: n explanations of the trace's residual
    after `layer` at `pos` from the trained AV, each with the FVE of the trained AR's reconstruction."""
    from chat.server import ApiError
    rec = chat.traced(str(body.get("trace", "")))
    tr = rec["trace"]
    pos, layer = int(body.get("pos", 0)), int(body.get("layer", 0))
    n = max(1, min(16, int(body.get("n", 4))))
    if not 0 <= layer < tr.n_layers or not 0 <= pos < len(tr.ids):
        raise ValueError(f"layer {layer} / pos {pos} outside the trace ({tr.n_layers} layers, {len(tr.ids)} tokens)")
    path = chat.get(rec["model"]).info.get("path")
    t = load_trained(path, layer) if path and mlx_available() else None
    if t is None:
        raise ApiError(404, f"no trained NLA for layer {layer} of this model" if mlx_available() else "MLX missing",
                       "train one: python -m lens.nla_train train --model MODEL --layer L (docs/nla_train.md)")
    a = tr.x[layer + 1][pos]
    texts = t.verbalize(a, n, float(body.get("temperature", 1.0)))
    f = t.fve(texts, a)
    return {"trace": body.get("trace"), "pos": pos, "layer": layer, "reader": t.cfg["reader"],
            "explanations": [{"text": s, "fve": float(v)} for s, v in zip(texts, f)]}


# ------------------------------------------------------------------ the run: data, stages, evaluation

class Data:
    """Targets and explanations of one split: A (N, D) real, Z normalized, templates, notes (explanation or None per
    row: the NLA-lite record's), note_fve (its stored fve), ids, pos."""

    def __init__(self, A, ids, pos, templates, notes=None, note_fve=None, note_src=None):
        self.A, self.ids, self.pos, self.templates = np.asarray(A, np.float64), ids, pos, templates
        self.notes = notes or [None] * len(ids)
        self.note_fve = note_fve or [None] * len(ids)
        self.note_src = note_src or [None] * len(ids)
        self.Z = None

    def __len__(self):
        return len(self.ids)

    def warm_texts(self, source="auto"):
        """The SFT target per row: the NLA-lite record (auto, claude: only "claude" ones) else the template."""
        out = []
        for n, s, t in zip(self.notes, self.note_src, self.templates):
            use = n is not None and (source == "auto" or (source == "claude" and s == "claude"))
            out.append(n if use and source != "template" else t)
        return out


def build_data(backend, pieces, layer, windows, positions, notes, heldout, seed=0):
    """(train, held-out) Data from the windows' sampled positions (split by window) and the NLA-lite records (split
    by a hash of their context)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(windows))
    nh = int(round(len(windows) * heldout)) if len(windows) > 1 else 0
    held_w = set(order[:nh].tolist())
    out = []
    for held in (False, True):
        ws = [w for i, w in enumerate(windows) if (i in held_w) == held]
        ps = [p for i, p in enumerate(positions) if (i in held_w) == held]
        d = trace_targets(backend, ws, layer, ps)
        tmpl = templates_for(d, pieces, layer)
        rows = [r for r in notes if split_key(r["ids"], r["pos"], heldout) == held]
        A, ids, pos, tm = d["A"], d["ids"], d["pos"], tmpl
        nt, nf, ns = [None] * len(ids), [None] * len(ids), [None] * len(ids)
        if rows:
            dn = trace_targets(backend, [r["ids"] for r in rows], layer, [[int(r["pos"])] for r in rows])
            A = np.concatenate([A.reshape(-1, dn["A"].shape[1]), dn["A"]])
            ids, pos = ids + dn["ids"], pos + dn["pos"]
            tm = tm + templates_for(dn, pieces, layer)
            nt += [r["explanation"] for r in rows]
            nf += [r.get("fve") for r in rows]
            ns += [r.get("source") for r in rows]
        out.append(Data(A, ids, pos, tm, nt, nf, ns))
    return out[0], out[1]


def log_line(f, rec):
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    with open(f, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), file=sys.stderr)


def evaluate(nla, data, mean, std, n_samples=2, temperature=1.0, ground_thresh=0.02, seed=0, max_new=None):
    """Held-out evaluation: FVE (over all rows, real units) of the AV -> AR round trip (greedy and sampled), of the
    mean (the train mean: about 0), of the AR on the templates and on the NLA-lite records (and their stored fve);
    the claim-flip audit of the greedy explanations; diversity of the samples."""
    rng = np.random.default_rng(seed)
    max_new = max_new or nla.cfg["max_new"]
    Z = normalize(data.A, mean, std)
    out = {"n": len(data)}
    rec = lambda texts: denormalize(nla.reconstruct(texts), mean, std)     # noqa: E731
    greedy = [g[0] for g in nla.verbalize(Z, 1, 0.0, max_new)]
    a_g = rec(greedy)
    out["fve_av_ar_greedy"] = fve(a_g, data.A, mean)
    sampled = nla.verbalize(Z, n_samples, temperature, max_new) if n_samples else []
    if sampled:
        flat = [s for row in sampled for s in row]
        a_s = rec(flat)
        out["fve_av_ar_sampled"] = fve(a_s, np.repeat(data.A, n_samples, 0), mean)
        out["diversity_sampled"] = diversity(flat)
        out["per_activation_unique"] = float(np.mean([len(set(r)) / len(r) for r in sampled]))
    out["diversity_greedy"] = diversity(greedy)
    out["fve_mean"] = fve(np.broadcast_to(mean, data.A.shape), data.A, mean)
    out["fve_template"] = fve(rec(data.templates), data.A, mean)
    have = [i for i, n in enumerate(data.notes) if n is not None]
    if have:
        out["fve_notes_ar"] = fve(rec([data.notes[i] for i in have]), data.A[have], mean)
        stored = [data.note_fve[i] for i in have if data.note_fve[i] is not None]
        out["notes"] = {"n": len(have), "claude": sum(data.note_src[i] == "claude" for i in have),
                        "stored_fve_mean": float(np.mean(stored)) if stored else None}
    # the claim-flip audit on the greedy explanations
    f0 = fve_rows(a_g, data.A, mean)
    pool = quoted(greedy + data.templates)
    flips = [flip_claim(s, pool, rng) for s in greedy]
    idx = [i for i, (t, _) in enumerate(flips) if t is not None]
    ff = [None] * len(greedy)
    if idx:
        fr = fve_rows(rec([flips[i][0] for i in idx]), data.A[idx], mean)
        for i, v in zip(idx, fr):
            ff[i] = float(v)
    g = grounding(list(f0), ff, ground_thresh)
    g["rules"] = {r: sum(1 for _, x in flips if x == r) for r in ("quote", "antonym", "negation")}
    out["grounding"] = g
    # and on the templates (a control: their quoted tokens are real claims)
    ft = fve_rows(rec(data.templates), data.A, mean)
    tf = [flip_claim(s, pool, rng) for s in data.templates]
    tidx = [i for i, (t, _) in enumerate(tf) if t is not None]
    tff = [None] * len(data)
    if tidx:
        for i, v in zip(tidx, fve_rows(rec([tf[i][0] for i in tidx]), data.A[tidx], mean)):
            tff[i] = float(v)
    out["grounding_template"] = grounding(list(ft), tff, ground_thresh)
    out["examples"] = [{"pos": data.pos[i], "greedy": greedy[i], "template": data.templates[i],
                        "fve": float(f0[i])} for i in range(min(4, len(data)))]
    return out


def sft(nla, train, mean, std, steps, batch, lr, source, log, seed=0, ar=True, av=True, warmup=0, ar_augment=0.0):
    """Stage 1: SFT of the AV (activation -> warm text) and the AR (warm text -> z)."""
    rng = np.random.default_rng(seed)
    texts = train.warm_texts(source)
    Z = normalize(train.A, mean, std)
    long = np.mean([len(nla.rtok.encode(t)) >= nla.cfg["max_new"] for t in texts]) if texts else 0.0
    log({"stage": "sft_data", "texts": len(texts), "longer_than_max_new": float(long)})
    if long > 0.05:
        print(f"warning: {long:.0%} of the warm-start texts are cut at --max-new {nla.cfg['max_new']} tokens: the AV "
              "learns cut explanations", file=sys.stderr)
    nla.make_optimizers(lr, lr, warmup)
    if ar:
        sub = rng.permutation(len(texts))[:2048]
        lam, f = nla.fit_ar_probe([texts[i] for i in sub], Z[sub])
        log({"stage": "ar_probe", "ridge": lam, "fve_z_holdout": f, "texts": len(sub)})
    it = minibatches(len(train), batch, rng)
    for step in range(1, steps + 1):
        b = next(it)
        bt = [texts[i] for i in b]
        rec = {"stage": "sft", "step": step}
        if av:
            rec["av_loss"] = nla.sft_av_step(Z[b], bt)
        if ar:
            rec["ar_loss"] = nla.ar_step(nla.truncate_texts(bt, ar_augment, rng) if ar_augment else bt, Z[b])
        if step == 1 or step % max(1, steps // 20) == 0 or step == steps:
            log(rec)


def grpo(nla, train, mean, std, a, log):
    """Stage 2: GRPO on the AV against the AR's reconstruction (joint AR regression unless a.freeze_ar)."""
    rng = np.random.default_rng(a.seed + 1)
    Z = normalize(train.A, mean, std)
    nla.make_optimizers(a.rl_lr, a.rl_lr * a.ar_lr_mult, min(a.warmup, a.rl_steps // 4))
    nla.snapshot_ref()
    it = minibatches(len(train), a.rl_batch, rng)
    for step in range(1, a.rl_steps + 1):
        b = next(it)
        st = nla.grpo_step(Z[b], train.A[b], mean, std, G=a.group, max_new=a.max_new, temperature=a.temperature,
                           clip=a.clip, beta=a.beta, len_penalty=a.len_penalty, kl_kind=a.kl,
                           ppo_epochs=a.ppo_epochs, train_ar=not a.freeze_ar and step % a.ar_every == 0)
        if step == 1 or step % max(1, a.rl_steps // 20) == 0 or step == a.rl_steps:
            log({"stage": "rl", "step": step, **st})


def windows_for(a, backend, tok):
    """Training windows from --text (the whole file) or --corpus (train split)."""
    from ternary.tokens import BOS
    from .tuned_lens import corpus_tokens, windows_of
    T = min(a.len, int(backend.info["max_len"]))
    rng = np.random.default_rng(a.seed)
    if a.text:
        ids = np.array([BOS] + tok.encode(Path(a.text).read_text()), dtype=np.int64)
    else:
        ids = corpus_tokens(a.corpus, "train")
    ws = windows_of(ids, a.windows, T, rng)
    if a.corpus:
        ws = [[BOS] + w[1:] for w in ws]
    return ws


def _args(argv):
    ap = argparse.ArgumentParser(prog="python -m lens.nla_train", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", required=True, help="an integer model .npz or an integer hybrid RUN/step_NNNNN")
        p.add_argument("--layer", type=int, help="the residual after this layer (default: the middle one, L // 2)")
        p.add_argument("--tokenizer", help="the target model's tokenizer (default: the run's, else data/tokenizer.json)")

    t = sub.add_parser("train", help="SFT warm start, GRPO, evaluation; weights to <model dir>/nla/trained/")
    common(t)
    src = t.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="a text file for the windows")
    src.add_argument("--corpus", help="a prepared corpus (tinystories, data/<name>)")
    t.add_argument("--windows", type=int, default=64)
    t.add_argument("--len", type=int, default=64, help="tokens per window")
    t.add_argument("--positions", type=int, default=8, help="sampled positions per window")
    t.add_argument("--heldout", type=float, default=0.2, help="held-out share of windows / NLA-lite records")
    t.add_argument("--reader", default="Qwen/Qwen2.5-0.5B-Instruct",
                   help="an mlx-lm model (HF repo or local path), or tiny[:DIM:LAYERS] (random init, the target's "
                        "tokenizer: smoke tests)")
    t.add_argument("--k", type=int, default=4, help="soft tokens")
    t.add_argument("--adapter", choices=("linear", "mlp"), default="mlp")
    t.add_argument("--hidden", type=int, default=None, help="the MLP adapter's width (default max(256, 2D))")
    t.add_argument("--lora-rank", type=int, default=16)
    t.add_argument("--lora-scale", type=float, default=2.0)
    t.add_argument("--lora-layers", type=int, default=-1, help="LoRA on the last N blocks (-1: all)")
    t.add_argument("--pool", choices=("mean", "last"), default="mean", help="the AR's pooling of the hidden states")
    t.add_argument("--sft-source", choices=("auto", "claude", "template"), default="auto")
    t.add_argument("--sft-steps", type=int, default=300)
    t.add_argument("--sft-lr", type=float, default=2e-4)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--rl-steps", type=int, default=200)
    t.add_argument("--rl-batch", type=int, default=8, help="activations per GRPO step")
    t.add_argument("--rl-lr", type=float, default=2e-5)
    t.add_argument("--group", type=int, default=6, help="G: samples per activation")
    t.add_argument("--max-new", type=int, default=64, help="the explanation's maximum length in tokens")
    t.add_argument("--temperature", type=float, default=1.0)
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--beta", type=float, default=0.02, help="KL penalty to the SFT AV in the reward")
    t.add_argument("--kl", choices=("k1", "k3"), default="k3")
    t.add_argument("--len-penalty", type=float, default=0.05, help="reward -= this * length / max_new")
    t.add_argument("--ppo-epochs", type=int, default=1)
    t.add_argument("--ar-augment", type=float, default=0.3,
                   help="SFT: the share of the AR's texts cut to a random prefix (robustness to the AV's samples)")
    t.add_argument("--warmup", type=int, default=30, help="linear learning-rate warmup steps of each stage")
    t.add_argument("--ar-every", type=int, default=2, help="the AR regresses on the samples every m steps")
    t.add_argument("--ar-lr-mult", type=float, default=0.5, help="the AR's learning rate during RL / the AV's")
    t.add_argument("--freeze-ar", action="store_true", help="keep the SFT AR fixed during RL (against private codes)")
    t.add_argument("--eval-samples", type=int, default=2)
    t.add_argument("--ground-thresh", type=float, default=0.02)
    t.add_argument("--resume", action="store_true", help="start from the saved weights (skip SFT unless --sft-steps)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", help="default: <model dir>/nla/trained/")
    e = sub.add_parser("explain", help="explanations of one position by the trained AV, with the AR's FVE")
    common(e)
    e.add_argument("--text", required=True, help="the context (text; BOS is put in front)")
    e.add_argument("--pos", type=int, default=-1)
    e.add_argument("--n", type=int, default=4)
    e.add_argument("--temperature", type=float, default=1.0)
    return ap.parse_args(argv)


def main(argv=None):
    a = _args(argv)
    from chat.engine import open_backend, run_tokenizer
    from ternary.tokens import BOS, Tokenizer
    backend = open_backend("ref", a.model)
    tok_path = a.tokenizer or run_tokenizer(a.model) or ROOT / "data" / "tokenizer.json"
    tok = Tokenizer(tok_path)
    layer = a.layer if a.layer is not None else int(backend.info["layers"]) // 2
    if a.cmd == "explain":
        t = load_trained(a.model, layer)
        if t is None:
            raise SystemExit(f"no trained NLA for layer {layer} under {trained_dir(a.model)}")
        from . import inspector as I
        tr = I.trace(backend, [BOS] + tok.encode(a.text))
        pos = a.pos % len(tr.ids)
        x = tr.x[layer + 1][pos]
        texts = t.verbalize(x, a.n, a.temperature)
        for s, f in zip(texts, t.fve(texts, x)):
            print(f"fve {f:+.3f}  {s}")
        return 0

    if not mlx_available():
        raise SystemExit("lens.nla_train needs MLX and mlx-lm (Apple Silicon; docs/nla_train.md)")
    from nla.mlx_nla import NLA
    out = Path(a.out) if a.out else trained_dir(a.model)
    out.mkdir(parents=True, exist_ok=True)
    logf = out / LOG
    log = lambda r: log_line(logf, r)                     # noqa: E731
    rng = np.random.default_rng(a.seed)
    windows = windows_for(a, backend, tok)
    positions = sample_positions(windows, a.positions, rng)
    notes = best_notes(read_notes(a.model, layer))
    t0 = time.perf_counter()
    train, held = build_data(backend, tok.pieces, layer, windows, positions, notes, a.heldout, a.seed)
    st = load_stats(a.model, layer)
    stats_src = "chat.nla" if st is not None else "train targets"
    mean, std = st if st is not None else (train.A.mean(0), train.A.std(0))
    std = std_floor(std)
    log({"stage": "data", "model": str(a.model), "layer": layer, "train": len(train), "heldout": len(held),
         "notes": sum(n is not None for n in train.notes), "heldout_notes": sum(n is not None for n in held.notes),
         "stats": stats_src, "seconds": round(time.perf_counter() - t0, 1)})
    if a.resume and (out / "config.json").exists():
        nla = NLA.load(out)
        mean, std = nla.mean, nla.std                     # the stats the saved weights were trained with
    else:
        nla = NLA.create(a.reader, D=train.A.shape[1], layer=layer, k=a.k, adapter=a.adapter, hidden=a.hidden,
                         lora_rank=a.lora_rank, lora_scale=a.lora_scale, lora_layers=a.lora_layers, pool=a.pool,
                         max_new=a.max_new, seed=a.seed, tokenizer=tok_path, model_name=Path(a.model).name)
    nla.set_stats(mean, std)
    log({"stage": "config", **nla.cfg, "args": vars(a)})
    if a.sft_steps and not (a.resume and "--sft-steps" not in (argv or sys.argv)):
        sft(nla, train, mean, std, a.sft_steps, a.batch, a.sft_lr, a.sft_source, log, a.seed,
            warmup=min(a.warmup, a.sft_steps // 4), ar_augment=a.ar_augment)
        nla.save(out)
        log({"stage": "eval_sft", **evaluate(nla, held, mean, std, a.eval_samples, a.temperature,
                                               a.ground_thresh, a.seed)})
    if a.rl_steps:
        grpo(nla, train, mean, std, a, log)
        nla.save(out)
    log({"stage": "eval", "freeze_ar": a.freeze_ar,
         **evaluate(nla, held, mean, std, a.eval_samples, a.temperature, a.ground_thresh, a.seed)})
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
