"""Sparse dictionaries of the integer models' activations for the chat harness (docs/dictionaries.md): an adapter
over sae/ (docs/sae.md) that brings its SAEs (TopK, BatchTopK, Matryoshka, the ternary-code trit / trit2 and binary
kinds) to the models the inspector traces (the integer transformer and the integer hybrid), adds TopK transcoders of
the FFNs, a splicing forward that measures what a dictionary costs the model, and per-feature dashboards.

Sites (real units: the traces' Q16 integers / 2^16):
    resid.{l}  an SAE of the residual stream after layer l (Trace.x[l + 1]; sae/'s dump site "resid", layer l)
    mid.{l}    an SAE of the residual after layer l's attention (Trace.mid[l]; sae/'s dump site "mid", layer l)
    ffn.{l}    a transcoder of layer l's FFN: input Trace.mid[l], target Trace.x[l + 1] - Trace.mid[l]

Files: <model dir>/dictionaries/*.npz in sae/model.py's format (the parameters in sae/'s normalized units plus a
"config" json array: sae.model.load reads every SAE written here; a transcoder has kind "transcoder" there and is
read by this module only), each with an optional <stem>.json (metrics and feature dashboards). <model dir> is the
model's path if it is a directory (a hybrid checkpoint), else its parent. sae/train.py's outputs can be added with
`python -m lens.dictionaries add`. sae/transcoder.py's transcoders of the hybrid's FFN (its own .npz format) load as
TCDictionary (code tc-mlp / tc-sparse / tc-dense) with an explicit input transform from Trace.mid to the FFN input
(docs/dictionaries.md, "Transcoders of sae/transcoder.py"); `add --tc` links one in.

encode / decode are numpy (MLX is not everywhere): sae/model.py's inference forward (forward with train=False)
restated; tests/test_dictionaries.py checks them against sae.model where MLX is installed. Training goes to
sae/train.py when MLX is installed (every kind and option), else to a numpy TopK trainer (topk SAEs, transcoders).

    uv run python -m lens.dictionaries train --model m.npz --text story.txt --sites all --width 512 --k 16
    uv run python -m lens.dictionaries add --model runs/hyb/step_02000 --sae runs/sae/l6-trit-k32.npz --text t.txt
"""

import argparse
import json
import math
import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from tern import intref as R
from ternary.corpus import read_tokens

from . import inspector as I

Q16 = 65536.0
N_LOGITS = 10
N_EXAMPLES = 8
CTX_BEFORE = 19            # an example's context: up to 24 tokens, ending a few after the max
CTX_AFTER = 4
AUX_COEF = 1 / 32
CODES = ("topk", "trit", "trit2", "binary")      # sae/model.py KINDS
SITE_KINDS = ("resid", "mid", "ffn")
SAE_SITE = {"resid": "resid", "mid": "mid"}      # our site kind -> sae/'s dump site


def mlx_available():
    """sae/model.py and sae/train.py need MLX (Apple Silicon); False where it is missing or broken."""
    try:
        import mlx.core  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


# ------------------------------------------------------------------ sites and files

def parse_site(site):
    """(kind of site "resid" | "mid" | "ffn", layer)."""
    a, _, l = str(site).partition(".")
    if a not in SITE_KINDS or not l.isdigit():
        raise ValueError(f"bad site {site!r}: resid.L, mid.L or ffn.L")
    return a, int(l)


def all_sites(n_layers):
    return [f"{a}.{l}" for l in range(n_layers) for a in ("resid", "ffn")]


def model_dir(model_path):
    p = Path(model_path)
    return p if p.is_dir() else p.parent


def dict_dir(model_path):
    return model_dir(model_path) / "dictionaries"


TC_KINDS = ("dense", "sparse", "mlp")             # sae/transcoder.py KINDS


def is_tc_config(cfg):
    """True for the config of an sae/transcoder.py file (kind dense / sparse / mlp, with norm_in)."""
    return cfg.get("kind") in TC_KINDS and "norm_in" in cfg


def site_of_config(cfg):
    """Our site of an sae/ config (its dump "site" and "layer"; ours as "dict_site"), or None (e.g. ffn_in). An
    sae/transcoder.py file is site ffn.{layer} (its extra "layer": the dump's)."""
    if cfg.get("dict_site"):
        return cfg["dict_site"]
    if (cfg.get("kind") == "transcoder" or is_tc_config(cfg)) and cfg.get("layer") is not None:
        return f"ffn.{int(cfg['layer'])}"
    if is_tc_config(cfg):
        return None
    s, l = cfg.get("site", "resid"), cfg.get("layer")
    if l is None or s not in SAE_SITE.values():
        return None
    return f"{s}.{int(l)}"


def read_config(path):
    """The config json of an sae/-format .npz (or {} for the legacy layout: arrays k, kind, site)."""
    with np.load(path) as z:
        if "config" in z.files:
            return json.loads(bytes(z["config"]).decode())
        if "site" in z.files:
            return {"dict_site": str(z["site"]), "kind": str(z["kind"]), "k": int(z["k"])}
    return {}


def find(model_path):
    """{site: path} of the dictionaries in <model dir>/dictionaries/ (sae/'s .npz format, or the legacy layout):
    the site from the file name if it is one (resid.3.npz), else from the config (sae/'s site and layer). Several
    for a site: the one named after it, else the newest. {} if none."""
    d = dict_dir(model_path)
    if not d.is_dir():
        return {}
    cand = {}
    for f in sorted(d.glob("*.npz")):
        try:
            parse_site(f.stem)
            site, named = f.stem, True
        except ValueError:
            try:
                site, named = site_of_config(read_config(f)), False
            except (OSError, ValueError, KeyError):
                continue
            if site is None:
                continue
        cand.setdefault(site, []).append((named, f.stat().st_mtime, f))
    out = {s: max(v, key=lambda t: (t[0], t[1]))[2] for s, v in cand.items()}
    return dict(sorted(out.items(), key=lambda kv: (parse_site(kv[0])[1], SITE_KINDS.index(parse_site(kv[0])[0]))))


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


def _topk_mask(score, k):
    if k >= score.shape[1]:
        return np.ones_like(score)
    idx = np.argpartition(-score, k - 1, axis=1)[:, :k]
    mask = np.zeros_like(score)
    np.put_along_axis(mask, idx, 1.0, axis=1)
    return mask


def _softplus(v):
    return np.logaddexp(0.0, v)


SAE_FIELDS = ("d", "m", "k", "kind", "scale", "k_aux", "aux_coef", "norm", "select", "gain", "pre_norm", "matryoshka")


class Dictionary:
    """A sparse dictionary of one site: an SAE of any sae/ kind (kind "sae"; code: topk, trit, trit2, binary) or a
    TopK transcoder (kind "transcoder", code topk).

    In real units (sae/'s normalization folded in), for every code:
        pre(x)    = (x - pre_bias) W_enc + b_enc               (the selection score's pre-activation)
        encode(x) = acts (T, F)                                (k nonzeros a row; BatchTopK: those above theta)
        decode(a) = a W_dec + b_dec                            (exact: W_dec's rows are unit vectors)
    topk: acts = the k largest of ReLU(pre) (exactly sae/'s TopK). trit / trit2 / binary: acts = s g z, the code z
    (levels(x): +-1 / +-2 / 1 on the k largest |pre| or pre) times the row's scale s (least squares, or learned) and
    the per-latent gain g: signed, not ReLU(pre); W_enc / b_enc give the selection score, not the acts.
    p / cfg: the parameters (sae/'s normalized units) and config, as sae.model.save writes them."""

    def __init__(self, site, kind, k, W_enc, b_enc, W_dec, b_dec, pre_bias, meta=None):
        """A TopK dictionary in real units (the contract's arrays)."""
        p = {"W_enc": W_enc, "b_enc": b_enc, "W_dec": W_dec, "b_dec": b_dec}
        if kind == "transcoder" or not np.array_equal(np.asarray(pre_bias), np.asarray(b_dec)):
            p["pre_bias"] = pre_bias
        W_enc = np.asarray(W_enc)
        cfg = {"d": int(W_enc.shape[0]), "m": int(W_enc.shape[1]), "k": int(k),
               "kind": "transcoder" if kind == "transcoder" else "topk", "norm": 1.0, "norm_out": 1.0,
               "d_out": int(np.asarray(W_dec).shape[1])}
        self._setup(p, cfg, site, meta)

    @classmethod
    def from_sae(cls, p, cfg, site=None, meta=None):
        """From sae/'s parameters (numpy or MLX arrays, normalized units) and config (dict or sae.model.Config)."""
        if not isinstance(cfg, dict):
            from dataclasses import asdict
            cfg = asdict(cfg)
        d = cls.__new__(cls)
        d._setup({n: np.array(v) for n, v in p.items()}, dict(cfg), site or site_of_config(cfg), meta)
        return d

    def _setup(self, p, cfg, site, meta):
        self.p = {n: np.asarray(v, np.float32) for n, v in p.items()}
        self.cfg = cfg
        cfg.setdefault("scale", "ls")
        cfg.setdefault("select", "token")
        self.site = site
        self.layer = parse_site(site)[1] if site else None
        self.code = "topk" if cfg["kind"] == "transcoder" else cfg["kind"]
        if self.code not in CODES:
            raise ValueError(f"unknown dictionary kind {cfg['kind']!r}")
        self.kind = "transcoder" if cfg["kind"] == "transcoder" else "sae"
        self.k = int(cfg["k"])
        self.norm = float(cfg.get("norm", 1.0))
        self.norm_out = float(cfg.get("norm_out", self.norm))
        P = self.p
        self.d_in, self.F = P["W_enc"].shape
        self.d_out = P["W_dec"].shape[1]
        r = P["rms"] + 1e-6 if "rms" in P else np.ones(self.F, np.float32)
        pb = P.get("pre_bias", P["b_dec"])
        # real units: pre' = pre_n / norm_out (so topk's acts are z / norm_out), x_hat = x_hat_n / norm_out
        self.W_enc = (P["W_enc"] * (self.norm / self.norm_out) / r).astype(np.float32)
        self.b_enc = (P["b_enc"] / (self.norm_out * r)).astype(np.float32)
        self.pre_bias = (pb / self.norm).astype(np.float32)
        self.W_dec = P["W_dec"]
        self.b_dec = (P["b_dec"] / self.norm_out).astype(np.float32)
        self.meta = meta if meta is not None else {}

    @property
    def signed(self):
        return self.code in ("trit", "trit2")

    # the input transform (docs/dictionaries.md): what the encoder reads is h = (x * in_gain) * in_scale(x) (up to
    # the model's own rounding, which ffn_input applies exactly); the identity here, the hybrid's mlp_norm for an
    # sae/transcoder.py transcoder (TCDictionary)
    graphable = True                 # attribution graphs can trace through it (a linear encoder with a frozen gate)
    has_features = True

    @property
    def in_gain(self):
        """(d_in,) the fixed per-dimension gain of the input transform (1 here)."""
        return np.ones(self.d_in)

    def in_scale(self, x):
        """(T,) the per-row factor of the input transform (1 here)."""
        return np.ones(len(x))

    def ffn_input(self, x):
        """What the encoder reads, from the site's input x (here x itself)."""
        return np.asarray(x, np.float32)

    # the inference forward of sae/model.py (forward, train=False), in numpy
    def _forward(self, x):
        P, cfg = self.p, self.cfg
        xn = np.asarray(x, np.float32) * np.float32(self.norm)
        xc = xn - P.get("pre_bias", P["b_dec"])
        pre = xc @ P["W_enc"] + P["b_enc"]
        if "rms" in P:
            pre = pre / (P["rms"] + 1e-6)
        if self.code in ("topk", "binary"):
            score = pre
        else:
            score = np.abs(pre)
            if "one_sided" in P:
                score = np.where(P["one_sided"] > 0, np.maximum(pre, 0), score)
        mask = (score > P["theta"]).astype(np.float32) if cfg.get("select") == "batch" else _topk_mask(score, self.k)
        if self.code == "topk":
            z = np.maximum(pre, 0) * mask
        elif self.code == "binary":
            z = mask
        else:
            sg = np.where(pre >= 0, 1.0, -1.0).astype(np.float32)
            if "one_sided" in P:
                sg = np.where(P["one_sided"] > 0, 1.0, sg).astype(np.float32)
            z = sg * mask
            if self.code == "trit2":
                a = np.abs(pre) * mask
                t = a.sum(-1, keepdims=True) / np.maximum(mask.sum(-1, keepdims=True), 1.0) + 1e-6
                z = z * np.where(a > 1.5 * t, 2.0, 1.0)
        g = np.exp(math.sqrt(self.d_in) * P["log_g"]) if "log_g" in P else None
        zz = z * g if g is not None else z
        u = zz @ P["W_dec"]
        if self.code == "topk":
            s = None
            y = u
        else:
            if cfg.get("scale", "ls") == "ls":
                s = np.maximum((u * xc).sum(-1, keepdims=True) / ((u * u).sum(-1, keepdims=True) + 1e-8), 0.0)
            else:
                s = _softplus(xc @ P["w_s"][:, None] + P["b_s"])
            y = s * u
        acts = (zz if s is None else s * zz) / np.float32(self.norm_out)
        return z, acts.astype(np.float32), ((y + P["b_dec"]) / np.float32(self.norm_out)).astype(np.float32)

    def pre(self, x):
        return (np.asarray(x, np.float32) - self.pre_bias) @ self.W_enc + self.b_enc

    def encode(self, x):
        """acts (T, F) in real units: decode(encode(x)) is the reconstruction."""
        return self._forward(x)[1]

    def gate(self, x):
        """(acts, gate) with acts = gate * pre(x) exactly (every normalization and offset is folded into W_enc, b_enc,
        pre_bias): topk: gate = the 0/1 selection; trit / trit2 / binary: gate = s g |z| / (norm_out |pre|) on the
        selected entries (sign(pre) z / |pre| for the levels), 0 elsewhere. Per token: frozen, it makes the
        encoder linear for attribution."""
        acts = self._forward(x)[1]
        pre = self.pre(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.where(acts != 0, acts / pre, 0.0).astype(np.float32)
        return acts, g

    def levels(self, x):
        """sae/'s codes z (T, F): topk the normalized activations, trit +-1, trit2 +-1 / +-2, binary 1."""
        return self._forward(x)[0]

    def decode(self, acts):
        return np.asarray(acts, np.float32) @ self.W_dec + self.b_dec

    def __call__(self, x):
        return self._forward(x)[2]

    def config(self):
        """The config as sae.model.save writes it (sae/'s fields plus site, layer, dict_site)."""
        c = dict(self.cfg)
        if self.site:
            a, l = parse_site(self.site)
            c.update(site=SAE_SITE.get(a, a), layer=l, dict_site=self.site)
        return c

    def save(self, path):
        """path: .npz in sae/model.py's format (and <stem>.json: the meta, if any)."""
        path = Path(path)
        _with_site(self)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrs = dict(self.p)
        arrs["config"] = np.frombuffer(json.dumps(self.config()).encode(), dtype=np.uint8)
        np.savez(path, **arrs)
        if self.meta:
            meta = {"site": self.site, "kind": self.kind, "code": self.code, "layer": self.layer, "d_in": self.d_in,
                    "d_out": self.d_out, "F": self.F, "k": self.k, **self.meta}
            path.with_suffix(".json").write_text(json.dumps(meta, separators=(",", ":")))
        return path

    @classmethod
    def load(cls, path, site=None, model=None):
        """An .npz of sae/model.py's format (written by sae/train.py or here) or the legacy layout; meta: <stem>.json,
        else the config and sae/train.py's <file>.metrics.json / .splice.json as metrics. An sae/transcoder.py file
        loads as a TCDictionary bound to the hybrid `model` (a checkpoint path or a backend; default: the checkpoint
        the dictionaries/ directory is in, else the file's "checkpoint")."""
        path = Path(path)
        z = dict(np.load(path))
        j = path.with_suffix(".json")
        meta = json.loads(j.read_text()) if j.exists() else None
        if "config" in z:
            cfg = json.loads(bytes(z.pop("config")).decode())
            if is_tc_config(cfg):
                return TCDictionary.from_file(path, z, cfg, site, meta, model)
            try:
                st = site or (path.stem if parse_site(path.stem) else None)
            except ValueError:
                st = site
            d = cls.from_sae(z, cfg, st or site_of_config(cfg), meta)
        else:
            d = cls(site or str(z["site"]), str(z["kind"]), int(z["k"]), z["W_enc"], z["b_enc"], z["W_dec"],
                    z["b_dec"], z["pre_bias"], meta)
        if meta is None:
            d.meta = sae_meta(path, d)
        return d


def sae_meta(path, d):
    """The meta of an sae/ file without our .json: its config and sae/train.py's metrics (fvu, l0, dead ->
    dead_frac) and sae/splice.py's delta (-> delta_nll), where present."""
    m = {}
    mp = Path(str(path) + ".metrics.json")
    if mp.exists():
        met = json.loads(mp.read_text())
        m.update(fvu=met.get("fvu"), l0=met.get("l0"), dead_frac=met.get("dead"))
    sp = Path(str(path) + ".splice.json")
    if sp.exists():
        m["delta_nll"] = json.loads(sp.read_text()).get("delta")
    out = {"site": d.site, "kind": d.kind, "code": d.code, "layer": d.layer, "d_in": d.d_in, "d_out": d.d_out,
           "F": d.F, "k": d.k, "config": d.cfg}
    if m:
        out["metrics"] = m
    return out


# ------------------------------------------------------------------ sae/transcoder.py's transcoders

TC_DEFAULTS = {"kind": "sparse", "d": 0, "n": 80, "k": 0, "r": 0, "code": "binary", "pre_norm": True, "gain": True,
               "scale": False, "skip": False, "pairs": 0, "k_aux": 0, "aux_coef": 1.0 / 32, "norm_in": 1.0,
               "norm_out": 1.0}                   # sae.transcoder.Config's fields and defaults, in its order
TC_CHUNK = 1 << 22                                # gathered cube entries (rows x pairs x width) at a time


def write_transcoder(path, p, cfg, extra=None):
    """An .npz in sae/transcoder.py's `save` format without MLX: the parameters (float32) and "config" (json of
    Config's fields, defaults filled in as Config.__post_init__ does, plus `extra`, e.g. layer; as uint8)."""
    c = dict(TC_DEFAULTS, **cfg)
    if c["k_aux"] <= 0:
        c["k_aux"] = min(int(c["n"]), max(1, int(c["d"]) // 2))
    arrs = {n: np.asarray(v, np.float32) for n, v in p.items()}
    arrs["config"] = np.frombuffer(json.dumps(dict(c, **(extra or {}))).encode(), dtype=np.uint8)
    np.savez(path, **arrs)
    return Path(path)


def _gm_of(model, layer):
    """The integer mlp_norm gain {layer}.gm (int64, (D,)) of a hybrid model: a backend (its par) or a checkpoint
    directory RUN/step_N; None if it has none."""
    if model is None:
        return None
    par = getattr(model, "par", None)
    if par is not None:
        return np.asarray(par[f"{layer}.gm"], np.int64).reshape(-1) if f"{layer}.gm" in par else None
    p = Path(getattr(model, "model_path", model))
    f = p / f"{layer}.gm.npy"
    return np.load(f).astype(np.int64).reshape(-1) if p.is_dir() and f.exists() else None


def _d0_of(model):
    """The base width D0 of a hybrid model (cfg.npy's 11th entry: the RMSNorms' divisor, docs/grow.md): a backend (its
    cfg) or a checkpoint directory (STEP/cfg.npy or RUN/cfg.npy); None if unknown or absent (the row length, D)."""
    if model is None or isinstance(model, np.ndarray):
        return None
    cfg = getattr(model, "cfg", None)
    if cfg is not None and hasattr(cfg, "D0"):
        return int(cfg.D0)
    p = Path(getattr(model, "model_path", model))
    for f in (p / "cfg.npy", p.parent / "cfg.npy"):
        if p.is_dir() and f.exists():
            v = np.load(f)
            return int(v[10]) if len(v) > 10 and v[10] > 0 else None
    return None


class TCDictionary(Dictionary):
    """A transcoder of sae/transcoder.py (MLX; docs/transcoder.md) for the integer hybrid's FFN at site ffn.{layer}:
    kind "transcoder", code "tc-mlp" | "tc-sparse" | "tc-dense". Its parameters are read from the .npz with numpy and
    its forward (sae.transcoder.forward at inference) restated in numpy.

    The input transform. The site's input is Trace.mid[l] (the residual after attention, real = Q16 / 2^16); the
    transcoder was trained on the FFN's input h, mlp_norm's output: RMSNorm with the integer gain {l}.gm, then int8
    quantization, h = q a / 2^24 (sae/acts.py's ffn_in rows, dequantized as acts.to_real). ffn_input(x) computes
    exactly that (tern.intref_train.inorm on the trace's integers: bit for bit the dump's rows). Its linear form:
        h ~= (x * in_gain) * in_scale(x),   in_gain = gm / 2^16,   in_scale_t = 127 a_t / (2^8 m_t)
    (m_t = max |x_t gm| in Q16, a_t the row's int8 unit Q24: what the model divides by), equal to h up to the int8
    rounding: at most half a quantization step a_t / 2^25 per element. The encoders read h * norm_in.

    tc-mlp: features z = TopK(ReLU(pre)), pre = h W_enc + b_enc (W_enc here includes norm_in), acts = z, decode(acts)
      = acts W_dec + b_dec (W_dec, b_dec / norm_out: real units); the skip connection h W_skip (if any) is in d(x),
      the reconstruction, but not in decode(acts): for attribution it belongs to the error node.
    tc-sparse: 2n code units, ids 0..n-1 the x code, n..2n-1 the y code; activation = the gained code value g z
      (z in {0, 1} binary, {-1, 0, +1} trit: signed); out = s U^T sum_{a in x, b in y} vx_a vy_b C[a, b] + b_out.
      decode(acts, x) needs x when the per-token scale or the pair selection (pairs) depend on it. W_enc / b_enc: the
      selection scores [pre_x, pre_y] (pre / rms with pre_norm); W_dec: None (a unit has no single output direction:
      unit_directions gives the mean one of its active pairs).
    tc-dense: no sparse features (F = 0): for splicing and evaluation only."""

    def __init__(self, p, cfg, site=None, meta=None, gm=None):
        cfg = dict(TC_DEFAULTS, **cfg)
        if cfg["kind"] not in TC_KINDS:
            raise ValueError(f"unknown transcoder kind {cfg['kind']!r}")
        self.cfg, self.p = cfg, {n: np.asarray(v, np.float32) for n, v in p.items()}
        self.kind = "transcoder"
        self.tc, self.tc_code = cfg["kind"], cfg["code"]
        self.code = "tc-" + self.tc
        self.site = site or site_of_config(cfg)
        self.layer = parse_site(self.site)[1] if self.site else None
        D = self.d_in = self.d_out = int(cfg["d"])
        self.n, self.k = int(cfg["n"]), int(cfg["k"])
        self.norm_in, self.norm_out = float(cfg["norm_in"]), float(cfg["norm_out"])
        self.norm = self.norm_in
        P, ni, no = self.p, np.float32(self.norm_in), np.float32(self.norm_out)
        self.pre_bias = np.zeros(D, np.float32)
        if self.tc == "mlp":
            self.F = self.n
            self.W_enc, self.b_enc = P["W_enc"] * ni, P["b_enc"]
            self.W_dec, self.b_dec = P["W_dec"] / no, P["b_dec"] / no
        elif self.tc == "sparse":
            self.F = 2 * self.n
            r = [P[f"rms_{w}"] + np.float32(1e-6) if cfg["pre_norm"] else np.float32(1) for w in "xy"]
            self.W_enc = np.concatenate([P["W_x"] / r[0], P["W_y"] / r[1]], 1) * ni
            self.b_enc = np.concatenate([P["b_x"] / r[0], P["b_y"] / r[1]])
            self.W_dec, self.b_dec = None, P["b_out"] / no
        else:
            self.F = self.k = 0
            self.W_enc, self.b_enc = np.zeros((D, 0), np.float32), np.zeros(0, np.float32)
            self.W_dec, self.b_dec = np.zeros((0, D), np.float32), P["b"] / no
        self.gm = None if gm is None else np.asarray(gm, np.int64).reshape(-1)
        self.d0 = None              # the model's base width D0 (the norm's divisor; None: the row length)
        self.meta = meta if meta is not None else {}

    @classmethod
    def from_file(cls, path, z, cfg, site=None, meta=None, model=None):
        path = Path(path)
        try:
            st = site or (path.stem if parse_site(path.stem) else None)
        except ValueError:
            st = site
        st = st or site_of_config(cfg)
        if st is None:
            raise ValueError(f"{path}: a transcoder without a layer in its config: give its site (ffn.L)")
        if parse_site(st)[0] != "ffn":
            raise ValueError(f"{path}: a transcoder is an ffn.L dictionary, not {st}")
        d = cls(z, cfg, st, meta)
        cands = [model] if model is not None else [path.parent.parent if path.parent.name == "dictionaries" else None,
                                                   cfg.get("checkpoint")]
        for c in cands:          # unbound if none has the gain: encode / d(x) then raise (_need_gm)
            gm = _gm_of(c, d.layer)
            if gm is not None and len(gm) == d.d_in:
                d.bind(gm, d0=_d0_of(c))
                break
        if meta is None:
            d.meta = tc_meta(path, d)
        return d

    def bind(self, model, d0=None):
        """Bind to the hybrid's layer: model a backend, a checkpoint directory or the gain gm itself (then d0: the
        model's base width D0, if not its D)."""
        gm = model if isinstance(model, np.ndarray) else _gm_of(model, self.layer)
        if gm is None or len(gm) != self.d_in:
            raise ValueError(f"{self.site}: no mlp_norm gain of width {self.d_in} in {model}")
        self.gm = np.asarray(gm, np.int64).reshape(-1)
        self.d0 = d0 if d0 is not None else _d0_of(model)
        return self

    # what the UI and the attribution need to know
    @property
    def signed(self):
        return self.tc == "sparse" and self.tc_code == "trit"

    @property
    def graphable(self):
        return self.tc == "mlp"

    @property
    def has_features(self):
        return self.F > 0

    @property
    def units(self):
        """tc-sparse: n (ids below are x units, the others y units); else None."""
        return self.n if self.tc == "sparse" else None

    @property
    def arch(self):
        """A short label: tc-sparse binary k8 n64 (r, scale, pairs if set), tc-mlp k16 n512 (skip), tc-dense n80."""
        c = self.cfg
        if self.tc == "dense":
            return f"tc-dense n{self.n}"
        if self.tc == "mlp":
            return f"tc-mlp k{self.k} n{self.n}" + (" skip" if c["skip"] else "")
        return (f"tc-sparse {self.tc_code} k{self.k} n{self.n}" + (f" r{c['r']}" if c["r"] else "") +
                (f" pairs{c['pairs']}" if c["pairs"] else "") + (" scale" if c["scale"] else ""))

    @property
    def features_note(self):
        if self.tc == "dense":
            return ("no features (dense transcoder): it stands in for the FFN for splicing and evaluation only")
        if self.tc == "sparse":
            return (f"code units: ids 0..{self.n - 1} are the x code (x0..), {self.n}..{2 * self.n - 1} the y code "
                    "(y0..); activation = the gained code value" + (" (signed)" if self.signed else "") + "; logit "
                    "effects: the mean output direction of the unit's active pairs, per unit of activation")
        return None

    # the input transform
    def _need_gm(self):
        if self.gm is None:
            raise ValueError(f"{self.site}: this sae/transcoder.py transcoder is not bound to an integer hybrid "
                             f"checkpoint (it reads layer {self.layer}'s mlp_norm output, with the model's gain "
                             f"{self.layer}.gm): load it with model=the checkpoint")
        return self.gm

    def _ints(self, x):
        return np.rint(np.asarray(x, np.float64) * Q16).astype(np.int64)

    def ffn_input(self, x):
        """h (T, d) float32: the hybrid's FFN input from Trace.mid[l] rows x, exactly as the model computes it and
        sae/acts.py dumps it (site ffn_in: q a / 2^24)."""
        from tern import intref_train as RT
        q, a, _ = RT.inorm(self._ints(x), self._need_gm(), self.d0)
        return q.astype(np.float32) * (a.astype(np.float64) / 2.0 ** 24).astype(np.float32)[:, None]

    @property
    def in_gain(self):
        return self._need_gm() / 2.0 ** R.F_G

    def in_scale(self, x):
        from tern import intref_train as RT
        gm, xi = self._need_gm(), self._ints(x)
        m = np.abs(R.sat(R.rshr(xi * gm, R.F_G), 32)).max(axis=-1)
        _, a, _ = RT.inorm(xi, gm, self.d0)
        return np.where(m > 0, 127.0 * a / (2.0 ** (R.F_A - R.F_G) * np.maximum(m, 1)), 0.0)

    # the forward (sae.transcoder.forward, inference) in numpy
    def pre(self, x):
        """The encoder's pre-activations of h (tc-mlp: pre; tc-sparse: the selection scores [pre_x, pre_y])."""
        return self.ffn_input(x) @ self.W_enc + self.b_enc

    def _code(self, pre):
        """(idx (B, k), levels (B, k)) as sae.transcoder.code_of (no anneal)."""
        k = self.k
        sc = np.abs(pre) if self.tc_code == "trit" else pre
        idx = np.argpartition(-sc, k - 1, axis=1)[:, :k] if k < sc.shape[1] else np.tile(np.arange(k), (len(sc), 1))
        if self.tc_code == "trit":
            return idx, np.where(np.take_along_axis(pre, idx, 1) >= 0, 1.0, -1.0).astype(np.float32)
        return idx, np.ones(idx.shape, np.float32)

    def _gains(self, w):
        return np.exp(np.float32(math.sqrt(self.d_in)) * self.p["lg_" + w]) if self.cfg["gain"] else None

    def _sparse(self, hn):
        """The sparse codes of normalized inputs hn: ix, iy, levels qx, qy, gained vx, vy, px, py (selection)."""
        P, c = self.p, self.cfg
        px, py = hn @ P["W_x"] + P["b_x"], hn @ P["W_y"] + P["b_y"]
        if c["pre_norm"]:
            px, py = px / (P["rms_x"] + np.float32(1e-6)), py / (P["rms_y"] + np.float32(1e-6))
        (ix, qx), (iy, qy) = self._code(px), self._code(py)
        gx, gy = self._gains("x"), self._gains("y")
        vx = qx * gx[ix] if gx is not None else qx
        vy = qy * gy[iy] if gy is not None else qy
        return {"ix": ix, "iy": iy, "qx": qx, "qy": qy, "vx": vx, "vy": vy, "px": px, "py": py}

    def _pairs(self, f):
        """(pair (B, P) cell ids a n + b, w (B, P) = vx_a vy_b): all k^2, or the `pairs` best by |px_a| + |py_b|."""
        n, k, B = self.n, self.k, len(f["ix"])
        pair = (f["ix"][:, :, None] * n + f["iy"][:, None, :]).reshape(B, k * k)
        w = (f["vx"][:, :, None] * f["vy"][:, None, :]).reshape(B, k * k)
        P = int(self.cfg["pairs"])
        if P:
            sx = np.abs(np.take_along_axis(f["px"], f["ix"], 1))
            sy = np.abs(np.take_along_axis(f["py"], f["iy"], 1))
            j = np.argpartition(-(sx[:, :, None] + sy[:, None, :]).reshape(B, k * k), P - 1, axis=1)[:, :P]
            pair, w = np.take_along_axis(pair, j, 1), np.take_along_axis(w, j, 1)
        return pair, w

    def _scale(self, hn):
        P = self.p
        return np.logaddexp(hn @ P["w_s"][:, None] + P["b_s"], 0.0).astype(np.float32) if self.cfg["scale"] else None

    def _cube(self, pair, w, hn):
        """The normalized output of the active cells: s U^T sum w C[pair] + b_out."""
        P = self.p
        C = P["C"]
        B, Pn = pair.shape
        step = max(1, TC_CHUNK // max(1, Pn * C.shape[1]))
        o = np.concatenate([np.einsum("bp,bpr->br", w[i:i + step], C[pair[i:i + step]]) for i in range(0, B, step)]) \
            if B else np.zeros((0, C.shape[1]), np.float32)
        if self.cfg["r"]:
            o = o @ P["U"]
        s = self._scale(hn)
        if s is not None:
            o = o * s
        return o + P["b_out"]

    def _dense(self, hn):
        P = self.p
        x, y = hn @ P["W_x"], hn @ P["W_y"]
        x = x / np.sqrt((x * x).sum(-1, keepdims=True) + np.float32(1e-12))
        y = y / np.sqrt((y * y).sum(-1, keepdims=True) + np.float32(1e-12))
        n, B = self.n, len(hn)
        step = max(1, TC_CHUNK // max(1, n * n))
        out = [(x[i:i + step, :, None] * y[i:i + step, None, :]).reshape(-1, n * n) @ P["C"]
               for i in range(0, B, step)]
        return (np.concatenate(out) if out else np.zeros((0, self.d_out), np.float32)) + P["b"]

    def _forward(self, x):
        """(levels, acts (T, F), the output in real units (T, d))."""
        P = self.p
        hn = self.ffn_input(x) * np.float32(self.norm_in)
        T = len(hn)
        if self.tc == "dense":
            z = np.zeros((T, 0), np.float32)
            return z, z, (self._dense(hn) / np.float32(self.norm_out)).astype(np.float32)
        if self.tc == "mlp":
            pre = hn @ P["W_enc"] + P["b_enc"]
            z = (np.maximum(pre, 0) * _topk_mask(pre, self.k)).astype(np.float32)
            y = z @ P["W_dec"] + P["b_dec"]
            if self.cfg["skip"]:
                y = y + hn @ P["W_skip"]
            return z, z, (y / np.float32(self.norm_out)).astype(np.float32)
        f = self._sparse(hn)
        y = self._cube(*self._pairs(f), hn)
        n, rows = self.n, np.arange(T)[:, None]
        acts, lev = np.zeros((T, 2 * n), np.float32), np.zeros((T, 2 * n), np.float32)
        acts[rows, f["ix"]], acts[rows, n + f["iy"]] = f["vx"], f["vy"]
        lev[rows, f["ix"]], lev[rows, n + f["iy"]] = f["qx"], f["qy"]
        return lev, acts, (y / np.float32(self.norm_out)).astype(np.float32)

    def skip_out(self, x):
        """tc-mlp with skip: h W_skip in real units (the part of d(x) that decode(acts) leaves out); else 0."""
        if self.tc != "mlp" or not self.cfg["skip"]:
            return np.zeros((len(x), self.d_out), np.float32)
        return (self.ffn_input(x) * np.float32(self.norm_in)) @ self.p["W_skip"] / np.float32(self.norm_out)

    def decode(self, acts, x=None):
        """tc-mlp: acts W_dec + b_dec (without the skip term). tc-sparse: the cube read at the active units of acts
        (k per code; x is needed for a per-token scale or a pair selection). tc-dense: nothing to decode."""
        if self.tc == "mlp":
            return super().decode(acts)
        if self.tc == "dense":
            raise ValueError("a dense transcoder has no features to decode: call it on x")
        acts = np.asarray(acts, np.float32)
        n, k = self.n, self.k
        need = self.cfg["scale"] or self.cfg["pairs"]
        if need and x is None:
            raise ValueError("this sparse transcoder's output depends on x (scale / pairs): decode(acts, x)")
        hn = self.ffn_input(x) * np.float32(self.norm_in) if x is not None else None
        f = {}
        for w, part in (("x", acts[:, :n]), ("y", acts[:, n:])):
            idx = np.argpartition(-np.abs(part), k - 1, axis=1)[:, :k] if k < n else np.tile(np.arange(k), (len(part), 1))
            f["i" + w], f["v" + w] = idx, np.take_along_axis(part, idx, 1)
        if self.cfg["pairs"]:
            g = self._sparse(hn)
            f["px"], f["py"] = g["px"], g["py"]
        if hn is None:
            hn = np.zeros((len(acts), self.d_in), np.float32)
        return (self._cube(*self._pairs(f), hn) / np.float32(self.norm_out)).astype(np.float32)

    def unit_directions(self, X):
        """tc-sparse: (2n, d) per code unit the mean, over the rows of X where it is active, of its output per unit
        of its activation (real units): x unit a: s U^T sum_{b active} vy_b C[a, b]; y unit b likewise with vx_a.
        Pairs with both units active count for both (a direction of each, holding the other fixed)."""
        n, C = self.n, self.p["C"]
        Wx, Wy, cnt = np.zeros(n * n), np.zeros(n * n), np.zeros(2 * n)
        for i in range(0, len(X), CHUNK):
            hn = self.ffn_input(X[i:i + CHUNK]) * np.float32(self.norm_in)
            f = self._sparse(hn)
            pair, _ = self._pairs(f)
            s = self._scale(hn)
            s = np.ones((len(hn), 1), np.float32) if s is None else s
            vx_full = np.zeros((len(hn), n), np.float64)
            vy_full = np.zeros((len(hn), n), np.float64)
            rows = np.arange(len(hn))[:, None]
            vx_full[rows, f["ix"]], vy_full[rows, f["iy"]] = f["vx"], f["vy"]
            a, b = pair // n, pair % n
            Wx += np.bincount(pair.ravel(), weights=(s * vy_full[rows, b]).ravel(), minlength=n * n)
            Wy += np.bincount(pair.ravel(), weights=(s * vx_full[rows, a]).ravel(), minlength=n * n)
            cnt += np.bincount(np.concatenate([f["ix"].ravel(), n + f["iy"].ravel()]), minlength=2 * n)
        C3 = C.astype(np.float64).reshape(n, n, -1)
        dx = np.einsum("ab,abr->ar", Wx.reshape(n, n), C3)
        dy = np.einsum("ab,abr->br", Wy.reshape(n, n), C3)
        dirs = np.concatenate([dx, dy]) / np.maximum(cnt, 1)[:, None]
        if self.cfg["r"]:
            dirs = dirs @ self.p["U"].astype(np.float64)
        return (dirs / self.norm_out).astype(np.float32)

    def logit_directions(self, X):
        """The rows whose logit effects a feature's dashboard shows: tc-mlp W_dec; tc-sparse unit_directions(X)."""
        return self.unit_directions(X) if self.tc == "sparse" else self.W_dec

    def config(self):
        c = dict(self.cfg)
        if self.site:
            c.update(layer=self.layer, dict_site=self.site)
        return c

    def info(self):
        return {"site": self.site, "kind": self.kind, "code": self.code, "arch": self.arch, "signed": self.signed,
                "units": self.units, "layer": self.layer, "d_in": self.d_in, "d_out": self.d_out, "F": self.F,
                "k": self.k, "features_note": self.features_note}

    def save(self, path):
        """<stem>.json (the meta); the .npz in sae/transcoder.py's format only if path does not exist yet (`add`
        links the trained file: it is left as sae/transcoder.py wrote it)."""
        path = Path(path)
        _with_site(self)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            write_transcoder(path, self.p, self.config())
        path.with_suffix(".json").write_text(json.dumps({**self.meta, **self.info()}, separators=(",", ":")))
        return path


def tc_meta(path, d):
    """The meta of an sae/transcoder.py file without our .json: its config, its <file>.metrics.json (fvu; l0 and
    dead_frac from the code statistics) and <file>.splice.json (delta -> delta_nll)."""
    m = {}
    mp = Path(str(path) + ".metrics.json")
    if mp.exists():
        met = json.loads(mp.read_text())
        m["fvu"] = met.get("fvu")
        if isinstance(met.get("z"), dict):
            m.update(l0=met["z"].get("l0"), dead_frac=met["z"].get("dead"))
        elif isinstance(met.get("x"), dict) and isinstance(met.get("y"), dict):
            m.update(l0=2.0 * d.k, dead_frac=(met["x"].get("dead", 0) + met["y"].get("dead", 0)) / 2)
    sp = Path(str(path) + ".splice.json")
    if sp.exists():
        m["delta_nll"] = json.loads(sp.read_text()).get("delta")
    out = {**d.info(), "config": d.cfg}
    if m:
        out["metrics"] = m
    return out


def unit_token_stats(rows, units, tok, n_units):
    """Per unit (feature) its token entropy (bits) and top-token share over the rows it is active on: the per-unit
    arrays of sae.transcoder.unit_peek (numpy; its units are ours here: tc-sparse units carry both signs)."""
    if not len(rows):
        return np.zeros(n_units), np.zeros(n_units)
    tok = np.asarray(tok, np.int64)
    base = int(tok.max()) + 1
    key, c = np.unique(np.asarray(units, np.int64) * base + tok[rows], return_counts=True)
    g = key // base
    n = np.bincount(g, weights=c, minlength=n_units)
    ent = np.log2(np.maximum(n, 1)) - np.bincount(g, weights=c * np.log2(c), minlength=n_units) / np.maximum(n, 1)
    top = np.zeros(n_units)
    np.maximum.at(top, g, c)
    return ent, top / np.maximum(n, 1)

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
    """(V, D) float64: the real-valued head rows (logit ~ row . normed residual): the tied embedding's; a two-level
    head's rows of its linear scores s_v = gl_g(v) + l_v, E_v + G_g(v) (lens/attribution.py head_rows)."""
    if _kind(backend) == "int":
        M = _int_model(backend)
        return M.E8.astype(np.float64) * (M.Escale.astype(np.float64) / 2.0 ** R.F_E)[:, None]
    from . import attribution as A
    return A.head_rows(*_hybrid(backend))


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
    if a == "mid":
        return tr.mid[l], tr.mid[l]
    return tr.mid[l], tr.x[l + 1] - tr.mid[l]


def _to_q16(v):
    return np.rint(np.asarray(v, np.float64) * Q16).astype(np.int64)


def spliced_logits(backend, ids, site, fn, with_target=False):
    """Real logits (T, V) of the reference forward with the activation at site replaced: resid.l: the residual after
    layer l becomes fn(it); mid.l: the residual after layer l's attention becomes fn(it); ffn.l: layer l's FFN
    output becomes fn(the FFN's input, the residual after attention) (with_target: fn(input, the clean output)).
    fn works in real units, (T, d) -> (T, d), so fn = dictionary.__call__ splices a dictionary in either case; its result is rounded to the residual's Q16 integers (identity: the clean
    logits exactly)."""
    a, l = parse_site(site)
    ids = [int(t) for t in ids][-int(backend.info["max_len"]):]

    def hook(where, x, mid=None, clean=None):
        if where != a:
            return clean if where == "ffn" else x
        if a in ("resid", "mid"):
            return _to_q16(fn(x / Q16))
        out = fn(mid / Q16, clean / Q16) if with_target else fn(mid / Q16)
        return _to_q16(out)

    if _kind(backend) == "int":
        return _int_forward(_int_model(backend), ids, l, hook) / Q16
    cfg, par = _hybrid(backend)
    return _hybrid_forward(cfg, par, ids, l, hook) / Q16


def _int_forward(M, ids, layer, hook):
    """tern/intref.py forward_seq; at layer `layer` the residual after attention, the FFN output and the residual
    after the layer pass through hook."""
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
        if i == layer:
            x = R.sat(hook("mid", x), 32)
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
def _rope_tables(T, DH, t0, L):
    """(k's, q's) RoPE tables (IH.rope_tables: YaRN's for L over t0 when L > 0, a YaRN fine-tune's cfg.yarn)."""
    from tern import intref_hybrid as IH
    return IH.rope_tables(T, DH, t0, L)


def _hybrid_forward(cfg, par, ids, layer, hook):
    """tern/intref_hybrid.py Trainer.forward on one window (B = 1) with the hook at `layer`."""
    from tern import intref_hybrid as IH
    from tern import intref_train as RT
    T = len(ids)
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0, NG=getattr(cfg, "NG", 0))
    L, t0 = getattr(cfg, "yarn", (0, 0))
    table, tableq = _rope_tables(T, c.DH, t0, L)

    def W8(n):
        return IH.w8(par[n])

    D = c.D
    x = IH.embed(W8("E"), par["E.e"], np.asarray(ids, np.int64))
    for l in range(c.NL):
        hq, ha, _ = RT.inorm(x, par[f"{l}.ga"].reshape(-1), c.D0)
        qkv = IH.lin(hq, ha, W8(f"{l}.qkv"), par[f"{l}.qkv.e"], 20, IH.QKV_MAX)
        tk, tq = IH.ckpt_layer_tables(cfg, T, l, (table, tableq))   # (rope_glob: its global heads')
        q = IH.q_quant(IH.rope(qkv[:, :D], c, tq), c, getattr(cfg, "qlevels", 0))
        k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tk), c)
        v = IH.kv_quant(qkv[:, 2 * D:], c)
        o8, ao = IH.quant(IH.gate_par(par, l, hq, ha, IH.attend(q, k, v, IH.ckpt_lcfg(cfg, c, l)), c.H))
        xm = IH.lin(o8, ao, W8(f"{l}.o"), par[f"{l}.o.e"], 16, IH.I32MAX, res=x)
        if l == layer:
            xm = IH.clampc(hook("mid", xm), IH.I32MAX)
        mq, ma, _ = RT.inorm(xm, par[f"{l}.gm"].reshape(-1), c.D0)
        p = IH.lin(mq, ma, W8(f"{l}.xy"), par[f"{l}.xy.e"], 16, IH.P_MAX)
        c8, ac, _ = IH.codes(p, c)
        xy, axy = IH.pair(c8, ac, c)
        x = IH.cube(xy, axy, W8(f"{l}.C"), par[f"{l}.C.e"], xm, c)
        if l == layer:
            y = hook("ffn", None, xm, x - xm)
            x = IH.clampc(xm + IH.clampc(y, IH.I32MAX), IH.I32MAX)
            x = IH.clampc(hook("resid", x), IH.I32MAX)
    fq, fa, _ = RT.inorm(x, par["gf"].reshape(-1), c.D0)
    return I.hybrid_head(cfg, fq, fa, W8, lambda n: par[n + ".e"])["logits"]     # (a two-level head: log p(v))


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
            # ffn inputs stay float64: a transcoder of sae/transcoder.py rounds them back to the model's Q16 integers
            acc[s][0].append(np.asarray(x, np.float64 if s.startswith("ffn.") else np.float32))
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


def logit_effects(backend, dictionary, n=N_LOGITS, W=None):
    """(top, bottom) (F, n) token ids and their values (F, n) each: W_dec's rows (or W's; residual space) dotted with
    the real embedding rows (unembed), largest / smallest first: ((top_ids, top_vals), (bottom_ids, bottom_vals))."""
    U = unembed(backend)
    n = min(n, U.shape[0])
    W = np.asarray(dictionary.W_dec if W is None else W, np.float64)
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




def train_numpy(inputs, targets, kind, F, k, steps, lr=1e-3, batch=256, seed=0, site=None, aux_k=None,
                dead_steps=50, log=None):
    """The numpy trainer (no MLX): a TopK dictionary (kind "sae": targets are the inputs; "transcoder") trained
    with Adam on the normalized mean squared error (the FVU of a batch), decoder rows kept at unit norm (the
    gradient's component along each row removed, then renormalized), W_enc initialized to W_dec^T, and the AuxK loss
    (1/32 of how well the aux_k largest pre-activations of the dead latents, unfired for dead_steps steps,
    reconstruct the error) reviving dead latents: sae/model.py's topk without its warmup and BatchTopK. Trained on
    inputs and targets scaled to unit mean squared value per dimension (norm = 1 / that scale, in sae/'s format).
    Deterministic per seed. site: the dictionary's (needed by evaluate, dashboards, save).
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
    # sae/'s format: the normalized parameters, norm = 1 / sx (inputs), norm_out = 1 / sy (targets)
    cfg = {"d": d_in, "m": F, "k": k, "kind": "topk" if kind == "sae" else "transcoder", "scale": "ls",
           "k_aux": aux_k, "aux_coef": AUX_COEF, "norm": 1.0 / sx, "select": "token", "gain": False,
           "pre_norm": False, "matryoshka": [], "trainer": "chat.dictionaries numpy", "steps": steps, "batch": B}
    if kind == "transcoder":
        P["pre_bias"] = pre_bias_fixed
        cfg.update(d_out=d_out, norm_out=1.0 / sy)
    return Dictionary.from_sae(P, cfg, site)



def train(inputs, targets, kind, F, k, steps, lr=None, batch=256, seed=0, site=None, code="topk", trainer="auto",
          log=None, **sae_opts):
    """A Dictionary trained on collected activations. kind "sae" (targets are the inputs) goes to sae/train.py's
    train when MLX is installed (trainer "auto" or "sae": every code, topk / trit / trit2 / binary, and its options
    sae_opts: select, gain, pre_norm, matryoshka, anneal, b_dec, resample_every, dead_tokens, ...; lr default sae/'s,
    2e-4 / sqrt(F / 2^14)), else (or trainer "numpy") to train_numpy (code topk only; deterministic per seed; lr
    default 1e-3). kind "transcoder" always trains in numpy (sae/ has no transcoders). site: the dictionary's (needed
    by evaluate, dashboards, save)."""
    if kind not in ("sae", "transcoder"):
        raise ValueError(f"kind {kind!r}: sae or transcoder")
    if code not in CODES:
        raise ValueError(f"code {code!r}: one of {', '.join(CODES)}")
    use_sae = kind == "sae" and (trainer == "sae" or (trainer == "auto" and mlx_available()))
    if trainer == "sae" and not use_sae:
        raise ValueError("sae/train.py trains SAEs only (kind sae)")
    if not use_sae:
        if code != "topk" or sae_opts:
            raise ValueError(f"code {code} / options {sorted(sae_opts)} need sae/train.py (MLX): the numpy trainer "
                             "has TopK only")
        nlog = (lambda step, f, dead: log(step, f, dead)) if log else None
        return train_numpy(inputs, targets, kind, F, k, steps, lr=lr or 1e-3, batch=batch, seed=seed, site=site,
                           log=nlog)
    from sae import train as ST
    X = np.asarray(inputs, np.float32)
    B = min(batch, len(X))
    p, cfg, hist = ST.train(ST.Rows(X), X.shape[1], F, k, kind=code, steps=steps, batch=B, lr=lr, seed=seed,
                            quiet=log is None, log_every=max(1, min(100, steps)), **sae_opts)
    c = dict(_asdict(cfg), trainer="sae/train.py", steps=steps, batch=B)
    d = Dictionary.from_sae(p, c, site)
    if log and hist:
        log(steps - 1, hist[-1]["fvu"], hist[-1]["dead"])
    return d


def _asdict(cfg):
    from dataclasses import asdict
    return asdict(cfg)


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
            "dead_frac": float((np.bincount(feats, minlength=d.F) == 0).mean()) if d.F else None,
            "delta_nll": ns - nc, "nll": nc, "tokens": len(X)}


# ------------------------------------------------------------------ dashboards

def _examples(sel, rows, vals, sign, windows, starts, win_of, n):
    """Up to n contexts of the largest sign * act among entries sel (one feature's), not overlapping."""
    act_at = dict(zip(rows[sel].tolist(), vals[sel].tolist()))
    ex, taken = [], []
    for j in sel[np.argsort(-sign * vals[sel], kind="stable")]:
        if sign * vals[j] <= 0:
            break
        r = rows[j]
        w, p = int(win_of[r]), int(r - starts[win_of[r]])
        if any(w == w2 and abs(p - p2) < CTX_AFTER for w2, p2 in taken):
            continue
        taken.append((w, p))
        s, e = max(0, p - CTX_BEFORE), min(len(windows[w]), p + CTX_AFTER + 1)
        seg = [act_at.get(int(starts[w]) + i, 0.0) for i in range(s, e)]
        ex.append({"ids": windows[w][s:e], "acts": [round(float(v), 5) for v in seg], "max_pos": p - s})
        if len(ex) == n:
            break
    return ex


def dashboards(backend, dictionary, windows, data=None, n_examples=N_EXAMPLES):
    """dictionary.meta["features"]: per feature its density (share of tokens it is active on), mean activation (when
    active), max activation, the tokens whose logits its decoder row raises / lowers most (top_logits / bottom_logits:
    [token id, W_dec row . the token's real embedding row]), its top-activating contexts (examples: ids, the
    feature's act per token, max_pos) and the tokens it is most often active on (top_tokens: [token id, count]), as
    sae/features.py reports them. A signed code (trit, trit2) has two polarities: density, mean_act and max_act count
    both (|act|), examples are the largest + acts, neg_density / neg_examples the - side's (whose logit effects are
    the + side's negated). Returns the list."""
    d = _with_site(dictionary)
    windows = [[int(t) for t in w][-int(backend.info["max_len"]):] for w in windows]
    if not d.has_features:                                    # a dense transcoder: nothing to show
        d.meta["features"] = []
        return []
    if data is None:
        data = collect(backend, windows, [d.site])[d.site]
    X = data[0]
    starts = np.cumsum([0] + [len(w) for w in windows])
    toks = np.concatenate([np.asarray(w, np.int64) for w in windows]) if windows else np.zeros(0, np.int64)
    rows, feats, vals = encode_sparse(d, X)                   # k nonzeros a row
    N = len(X)
    count = np.bincount(feats, minlength=d.F)
    neg = np.bincount(feats[vals < 0], minlength=d.F)
    total = np.bincount(feats, weights=np.abs(vals), minlength=d.F)
    mx = np.zeros(d.F)
    np.maximum.at(mx, feats, np.abs(vals))
    W = d.logit_directions(X) if hasattr(d, "logit_directions") else d.W_dec
    (ti, tv), (bi, bv) = logit_effects(backend, d, W=W)
    live = np.abs(np.asarray(W)).sum(1) > 0                   # a tc-sparse unit never active has no direction
    tcd = isinstance(d, TCDictionary)
    if tcd:
        ent, top_share = unit_token_stats(rows, feats, toks, d.F)
    order = np.argsort(feats, kind="stable")
    bounds = np.searchsorted(feats[order], np.arange(d.F + 1))
    win_of = np.searchsorted(starts, np.arange(N), side="right") - 1
    out = []
    for f in range(d.F):
        sel = order[bounds[f]:bounds[f + 1]]
        tk, tc = np.unique(toks[rows[sel]], return_counts=True) if len(sel) else (np.zeros(0, int), np.zeros(0, int))
        o = np.argsort(-tc, kind="stable")[:8]
        e = {"id": f, "density": float(count[f] / max(N, 1)),
             "mean_act": float(total[f] / count[f]) if count[f] else 0.0, "max_act": float(mx[f]),
             "top_logits": [[int(t), round(float(v), 5)] for t, v in zip(ti[f], tv[f])] if live[f] else [],
             "bottom_logits": [[int(t), round(float(v), 5)] for t, v in zip(bi[f], bv[f])] if live[f] else [],
             "examples": _examples(sel, rows, vals, 1, windows, starts, win_of, n_examples),
             "top_tokens": [[int(tk[i]), int(tc[i])] for i in o]}
        if d.signed:
            e["neg_density"] = float(neg[f] / max(N, 1))
            e["neg_examples"] = _examples(sel, rows, vals, -1, windows, starts, win_of, n_examples)
        if tcd:
            if d.units:
                e["unit"] = f"x{f}" if f < d.units else f"y{f - d.units}"
            if count[f]:
                e["token_entropy"], e["top_token_share"] = round(float(ent[f]), 4), round(float(top_share[f]), 4)
        out.append(e)
    d.meta["features"] = out
    if tcd and d.tc == "sparse":
        d.meta["logit_effects"] = ("the mean output direction of the unit's active pairs per unit of activation, "
                                   f"over the {N} dashboard tokens (TCDictionary.unit_directions)")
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
    """n random windows of T tokens of a prepared corpus (ternary/corpus.py's layout: data/ for tinystories, else
    data/<corpus>/; uint16 {split}.bin)."""
    from ternary.corpus import corpus_dir
    d = corpus_dir(corpus)
    f = d / f"{split}.bin"
    if not f.exists():
        raise SystemExit(f"corpus {corpus!r}: {f} missing (prepare it: phase0/data.py, phase0/web_data.py)")
    tok = read_tokens(f)
    starts = np.random.default_rng(seed).integers(0, len(tok) - T - 1, size=n)
    return [tok[s:s + T].astype(np.int64).tolist() for s in starts], d / "tokenizer.json"




def _windows_of(a, backend):
    """(windows, T) of the CLI's --text / --corpus options."""
    from chat.engine import run_tokenizer
    from ternary.paths import ROOT
    from ternary.tokens import BOS, Tokenizer
    T = min(a.len or min(128, int(backend.info["max_len"])), int(backend.info["max_len"]))
    if a.text:
        tokp = a.tokenizer or run_tokenizer(a.model) or ROOT / "data" / "tokenizer.json"
        windows = text_windows([BOS] + Tokenizer(tokp).encode(Path(a.text).read_text()), a.windows, T)
    else:
        windows, _ = corpus_windows(a.corpus, a.windows, T, a.seed)
    if not windows:
        raise SystemExit("no windows: the text is too short")
    vocab = int(backend.info["vocab"])
    if max(max(w) for w in windows) >= vocab:
        raise SystemExit(f"token ids past the model's vocabulary ({vocab}): the wrong --tokenizer?")
    return windows, T


def _split(windows):
    """(training, held-out) windows: an eighth (at least one) held out; one window serves both."""
    n_eval = max(1, len(windows) // 8) if len(windows) > 1 else 0
    return windows[:len(windows) - n_eval], (windows[len(windows) - n_eval:] or windows)


def _finish(backend, d, eval_w, ev, all_w, all_x, extra, path):
    """Evaluate, dashboards, save; print a line."""
    m = evaluate(backend, d, eval_w, data=ev)
    d.meta = {**extra, "metrics": {k_: m[k_] for k_ in ("fvu", "l0", "dead_frac", "delta_nll")}, "nll": m["nll"]}
    dashboards(backend, d, all_w, data=(all_x, None))
    d.save(path)
    print(f"{d.site} ({d.kind} {d.code}, F {d.F}, k {d.k}): fvu {m['fvu']:.4f}  l0 {m['l0']:.1f}  "
          f"dead {m['dead_frac']:.3f}  delta nll {m['delta_nll']:+.4f} (clean {m['nll']:.4f})  -> {path}", flush=True)
    return m


def _add_source(t):
    t.add_argument("--model", required=True, help="an integer model .npz or an integer hybrid checkpoint RUN/step_N")
    t.add_argument("--tokenizer", default=None, help="for --text (default: the run's / data/tokenizer.json)")
    src = t.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="a text file: its tokens, cut into windows")
    src.add_argument("--corpus", help="a prepared corpus (tinystories, data/<name>): random windows of valid.bin")
    t.add_argument("--windows", type=int, default=64, help="windows to collect (an eighth, at least one, held out "
                   "for the metrics)")
    t.add_argument("--len", type=int, default=None, help="window length (default: min(128, the context))")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default=None, help="default: <model dir>/dictionaries")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m lens.dictionaries", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="collect activations, train (sae/train.py, or numpy), evaluate, dashboards, save")
    _add_source(t)
    t.add_argument("--sites", default="all", help="resid.0,mid.1,ffn.1,... or all (resid and ffn of every layer)")
    t.add_argument("--kind", default=None, choices=["sae", "transcoder"],
                   help="default: sae for resid / mid sites, transcoder for ffn sites")
    t.add_argument("--code", default="topk", choices=CODES, help="the SAEs' code (sae/model.py kind; not topk: MLX)")
    t.add_argument("--trainer", default="auto", choices=["auto", "sae", "numpy"],
                   help="auto: sae/train.py if MLX is installed, else numpy (transcoders: numpy)")
    t.add_argument("--width", type=int, default=None, help="latents F (default 8 x the model's width)")
    t.add_argument("--k", type=int, default=32, help="active latents per token")
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--lr", type=float, default=None, help="default: sae/'s 2e-4 / sqrt(F / 2^14), numpy 1e-3")
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--select", choices=("token", "batch"), default=None, help="sae/: BatchTopK")
    t.add_argument("--gain", action="store_true", help="sae/ trit: a learned per-latent gain")
    t.add_argument("--pre-norm", action="store_true", help="sae/ trit: select on |pre| / the latent's running RMS")
    t.add_argument("--anneal", type=float, default=None, help="sae/ trit: anneal the codes over this fraction")
    t.add_argument("--matryoshka", default="", help="sae/: nested prefix sizes, e.g. 128,512")
    t.add_argument("--dead-tokens", type=int, default=None, help="sae/: dead after this many tokens unfired")
    a_ = sub.add_parser("add", help="add an SAE of sae/train.py or a transcoder of sae/transcoder.py (a .npz) to the "
                        "model's dictionaries: evaluate, dashboards; linked (or --copy) as <site>.npz")
    _add_source(a_)
    a_.add_argument("--sae", "--tc", dest="sae", required=True,
                    help="an sae/train.py output or an sae/transcoder.py one (.npz; transcoders: a hybrid --model)")
    a_.add_argument("--site", default=None, help="default: from its config (dump site resid / mid, layer; a "
                    "transcoder: ffn.<layer>)")
    a_.add_argument("--copy", action="store_true", help="copy the file instead of a symbolic link")
    a = p.parse_args(argv)

    from chat.engine import open_backend
    backend = open_backend("ref", a.model)
    _kind(backend)
    L = n_layers(backend)
    out = Path(a.out) if a.out else dict_dir(a.model)
    windows, T = _windows_of(a, backend)
    train_w, eval_w = _split(windows)

    if a.cmd == "add":
        cfg = read_config(a.sae)
        site = a.site or site_of_config(cfg)
        if site is None:
            raise SystemExit(f"{a.sae}: no site in its config (dump site {cfg.get('site')!r}): give --site")
        tc = is_tc_config(cfg)
        if parse_site(site)[1] >= L or parse_site(site)[0] == "ffn" and cfg.get("kind") != "transcoder" and not tc:
            raise SystemExit(f"site {site}: not an SAE site of this {L}-layer model")
        if tc and (parse_site(site)[0] != "ffn" or _kind(backend) != "hybrid"):
            raise SystemExit(f"{a.sae}: an sae/transcoder.py transcoder replaces an FFN of the integer hybrid: site "
                             f"ffn.L of a hybrid checkpoint, not {site} of {a.model}")
        dst = out / f"{site}.npz"
        out.mkdir(parents=True, exist_ok=True)
        if Path(a.sae).resolve() != dst.resolve():
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if a.copy:
                shutil.copyfile(a.sae, dst)
            else:
                os.symlink(Path(a.sae).resolve(), dst)
        d = Dictionary.load(dst, site=site, model=backend if tc else None)
        if d.d_in != int(backend.info["dim"]):
            raise SystemExit(f"{a.sae}: d {d.d_in}, the model's width {backend.info['dim']}")
        print(f"evaluating {a.sae} as {site} on {len(eval_w)} held-out windows of {T} tokens", flush=True)
        ev = collect(backend, eval_w, [site])[site]
        allx = collect(backend, eval_w + train_w, [site])[site][0]
        extra = {"source": str(a.sae), "config": d.cfg}
        d.meta = {}
        _finish(backend, d, eval_w, ev, eval_w + train_w, allx, extra, dst)
        return 0

    sites = all_sites(L) if a.sites == "all" else [s.strip() for s in a.sites.split(",") if s.strip()]
    for s in sites:
        if parse_site(s)[1] >= L:
            raise SystemExit(f"site {s}: the model has {L} layers")
    D = int(backend.info["dim"])
    F = a.width or 8 * D
    opts = {k_: v for k_, v in (("select", a.select), ("anneal", a.anneal), ("dead_tokens", a.dead_tokens)) if v}
    if a.gain:
        opts["gain"] = True
    if a.pre_norm:
        opts["pre_norm"] = True
    if a.matryoshka:
        opts["matryoshka"] = tuple(int(v) for v in a.matryoshka.split(","))
    print(f"collecting {len(train_w)} + {len(eval_w)} windows of {T} tokens, sites {', '.join(sites)}", flush=True)
    tr_data, ev_data = collect(backend, train_w, sites), collect(backend, eval_w, sites)
    for s in sites:
        kind = a.kind or ("transcoder" if s.startswith("ffn") else "sae")
        X, Y = tr_data[s]

        def log(step, f, dead, s=s):
            print(f"  {s} step {step:5d}  fvu {f:.4f}  dead {dead:.3f}", flush=True)

        d = train(X, Y, kind, F, a.k, a.steps, lr=a.lr, batch=a.batch, seed=a.seed, site=s,
                  code=a.code if kind == "sae" else "topk", trainer=a.trainer, log=log,
                  **(opts if kind == "sae" else {}))
        extra = {"tokens_trained": a.steps * min(a.batch, len(X)), "tokens_collected": len(X),
                 "trainer": d.cfg.get("trainer")}
        _finish(backend, d, eval_w, ev_data[s], eval_w + train_w, np.concatenate([ev_data[s][0], X]), extra,
                out / f"{s}.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
