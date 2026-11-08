"""Latent reason_more for the integer hybrid (docs/latent_reason.md): an OPTIONAL recurrence that updates an actor's
working state without consuming a text token, advancing the position, adding a cache entry, reading anything external
or changing any weight. Opt-in per checkpoint: STEP/latent/ (latent.json + lat.npy / lat.e.npy / lat.g.npy); a
checkpoint without it has no recurrence and reason_step raises Unsupported (never a fallback to a thought token).

State of one actor (R = 1 row): z (D,) int64, the working state, steering the residual after layer `layer` (the
decoder's existing steering hook: examples/hybrid_int_decode.tern set_steer / steer_add on the CPU and the GPU), and
h, the decoder's final residual of the last position (Decoder.xlast). With p the committed length and t the last
committed token (position p - 1):

    reason step k -> k + 1:
        (q, a) = inorm(h_k, g_lat)                               # tern/intref_train.inorm, as every BitLinear input
        z_{k+1} = clampc(z_k + lin(q, a, W_lat, e_lat, 16, I32MAX), I32MAX)      # tern/intref_hybrid.lin
        h_{k+1}, logits_{k+1} = forward of t at position p - 1 over cache [0, p - 1), residual after layer `layer`
                                += z_{k+1}  (clamped)            # Decoder.forward_rows with steer {layer: z_{k+1}}

    The forward RE-ENCODES the committed token t in its own slot p - 1 (its K / V at layers > `layer` are rewritten
    under z_{k+1}; layers <= `layer` are bit-identical): no slot is added, pos stays p, no token is consumed.
    logits_{k+1} are the actor's next action distribution (the shared one: reason_more / call / spawn / ... / text).

    commit (the actor emits a real token): the token is fed as usual while z steers (z persists: every position fed
        after a reason step is steered by the current z, exactly as hybrid_int_gen steer=F start=S); the per-commit
        counter k resets to 0.
    reset: z = 0 and steering off (the next fed positions are the plain decoder's).

With z = 0 nothing is steered and every logit is the plain decoder's. W_lat is a NEW parameter: make_params(init=
"zero") is the identity recurrence (z stays 0), init="random" an explicitly UNTRAINED one; no pretrained weights know
it. Training it needs a backward through the recurrence (not here: docs/latent_reason.md "Missing").

Budgets: kmax reason steps between commits (latent.json), total_max per state; past either: LatentBudget.
"""

import json
import os
from dataclasses import dataclass

import numpy as np

from . import intref_hybrid as H
from . import intref_train as RT

I64 = np.int64
VERSION = 1
SUBDIR = "latent"
KMAX_LIMIT = 64


class Unsupported(Exception):
    pass


class LatentBudget(Exception):
    pass


@dataclass
class LatentParams:
    layer: int
    kmax: int
    trained: bool
    P: np.ndarray          # (D, D) int16 master (W8 = rshr(P, 8), as every matrix)
    e: np.ndarray          # (D,) int64 per-output-row exponents (real = W8 e / 2^32)
    g: np.ndarray          # (D,) int64 Q16 gains of the input norm
    quantization: str = "legacy_w8"
    training_steps: int = 0
    effective_updates: int = 0

    @property
    def W8(self):
        return H.w8(np.asarray(self.P, I64))

    def meta(self):
        version = 2 if self.quantization == "trit" else VERSION
        return {"kind": "latent", "version": version, "layer": int(self.layer), "kmax": int(self.kmax),
                "trained": bool(self.trained), "D": int(self.P.shape[0]),
                "quantization": self.quantization, "training_steps": int(self.training_steps),
                "effective_updates": int(self.effective_updates),
                "grouped_head": "original_factorized_distribution",
                "equation": "z' = clampc(z + lin(inorm(h, g), W, e, 16)); h', logits = forward(t, p-1; steer layer += z')"}


def make_params(cfg, layer, kmax=4, init="zero", seed=0, scale=0.05):
    """New (untrained) latent parameters for a checkpoint of cfg: init "zero" (the identity: z stays 0) or "random"
    (N(0, scale) reals as integers, as the trainer stores matrices)."""
    D = cfg.D
    if not 0 <= layer < cfg.NL:
        raise ValueError(f"layer {layer}: 0 .. {cfg.NL - 1}")
    if not 1 <= kmax <= KMAX_LIMIT:
        raise ValueError(f"kmax {kmax}: 1 .. {KMAX_LIMIT}")
    if init == "zero":
        P, e = np.zeros((D, D), np.int16), np.ones(D, I64)
    elif init == "random":
        w = np.random.default_rng(seed).normal(0, scale, (D, D))
        m = np.maximum(np.abs(w).max(axis=1), 1e-12)
        P = (np.round(w / m[:, None] * 127).astype(I64) << 8).astype(np.int16)
        e = np.round(m / 127 * 2.0 ** 32).astype(I64)
    else:
        raise ValueError(f"init {init}: zero or random")
    return LatentParams(layer, kmax, False, P, e, np.full(D, 1 << 16, I64))


def make_trit_params(cfg, layer, kmax=4, init="zero", seed=0, row_scale=1 << 24):
    """Version2: actual trits, master=t<<8, fixed nonzero Q32 training scale.

    Zero output preserves the base exactly without legacy zero fixture's e=1.
    The row scale is an explicit integer hyperparameter, not a learned benefit.
    """
    if not 0 <= layer < cfg.NL or not 1 <= kmax <= KMAX_LIMIT:
        raise ValueError("latent layer/kmax")
    if not 1 <= row_scale < 1 << 29:
        raise ValueError("trit latent row_scale: 1..2^29-1")
    if init == "zero":
        t = np.zeros((cfg.D, cfg.D), np.int16)
    elif init == "random":
        t = np.random.default_rng(seed).integers(-1, 2, (cfg.D, cfg.D), dtype=np.int16)
    else:
        raise ValueError("trit latent init: zero or random")
    return LatentParams(layer, kmax, False, t << 8, np.full(cfg.D, row_scale, I64),
                        np.full(cfg.D, 1 << 16, I64), "trit")


def save(lp, step):
    """lp into STEP/latent/ (refuses an existing one; never touches the checkpoint's own files)."""
    version = lp.meta()["version"]
    if version == 2:
        if not np.isin(lp.W8, [-1, 0, 1]).all() or not np.array_equal(lp.P, lp.W8 << 8):
            raise ValueError("version2 requires trit weights and exact master=t<<8")
        if lp.trained and (lp.training_steps < 1 or lp.effective_updates < 1 or not lp.W8.any()):
            raise ValueError("trained version2 requires optimizer steps and nonzero effective trit updates")
    d = os.path.join(str(step), SUBDIR)
    if os.path.exists(d):
        raise FileExistsError(d)
    os.makedirs(d)
    np.save(os.path.join(d, "lat.npy"), np.ascontiguousarray(lp.P, np.int16))
    np.save(os.path.join(d, "lat.e.npy"), np.asarray(lp.e, I64))
    np.save(os.path.join(d, "lat.g.npy"), np.asarray(lp.g, I64))
    with open(os.path.join(d, "latent.json"), "w") as f:
        json.dump(lp.meta(), f, indent=1)
    # the compiled decoder's copy (examples/hybrid_int_gen.tern lat_load): [version, layer, kmax, trained, D]
    meta = [version, lp.layer, lp.kmax, int(lp.trained), lp.P.shape[0]]
    if version == 2:
        meta += [1, lp.training_steps, lp.effective_updates]  # kind1=trit
    np.save(os.path.join(d, "meta.npy"), np.array(meta, I64))
    return d


def load(step, cfg):
    """STEP/latent/'s parameters, or None (a checkpoint without the recurrence)."""
    d = os.path.join(str(step), SUBDIR)
    if not os.path.exists(os.path.join(d, "latent.json")):
        return None
    m = json.load(open(os.path.join(d, "latent.json")))
    if m.get("kind") != "latent" or m.get("version") not in (1, 2):
        raise Unsupported(f"{d}: latent.json kind/version {m.get('kind')}/{m.get('version')} (want latent/{VERSION})")
    P = np.load(os.path.join(d, "lat.npy"))
    e, g = np.load(os.path.join(d, "lat.e.npy")).astype(I64), np.load(os.path.join(d, "lat.g.npy")).astype(I64)
    if P.shape != (cfg.D, cfg.D) or e.shape != (cfg.D,) or g.shape != (cfg.D,) or m["D"] != cfg.D:
        raise Unsupported(f"{d}: shapes {P.shape} {e.shape} {g.shape} for D = {cfg.D}")
    if not 0 <= m["layer"] < cfg.NL or not 1 <= m["kmax"] <= KMAX_LIMIT:
        raise Unsupported(f"{d}: layer {m['layer']} / kmax {m['kmax']} out of range")
    quantization = m.get("quantization", "legacy_w8")
    if m["version"] == 2:
        if quantization != "trit" or not np.isin(H.w8(P), [-1, 0, 1]).all() or not np.array_equal(P, H.w8(P) << 8):
            raise Unsupported("version2 latent requires exact trit masters")
    elif quantization != "legacy_w8":
        raise Unsupported("version1 latent requires legacy_w8 quantization")
    return LatentParams(int(m["layer"]), int(m["kmax"]), bool(m["trained"]), P.astype(np.int16), e, g,
                        quantization, int(m.get("training_steps", 0)), int(m.get("effective_updates", 0)))


@dataclass
class State:
    """One actor's latent state (kept with the actor's cache; to_arrays / from_arrays for save / load)."""
    z: np.ndarray
    k: int = 0             # reason steps since the last commit
    total: int = 0         # reason steps in all
    total_max: int = 256

    def to_arrays(self):
        return {"z": self.z.copy(), "meta": np.array([VERSION, self.k, self.total, self.total_max], I64)}

    @classmethod
    def from_arrays(cls, a):
        v, k, t, tm = (int(x) for x in a["meta"])
        if v != VERSION:
            raise Unsupported(f"latent state version {v}")
        return cls(np.asarray(a["z"], I64).copy(), k, t, tm)


def new_state(cfg, total_max=256):
    return State(np.zeros(cfg.D, I64), 0, 0, int(total_max))


def apply(d, lp, st):
    """Point the decoder's steering at st (before feeding this actor's next tokens): z = 0 is no steering at all."""
    if lp is None:
        d.steer = None
        return
    if d.steer is not None and getattr(d, "_latent_owner", None) is not st:
        raise Unsupported("the decoder is steered (set_steer): latent state and steering are not combined")
    d.steer = None if not st.z.any() else {lp.layer: st.z}
    d._latent_owner = st


def reason_step(d, lp, st):
    """One latent step on decoder d (one row, at least one position fed): z and h updated, the new logits (1, V)
    returned; d.pos unchanged, no cache slot added. Raises Unsupported without latent parameters, LatentBudget past
    kmax / total_max."""
    if lp is None:
        raise Unsupported("this checkpoint has no latent recurrence (STEP/latent/): reason_more is unsupported")
    if d.R != 1:
        raise Unsupported("latent steps: one row")
    if d.pos < 1 or getattr(d, "xlast", None) is None:
        raise Unsupported("latent step before any token was fed")
    if st.k >= lp.kmax or st.total >= st.total_max:
        raise LatentBudget(f"latent budget: k {st.k} / kmax {lp.kmax}, total {st.total} / {st.total_max}")
    if d.steer is not None and getattr(d, "_latent_owner", None) is not st:
        raise Unsupported("the decoder is steered (set_steer): latent state and steering are not combined")
    q, a, _ = RT.inorm(np.asarray(d.xlast, I64), lp.g, d.cfg.D0)
    u = H.lin(q, a, lp.W8, lp.e, 16, H.I32MAX)[0]
    st.z = H.clampc(st.z + u, H.I32MAX).astype(I64)
    st.k += 1
    st.total += 1
    p = d.pos
    apply(d, lp, st)
    d.pos = p - 1
    lg = d.forward_rows(np.asarray(d.tlast, I64).reshape(1, 1))
    assert d.pos == p
    return lg


def commit(st):
    """The actor emitted a real token: the per-commit counter resets (z persists and steers the fed positions)."""
    st.k = 0


def reset(d, st):
    st.z = np.zeros_like(st.z)
    st.k = 0
    if getattr(d, "_latent_owner", None) is st:
        d.steer = None


def steer_file_rows(cfg, lp, st):
    """hybrid_int_gen's steer= array (NL, D) int64 for st (row `layer` = z, the rest 0): the compiled decoder's route
    (CPU, or the GPU's steer_add) for the latent forward."""
    V = np.zeros((cfg.NL, cfg.D), I64)
    V[lp.layer] = st.z
    return V
