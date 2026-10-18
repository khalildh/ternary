"""Transcoders for the integer hybrid LM's triadic FFN (MLX; docs/transcoder.md).

A transcoder replaces one FFN: it is trained to map the FFN's input rows (site ffn_in: mlp_norm's output h) to the
FFN's contribution to the residual (site ffn_out: X[L+1] - XM[L]); spliced into the integer model (the residual after
block L = satc(XM[L] + its output), examples/hybrid_int_train.tern `splice`) it gives the LM loss with that FFN
replaced (Dunefsky et al. 2024, arXiv 2406.11944).

Kinds (inputs scaled to a unit mean square per dimension, targets likewise; the loss is the batch's FVU):

- ``dense`` (dense-tri): the model's own FFN shape in float: codes x = W_x h, y = W_y h (F each) l2-normalized, out =
  (x (x) y) C + b, C (F^2, D). The ceiling of this training setup for an FFN of the model's form (``init_from_ckpt``
  loads the checkpoint's own W_xy and C instead: the dump / unit check).
- ``sparse`` (sparse-tri): codes x, y = the top k of n of pre_x = W_x h + b_x, pre_y = W_y h + b_y, as
  ``code="binary"`` {0, 1} (the k largest pre) or ``"trit"`` {-1, 0, +1} (the k largest |pre|, their signs);
  out = s U^T sum_{a in x, b in y} g_a g_b x_a y_b C[a, b] + b_out with the cube C (n, n, r) and an up-projection U
  (r, D) (``r=0``: C (n, n, D), no U); only the k^2 active pairs are read. The SAE tricks of sae/model.py: a
  straight-through backward (dz/dpre = 1 / t on the selected entries, t the row's mean selected |pre|), ``anneal``
  (graded codes alpha level + (1 - alpha) |pre| / t, alpha 0 -> 1 over that fraction of training), ``pre_norm``
  (select on pre / the latent's running RMS), per-latent gains g (``gain``), dead-code resampling, and an optional
  learned per-token scale s = softplus(w_s . h + b_s) (``scale``).
- ``mlp`` (topk-mlp): the standard transcoder: z = TopK(W_enc h + b_enc) (ReLU), out = z W_dec + b_dec, m latents,
  AuxK on dead latents (Gao et al. 2024); ``skip``: plus a linear skip h W_skip (skip transcoders, Paulo et al. 2025).
"""

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from . import acts as A
from .model import mean_sel, ste, topk_idx

KINDS = ("dense", "sparse", "mlp")
BUFFERS = ("rms_x", "rms_y")


@dataclass
class Config:
    kind: str
    d: int
    n: int = 80                 # dense: F; sparse: the code length; mlp: the width m
    k: int = 0                  # sparse / mlp: active entries per code
    r: int = 0                  # sparse: the cube's output rank (0: D, no up-projection)
    code: str = "binary"        # sparse: "binary" or "trit"
    pre_norm: bool = True       # sparse: select on pre / the latent's running RMS
    gain: bool = True           # sparse: per-latent gains
    scale: bool = False         # sparse: a learned per-token output scale
    skip: bool = False          # mlp: a linear skip connection
    pairs: int = 0              # sparse: read only the P of the k^2 pairs with the largest |s_x| + |s_y| (0: all)
    k_aux: int = 0              # mlp: AuxK latents (0: d / 2)
    aux_coef: float = 1.0 / 32
    norm_in: float = 1.0        # inputs are multiplied by this (unit mean square per dimension)
    norm_out: float = 1.0       # targets are multiplied by this; outputs divided

    def __post_init__(self):
        assert self.kind in KINDS and self.code in ("binary", "trit")
        if self.kind != "dense":
            assert 0 < self.k <= self.n and 0 <= self.pairs <= self.k * self.k
        if self.k_aux <= 0:
            self.k_aux = min(self.n, max(1, self.d // 2))

    def params(self):
        """Parameter count (trained parameters, buffers excluded)."""
        d, n, k, r = self.d, self.n, self.k, self.r
        if self.kind == "dense":
            return 2 * n * d + n * n * d + d
        if self.kind == "mlp":
            return n * d + n + n * d + d + (d * d if self.skip else 0)
        R = r if r else d
        return 2 * (n * d + n) + n * n * R + (r * d if r else 0) + d + (2 * n if self.gain else 0) + \
            (d + 1 if self.scale else 0)

    def flops(self):
        """Multiply-adds x 2 per token of the forward (selection and norms not counted)."""
        d, n, k, r = self.d, self.n, self.k, self.r
        if self.kind == "dense":
            return 2 * (2 * n * d) + n * n + 2 * n * n * d
        if self.kind == "mlp":
            return 2 * n * d + 2 * k * d + (2 * d * d if self.skip else 0)
        R = r if r else d
        P = self.pairs or k * k
        return 2 * (2 * n * d) + k * k + 2 * P * R + (2 * r * d if r else 0) + (2 * d if self.scale else 0)

    def reads(self):
        """Cube / decoder rows read per token (and their width)."""
        if self.kind == "dense":
            return self.n * self.n, self.d
        if self.kind == "mlp":
            return self.k, self.d
        return self.pairs or self.k * self.k, (self.r if self.r else self.d)


def init_params(cfg, mean_out=None, seed=0):
    rng = np.random.default_rng(seed)
    d, n = cfg.d, cfg.n
    f32 = lambda a: mx.array(np.asarray(a, np.float32))
    b_out = np.zeros(d) if mean_out is None else mean_out
    if cfg.kind == "dense":
        return {"W_x": f32(rng.normal(size=(d, n)) / math.sqrt(d)), "W_y": f32(rng.normal(size=(d, n)) / math.sqrt(d)),
                "C": f32(rng.normal(size=(n * n, d))), "b": f32(b_out)}
    if cfg.kind == "mlp":
        p = {"W_enc": f32(rng.normal(size=(d, n)) / math.sqrt(d)), "b_enc": mx.zeros((n,)),
             "W_dec": f32(rng.normal(size=(n, d)) / math.sqrt(cfg.k)), "b_dec": f32(b_out)}
        if cfg.skip:
            p["W_skip"] = mx.zeros((d, d))
        return p
    R = cfg.r if cfg.r else d
    p = {"W_x": f32(rng.normal(size=(d, n)) / math.sqrt(d)), "b_x": mx.zeros((n,)),
         "W_y": f32(rng.normal(size=(d, n)) / math.sqrt(d)), "b_y": mx.zeros((n,)),
         "C": f32(rng.normal(size=(n * n, R)) / cfg.k), "b_out": f32(b_out)}
    if cfg.r:
        p["U"] = f32(rng.normal(size=(cfg.r, d)) / math.sqrt(cfg.r))
    if cfg.gain:
        p["lg_x"], p["lg_y"] = mx.zeros((n,)), mx.zeros((n,))
    if cfg.scale:
        p["w_s"], p["b_s"] = mx.zeros((d,)), mx.array([math.log(math.e - 1.0)])
    if cfg.pre_norm:
        p["rms_x"], p["rms_y"] = mx.ones((n,)), mx.ones((n,))
    return p


def code_of(pre, cfg, alpha=None):
    """(idx (B, k), values (B, k) differentiable, mask (B, n)) of pre-activations (B, n)."""
    sc = mx.stop_gradient(mx.abs(pre) if cfg.code == "trit" else pre)
    idx = topk_idx(sc, cfg.k)
    mask = mx.put_along_axis(mx.zeros_like(pre), idx, mx.ones(idx.shape, pre.dtype), axis=-1)
    if cfg.code == "trit":
        q = mx.where(pre >= 0, 1.0, -1.0) * mask
        mag = pre
    else:
        q = mask
        mag = mx.maximum(pre, 0.0)
    if alpha is not None:
        q = alpha * q + (1.0 - alpha) * mag * mask / mean_sel(pre, mask)
    z = mx.stop_gradient(q) + ste(pre, mask)
    return idx, mx.take_along_axis(z, idx, axis=-1), mask


def gains(p, cfg, which):
    return mx.exp(math.sqrt(cfg.d) * p["lg_" + which]) if cfg.gain else None


def forward(p, cfg, h, alpha=None):
    """h (B, d) normalized -> dict(y (B, d) normalized output, and for sparse / mlp the codes)."""
    if cfg.kind == "dense":
        x = h @ p["W_x"]
        y = h @ p["W_y"]
        x = x / mx.sqrt((x * x).sum(-1, keepdims=True) + 1e-12)
        y = y / mx.sqrt((y * y).sum(-1, keepdims=True) + 1e-12)
        B = h.shape[0]
        return {"y": (x[:, :, None] * y[:, None, :]).reshape(B, -1) @ p["C"] + p["b"]}
    if cfg.kind == "mlp":
        pre = h @ p["W_enc"] + p["b_enc"]
        idx = topk_idx(mx.stop_gradient(pre), cfg.k)
        mask = mx.put_along_axis(mx.zeros_like(pre), idx, mx.ones(idx.shape, pre.dtype), axis=-1)
        z = mx.maximum(pre, 0.0) * mask
        y = z @ p["W_dec"] + p["b_dec"]
        if cfg.skip:
            y = y + h @ p["W_skip"]
        return {"y": y, "pre": pre, "mask": mask, "idx": idx, "z": z}
    raw_x = h @ p["W_x"] + p["b_x"]
    raw_y = h @ p["W_y"] + p["b_y"]
    px, py = raw_x, raw_y
    if cfg.pre_norm:
        px = raw_x / (mx.stop_gradient(p["rms_x"]) + 1e-6)
        py = raw_y / (mx.stop_gradient(p["rms_y"]) + 1e-6)
    ix, vx, mxk = code_of(px, cfg, alpha)
    iy, vy, myk = code_of(py, cfg, alpha)
    if cfg.gain:
        vx = vx * gains(p, cfg, "x")[ix]
        vy = vy * gains(p, cfg, "y")[iy]
    n, k, B = cfg.n, cfg.k, h.shape[0]
    pair = (ix[:, :, None] * n + iy[:, None, :]).reshape(B, k * k)
    w = (vx[:, :, None] * vy[:, None, :]).reshape(B, k * k)
    if cfg.pairs:                                         # product-key style: the P best of the k^2 pairs
        sx = mx.stop_gradient(mx.abs(mx.take_along_axis(px, ix, axis=-1)))
        sy = mx.stop_gradient(mx.abs(mx.take_along_axis(py, iy, axis=-1)))
        j = mx.argpartition(-(sx[:, :, None] + sy[:, None, :]).reshape(B, k * k), kth=cfg.pairs - 1,
                            axis=-1)[:, :cfg.pairs]
        pair, w = mx.take_along_axis(pair, j, axis=-1), mx.take_along_axis(w, j, axis=-1)
    o = (w[:, None, :] @ p["C"][pair]).reshape(B, -1)     # the active cells only
    if cfg.r:
        o = o @ p["U"]
    if cfg.scale:
        o = o * mx.logaddexp(h @ p["w_s"][:, None] + p["b_s"], 0.0)
    return {"y": o + p["b_out"], "ix": ix, "iy": iy, "vx": vx, "vy": vy, "mx": mxk, "my": myk,
            "raw_x": raw_x, "raw_y": raw_y}


def aux_loss(p, cfg, h, t, f, dead):
    """mlp AuxK: the residual (no gradient) from the k_aux most active dead latents."""
    e = mx.stop_gradient(t - f["y"])
    score = mx.where(dead > 0, mx.stop_gradient(f["pre"]), mx.array(-1e30, f["pre"].dtype))
    idx = topk_idx(score, cfg.k_aux)
    mask = mx.put_along_axis(mx.zeros_like(score), idx, mx.ones(idx.shape, score.dtype), axis=-1) * dead
    e_hat = (mx.maximum(f["pre"], 0.0) * mask) @ p["W_dec"]
    return ((e - e_hat) ** 2).sum(-1).mean() / mx.maximum((e * e).sum(-1).mean(), 1e-12)


def loss_fn(p, cfg, h, t, var, dead, use_aux, alpha=None):
    f = forward(p, cfg, h, alpha)
    fvu = ((t - f["y"]) ** 2).sum(-1).mean() / var
    loss = fvu
    if cfg.kind == "mlp" and use_aux:
        loss = loss + cfg.aux_coef * aux_loss(p, cfg, h, t, f, dead)
    if cfg.kind == "sparse":
        used = mx.concatenate([f["mx"].sum(0), f["my"].sum(0)])
        ms = mx.stop_gradient(mx.concatenate([(f["raw_x"] ** 2).mean(0), (f["raw_y"] ** 2).mean(0)]))
    elif cfg.kind == "mlp":
        used, ms = f["mask"].sum(0), mx.zeros(())
    else:
        used, ms = mx.zeros((1,)), mx.zeros(())
    return loss, (fvu, used, ms)


# ---------------------------------------------------------------- data

class Pairs:
    """(input, target) rows in memory, float32 (h raw, y raw), with token ids / offsets / positions."""

    def __init__(self, h, y, tok=None, off=None, pos=None):
        self.h, self.y = np.asarray(h), np.asarray(y)
        n = len(self.h)
        self.tok = np.zeros(n, np.int32) if tok is None else np.asarray(tok)
        self.off = np.arange(n, dtype=np.int64) if off is None else np.asarray(off)
        self.pos = np.zeros(n, np.int32) if pos is None else np.asarray(pos)

    def __len__(self):
        return len(self.h)

    def subset(self, sel):
        return Pairs(self.h[sel], self.y[sel], self.tok[sel], self.off[sel], self.pos[sel])

    def batches(self, batch, rng):
        while True:
            o = rng.permutation(len(self.h))
            for a in range(0, len(o) - batch + 1, batch):
                s = np.sort(o[a:a + batch])
                yield self.h[s].astype(np.float32), self.y[s].astype(np.float32)

    def sample(self, n, rng):
        s = rng.permutation(len(self.h))[:n]
        return self.h[s].astype(np.float32), self.y[s].astype(np.float32)


def load_pairs(dump, i, min_pos=0, dtype=np.float16):
    """Shard i of an ffn_out dump as Pairs (stored as float16 to halve the memory)."""
    keep = dump.pos(i) >= min_pos
    return Pairs(dump.inp(i)[keep].astype(dtype), dump.real(i)[keep].astype(dtype), dump.tok(i)[keep],
                 dump.off(i)[keep], dump.pos(i)[keep])


class DumpPairs:
    """An ffn_out dump's shards as shuffled batches, `mix` shards in memory at a time."""

    def __init__(self, dump, shards, min_pos=0, mix=1):
        self.dump, self.shards, self.min_pos, self.mix = dump, list(shards), min_pos, mix

    def batches(self, batch, rng):
        while True:
            order = rng.permutation(self.shards)
            for a in range(0, len(order), self.mix):
                ps = [load_pairs(self.dump, i, self.min_pos) for i in order[a:a + self.mix]]
                P = ps[0] if len(ps) == 1 else Pairs(np.concatenate([q.h for q in ps]), np.concatenate([q.y for q in ps]))
                del ps
                o = rng.permutation(len(P))
                for b in range(0, len(o) - batch + 1, batch):
                    s = np.sort(o[b:b + batch])
                    yield P.h[s].astype(np.float32), P.y[s].astype(np.float32)

    def sample(self, n, rng):
        P = load_pairs(self.dump, int(rng.choice(self.shards)), self.min_pos)
        return P.sample(n, rng)


# ---------------------------------------------------------------- training

def lr_at(step, steps, lr, warmup=0.02, decay=0.2):
    w = max(1, int(warmup * steps))
    if step < w:
        return lr * (step + 1) / w
    d = int(decay * steps)
    if d > 0 and step >= steps - d:
        return lr * (steps - step) / d
    return lr


def resample(P, opt, cfg, h, dead, rng):
    """sparse: re-initialize dead code entries (x and y separately) as encoder columns pointing at random rows of the
    batch (normalized; scaled to the alive columns' mean norm), bias 0, rms from the batch, gain the alive median,
    their Adam moments zeroed. Returns the count."""
    dead = np.array(dead) > 0
    cnt = 0
    hn = np.array(h, np.float64)
    for j, w in enumerate(("x", "y")):
        di = np.nonzero(dead[j * cfg.n:(j + 1) * cfg.n])[0]
        if len(di) == 0:
            continue
        cnt += len(di)
        W = np.array(P["W_" + w])
        alive = np.ones(cfg.n, bool)
        alive[di] = False
        nrm = float(np.linalg.norm(W[:, alive], axis=0).mean()) if alive.any() else 1.0
        rows = hn[rng.integers(0, len(hn), len(di))]
        rows = rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
        W[:, di] = (rows.T * nrm).astype(np.float32)
        b = np.array(P["b_" + w])
        b[di] = 0.0
        P["W_" + w], P["b_" + w] = mx.array(W), mx.array(b)
        if cfg.pre_norm:
            r = np.array(P["rms_" + w])
            raw = hn @ W[:, di]
            r[di] = np.sqrt((raw ** 2).mean(axis=0)).astype(np.float32)
            P["rms_" + w] = mx.array(r)
        if cfg.gain:
            lg = np.array(P["lg_" + w])
            lg[di] = float(np.median(lg[alive])) if alive.any() else 0.0
            P["lg_" + w] = mx.array(lg)
        dm = np.zeros(cfg.n, bool)
        dm[di] = True
        dmx = mx.array(dm)
        for name, sel in (("W_" + w, dmx[None, :]), ("b_" + w, dmx), ("lg_" + w, dmx)):
            if name in opt.state:
                for mom in ("m", "v"):
                    opt.state[name][mom] = mx.where(sel, 0.0, opt.state[name][mom])
    return cnt


def train(source, d, kind, n, k=0, steps=1000, batch=1024, lr=1e-3, seed=0, log_every=100, log=None, quiet=False,
          anneal=0.0, dead_tokens=2_000_000, resample_every=0, init=None, **ckw):
    """Train a transcoder on source (Pairs or DumpPairs): (params, cfg, history). ckw: Config fields (r, code,
    pre_norm, gain, scale, skip, ...). init: a function (norm_in, norm_out) -> parameters to start from (e.g.
    init_from_ckpt)."""
    rng = np.random.default_rng(seed)
    hs, ys = source.sample(min(65536, 32 * batch), rng)
    norm_in = math.sqrt(d / float(np.mean(np.sum(hs.astype(np.float64) ** 2, axis=1))))
    norm_out = math.sqrt(d / float(np.mean(np.sum(ys.astype(np.float64) ** 2, axis=1))))
    cfg = Config(kind=kind, d=d, n=n, k=k, norm_in=norm_in, norm_out=norm_out, **ckw)
    yn = ys * norm_out
    mean = yn.mean(axis=0)
    var = float(np.mean(np.sum((yn - mean) ** 2, axis=1)))
    P = dict(init(norm_in, norm_out)) if init is not None else init_params(cfg, mean, seed)
    if kind == "sparse" and cfg.pre_norm and init is None:
        h0 = mx.array(hs[:4096] * norm_in)
        P["rms_x"] = mx.sqrt(((h0 @ P["W_x"] + P["b_x"]) ** 2).mean(0))
        P["rms_y"] = mx.sqrt(((h0 @ P["W_y"] + P["b_y"]) ** 2).mean(0))
    trainable = {kk: v for kk, v in P.items() if kk not in BUFFERS}
    opt = optim.Adam(learning_rate=lr)
    opt.init(trainable)
    vg = mx.value_and_grad(lambda tp, buf, h, t, dead, ua, al: loss_fn(dict(tp, **buf), cfg, h, t, var, dead, ua, al))
    nl = 2 * n if kind == "sparse" else n
    S = {"since": mx.zeros((nl,), mx.int32), "fvu": mx.zeros(())}
    buf = {kk: P[kk] for kk in BUFFERS if kk in P}
    state = [trainable, buf, opt.state, S]
    annealed = anneal > 0 and kind == "sparse"

    def step_fn(h, t, use_aux, alpha):
        dead = (S["since"] >= dead_tokens).astype(mx.float32)
        (loss, (fvu, used, ms)), g = vg(trainable, buf, h, t, dead, use_aux, alpha if annealed else None)
        trainable.update(opt.apply_gradients(g, trainable))
        if "rms_x" in buf:
            r2 = 0.99 * mx.concatenate([buf["rms_x"], buf["rms_y"]]) ** 2 + 0.01 * ms
            buf["rms_x"], buf["rms_y"] = mx.sqrt(r2[:n]), mx.sqrt(r2[n:])
        if kind != "dense":
            S["since"] = mx.where(used > 0, 0, mx.minimum(S["since"] + h.shape[0], 2 ** 30))
        S["fvu"] = S["fvu"] + fvu
        return loss

    steps_c = {b: mx.compile(lambda h, t, al, b=b: step_fn(h, t, b, al), inputs=state, outputs=state)
               for b in (False, True)}
    hist = []
    t0 = time.time()
    it = source.batches(batch, rng)
    n_acc, use_aux, resampled = 0, False, 0
    for step in range(steps):
        hb, tb = next(it)
        h, t = mx.array(hb * norm_in), mx.array(tb * norm_out)
        opt.learning_rate = lr_at(step, steps, lr)
        al = min(1.0, step / max(1.0, anneal * steps)) if annealed else 1.0
        loss = steps_c[use_aux](h, t, mx.array(al, mx.float32))
        mx.eval(state, loss)
        n_acc += 1
        if kind == "sparse" and resample_every and (step + 1) % resample_every == 0 and step < 0.8 * steps:
            P2 = dict(trainable, **buf)
            resampled += resample(P2, opt, cfg, h, S["since"] >= dead_tokens, rng)
            for kk in trainable:
                trainable[kk] = P2[kk]
            for kk in buf:
                buf[kk] = P2[kk]
            S["since"] = mx.where(S["since"] >= dead_tokens, 0, S["since"])
        if step % 20 == 0 and kind == "mlp":
            use_aux = cfg.aux_coef > 0 and bool((S["since"] >= dead_tokens).any().item())
        if (step + 1) % log_every == 0 or step + 1 == steps:
            hh = dict(step=step + 1, tokens=(step + 1) * batch, fvu=S["fvu"].item() / n_acc, lr=float(opt.learning_rate),
                      dead=float((S["since"] >= dead_tokens).astype(mx.float32).mean().item()) if kind != "dense" else 0.0,
                      sec=time.time() - t0)
            if annealed:
                hh["alpha"] = al
            if resample_every:
                hh["resampled"] = resampled
            S["fvu"] = mx.zeros(())
            n_acc = 0
            hist.append(hh)
            if log:
                with open(log, "a") as fh:
                    fh.write(json.dumps(hh) + "\n")
            if not quiet:
                print(f"step {hh['step']} | fvu {hh['fvu']:.4f} | dead {hh['dead']:.3f} | lr {hh['lr']:.2e} | "
                      f"{hh['tokens'] / max(hh['sec'], 1e-9):.0f} tok/s" + (f" | alpha {al:.2f}" if annealed else "") +
                      (f" | resampled {resampled}" if resample_every else ""), flush=True)
    return dict(trainable, **buf), cfg, hist


# ---------------------------------------------------------------- use

def predict(p, cfg, h, batch=2048):
    """The transcoder's output (raw units, float32 numpy) for raw input rows h."""
    out = []
    for a in range(0, len(h), batch):
        f = forward(p, cfg, mx.array(np.asarray(h[a:a + batch], np.float32) * cfg.norm_in))
        out.append(np.array(f["y"]) / cfg.norm_out)
    return np.concatenate(out) if out else np.zeros((0, cfg.d), np.float32)


def codes(p, cfg, h, batch=2048):
    """sparse: (ix, vx, iy, vy) (n_rows, k) of raw rows (values: the code levels, gains excluded); mlp: (idx, z)."""
    out = []
    for a in range(0, len(h), batch):
        hh = mx.array(np.asarray(h[a:a + batch], np.float32) * cfg.norm_in)
        if cfg.kind == "mlp":
            f = forward(p, cfg, hh)
            out.append((np.array(f["idx"]), np.array(mx.take_along_axis(f["z"], f["idx"], axis=-1))))
            continue
        q = dict(p, lg_x=mx.zeros((cfg.n,)), lg_y=mx.zeros((cfg.n,))) if cfg.gain else p
        f = forward(q, cfg, hh)
        out.append(tuple(np.array(f[kk]) for kk in ("ix", "vx", "iy", "vy")))
    return tuple(np.concatenate([o[j] for o in out]) for j in range(len(out[0])))


def overlap(idx, a, b, chunk=4096):
    sh = []
    for s in range(0, len(a), chunk):
        ia, ib = idx[a[s:s + chunk]], idx[b[s:s + chunk]]
        sh.append((ia[:, :, None] == ib[:, None, :]).sum(axis=(1, 2)))
    return float(np.concatenate(sh).mean()) if sh else float("nan")


def code_stats(idx, n, tok, off, rng, n_pairs=20000):
    """Dead fraction, usage entropy (bits), max usage, and mean shared entries: random pairs (k^2 / n expected),
    adjacent tokens, same token id, different ids."""
    cnt = np.bincount(idx[idx >= 0], minlength=n)
    pu = cnt / max(cnt.sum(), 1)
    nz = pu[pu > 0]
    out = dict(dead=float((cnt == 0).mean()), entropy_bits=float(-(nz * np.log2(nz)).sum()),
               max_use=float(cnt.max() / len(idx)), k2_over_n=float(idx.shape[1] ** 2 / n))
    N = len(idx)
    a, b = rng.integers(0, N, n_pairs), rng.integers(0, N, n_pairs)
    keep = a != b
    out["random"] = overlap(idx, a[keep], b[keep])
    adj = np.nonzero(off[1:] == off[:-1] + 1)[0][:n_pairs]
    out["adjacent"] = overlap(idx, adj, adj + 1)
    o = np.argsort(tok, kind="stable")
    st = tok[o]
    same = np.nonzero(st[1:] == st[:-1])[0]
    same = same[rng.permutation(len(same))[:n_pairs]]
    out["same_token"] = overlap(idx, o[same], o[same + 1])
    diff = keep & (tok[a] != tok[b])
    out["diff_token"] = overlap(idx, a[diff], b[diff])
    return out


def evaluate(p, cfg, ev, seed=0):
    """FVU (and cosine) of the held-out Pairs' FFN output; code statistics for sparse / mlp."""
    yh = predict(p, cfg, ev.h)
    y = ev.y.astype(np.float64)
    res = ((y - yh) ** 2).sum()
    tot = ((y - y.mean(0)) ** 2).sum()
    cos = (y * yh).sum(1) / np.maximum(np.linalg.norm(y, axis=1) * np.linalg.norm(yh, axis=1), 1e-12)
    out = dict(fvu=float(res / tot), cos=float(cos.mean()), params=cfg.params(), flops=cfg.flops(),
               reads=list(cfg.reads()))
    rng = np.random.default_rng(seed)
    if cfg.kind == "sparse":
        ix, vx, iy, vy = codes(p, cfg, ev.h)
        out["x"] = code_stats(ix, cfg.n, ev.tok, ev.off, rng)
        out["y"] = code_stats(iy, cfg.n, ev.tok, ev.off, rng)
        pr = ix[:, :, None] * cfg.n + iy[:, None, :]
        cells = np.unique(pr.reshape(-1))
        out["cells_used"] = float(len(cells) / cfg.n ** 2)
        if cfg.code == "trit":
            out["x"]["pos_frac"] = float((vx > 0).mean())
    elif cfg.kind == "mlp":
        idx, z = codes(p, cfg, ev.h)
        act = z > 0
        # inactive entries (the ReLU zeroed them) as distinct negative ids: never shared, not counted as use
        idx = np.where(act, idx, -1 - np.arange(idx.size).reshape(idx.shape))
        st = code_stats(idx, cfg.n, ev.tok, ev.off, rng)
        cnt = np.bincount(idx[act], minlength=cfg.n)
        pu = cnt / max(cnt.sum(), 1)
        st.update(dead=float((cnt == 0).mean()), entropy_bits=float(-(pu[pu > 0] * np.log2(pu[pu > 0])).sum()),
                  max_use=float(cnt.max() / len(idx)), l0=float(act.sum(1).mean()))
        out["z"] = st
    return out


def init_from_ckpt(ckpt, layer, cfg_d, norm_in, norm_out):
    """dense: the checkpoint's own FFN of a layer as dense-tri parameters (real values of W_xy and the cube; codes
    unquantized), in the normalized units of norm_in / norm_out."""
    from tern import intref_hybrid as H
    ck = Path(ckpt)
    cfgv = np.load(ck / "cfg.npy") if (ck / "cfg.npy").exists() else np.load(ck.parent / "cfg.npy")
    D, F = int(cfgv[1]), int(cfgv[4])
    def real(nm):                            # what the forward reads: W8 = rshr(P, 8), real = W8 e / 2^32
        P = np.load(ck / f"{layer}.{nm}.npy").astype(np.int64)
        e = np.load(ck / f"{layer}.{nm}.e.npy").astype(np.float64)
        return H.rshr(P, 8).astype(np.float64) * (e / 2.0**32)[:, None]

    Wxy = real("xy")                         # (2F, D): p = h Wxy^T (the l2 normalization makes h's scale irrelevant)
    Ct = real("C")                           # (D, F^2): out = sqrt(D) (x^ (x) y^) C^T
    sq = H.sqd(int(cfgv[10]) if len(cfgv) > 10 and cfgv[10] else D) / 2.0**14     # (the base width D0)
    C = (Ct.T * sq) * norm_out
    f32 = lambda a: mx.array(np.asarray(a, np.float32))
    return {"W_x": f32(Wxy[:F].T), "W_y": f32(Wxy[F:].T), "C": f32(C), "b": mx.zeros((D,))}


def save(path, p, cfg, extra=None):
    arrs = {kk: np.array(v) for kk, v in p.items()}
    arrs["config"] = np.frombuffer(json.dumps(dict(asdict(cfg), **(extra or {}))).encode(), dtype=np.uint8)
    np.savez(path, **arrs)


def load(path):
    z = np.load(path)
    meta = json.loads(bytes(z["config"]).decode())
    cfg = Config(**{kk: meta[kk] for kk in Config.__dataclass_fields__ if kk in meta})
    return {kk: mx.array(z[kk]) for kk in z.files if kk != "config"}, cfg, meta


# ---------------------------------------------------------------- splicing into the integer model

def resid_shards(dm, ys):
    """The residual after block L with the FFN output replaced: satc(mid + round(y 2^16)) per shard."""
    return [A.resid_rows(dm.mid(i), np.round(np.asarray(y, np.float64) * 65536.0).astype(np.int64))
            for i, y in enumerate(ys)]


def replaced(p, cfg, dm, windows, min_pos=0):
    """Per shard of an ffn_out int32 dump (its first `windows` windows): the transcoder's output (raw); rows at
    positions < min_pos keep the true FFN output."""
    out, need = [], windows * dm.T
    for i in range(dm.n_shards):
        if need <= 0:
            break
        y = predict(p, cfg, dm.inp(i))
        keep = dm.pos(i) < min_pos
        y[keep] = dm.q16(i)[keep] / 65536.0
        out.append(y)
        need -= len(y)
    return out


def splice_eval(tcs, valid, exe, windows=64, work=None, batch=None, device=None, baselines=True, min_pos=0):
    """The LM loss with the FFNs of the transcoders' layers replaced, in the integer model (exact injection).
    tcs: [(params, cfg, layer)] in layer order; valid: an ffn_out dump (fmt int32, skip 0) of the first one's layer.
    Each later layer gets its FFN input from the integer model run on the replaced residual (acts in=), so a chain
    of replacements stays exact. Returns dict(clean, spliced, delta; for one layer also zero / mean ablation and the
    fraction of the loss recovered, (L_mean - L_tc) / (L_mean - L_clean))."""
    import os
    import subprocess
    import tempfile

    from . import splice as SP
    work = Path(work or tempfile.mkdtemp(prefix="tc-splice-"))
    dm = A.Dump(valid)
    assert dm.site == "ffn_out" and dm.fmt == "int32" and dm.skip == 0, "splice needs an ffn_out int32 dump, skip 0"
    assert dm.layer == tcs[0][2], (dm.layer, tcs[0][2])
    windows = min(windows, dm.windows)
    ckpt, binp = dm.meta["checkpoint"], dm.meta["bin"]
    env = dict(os.environ, **({"TERN_DEVICE": device} if device else {}))
    res = {"layers": [t[2] for t in tcs]}
    cur = dm
    for j, (p, cfg, L) in enumerate(tcs):
        r = work / f"resid{j}"
        A.write_like(cur, r, resid_shards(cur, replaced(p, cfg, cur, windows, min_pos)), site="resid")
        if j + 1 < len(tcs):
            L2 = tcs[j + 1][2]
            assert L2 > L
            nxt = work / f"ffn{j + 1}"
            cmd = SP.command(exe) + ["acts", str(ckpt), f"layer={L2}", "site=ffn_out", "fmt=int32", f"in={r}",
                                     f"bin={binp}", f"out={nxt}"] + ([f"batch={batch}"] if batch else [])
            rr = subprocess.run(cmd, capture_output=True, text=True, cwd=SP.ROOT, env=env)
            if rr.returncode != 0:
                raise RuntimeError(rr.stderr[-3000:])
            cur = A.Dump(nxt)

    def spl(inp, clean=False):
        return SP.run_splice(exe, ckpt, inp, binp, windows, clean=clean, device=device, batch=batch)

    out = spl(work / f"resid{len(tcs) - 1}", clean=True)
    res.update(clean=out["clean"]["loss"], spliced=out["splice"]["loss"], tokens=out["clean"]["tokens"])
    res["delta"] = res["spliced"] - res["clean"]
    if baselines and len(tcs) == 1:
        ys = [dm.q16(i) / 65536.0 for i in range(len(replaced(*tcs[0][:2], dm, windows, min_pos)))]
        mean = np.concatenate(ys).mean(0)
        A.write_like(dm, work / "zero", resid_shards(dm, [np.zeros_like(y) for y in ys]), site="resid")
        A.write_like(dm, work / "mean", resid_shards(dm, [np.broadcast_to(mean, y.shape) for y in ys]), site="resid")
        res["zero_ablation"] = spl(work / "zero")["splice"]["loss"]
        res["mean_ablation"] = spl(work / "mean")["splice"]["loss"]
        den = res["mean_ablation"] - res["clean"]
        res["loss_recovered"] = (res["mean_ablation"] - res["spliced"]) / den if den else None
    return res


# ---------------------------------------------------------------- interpretability proxies

def units_of(p, cfg, h):
    """(row index, unit id, n_units) of every active code entry: sparse: x latents are units 0..n-1 (trit: x a with
    sign - is unit n + a), y latents follow; mlp: the active latents."""
    if cfg.kind == "mlp":
        idx, z = codes(p, cfg, h)
        r, j = np.nonzero(z > 0)
        return r, idx[r, j], cfg.n
    ix, vx, iy, vy = codes(p, cfg, h)
    two = 2 if cfg.code == "trit" else 1
    rows = np.repeat(np.arange(len(h)), cfg.k)
    ux = ix.reshape(-1) + cfg.n * (vx.reshape(-1) < 0)
    uy = iy.reshape(-1) + cfg.n * (vy.reshape(-1) < 0) + two * cfg.n
    return np.concatenate([rows, rows]), np.concatenate([ux, uy]), 2 * two * cfg.n


def unit_peek(p, cfg, h, tok, src=None, n_min=20):
    """Per unit with >= n_min activations: token entropy (bits), top-token share, source purity (src: a label per
    row); their medians, and the per-unit arrays."""
    r, u, nU = units_of(p, cfg, h)
    cnt = np.bincount(u, minlength=nU)
    ok = cnt >= n_min
    base = int(tok.max()) + 1
    key, c = np.unique(u.astype(np.int64) * base + tok[r], return_counts=True)
    g = key // base
    n = np.bincount(g, weights=c, minlength=nU)
    ent = np.log2(np.maximum(n, 1)) - np.bincount(g, weights=c * np.log2(c), minlength=nU) / np.maximum(n, 1)
    top = np.zeros(nU)
    np.maximum.at(top, g, c)
    top = top / np.maximum(n, 1)
    per = dict(count=cnt, token_entropy=ent, top_token_share=top)
    if src is not None:
        S = int(src.max()) + 1
        sc = np.bincount(u * S + src[r], minlength=nU * S).reshape(nU, S)
        per["source_purity"] = sc.max(1) / np.maximum(sc.sum(1), 1)
    out = dict(units=int(ok.sum()), of=int(nU))
    for kk in ("token_entropy", "top_token_share", "source_purity"):
        if kk in per:
            out[kk] = float(np.median(per[kk][ok])) if ok.any() else float("nan")
    if src is not None:
        out["base_source_purity"] = float(np.bincount(src).max() / len(src))
    return out, per, (r, u)


def peek_main(a):
    from .interp import Vocab
    p, cfg, meta = load(a.tc)
    dirs = sorted(d for d in Path(a.src).iterdir() if (d / "meta.json").exists())
    H, T, S, names = [], [], [], []
    for j, d in enumerate(dirs):
        dm = A.Dump(d)
        pr = load_pairs(dm, 0, 1, np.float32)                # (position 0 left out)
        H.append(pr.h)
        T.append(pr.tok)
        S.append(np.full(len(pr), j))
        names.append(d.name)
    h, tok, src = np.concatenate(H), np.concatenate(T), np.concatenate(S)
    out, per, (r, u) = unit_peek(p, cfg, h, tok, src, a.n_min)
    out.update(tc=str(a.tc), sources=names, rows=int(len(h)))
    ck = Path(meta.get("checkpoint") or "")
    vocab = Vocab(a.tokenizer or (str(ck / "tokenizer.json") if (ck / "tokenizer.json").exists() else None),
                  int(tok.max()) + 1)
    rng = np.random.default_rng(0)
    cnt = per["count"]
    alive = np.nonzero(cnt >= a.n_min)[0]
    pick = list(np.argsort(-cnt)[:a.show // 2]) + list(rng.choice(alive, min(len(alive), a.show - a.show // 2),
                                                                   replace=False))
    lines = []
    for un in pick:
        rows = r[u == un]
        tt, tc = np.unique(tok[rows], return_counts=True)
        o = np.argsort(-tc)[:8]
        sc = np.bincount(src[rows], minlength=len(names))
        lines.append(dict(unit=int(un), count=int(cnt[un]), token_entropy=float(per["token_entropy"][un]),
                          top_tokens=[(vocab.text[int(tt[i])], int(tc[i])) for i in o],
                          top_source=names[int(sc.argmax())], source_share=float(sc.max() / max(sc.sum(), 1))))
    out["examples"] = lines
    Path(a.out or str(a.tc) + ".peek.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({kk: v for kk, v in out.items() if kk != "examples"}), flush=True)
    for ln in lines:
        print(ln, flush=True)


# ---------------------------------------------------------------- CLI

def split_dump(dump, eval_dump, min_pos, eval_rows):
    shards = list(range(dump.n_shards))
    if eval_dump is not None:
        ev = load_pairs(eval_dump, 0, min_pos, np.float32)
    else:
        shards, ev = shards[:-1], load_pairs(dump, shards[-1], min_pos, np.float32)
    return shards, ev.subset(np.arange(min(len(ev), eval_rows)))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train a transcoder on an ffn_out dump")
    t.add_argument("--acts", required=True)
    t.add_argument("--eval-acts", help="held-out rows (an ffn_out dump; default the dump's last shard)")
    t.add_argument("--kind", choices=KINDS, default="sparse")
    t.add_argument("--n", type=int, default=512, help="dense: F; sparse: code length; mlp: width")
    t.add_argument("--k", type=int, default=16)
    t.add_argument("--r", type=int, default=0, help="sparse: cube output rank (0: D)")
    t.add_argument("--code", choices=("binary", "trit"), default="binary")
    t.add_argument("--no-pre-norm", action="store_true")
    t.add_argument("--no-gain", action="store_true")
    t.add_argument("--scale", action="store_true", help="sparse: learned per-token output scale")
    t.add_argument("--skip", action="store_true", help="mlp: linear skip connection")
    t.add_argument("--pairs", type=int, default=0, help="sparse: read the P best of the k^2 pairs (product keys)")
    t.add_argument("--anneal", type=float, default=0.0)
    t.add_argument("--resample-every", type=int, default=0)
    t.add_argument("--dead-tokens", type=int, default=2_000_000)
    t.add_argument("--init-ckpt", action="store_true", help="dense: start from the checkpoint's own FFN")
    t.add_argument("--tokens", type=int, default=0)
    t.add_argument("--steps", type=int, default=1000)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--min-pos", type=int, default=0)
    t.add_argument("--mix", type=int, default=1)
    t.add_argument("--eval-rows", type=int, default=65536)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log-every", type=int, default=200)
    t.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    t.add_argument("--out", required=True)
    s = sub.add_parser("splice", help="spliced LM loss with FFNs replaced (one transcoder, or a chain)")
    s.add_argument("--tc", required=True, help="transcoder .npz files in layer order, comma separated")
    s.add_argument("--acts", required=True, help="ffn_out int32 dump (skip 0) of the first transcoder's layer")
    s.add_argument("--windows", type=int, default=64)
    s.add_argument("--exe", default=str(Path(__file__).resolve().parent.parent / "build" / "hybrid_int_train"))
    s.add_argument("--batch", type=int, default=None)
    s.add_argument("--work")
    s.add_argument("--out")
    s.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    q = sub.add_parser("peek", help="interpretability proxies of the codes on per-source dumps (sae/interp.py-style)")
    q.add_argument("--tc", required=True)
    q.add_argument("--src", required=True, help="a directory of ffn_out dumps, one per source (e.g. of valid_*.bin)")
    q.add_argument("--tokenizer", default=None, help="tokenizer.json (default: the checkpoint's)")
    q.add_argument("--show", type=int, default=6, help="units to print (frequent and random)")
    q.add_argument("--n-min", type=int, default=20)
    q.add_argument("--out")
    q.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    a = ap.parse_args(argv)
    mx.set_default_device(mx.gpu if a.device == "gpu" else mx.cpu)
    if a.cmd == "train":
        dump = A.Dump(a.acts)
        assert dump.site == "ffn_out", "train needs an ffn_out dump"
        shards, ev = split_dump(dump, A.Dump(a.eval_acts) if a.eval_acts else None, a.min_pos, a.eval_rows)
        steps = a.tokens // a.batch if a.tokens else a.steps
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        log = Path(str(out) + ".log.jsonl")
        log.write_text("")
        ckw = {}
        if a.kind == "sparse":
            ckw = dict(r=a.r, code=a.code, pre_norm=not a.no_pre_norm, gain=not a.no_gain, scale=a.scale,
                       pairs=a.pairs)
        elif a.kind == "mlp":
            ckw = dict(skip=a.skip)
        init = None
        if a.init_ckpt:
            assert a.kind == "dense"
            init = lambda ni, no: init_from_ckpt(dump.meta["checkpoint"], dump.layer, dump.D, ni, no)
        k = a.k if a.kind != "dense" else 0
        c0 = Config(kind=a.kind, d=dump.D, n=a.n, k=k, **ckw)
        print(f"transcoder {a.kind} n {a.n} k {k} {ckw}: {c0.params()} params, {c0.flops()} flops/token; {steps} "
              f"steps x {a.batch} rows (layer {dump.layer}, {dump.rows} rows in {dump.n_shards} shards; held out "
              f"{len(ev)})", flush=True)
        t0 = time.time()
        p, cfg, hist = train(DumpPairs(dump, shards, a.min_pos, a.mix), dump.D, a.kind, a.n, k, steps, a.batch, a.lr,
                             a.seed, a.log_every, log, anneal=a.anneal, dead_tokens=a.dead_tokens,
                             resample_every=a.resample_every, init=init, **ckw)
        extra = dict(acts=str(a.acts), layer=dump.layer, min_pos=a.min_pos, steps=steps, batch=a.batch, lr=a.lr,
                     anneal=a.anneal, resample_every=a.resample_every, checkpoint=dump.meta.get("checkpoint"),
                     train_sec=time.time() - t0, init_ckpt=a.init_ckpt)
        save(out, p, cfg, extra)
        met = evaluate(p, cfg, ev)
        met.update(extra, train_fvu=[h["fvu"] for h in hist][-5:], train_dead=hist[-1]["dead"] if hist else None)
        Path(str(out) + ".metrics.json").write_text(json.dumps(dict(asdict(cfg), **met), indent=2) + "\n")
        print(json.dumps({kk: met[kk] for kk in ("fvu", "cos", "params", "flops")}), flush=True)
        for kk in ("x", "y", "z"):
            if kk in met:
                print(kk, json.dumps(met[kk]), flush=True)
    elif a.cmd == "peek":
        peek_main(a)
    else:
        tcs = []
        files = [f for f in a.tc.split(",") if f]
        for f in files:
            p, cfg, meta = load(f)
            tcs.append((p, cfg, meta["layer"]))
        res = splice_eval(tcs, a.acts, a.exe, a.windows, a.work, a.batch)
        res["tc"] = files
        out = Path(a.out or (files[0] + (".splice.json" if len(files) == 1 else ".chain.json")))
        out.write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
