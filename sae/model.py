"""Sparse autoencoders with TopK and ternary codes (MLX; docs/sae.md).

Variants (same dictionary size m and sparsity k):

- ``topk``: the TopK SAE of Gao et al. 2024. pre = W_enc (x - b_dec) + b_enc; the k largest pre-activations kept
  (no ReLU before the selection), then clamped at 0 (non-negative codes); x_hat = W_dec^T z + b_dec with unit-norm
  decoder rows (renormalized after every step, the gradient's component along each row removed first); b_dec
  initialized to the data mean, W_enc = W_dec^T.
- ``trit``: the k largest |pre| kept as their signs: z in {-1, 0, +1}^m with exactly k nonzeros (a learned sparse
  ternary hypervector / SDR); x_hat = s D^T z + b_dec with a per-token scale s: ``scale=ls`` the closed-form least
  squares s = <D^T z, x - b_dec> / |D^T z|^2 (clamped at 0), or ``scale=learned`` s = softplus(w_s . (x - b_dec) + b_s).
  The backward goes straight through the sign (dz / dpre = 1 on the k selected entries).
- ``trit2``: the same with two levels per sign: |z| = 2 where |pre| > 1.5 x the mean |pre| of the row's k selected
  entries, else 1 (z in {-2, -1, 0, 1, 2}).

AuxK (Gao et al.): the residual x - x_hat (no gradient) is reconstructed from the k_aux most active dead latents
(no activation in the last ``dead_tokens`` training tokens), with weight ``aux_coef`` in the loss; the codes used
are the variant's own (TopK, or signs with their least-squares scale).

The loss is the reconstruction's mean squared error over the data's variance (an FVU per batch).
"""

import json
import math
from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

KINDS = ("topk", "trit", "trit2")


@dataclass
class Config:
    d: int
    m: int
    k: int
    kind: str = "topk"
    scale: str = "ls"           # trit / trit2: "ls" or "learned"
    k_aux: int = 0              # 0: d / 2
    aux_coef: float = 1.0 / 32
    norm: float = 1.0           # inputs are multiplied by this first (unit mean squared norm per dimension)

    def __post_init__(self):
        assert self.kind in KINDS and self.scale in ("ls", "learned") and 0 < self.k <= self.m
        if self.k_aux <= 0:
            self.k_aux = min(self.m, max(1, self.d // 2))


def init_params(cfg, mean=None, seed=0):
    """W_dec unit rows (m, d), W_enc = W_dec^T, b_dec = the (normalized) data mean."""
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(cfg.m, cfg.d)).astype(np.float32)
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    p = {"W_dec": mx.array(W), "W_enc": mx.array(W.T.copy()), "b_enc": mx.zeros((cfg.m,)),
         "b_dec": mx.array(np.zeros(cfg.d, np.float32) if mean is None else np.asarray(mean, np.float32))}
    if cfg.kind != "topk" and cfg.scale == "learned":
        p["w_s"] = mx.zeros((cfg.d,))
        p["b_s"] = mx.array([math.log(math.e - 1.0)])          # softplus(b_s) = 1
    return p


def topk_idx(score, k, nb=32):
    """The indices (B, k) of the k largest entries of each row (in no order). Wide rows in two stages (MLX's
    argpartition over 16384 columns is slow): the top k of each of nb blocks, then the top k of those candidates
    (the same set: every global top-k entry is in its block's top k)."""
    B, m = score.shape
    if m % nb != 0 or m // nb < 2 * k or m < 4096:
        return mx.argpartition(-score, kth=k - 1, axis=-1)[:, :k]
    w = m // nb
    zr = score.reshape(B, nb, w)
    ib = mx.argpartition(-zr, kth=k - 1, axis=-1)[..., :k]
    vb = mx.take_along_axis(zr, ib, axis=-1).reshape(B, nb * k)
    gi = (ib + (mx.arange(nb) * w)[None, :, None]).reshape(B, nb * k)
    j = mx.argpartition(-vb, kth=k - 1, axis=-1)[:, :k]
    return mx.take_along_axis(gi, j, axis=-1)


def topk_mask(score, k):
    """0/1 (B, m): the k largest entries of each row of score (exactly k), and their indices."""
    idx = topk_idx(score, k)
    return mx.put_along_axis(mx.zeros_like(score), idx, mx.ones(idx.shape, score.dtype), axis=-1), idx


def levels(pre, mask, kind):
    """The ternary codes' values on the selected entries: sign(pre), and for trit2 |z| = 2 where |pre| > 1.5 x the
    row's mean selected |pre|."""
    sg = mx.where(pre >= 0, 1.0, -1.0)
    if kind == "trit":
        return sg * mask
    a = mx.abs(pre) * mask
    t = a.sum(axis=-1, keepdims=True) / mx.maximum(mask.sum(axis=-1, keepdims=True), 1.0)
    return sg * mask * mx.where(a > 1.5 * t, 2.0, 1.0)


def ste(pre, mask):
    """The straight-through term (0 forward): dz / dpre = 1 / t on the selected entries, t = the row's mean selected
    |pre| (no gradient), so the gradient does not depend on the encoder's overall scale (the forward doesn't)."""
    t = mx.stop_gradient((mx.abs(pre) * mask).sum(axis=-1, keepdims=True) /
                         mx.maximum(mask.sum(axis=-1, keepdims=True), 1.0)) + 1e-6
    r = pre / t
    return (r - mx.stop_gradient(r)) * mask


def ls_scale(u, xc):
    """The least-squares s of xc ~ s u per row, clamped at 0."""
    return mx.maximum((u * xc).sum(axis=-1, keepdims=True) / ((u * u).sum(axis=-1, keepdims=True) + 1e-8), 0.0)


def forward(p, cfg, x):
    """x (B, d) normalized -> dict(x_hat, z (dense codes), pre, mask, s)."""
    xc = x - p["b_dec"]
    pre = xc @ p["W_enc"] + p["b_enc"]
    if cfg.kind == "topk":
        mask, idx = topk_mask(mx.stop_gradient(pre), cfg.k)
        z = mx.maximum(pre, 0.0) * mask
        return dict(x_hat=z @ p["W_dec"] + p["b_dec"], z=z, pre=pre, mask=mask, idx=idx, s=None)
    mask, idx = topk_mask(mx.stop_gradient(mx.abs(pre)), cfg.k)
    q = mx.stop_gradient(levels(pre, mask, cfg.kind))
    z = q + ste(pre, mask)
    u = z @ p["W_dec"]
    if cfg.scale == "ls":
        s = ls_scale(u, xc)
    else:
        s = nn.softplus(xc @ p["w_s"][:, None] + p["b_s"])
    return dict(x_hat=s * u + p["b_dec"], z=z, pre=pre, mask=mask, idx=idx, s=s)


def aux_loss(p, cfg, x, f, dead):
    """AuxK: the residual e = x - x_hat (no gradient) from the k_aux most active dead latents, over |e|^2."""
    e = mx.stop_gradient(x - f["x_hat"])
    pre = f["pre"]
    big = mx.array(-1e30, pre.dtype)
    if cfg.kind == "topk":
        score = mx.where(dead, mx.stop_gradient(pre), big)
        mask, _ = topk_mask(score, cfg.k_aux)
        mask = mask * dead
        e_hat = (mx.maximum(pre, 0.0) * mask) @ p["W_dec"]
    else:
        score = mx.where(dead, mx.stop_gradient(mx.abs(pre)), big)
        mask, _ = topk_mask(score, cfg.k_aux)
        mask = mask * dead
        q = mx.stop_gradient(mx.where(pre >= 0, 1.0, -1.0) * mask)
        u = (q + ste(pre, mask)) @ p["W_dec"]
        e_hat = ls_scale(u, e) * u
    return ((e - e_hat) ** 2).sum(axis=-1).mean() / mx.maximum((e * e).sum(axis=-1).mean(), 1e-12)


def loss_fn(p, cfg, x, var, dead, use_aux):
    """(loss, (fvu of the batch, the forward's mask)): MSE / var (var = the data's mean squared deviation per row)."""
    f = forward(p, cfg, x)
    fvu = ((x - f["x_hat"]) ** 2).sum(axis=-1).mean() / var
    loss = fvu
    if use_aux:
        loss = loss + cfg.aux_coef * aux_loss(p, cfg, x, f, dead)
    return loss, (fvu, f["mask"])


def project_grad(p, g):
    """Remove each decoder row's gradient component along the row (the rows stay unit norm to first order)."""
    W = p["W_dec"]
    g = dict(g)
    g["W_dec"] = g["W_dec"] - (g["W_dec"] * W).sum(axis=-1, keepdims=True) * W
    return g


def renorm(p):
    p["W_dec"] = p["W_dec"] / mx.linalg.norm(p["W_dec"], axis=-1, keepdims=True)
    return p


def encode(p, cfg, x):
    """Sparse codes of raw (unnormalized) rows x (numpy (B, d)): (idx (B, k) int32 sorted, values (B, k) float32 ->
    topk: the activations (>= 0); trit / trit2: the levels +-1 / +-2), scores (B, k) (the activation or |pre|), the
    per-row scale s (trit) or None."""
    xx = mx.array(np.asarray(x, np.float32) * cfg.norm)
    f = forward(p, cfg, xx)
    idx = f["idx"]
    vals = mx.take_along_axis(f["z"], idx, axis=-1)
    if cfg.kind == "topk":
        score = vals
    else:
        score = mx.take_along_axis(mx.abs(f["pre"]), idx, axis=-1)
    mx.eval(idx, vals, score)
    idx, vals, score = np.array(idx), np.array(vals), np.array(score)
    o = np.argsort(idx, axis=1)
    take = lambda a: np.take_along_axis(a, o, axis=1)
    s = None if f["s"] is None else np.array(f["s"])[:, 0]
    return take(idx).astype(np.int32), take(vals).astype(np.float32), take(score).astype(np.float32), s


def reconstruct(p, cfg, x):
    """x_hat of raw rows x (numpy), in raw units."""
    f = forward(p, cfg, mx.array(np.asarray(x, np.float32) * cfg.norm))
    return np.array(f["x_hat"]) / cfg.norm


def save(path, p, cfg, extra=None):
    arrs = {k: np.array(v) for k, v in p.items()}
    arrs["config"] = np.frombuffer(json.dumps(dict(asdict(cfg), **(extra or {}))).encode(), dtype=np.uint8)
    np.savez(path, **arrs)


def load(path):
    z = np.load(path)
    meta = json.loads(bytes(z["config"]).decode())
    cfg = Config(**{k: meta[k] for k in Config.__dataclass_fields__})
    p = {k: mx.array(z[k]) for k in z.files if k != "config"}
    return p, cfg, meta
