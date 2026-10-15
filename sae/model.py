"""Sparse autoencoders with TopK and ternary codes (MLX; docs/sae.md, docs/sae_research.md).

Variants (same dictionary size m and sparsity k):

- ``topk``: the TopK SAE of Gao et al. 2024. pre = W_enc (x - b_dec) + b_enc; the k largest pre-activations kept
  (no ReLU before the selection), then clamped at 0 (non-negative codes); x_hat = W_dec^T z + b_dec with unit-norm
  decoder rows (renormalized after every step, the gradient's component along each row removed first); b_dec
  initialized to the data mean (or geometric median), W_enc = W_dec^T.
- ``trit``: the k largest |pre| kept as their signs: z in {-1, 0, +1}^m with exactly k nonzeros (a learned sparse
  ternary hypervector / SDR); x_hat = s D^T z + b_dec with a per-token scale s: ``scale=ls`` the closed-form least
  squares s = <D^T z, x - b_dec> / |D^T z|^2 (clamped at 0), or ``scale=learned`` s = softplus(w_s . (x - b_dec) + b_s).
  The backward goes straight through the sign (dz / dpre = 1 / t on the k selected entries, t = the row's mean
  selected |pre|).
- ``trit2``: the same with two levels per sign: |z| = 2 where |pre| > 1.5 x the mean |pre| of the row's k selected
  entries, else 1 (z in {-2, -1, 0, 1, 2}).
- ``binary``: the one-sided counterpart of trit (Binary Sparse Coding, Quirke et al. 2025): the k largest pre (not
  |pre|) kept as 1, z in {0, 1}^m, x_hat = s D^T z + b_dec with the same per-token scale, straight-through backward
  and options (gain, pre_norm, anneal). With 2m latents it has as many one-sided features as trit's m latents have
  polarities, without trit's tie d_- = -d_+ (docs/sae_interp.md: is the sign helpful?).

Options (Config; docs/sae_research.md for why):

- ``select="batch"``: BatchTopK (Bussmann et al. 2024): training keeps the B k largest scores of the batch (pre for
  topk, |pre| for trit), so the per-row count varies around k; inference keeps the scores above ``theta``, an EMA of
  the training batches' cut.
- ``gain`` (trit / trit2): a learned per-latent gain g: x_hat = s D^T (g * z) + b_dec. The codes stay ternary; a latent
  whose direction is needed with a smaller weight than the row's common scale s no longer hurts whenever it fires.
- ``pre_norm`` (trit / trit2): the selection is on |pre_i| / rms_i, rms an EMA of each latent's RMS pre-activation
  (no gradient). The forward of a ternary SAE does not depend on a latent's encoder norm, so nothing stops the norms
  from drifting apart and the small ones from never being selected again; this removes that degree of freedom.
- ``matryoshka=(m_1, .., m_J)``: the loss averages the reconstruction FVU of the codes' first m_j latents and of all
  of them (Bussmann et al. 2025, Nabeshima 2025): early latents learn general features, and a code's prefix is a
  coarser code of the same row.
- ``one_sided`` (a buffer, trit / trit2; sae/train.py split): latents flagged 1 fire on their + side only (selection on
  max(pre, 0), level +1): a latent whose two polarities are unrelated features is split into two one-sided latents.
- training only (sae/train.py): ``alpha`` < 1 makes the trit forward use the signed magnitudes
  alpha level + (1 - alpha) |pre| / t (annealed to the signs), and the trainer can resample dead latents.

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

KINDS = ("topk", "trit", "trit2", "binary")
BUFFERS = ("theta", "rms", "one_sided")      # state kept with the parameters but not trained (no gradient reaches them)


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
    select: str = "token"       # "token" (the k largest per row) or "batch" (BatchTopK)
    gain: bool = False          # trit / trit2: a learned per-latent gain
    pre_norm: bool = False      # trit / trit2: select on |pre| / (the latent's running RMS pre)
    matryoshka: tuple = ()      # nested prefix sizes m_1 < .. < m_J < m with their own reconstruction losses

    @property
    def signed(self):
        """Codes with two polarities per latent (trit, trit2)."""
        return self.kind in ("trit", "trit2")

    def __post_init__(self):
        assert self.kind in KINDS and self.scale in ("ls", "learned") and 0 < self.k <= self.m
        assert self.select in ("token", "batch")
        self.matryoshka = tuple(int(v) for v in self.matryoshka)
        assert all(0 < a < b for a, b in zip(self.matryoshka, self.matryoshka[1:] + (self.m,))), self.matryoshka
        if self.k_aux <= 0:
            self.k_aux = min(self.m, max(1, self.d // 2))


def init_params(cfg, mean=None, seed=0):
    """W_dec unit rows (m, d), W_enc = W_dec^T, b_dec = `mean` (the normalized data's mean or geometric median), the
    variant's extra parameters and buffers."""
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(cfg.m, cfg.d)).astype(np.float32)
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    p = {"W_dec": mx.array(W), "W_enc": mx.array(W.T.copy()), "b_enc": mx.zeros((cfg.m,)),
         "b_dec": mx.array(np.zeros(cfg.d, np.float32) if mean is None else np.asarray(mean, np.float32))}
    if cfg.kind != "topk" and cfg.scale == "learned":
        p["w_s"] = mx.zeros((cfg.d,))
        p["b_s"] = mx.array([math.log(math.e - 1.0)])          # softplus(b_s) = 1
    if cfg.kind != "topk" and cfg.gain:
        p["log_g"] = mx.zeros((cfg.m,))                         # g = exp(sqrt(d) log_g) (gain())
    if cfg.select == "batch":
        p["theta"] = mx.zeros(())                               # set from the first training batch's cut
    if cfg.kind != "topk" and cfg.pre_norm:
        p["rms"] = mx.zeros((cfg.m,))                           # set from the first training batch
    return p


def ensure_one_sided(p, cfg):
    """Add the one_sided buffer (all 0: every latent two-sided) to the parameters of a signed SAE."""
    if cfg.signed and "one_sided" not in p:
        p["one_sided"] = mx.zeros((cfg.m,))
    return p


def geometric_median(x, iters=50):
    """Weiszfeld's iteration for argmin_y sum_i |x_i - y| over the rows of x (numpy (n, d)), from the mean."""
    x = np.asarray(x, np.float64)
    y = x.mean(axis=0)
    for _ in range(iters):
        w = 1.0 / np.maximum(np.linalg.norm(x - y, axis=1), 1e-9)
        y2 = (w[:, None] * x).sum(axis=0) / w.sum()
        done = np.linalg.norm(y2 - y) <= 1e-7 * max(np.linalg.norm(y), 1.0)
        y = y2
        if done:
            break
    return y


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


def batch_cut(score, k, cap=4):
    """BatchTopK's cut: the (B k)-th largest entry of score (B, m), found among each row's cap k largest (exact
    unless a row holds more than cap k of the batch's B k largest; then the cut is a little lower)."""
    B, m = score.shape
    c = min(m, cap * k)
    cand = mx.take_along_axis(score, topk_idx(score, c), axis=-1).reshape(-1)
    return mx.sort(cand)[-B * k]


def select(p, cfg, score, train):
    """(mask (B, m) 0/1, idx (B, k) or None, the batch's cut or None). token: the k largest per row; batch: in training
    the B k largest of the batch, at inference the entries above theta."""
    if cfg.select == "token":
        mask, idx = topk_mask(score, cfg.k)
        return mask, idx, None
    if train:
        cut = batch_cut(score, cfg.k)
        return (score >= cut).astype(score.dtype), None, cut
    return (score > p["theta"]).astype(score.dtype), None, None


def levels(pre, mask, kind, one_sided=None):
    """The codes' values on the selected entries: sign(pre) (binary and one-sided latents: 1), and for trit2 |z| = 2
    where |pre| > 1.5 x the row's mean selected |pre|."""
    if kind == "binary":
        return mask
    sg = mx.where(pre >= 0, 1.0, -1.0)
    if one_sided is not None:
        sg = mx.where(one_sided > 0, 1.0, sg)
    if kind == "trit":
        return sg * mask
    a = mx.abs(pre) * mask
    return sg * mask * mx.where(a > 1.5 * mean_sel(pre, mask), 2.0, 1.0)


def mean_sel(pre, mask):
    """t: the row's mean selected |pre| (no gradient)."""
    return mx.stop_gradient((mx.abs(pre) * mask).sum(axis=-1, keepdims=True) /
                            mx.maximum(mask.sum(axis=-1, keepdims=True), 1.0)) + 1e-6


def ste(pre, mask):
    """The straight-through term (0 forward): dz / dpre = 1 / t on the selected entries, t = the row's mean selected
    |pre| (no gradient), so the gradient does not depend on the encoder's overall scale (the forward doesn't)."""
    r = pre / mean_sel(pre, mask)
    return (r - mx.stop_gradient(r)) * mask


def ls_scale(u, xc):
    """The least-squares s of xc ~ s u per row, clamped at 0."""
    return mx.maximum((u * xc).sum(axis=-1, keepdims=True) / ((u * u).sum(axis=-1, keepdims=True) + 1e-8), 0.0)


def preacts(p, cfg, x):
    """(x - b_dec, pre, raw pre): pre = W_enc (x - b_dec) + b_enc, with pre_norm divided by the running RMS."""
    xc = x - p["b_dec"]
    raw = xc @ p["W_enc"] + p["b_enc"]
    if "rms" in p:
        return xc, raw / (mx.stop_gradient(p["rms"]) + 1e-6), raw
    return xc, raw, raw


def gain(p, cfg):
    """The per-latent gain g = exp(sqrt(d) log_g), or 1. (The sqrt(d): Adam moves a parameter by about the learning
    rate per step, a relative step of lr sqrt(d) for the decoder's entries (~1 / sqrt(d)); so the same for g.)"""
    return mx.exp(math.sqrt(cfg.d) * p["log_g"]) if "log_g" in p else 1.0


def decode(p, cfg, z, xc, prefix=None):
    """(x_hat - b_dec, s) of dense codes z (B, m), from the first `prefix` latents only if given."""
    W = p["W_dec"]
    if "log_g" in p:
        z = z * gain(p, cfg)
    if prefix is not None:
        z, W = z[:, :prefix], W[:prefix]
    u = z @ W
    if cfg.kind == "topk":
        return u, None
    s = ls_scale(u, xc) if cfg.scale == "ls" else nn.softplus(xc @ p["w_s"][:, None] + p["b_s"])
    return s * u, s


def code_score(pre, cfg, one_sided=None):
    """The selection score of the coded kinds: |pre| (trit, trit2; one-sided latents max(pre, 0)), pre (binary)."""
    if cfg.kind == "binary":
        return pre
    a = mx.abs(pre)
    return a if one_sided is None else mx.where(one_sided > 0, mx.maximum(pre, 0.0), a)


def forward(p, cfg, x, alpha=None, train=False):
    """x (B, d) normalized -> dict(x_hat, z (dense codes), pre, raw (pre before pre_norm), mask, idx (token select),
    s, cut (batch select, training), xc). alpha (trit / trit2, training; None = 1): the forward's codes are
    alpha level + (1 - alpha) sign |pre| / t on the selected entries; the backward is the same for any alpha."""
    xc, pre, raw = preacts(p, cfg, x)
    if cfg.kind == "topk":
        mask, idx, cut = select(p, cfg, mx.stop_gradient(pre), train)
        z = mx.maximum(pre, 0.0) * mask
    else:
        os_ = mx.stop_gradient(p["one_sided"]) if "one_sided" in p else None
        mask, idx, cut = select(p, cfg, mx.stop_gradient(code_score(pre, cfg, os_)), train)
        q = levels(pre, mask, cfg.kind, os_)
        if alpha is not None:
            mag = pre if cfg.kind != "binary" else mx.maximum(pre, 0.0)
            q = alpha * q + (1.0 - alpha) * mag * mask / mean_sel(pre, mask)
        z = mx.stop_gradient(q) + ste(pre, mask)
    y, s = decode(p, cfg, z, xc)
    return dict(x_hat=y + p["b_dec"], z=z, pre=pre, raw=raw, mask=mask, idx=idx, s=s, cut=cut, xc=xc)


def aux_loss(p, cfg, x, f, dead):
    """AuxK: the residual e = x - x_hat (no gradient) from the k_aux most active dead latents, over |e|^2."""
    e = mx.stop_gradient(x - f["x_hat"])
    pre = f["pre"]
    big = mx.array(-1e30, pre.dtype)
    g = gain(p, cfg)
    if cfg.kind == "topk":
        score = mx.where(dead, mx.stop_gradient(pre), big)
        mask, _ = topk_mask(score, cfg.k_aux)
        mask = mask * dead
        e_hat = (mx.maximum(pre, 0.0) * mask) @ p["W_dec"]
    else:
        os_ = mx.stop_gradient(p["one_sided"]) if "one_sided" in p else None
        score = mx.where(dead, mx.stop_gradient(code_score(pre, cfg, os_)), big)
        mask, _ = topk_mask(score, cfg.k_aux)
        mask = mask * dead
        q = mx.stop_gradient(levels(pre, mask, "binary" if cfg.kind == "binary" else "trit", os_))
        u = ((q + ste(pre, mask)) * g) @ p["W_dec"]
        e_hat = ls_scale(u, e) * u
    return ((e - e_hat) ** 2).sum(axis=-1).mean() / mx.maximum((e * e).sum(axis=-1).mean(), 1e-12)


def loss_fn(p, cfg, x, var, dead, use_aux, alpha=None):
    """(loss, (fvu of the batch, the forward's mask, the batch cut or 0, the batch's mean raw pre^2 per latent)):
    MSE / var (var = the data's mean squared deviation per row); with matryoshka the mean of the prefixes' and the
    whole code's FVU."""
    f = forward(p, cfg, x, alpha, train=True)
    fvu = ((x - f["x_hat"]) ** 2).sum(axis=-1).mean() / var
    loss = fvu
    if cfg.matryoshka:
        for m_j in cfg.matryoshka:
            y, _ = decode(p, cfg, f["z"], f["xc"], prefix=m_j)
            loss = loss + ((f["xc"] - y) ** 2).sum(axis=-1).mean() / var
        loss = loss / (len(cfg.matryoshka) + 1)
    if use_aux:
        loss = loss + cfg.aux_coef * aux_loss(p, cfg, x, f, dead)
    cut = f["cut"] if f["cut"] is not None else mx.zeros(())
    ms = mx.stop_gradient((f["raw"] ** 2).mean(axis=0)) if "rms" in p else mx.zeros(())
    return loss, (fvu, f["mask"], mx.stop_gradient(cut), ms)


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
    """Sparse codes of raw (unnormalized) rows x (numpy (B, d)): (idx (B, w) int32 sorted, values (B, w) float32 ->
    topk: the activations (>= 0); trit / trit2: the levels +-1 / +-2; binary: 1), scores (B, w) (the activation or |pre|), the
    per-row scale s (trit) or None. w = k; with select=batch w = 4 k, the rows' active latents (those above theta)
    first by score, the rest of the w entries with value and score 0."""
    xx = mx.array(np.asarray(x, np.float32) * cfg.norm)
    f = forward(p, cfg, xx)
    sc = f["z"] if cfg.kind == "topk" else mx.abs(f["pre"]) * f["mask"]   # (binary: the selected pre are > 0)
    idx = f["idx"] if f["idx"] is not None else topk_idx(sc, min(cfg.m, 4 * cfg.k))
    vals = mx.take_along_axis(f["z"], idx, axis=-1)
    score = mx.take_along_axis(sc, idx, axis=-1)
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
    cfg = Config(**{k: meta[k] for k in Config.__dataclass_fields__ if k in meta})
    p = {k: mx.array(z[k]) for k in z.files if k != "config"}
    return p, cfg, meta
