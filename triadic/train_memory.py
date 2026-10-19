"""Small LM on TinyStories with the attention layer swapped for a delta-rule memory.

Mixers (the sequence-mixing layer of each block; the MLP, norms and embedding are phase0's):
  attn         causal softmax attention with RoPE (phase0.model.Attention)
  delta        DeltaNet-style fast-weight memory per head: S ← S + β k (v − Sᵀk)ᵀ, o = Sᵀq,
               k and q L2-normalized, β = sigmoid(W_β x) per head and token
  delta-tern   as delta, but q and k are sparse ternary codes: the top-p magnitudes of each head's
               vector with their signs, scaled to unit norm (straight-through gradient to the
               normalized float vector), as in the triadic-memory experiments

All weights float, AdamW, cosine schedule. Prints val loss on fixed valid batches.
usage: python -m triadic.train_memory --mixer delta-tern [--tokens 1e5] [--seed 0]

Checkpoints (with --save DIR): every --ckpt-every of training (default 10%) the weights go to
DIR/step_NNNNN/model.safetensors and the val loss is measured; DIR/resume/ holds the latest weights,
the AdamW state and the data sampler's state, so --resume continues a stopped run (same batches,
same schedule). At the end: DIR/model.safetensors, DIR/args.json and DIR/curve.json (train loss every
10 steps, val loss at every checkpoint, wall time without the checkpoints).
"""

import argparse
import json
import os
import math
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from phase0.data import TokenStream, CORPUS, CORPUS_HELP, set_corpus, vocab_size
from phase0.model import EPS, MLP, Attention, ModelConfig


def l2norm(x):
    return x / mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True) + 1e-6)


C_INIT = 1.0   # scale of the triadic FFN cube at init (0: the layer starts as a no-op)
KV_BITS = 0    # > 0: attention keys (after RoPE) and values stored in this many bits (2 = ternary), straight-through
KV_LEVELS = 0  # > 0: K and V as integers in -L..L times a per-vector scale (4 = two balanced trits), straight-through
KV_SCALE = "absmean"   # with KV_LEVELS: scale = KV_SCALE_K · mean |z| ("absmean") or max |z| / L ("max")
KV_SCALE_K = 0.5
LEVELS = 1     # code levels per sign with THRESH: 1 = ternary (-1, 0, 1); L: sign · #{i <= L : |x| > i·THRESH·rms}
THRESH = 0.0   # > 0: ternarize by threshold (|x| > THRESH · rms(x)) instead of top-p


def sparse_ternary(x, p, alpha=1.0):
    """Top-p |x| entries kept as ±1/sqrt(p), the rest 0; gradient straight through to l2norm(x).
    With THRESH > 0 the entries with |x| > THRESH·rms(x) are kept (a varying number), unit norm.
    alpha < 1 blends the forward value toward the float code (annealing)."""
    a = mx.abs(x)
    if THRESH > 0:
        rms = mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-12)
        t = mx.sign(x) * sum((a > (i + 1) * THRESH * rms).astype(x.dtype) for i in range(LEVELS))
        hard = t / mx.sqrt(mx.maximum(mx.sum(t * t, axis=-1, keepdims=True), 1.0))
    else:
        thr = mx.sort(a, axis=-1)[..., -p:-p + 1]
        hard = mx.where(a >= thr, mx.sign(x), 0.0) / math.sqrt(p)
    soft = l2norm(x)
    return soft + alpha * mx.stop_gradient(hard - soft)


def quantize_vec(z, bits):
    """Each vector (last axis) in `bits` bits per entry: 2 = ternary times the mean |entry| (absmean), more =
    symmetric uniform levels times max |entry|. Straight-through gradient (reason.py's --kv-bits)."""
    if bits == 2:
        sc = mx.mean(mx.abs(z), axis=-1, keepdims=True) + 1e-12
        q = mx.clip(mx.round(z / sc), -1, 1) * sc
    else:
        L = 2 ** (bits - 1) - 1
        sc = mx.max(mx.abs(z), axis=-1, keepdims=True) / L + 1e-12
        q = mx.round(z / sc) * sc
    return z + mx.stop_gradient(q - z)


def quantize_levels(z, L):
    """Each vector (last axis) as integers in -L..L times one scale (L = 4: two balanced trits per entry), the scale
    KV_SCALE_K · mean |z| or max |z| / L; L = 1 with KV_SCALE_K = 1 is quantize_vec(z, 2). Straight-through."""
    if KV_SCALE == "max":
        sc = mx.max(mx.abs(z), axis=-1, keepdims=True) / L + 1e-12
    else:
        sc = KV_SCALE_K * mx.mean(mx.abs(z), axis=-1, keepdims=True) + 1e-12
    q = mx.clip(mx.round(z / sc), -L, L) * sc
    return z + mx.stop_gradient(q - z)


class KVQuantAttention(Attention):
    """phase0's attention with the cache's keys (after RoPE) and values stored in KV_BITS bits per entry."""

    def __call__(self, x):
        B, T, D = x.shape
        heads = lambda a: a.reshape(B, T, self.n_heads, -1).transpose(0, 2, 1, 3)
        q, k, v = heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x))
        q, k = self.rope(q), self.rope(k)
        quant = (lambda z: quantize_levels(z, KV_LEVELS)) if KV_LEVELS else (lambda z: quantize_vec(z, KV_BITS))
        k, v = quant(k), quant(v)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(q.shape[-1]), mask="causal")
        o = o.transpose(0, 2, 1, 3).reshape(B, T, D)
        if self.subln is not None:
            o = self.subln(o)
        return self.o_proj(o)


CHUNK = 0   # > 0: the delta-rule recurrences run chunkwise (chunked_delta), C tokens per chunk


def chunked_delta(q, k, v, beta, C):
    """The delta-rule memory S_t = S_{t-1} + k_t (beta_t (v_t - S_{t-1}^T k_t))^T, o_t = S_t^T q_t (S starts at 0),
    for all t at once per chunk of C tokens: within a chunk the corrections U solve
    (I + strictly_lower(beta K K^T)) U = beta (V - K S0), outputs O = Q S0 + lower(Q K^T) U (diagonal included:
    a token reads its own write), and S = S0 + K^T U carries to the next chunk. The unit lower-triangular inverse
    is the product (I - N)(I + N^2)(I + N^4)... (N is nilpotent). q, k: (B, H, T, K); v: (B, H, T, V); beta:
    (B, H, T, 1); T a multiple of C (a power of two)."""
    B, H, T, K = k.shape
    V = v.shape[-1]
    n = T // C
    ch = lambda a: a.reshape(B, H, n, C, a.shape[-1])
    qc, kc, vc, bc = ch(q), ch(k), ch(v), ch(beta)
    eye = mx.eye(C, dtype=k.dtype)
    strict = mx.tril(mx.ones((C, C), dtype=k.dtype), -1)
    P = -(bc * (kc @ mx.swapaxes(kc, -1, -2))) * strict                 # -N, (B, H, n, C, C)
    R = eye + P                                                           # (I + N)^-1 = prod (I + (-N)^(2^j))
    Pk = P
    j = 2
    while j < C:
        Pk = Pk @ Pk
        R = R @ (eye + Pk)
        j *= 2
    W, U0 = R @ (bc * kc), R @ (bc * vc)                                  # (I+N)^-1 beta K, (I+N)^-1 beta V
    QK = (qc @ mx.swapaxes(kc, -1, -2)) * (strict + eye)                  # lower(Q K^T), diagonal included
    S = mx.zeros((B, H, K, V), dtype=k.dtype)
    outs = []
    for i in range(n):
        U = U0[:, :, i] - W[:, :, i] @ S                                  # this chunk's corrections
        outs.append(qc[:, :, i] @ S + QK[:, :, i] @ U)
        S = S + mx.swapaxes(kc[:, :, i], -1, -2) @ U
    return mx.stack(outs, axis=2).reshape(B, H, T, V)


class DeltaMemory(nn.Module):
    def __init__(self, cfg, out_std, tern_p=0):
        super().__init__()
        d = cfg.dim
        self.h, self.dh, self.tern_p = cfg.n_heads, d // cfg.n_heads, tern_p
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.b_proj = nn.Linear(d, cfg.n_heads, bias=True)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.o_proj.weight = mx.random.normal(self.o_proj.weight.shape) * out_std
        self.o_norm = nn.RMSNorm(self.dh, eps=EPS)

    def __call__(self, x, alpha=1.0):
        B, T, D = x.shape
        heads = lambda a: a.reshape(B, T, self.h, self.dh).transpose(0, 2, 1, 3)   # B,H,T,dh
        q, k, v = heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x))
        if self.tern_p:
            q, k = sparse_ternary(q, self.tern_p, alpha), sparse_ternary(k, self.tern_p, alpha)
        else:
            q, k = l2norm(q), l2norm(k)
        beta = mx.sigmoid(self.b_proj(x)).transpose(0, 2, 1)[..., None]           # B,H,T,1
        if CHUNK:
            o = self.o_norm(chunked_delta(q, k, v, beta, CHUNK))
            return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, T, D))
        S = mx.zeros((B, self.h, self.dh, self.dh), dtype=x.dtype)               # key dim x value dim
        outs = []
        for t in range(T):
            kt, vt, qt, bt = k[:, :, t], v[:, :, t], q[:, :, t], beta[:, :, t]
            err = vt - mx.einsum("bhkv,bhk->bhv", S, kt)                         # v − Sᵀk
            S = S + mx.einsum("bhk,bhv->bhkv", bt * kt, err)                     # delta rule
            outs.append(mx.einsum("bhkv,bhk->bhv", S, qt))
        o = self.o_norm(mx.stack(outs, axis=2))
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, T, D))


class TriadicMemory(nn.Module):
    """Per head a cube S (dk x dk x dh): written with key codes x (token t) and y (token t−1)."""

    def __init__(self, cfg, out_std, dk, tern_p=0):
        super().__init__()
        d = cfg.dim
        self.h, self.dh, self.dk, self.tern_p = cfg.n_heads, d // cfg.n_heads, dk, tern_p
        hk = cfg.n_heads * dk
        self.x_proj, self.y_proj, self.qx_proj, self.qy_proj = (nn.Linear(d, hk, bias=False) for _ in range(4))
        self.v_proj = nn.Linear(d, d, bias=False)
        self.b_proj = nn.Linear(d, cfg.n_heads, bias=True)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.o_proj.weight = mx.random.normal(self.o_proj.weight.shape) * out_std
        self.o_norm = nn.RMSNorm(self.dh, eps=EPS)

    def __call__(self, x, alpha=1.0, tc=None):
        B, T, D = x.shape
        prev = mx.concatenate([mx.zeros((B, 1, D), x.dtype), x[:, :-1]], axis=1)          # token t−1
        heads = lambda a, e: a.reshape(B, T, self.h, e).transpose(0, 2, 1, 3)
        code = ((lambda a: sparse_ternary(a, self.tern_p, alpha)) if self.tern_p else l2norm)
        qx, qy = code(heads(self.qx_proj(x), self.dk)), code(heads(self.qy_proj(prev), self.dk))
        if tc is not None and tc["use"] in ("both", "mix", "mix+embed", "all-embed"):     # write keys = the learned codes of tokens t and t−1 (per head, already coded)
            kx, ky = heads(tc["kx"], self.dk), heads(tc["ky"], self.dk)
        else:
            kx, ky = code(heads(self.x_proj(x), self.dk)), code(heads(self.y_proj(prev), self.dk))
        v = heads(self.v_proj(x), self.dh)
        beta = mx.sigmoid(self.b_proj(x)).transpose(0, 2, 1)[..., None]
        if CHUNK:   # the cube as a delta memory whose keys are the flattened pairs x ⊗ y (dk² per head)
            pair = lambda a, b: (a[..., :, None] * b[..., None, :]).reshape(B, self.h, T, self.dk * self.dk)
            o = self.o_norm(chunked_delta(pair(qx, qy), pair(kx, ky), v, beta, CHUNK))
            return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, T, D))
        S = mx.zeros((B, self.h, self.dk, self.dk, self.dh), dtype=x.dtype)
        outs = []
        for t in range(T):
            a, b = kx[:, :, t], ky[:, :, t]
            est = mx.einsum("bhijv,bhi,bhj->bhv", S, a, b)                                 # read(x, y)
            S = S + mx.einsum("bhi,bhj,bhv->bhijv", a, b, beta[:, :, t] * (v[:, :, t] - est))
            outs.append(mx.einsum("bhijv,bhi,bhj->bhv", S, qx[:, :, t], qy[:, :, t]))
        o = self.o_norm(mx.stack(outs, axis=2))
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, T, D))


class TriadicFFN(nn.Module):
    """A slow triadic memory in place of the MLP: per token, codes x, y (dk each) from two
    projections of the token vector, output = (x⊗y) · C with a learned cube C (dk × dk × dim)."""

    def __init__(self, cfg, out_std, dk, tern):
        super().__init__()
        d = cfg.dim
        self.dk, self.tern = dk, tern
        self.x_proj, self.y_proj = nn.Linear(d, dk, bias=False), nn.Linear(d, dk, bias=False)
        self.C = mx.random.normal((dk * dk, d)) * out_std * C_INIT

    def __call__(self, h, alpha=1.0, tc=None):
        code = (lambda a: sparse_ternary(a, 0, alpha)) if self.tern else l2norm
        x = tc["f"] if tc is not None and tc["use"] in ("both", "ffn", "embed", "mix+embed", "all-embed") else code(self.x_proj(h))           # learned token code, or projection
        y = code(self.y_proj(h))                                           # B,T,dk
        xy = (x[..., :, None] * y[..., None, :]).reshape(*h.shape[:-1], self.dk * self.dk)
        return math.sqrt(h.shape[-1]) * (xy @ self.C)                       # B·T·dk² intermediate


class SparseTriFFN(nn.Module):
    """A sparse triadic FFN (docs/transcoder.md's sparse-tri, trained in the LM; docs/research_q5_hybrid_pretrain.md):
    codes x, y = ternary top-k of n of two projections (the k largest |pre| keep their sign; pre divided by the
    batch's per-latent RMS for the selection, the transcoders' pre_norm), per-latent gains, and out = sqrt(D) Σ_ab
    x_a y_b g_a g_b / k · C[a, b] over the k² active cells of an n × n × D cube only. Straight-through backward
    (dz/dpre = 1/t on the selected entries, sae.model.ste). With a shared cube the C passed in is used instead."""

    def __init__(self, cfg, out_std, n, k, own_cube=True):
        super().__init__()
        d = cfg.dim
        self.n, self.k = n, k
        self.x_proj, self.y_proj = nn.Linear(d, n, bias=False), nn.Linear(d, n, bias=False)
        self.lg_x, self.lg_y = mx.zeros((n,)), mx.zeros((n,))
        if own_cube:
            self.C = mx.random.normal((n * n, d)) * out_std * C_INIT

    def code(self, pre):
        from sae.model import ste, topk_idx
        pre = pre / (mx.stop_gradient(mx.sqrt(mx.mean(pre * pre, axis=0, keepdims=True))) + 1e-6)
        idx = topk_idx(mx.stop_gradient(mx.abs(pre)), self.k)
        mask = mx.put_along_axis(mx.zeros_like(pre), idx, mx.ones(idx.shape, pre.dtype), axis=-1)
        z = mx.stop_gradient(mx.where(pre >= 0, 1.0, -1.0) * mask) + ste(pre, mask)
        return idx, mx.take_along_axis(z, idx, axis=-1)

    def __call__(self, h, C=None):
        C = self.C if C is None else C
        B, T, D = h.shape
        hf = h.reshape(B * T, D)
        ix, vx = self.code(self.x_proj(hf))
        iy, vy = self.code(self.y_proj(hf))
        vx, vy = vx * mx.exp(self.lg_x)[ix], vy * mx.exp(self.lg_y)[iy]
        k, n = self.k, self.n
        pair = (ix[:, :, None] * n + iy[:, None, :]).reshape(B * T, k * k)
        w = (vx[:, :, None] * vy[:, None, :]).reshape(B * T, 1, k * k) / k
        o = (w @ C[pair]).reshape(B, T, D)                                   # the k² active cells only
        return math.sqrt(D) * o


SPARSE = None   # (n, k, layers, mode, share) of --sparse: a sparse triadic FFN added to / replacing the FFN


class Block(nn.Module):
    def __init__(self, cfg, mixer, out_std, tern_p, dk, ffn="mlp", ffn_dk=40, sparse=None):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.dim, eps=EPS)
        tp = tern_p if mixer.endswith("-tern") else 0
        if mixer == "attn": self.attn = (KVQuantAttention if KV_BITS or KV_LEVELS else Attention)(cfg, mx.float32, out_std)
        elif mixer.startswith("tri"): self.attn = TriadicMemory(cfg, out_std, dk, tp)
        else: self.attn = DeltaMemory(cfg, out_std, tp)
        self.mixer = mixer
        self.mlp_norm = nn.RMSNorm(cfg.dim, eps=EPS)
        self.sparse_mode = sparse[3] if sparse else None
        if self.sparse_mode != "replace":
            self.mlp = MLP(cfg, mx.float32, out_std) if ffn == "mlp" else TriadicFFN(cfg, out_std, ffn_dk, ffn == "tri-tern")
        if sparse:
            self.sparse = SparseTriFFN(cfg, out_std, sparse[0], sparse[1], own_cube=not sparse[4])
        self.ffn = ffn

    def __call__(self, x, alpha=1.0, tc=None, cube=None):
        h = self.attn_norm(x)
        if self.mixer == "attn": x = x + self.attn(h)
        elif self.mixer.startswith("tri"): x = x + self.attn(h, alpha, tc)
        else: x = x + self.attn(h, alpha)
        h = self.mlp_norm(x)
        out = 0.0
        if self.sparse_mode != "replace":
            out = self.mlp(h) if self.ffn == "mlp" else self.mlp(h, alpha, tc)
        if self.sparse_mode:
            out = out + self.sparse(h, cube)
        return x + out


class LM(nn.Module):
    def __init__(self, cfg, mixer, tern_p, dk=16, ffn="mlp", ffn_dk=40, token_codes=False):
        super().__init__()
        out_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        self.token_codes = token_codes
        self.ffn_tern = ffn == "tri-tern"     # the FFN's token code is ternary only with a ternary FFN
        if token_codes:        # one learned code per token per role, shared by all layers
            V = cfg.vocab_size
            self.code_kx = mx.random.normal((V, cfg.n_heads * dk)) * 0.02   # embedding-sized, so Adam moves them
            self.code_ky = mx.random.normal((V, cfg.n_heads * dk)) * 0.02   # embedding-sized, so Adam moves them
            self.code_f = mx.random.normal((V, ffn_dk)) * 0.02
            self.embed_to_f = nn.Linear(cfg.dim, ffn_dk, bias=False)   # "embed": FFN token code = code(W · embedding)
            self.embed_to_kx = nn.Linear(cfg.dim, cfg.n_heads * dk, bias=False)   # "all-embed": mixer keys too
            self.embed_to_ky = nn.Linear(cfg.dim, cfg.n_heads * dk, bias=False)
            self.heads, self.dk = cfg.n_heads, dk
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.embed.weight = mx.random.normal((cfg.vocab_size, cfg.dim)) * 0.02
        sp = lambda i: SPARSE if SPARSE and i in SPARSE[2] else None
        self.layers = [Block(cfg, mixer, out_std, tern_p, dk, ffn, ffn_dk, sp(i)) for i in range(cfg.n_layers)]
        if SPARSE and SPARSE[4]:                  # one cube shared by the sparse layers (Memory Layers at Scale)
            self.shared_C = mx.random.normal((SPARSE[0] ** 2, cfg.dim)) * out_std * C_INIT
        self.norm = nn.RMSNorm(cfg.dim, eps=EPS)

    def __call__(self, tokens, alpha=1.0):
        x = self.embed(tokens)
        tc = None
        if self.token_codes:   # ternary (with --thresh) or float codes, per head for the mixer keys
            code = (lambda a: sparse_ternary(a, 0, alpha)) if THRESH > 0 else l2norm
            per_head = lambda tab, gathered=False: code((tab if gathered else tab[tokens]).reshape(*tokens.shape, self.heads, self.dk)).reshape(*tokens.shape, -1)
            if self.token_codes == "all-embed":
                e = self.embed.weight[tokens]
                kx = per_head(self.embed_to_kx(e), gathered=True)
                ky = per_head(self.embed_to_ky(e), gathered=True)
            else:
                kx, ky = per_head(self.code_kx), per_head(self.code_ky)
            ky = mx.concatenate([mx.zeros_like(ky[:, :1]), ky[:, :-1]], axis=1)          # code of token t−1
            f = self.embed_to_f(self.embed.weight[tokens]) if "embed" in self.token_codes else self.code_f[tokens]
            tc = {"kx": kx, "ky": ky, "f": code(f) if self.ffn_tern else l2norm(f), "use": self.token_codes}
        cube = getattr(self, "shared_C", None) if SPARSE and SPARSE[4] else None
        for layer in self.layers:
            x = layer(x, alpha, tc, cube)
        return self.norm(x) @ self.embed.weight.T


def forward_flops(a, cfg):
    """Forward FLOPs per token (2 × multiply-adds) of the attn-mixer LM: attention projections and scores (causal:
    the mean context T/2), the FFNs (MLP 6·D·ffn_dim; dense triadic 4FD + 2F²D; sparse 4nD + 2k²D, transcoder.md's
    count: selection, norms and code products not counted) and the head 2VD."""
    D, T, L = cfg.dim, a.seq_len, cfg.n_layers
    attn = 8 * D * D + 2 * T * D
    dense = 6 * D * cfg.ffn_dim if a.ffn == "mlp" else 4 * a.ffn_dk * D + 2 * a.ffn_dk ** 2 * D
    ffn = 0
    for i in range(L):
        sp = SPARSE and i in SPARSE[2]
        ffn += (0 if sp and SPARSE[3] == "replace" else dense) + (4 * SPARSE[0] * D + 2 * SPARSE[1] ** 2 * D if sp else 0)
    head = 2 * cfg.vocab_size * D
    return {"total": L * attn + ffn + head, "ffn": ffn, "attn": L * attn, "head": head}


def loss_fn(model, x, y, alpha=1.0):
    return nn.losses.cross_entropy(model(x, alpha), y, reduction="mean")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mixer", required=True, choices=["attn", "delta", "delta-tern", "tri", "tri-tern"])
    ap.add_argument("--tokens", type=float, default=1e5)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--tern-p", type=int, default=8, help="active positions per head for delta-tern")
    ap.add_argument("--ffn", default="mlp", choices=["mlp", "tri", "tri-tern"], help="MLP or a slow triadic memory")
    ap.add_argument("--token-codes", nargs="?", const="both", default="", choices=["", "both", "mix", "ffn", "embed", "mix+embed", "all-embed"],
                    help="tri mixer / tri FFN: write keys / FFN x are learned per-token code tables (ternary with --thresh)")
    ap.add_argument("--ffn-c-init", type=float, default=1.0, help="init scale of the triadic FFN cube (0 = start as a no-op)")
    ap.add_argument("--ffn-dk", type=int, default=40, help="code size per axis of the triadic FFN")
    ap.add_argument("--mem-gb", type=float, default=4.0, help="hard cap on MLX memory")
    ap.add_argument("--dk", type=int, default=16, help="key code size per axis for tri / tri-tern")
    ap.add_argument("--thresh", type=float, default=0.0, help="ternarize by |x| > k·rms(x) instead of top-p")
    ap.add_argument("--code-levels", type=int, default=1, help="code levels per sign (1: ternary; 4: two balanced trits, -4..4)")
    ap.add_argument("--anneal", type=float, default=0.0, help="fraction of training to blend ternary codes in")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-tokens", type=int, default=1 << 14)
    ap.add_argument("--corpus", default=CORPUS, help=CORPUS_HELP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=0, help="delta-rule recurrences chunkwise, C tokens per chunk (0: per token)")
    ap.add_argument("--save", help="directory to save the trained weights and arguments into")
    ap.add_argument("--kv-bits", type=int, default=0, help="attention keys and values in this many bits (2 = ternary)")
    ap.add_argument("--kv-levels", type=int, default=0, help="attention K and V as integers in -L..L times a per-vector scale (4: two trits)")
    ap.add_argument("--kv-scale", default="absmean", choices=["absmean", "max"], help="with --kv-levels: k·mean|z| or max|z|/L")
    ap.add_argument("--kv-scale-k", type=float, default=0.5, help="with --kv-levels and --kv-scale absmean: the k")
    ap.add_argument("--ckpt-every", type=float, default=0.1, help="with --save: checkpoint every this fraction of training")
    ap.add_argument("--sparse", default="", help="N,K: a sparse triadic FFN (ternary top-K of N codes per side, an N×N×dim cube)")
    ap.add_argument("--sparse-layers", default="", help="with --sparse: comma-separated layer indices (default: all)")
    ap.add_argument("--sparse-mode", default="add", choices=["add", "replace"], help="add to the layer's FFN (hybrid) or replace it")
    ap.add_argument("--sparse-share", action="store_true", help="one cube shared by all sparse layers")
    ap.add_argument("--sparse-wd", type=float, default=0.0, help="AdamW weight decay of the sparse cubes (cells see few tokens)")
    ap.add_argument("--val-points", type=int, default=0, help="also measure the val loss at this many evenly spaced steps (no checkpoint)")
    ap.add_argument("--log", help="append the RESULT (and the val curve) as one JSON line to this file")
    ap.add_argument("--resume", action="store_true", help="with --save: continue from DIR/resume/ if it is there")
    ap.add_argument("--stop-after", type=int, default=0, help="stop after this many steps (to test --resume)")
    a = ap.parse_args()
    set_corpus(a.corpus)
    global THRESH, C_INIT, CHUNK, LEVELS, KV_BITS, KV_LEVELS, KV_SCALE, KV_SCALE_K, SPARSE
    if a.sparse:
        sn, sk = map(int, a.sparse.split(","))
        sl = [int(i) for i in a.sparse_layers.split(",")] if a.sparse_layers else list(range(a.layers))
        SPARSE = (sn, sk, sl, a.sparse_mode, a.sparse_share)
    THRESH, C_INIT, CHUNK, LEVELS, KV_BITS = a.thresh, a.ffn_c_init, a.chunk, a.code_levels, a.kv_bits
    KV_LEVELS, KV_SCALE, KV_SCALE_K = a.kv_levels, a.kv_scale, a.kv_scale_k
    (mx.set_memory_limit if hasattr(mx, "set_memory_limit") else mx.metal.set_memory_limit)(int(a.mem_gb * 2**30))

    cfg = ModelConfig(vocab_size=vocab_size(), dim=a.dim, n_layers=a.layers, n_heads=a.heads,
                      ffn_dim=int(a.dim * 8 / 3) // 32 * 32, compute_dtype="float32")
    mx.random.seed(a.seed)
    model = LM(cfg, a.mixer, a.tern_p, a.dk, a.ffn, a.ffn_dk, a.token_codes)
    mx.eval(model.parameters())
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    steps = math.ceil(a.tokens / (a.batch_size * a.seq_len))
    warmup = max(1, steps // 10)
    sched = optim.join_schedules([optim.linear_schedule(0, a.lr, warmup),
                                  optim.cosine_decay(a.lr, steps - warmup, a.lr * 0.1)], [warmup])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.1)
    if SPARSE:   # the cubes' cells are visited by (k/n)² of the tokens: decaying them every step erases them
        is_cube = lambda path, w: path.endswith("sparse.C") or path == "shared_C"
        opt = optim.MultiOptimizer([optim.AdamW(learning_rate=sched, weight_decay=a.sparse_wd),
                                    optim.AdamW(learning_rate=sched, weight_decay=0.1)], [is_cube])
    opt.init(model.trainable_parameters())

    train, rng = TokenStream("train"), np.random.default_rng(a.seed)
    start, t_prev, recent0 = 1, 0.0, []
    curve = {"train": [], "val": []}       # train: [step, mean loss of the last 10]; val: [step, tokens, loss, s]
    res_dir = os.path.join(a.save, "resume") if a.save else None
    if a.save and a.resume and os.path.exists(os.path.join(res_dir, "state.json")):
        st = json.load(open(os.path.join(res_dir, "state.json")))
        model.load_weights(os.path.join(res_dir, "model.safetensors"))
        for key, arr in mx.load(os.path.join(res_dir, "opt.safetensors")).items():   # in place: keep the tree's shape
            *path, last = key.split(".")
            node = opt.state
            for p in path:
                node = node[int(p)] if isinstance(node, list) else node[p]
            node[int(last) if isinstance(node, list) else last] = arr
        rng.bit_generator.state = st["rng"]
        start, t_prev, curve, recent0 = st["step"] + 1, st["time"], st["curve"], st.get("recent", [])
        mx.eval(model.parameters(), opt.state)
        print(f"resumed {a.save} at step {st['step']}", flush=True)

    state = [model.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, y, alpha):
        loss, grads = nn.value_and_grad(model, loss_fn)(model, x, y, alpha)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss

    val = TokenStream("valid")
    def evaluate():
        return float(np.mean([loss_fn(model, x, y).item()
                              for x, y in val.sequential(a.batch_size, a.seq_len, a.eval_tokens)]))

    every = max(1, round(a.ckpt_every * steps)) if a.ckpt_every > 0 else steps

    def checkpoint(s, elapsed):
        """The weights at step s (kept in DIR/step_NNNNN), the val loss, and the resume state (overwritten)."""
        v = evaluate()
        curve["val"].append([s, s * a.batch_size * a.seq_len, round(v, 5), round(elapsed, 1)])
        print(f"checkpoint step {s} | val {v:.4f}", flush=True)
        d = os.path.join(a.save, f"step_{s:05d}")
        os.makedirs(d, exist_ok=True)
        model.save_weights(os.path.join(d, "model.safetensors"))
        os.makedirs(res_dir, exist_ok=True)
        model.save_weights(os.path.join(res_dir, "model.safetensors"))
        mx.save_safetensors(os.path.join(res_dir, "opt.safetensors"), dict(tree_flatten(opt.state)))
        with open(os.path.join(res_dir, "state.json"), "w") as f:
            json.dump({"step": s, "rng": rng.bit_generator.state, "time": elapsed, "curve": curve, "recent": recent[-10:]}, f)
        return v

    if a.save:
        os.makedirs(a.save, exist_ok=True)
        with open(os.path.join(a.save, "args.json"), "w") as f:
            json.dump(vars(a), f, indent=1)
    flops = forward_flops(a, cfg)
    print(f"{a.mixer}: {n_params / 1e6:.2f}M params, {flops['total'] / 1e6:.3f}M forward FLOPs/token "
          f"(FFN {flops['ffn'] / 1e6:.3f}M), {steps} steps x {a.batch_size * a.seq_len} tokens", flush=True)
    val_at = {round(steps * (i + 1) / a.val_points) for i in range(a.val_points)} if a.val_points else set()
    t0, recent, v_end = time.perf_counter() - t_prev, list(recent0), None
    for s in range(start, steps + 1):
        alpha = mx.array(min(1.0, s / (a.anneal * steps)) if a.anneal > 0 else 1.0)
        loss = step(*train.sample(rng, a.batch_size, a.seq_len), alpha)
        mx.eval(loss, state)
        recent.append(loss.item())
        if s % 10 == 0 or s == steps:
            curve["train"].append([s, round(float(np.mean(recent[-10:])), 4)])
            print(f"step {s:4d} | train {np.mean(recent[-10:]):.3f} | {time.perf_counter() - t0:.0f}s", flush=True)
        if s in val_at and s != steps:
            t_v = time.perf_counter()
            curve["val"].append([s, s * a.batch_size * a.seq_len, round(evaluate(), 5), round(t_v - t0, 1)])
            print(f"val step {s} | {curve['val'][-1][2]:.4f}", flush=True)
            t0 += time.perf_counter() - t_v
        if a.save and (s % every == 0 or s == steps):
            t_ck = time.perf_counter()
            v = checkpoint(s, t_ck - t0)
            t0 += time.perf_counter() - t_ck           # the wall time counts training, not checkpoints
            if s == steps:
                v_end = v
        if a.stop_after and a.stop_after <= s < steps:
            print(f"stopped at step {s}", flush=True)
            return
    train_time = time.perf_counter() - t0
    if v_end is None:
        v_end = evaluate()
    print(f"RESULT levels={a.code_levels} mixer={a.mixer} ffn={a.ffn} kv_bits={a.kv_bits} kv_levels={a.kv_levels} kv_scale={a.kv_scale}:{a.kv_scale_k} token_codes={a.token_codes} params={n_params / 1e6:.2f}M peak={mx.get_peak_memory() / 2**30:.2f}GB seed={a.seed} tern_p={a.tern_p} thresh={a.thresh} anneal={a.anneal} lr={a.lr} tokens={steps * a.batch_size * a.seq_len} "
          f"val={v_end:.4f} time={train_time:.0f}s", flush=True)

    if a.log:
        n_tok = steps * a.batch_size * a.seq_len
        with open(a.log, "a") as f:
            f.write(json.dumps({"args": vars(a), "params": n_params, "flops": flops, "val": v_end,
                                "time": round(train_time, 1), "tokens": n_tok,
                                "val_curve": curve["val"] + [[steps, n_tok, round(v_end, 5), round(train_time, 1)]],
                                "train_curve": curve["train"]}) + "\n")
    if a.save:
        model.save_weights(os.path.join(a.save, "model.safetensors"))
        with open(os.path.join(a.save, "curve.json"), "w") as f:
            json.dump({"val_loss": v_end, "time": round(train_time, 1), "params": n_params, **curve}, f)


if __name__ == "__main__":
    main()
