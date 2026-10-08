"""Llama-style decoder with an optional BitNet b1.58 mode.

In ternary mode every attention/MLP projection becomes a BitLinear: weights are
ternarized per tensor with absmean scaling, input activations are quantized to
int8 per token with absmax scaling, and both use a straight-through estimator.
A latent fp32 weight is kept and trained (the standard recipe this project
wants to replace). Embeddings, norms and the (tied) output head stay float.
Following BitNet b1.58 2B4T, ternary blocks add an extra RMSNorm (subln) before
the output projections of attention and MLP.

With latent_free=True (Phase 1) there is no latent weight: each BitLinear stores
its trits directly as `weight` plus one float `scale`, and phase0.optim.LatentFree
steps the trits. Only the scale (and embeddings, norms) are trained by AdamW.
"""

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

EPS = 1e-5


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    ffn_dim: int = 2048
    ternary: bool = False
    latent_free: bool = False
    compute_dtype: str = "bfloat16"


PRESETS = {
    "smoke": dict(dim=128, n_layers=2, n_heads=4, ffn_dim=352),
    "100m": dict(dim=768, n_layers=12, n_heads=12, ffn_dim=2048),
}


def ternary_codes(w):
    """Trits in {-1, 0, +1} and the per-tensor absmean scale."""
    scale = mx.maximum(mx.mean(mx.abs(w)), EPS)
    return mx.clip(mx.round(w / scale), -1, 1), scale


def ternarize(w):
    """Absmean ternarization with a straight-through estimator."""
    q, scale = ternary_codes(w)
    return w + mx.stop_gradient(q * scale - w)


def quantize_activations(x):
    """Per-token absmax int8 quantization with a straight-through estimator."""
    s = 127.0 / mx.maximum(mx.max(mx.abs(x), axis=-1, keepdims=True), EPS)
    return x + mx.stop_gradient(mx.clip(mx.round(x * s), -128, 127) / s - x)


def ternary_mode(cfg):
    return ("latent_free" if cfg.latent_free else "bitnet") if cfg.ternary else None


class Linear(nn.Module):
    """`ternary` is None (float), "bitnet" (latent weight + STE) or "latent_free"."""

    def __init__(self, in_dim, out_dim, ternary, dtype, std=0.02):
        super().__init__()
        self.weight = mx.random.normal((out_dim, in_dim)) * std
        if ternary == "latent_free":
            codes, scale = ternary_codes(self.weight)
            self.weight, self.scale = codes, scale.reshape(1)
        self.ternary = ternary
        self.dtype = dtype

    def __call__(self, x):
        w = self.weight
        if self.ternary == "bitnet":
            w = ternarize(w)
        elif self.ternary == "latent_free":
            w = w * self.scale
        if self.ternary:
            x = quantize_activations(x.astype(mx.float32))
        return x.astype(self.dtype) @ w.astype(self.dtype).T

    def codes(self):
        return self.weight if self.ternary == "latent_free" else ternary_codes(self.weight)[0]


class Attention(nn.Module):
    def __init__(self, cfg, dtype, out_std):
        super().__init__()
        d, t = cfg.dim, ternary_mode(cfg)
        self.n_heads = cfg.n_heads
        self.q_proj = Linear(d, d, t, dtype)
        self.k_proj = Linear(d, d, t, dtype)
        self.v_proj = Linear(d, d, t, dtype)
        self.o_proj = Linear(d, d, t, dtype, out_std)
        self.subln = nn.RMSNorm(d, eps=EPS) if t else None
        self.rope = nn.RoPE(d // cfg.n_heads)

    def __call__(self, x):
        B, T, D = x.shape
        heads = lambda a: a.reshape(B, T, self.n_heads, -1).transpose(0, 2, 1, 3)
        q, k, v = heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x))
        q, k = self.rope(q), self.rope(k)
        scale = 1.0 / math.sqrt(q.shape[-1])
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        o = o.transpose(0, 2, 1, 3).reshape(B, T, D)
        if self.subln is not None:
            o = self.subln(o)
        return self.o_proj(o)


class MLP(nn.Module):
    def __init__(self, cfg, dtype, out_std):
        super().__init__()
        d, f, t = cfg.dim, cfg.ffn_dim, ternary_mode(cfg)
        self.gate_proj = Linear(d, f, t, dtype)
        self.up_proj = Linear(d, f, t, dtype)
        self.down_proj = Linear(f, d, t, dtype, out_std)
        self.subln = nn.RMSNorm(f, eps=EPS) if t else None

    def __call__(self, x):
        h = nn.silu(self.gate_proj(x)) * self.up_proj(x)
        if self.subln is not None:
            h = self.subln(h)
        return self.down_proj(h)


class Block(nn.Module):
    def __init__(self, cfg, dtype, out_std):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.dim, eps=EPS)
        self.attn = Attention(cfg, dtype, out_std)
        self.mlp_norm = nn.RMSNorm(cfg.dim, eps=EPS)
        self.mlp = MLP(cfg, dtype, out_std)

    def __call__(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        dtype = getattr(mx, cfg.compute_dtype)
        out_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.embed.weight = mx.random.normal((cfg.vocab_size, cfg.dim)) * 0.02
        self.layers = [Block(cfg, dtype, out_std) for _ in range(cfg.n_layers)]
        self.norm = nn.RMSNorm(cfg.dim, eps=EPS)
        self.dtype = dtype

    def __call__(self, tokens):
        x = self.embed(tokens)  # fp32 residual stream
        for layer in self.layers:
            x = layer(x)
        h = self.norm(x).astype(self.dtype)
        return (h @ self.embed.weight.astype(self.dtype).T).astype(mx.float32)

    def bitlinears(self):
        """Every BitLinear, keyed by module path."""
        return {name: m for name, m in self.named_modules() if isinstance(m, Linear) and m.ternary}

    def ternary_weights(self):
        """Weights of every BitLinear (latent floats, or trits if latent-free), keyed by parameter path."""
        return {f"{name}.weight": m.weight for name, m in self.bitlinears().items()}

    def trit_codes(self):
        return {f"{name}.weight": m.codes() for name, m in self.bitlinears().items()}


def loss_fn(model, x, y):
    return nn.losses.cross_entropy(model(x), y, reduction="mean")
