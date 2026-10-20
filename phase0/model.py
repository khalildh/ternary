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

The output head (`head`) is "tied" (the embedding table, the default), "untied" (a separate float V x D
Linear) or "lf:R": a float Linear(D, R) followed by a latent_free Linear(R, V), i.e. logits = q(h W^T) (s A)^T
with A a V x R trit matrix stepped by LatentFree like every other latent-free BitLinear (the `ternlf:R` head
of bytelevel/exp.py, docs/byte_level.md). The input embedding (`emb`) is "table" (the default) or "lf:R": a
V x R latent-free trit matrix times a learned R x D float matrix (TritEmbedding, stored as a latent_free
Linear stores its trits: `weight` the trits, `scale` one float, so the same optimizer steps them).
"""

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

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
    head: str = "tied"      # "tied" | "untied" | "lf:R"
    emb: str = "table"      # "table" | "lf:R"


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


def lf_rank(spec):
    """R of an "lf:R" head / embedding spec, else None."""
    if not isinstance(spec, str) or not spec.startswith("lf:"):
        return None
    r = int(spec[3:])
    if r <= 0:
        raise ValueError(f"{spec!r}: the rank must be positive")
    return r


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


class TritEmbedding(nn.Module):
    """V x R latent-free trits (`weight`, with one float `scale`, exactly as a latent_free Linear stores them,
    so LatentFree steps them) times a learned R x D float matrix `proj`: e_t = (scale * trits)[t] @ proj.
    The trits start as the ternary codes of a N(0, 1/R) matrix (rows of scale * trits of norm ~1), proj at
    std 0.02 (the table's scale), as bytelevel/exp.py's ternlf embedding. Output in float32."""

    def __init__(self, vocab_size, rank, dim):
        super().__init__()
        codes, scale = ternary_codes(mx.random.normal((vocab_size, rank)) * (1.0 / math.sqrt(rank)))
        self.weight, self.scale = codes, scale.reshape(1)
        self.proj = mx.random.normal((rank, dim)) * 0.02
        self.ternary = "latent_free"

    def __call__(self, tokens):
        return (self.weight[tokens] * self.scale) @ self.proj

    def codes(self):
        return self.weight


class LFHead(nn.Module):
    """logits = q(h W^T) (scale * A)^T: a float Linear(D, R) `proj` (no activation quantization) into a
    latent_free Linear(R, V) `codes` (int8 activation quantization of z, trits A with one scale)."""

    def __init__(self, dim, rank, vocab_size, dtype):
        super().__init__()
        self.proj = Linear(dim, rank, None, dtype, std=1.0 / math.sqrt(dim))
        self.codes = Linear(rank, vocab_size, "latent_free", dtype, std=1.0 / math.sqrt(rank))

    def __call__(self, h):
        return self.codes(self.proj(h))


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
        self.head_kind, self.emb_kind = cfg.head, cfg.emb
        if cfg.head == "tied" and cfg.emb != "table":
            raise ValueError(f"head='tied' needs emb='table' (got emb={cfg.emb!r}); use head='untied' or 'lf:R'")
        if cfg.head not in ("tied", "untied") and lf_rank(cfg.head) is None:
            raise ValueError(f"head={cfg.head!r}: 'tied', 'untied' or 'lf:R'")
        if cfg.emb != "table" and lf_rank(cfg.emb) is None:
            raise ValueError(f"emb={cfg.emb!r}: 'table' or 'lf:R'")
        if lf_rank(cfg.emb):
            self.embed = TritEmbedding(cfg.vocab_size, lf_rank(cfg.emb), cfg.dim)
        else:
            self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
            self.embed.weight = mx.random.normal((cfg.vocab_size, cfg.dim)) * 0.02
        self.layers = [Block(cfg, dtype, out_std) for _ in range(cfg.n_layers)]
        self.norm = nn.RMSNorm(cfg.dim, eps=EPS)
        if cfg.head == "untied":
            self.head = Linear(cfg.dim, cfg.vocab_size, None, dtype)
        elif cfg.head != "tied":
            self.head = LFHead(cfg.dim, lf_rank(cfg.head), cfg.vocab_size, dtype)
        self.dtype = dtype

    def __call__(self, tokens):
        x = self.embed(tokens)  # fp32 residual stream
        for layer in self.layers:
            x = layer(x)
        h = self.norm(x).astype(self.dtype)
        if self.head_kind == "tied":
            return (h @ self.embed.weight.astype(self.dtype).T).astype(mx.float32)
        return self.head(h).astype(mx.float32)

    def bitlinears(self):
        """Every BitLinear (including an lf head's `head.codes`), keyed by module path."""
        return {name: m for name, m in self.named_modules() if isinstance(m, Linear) and m.ternary}

    def trit_modules(self):
        """Every module holding trits the trit optimizer steps: the BitLinears and an lf embedding."""
        mods = self.bitlinears()
        if isinstance(self.embed, TritEmbedding):
            mods["embed"] = self.embed
        return mods

    def ternary_weights(self):
        """Weights of every trit module (latent floats, or trits if latent-free), keyed by parameter path."""
        return {f"{name}.weight": m.weight for name, m in self.trit_modules().items()}

    def trit_codes(self):
        return {f"{name}.weight": m.codes() for name, m in self.trit_modules().items()}

    def embed_head_params(self):
        """Parameter counts of the input embedding and the output head (0 for a tied head: it is the table),
        and the number of trits in each, for the tied / untied / lf:R comparison."""
        count = lambda m: sum(v.size for _, v in tree_flatten(m.parameters()))
        emb_trits = self.embed.weight.size if isinstance(self.embed, TritEmbedding) else 0
        if self.head_kind == "tied":
            head, head_trits = 0, 0
        else:
            head = count(self.head)
            head_trits = self.head.codes.weight.size if isinstance(self.head, LFHead) else 0
        return dict(emb=self.emb_kind, emb_params=count(self.embed), emb_trits=emb_trits,
                    head=self.head_kind, head_params=head, head_trits=head_trits)


def loss_fn(model, x, y):
    return nn.losses.cross_entropy(model(x), y, reduction="mean")
