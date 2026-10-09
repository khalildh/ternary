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
"""

import argparse
import math
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from phase0.data import TokenStream
from phase0.model import EPS, MLP, Attention, ModelConfig


def l2norm(x):
    return x / mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True) + 1e-6)


def sparse_ternary(x, p):
    """Top-p |x| entries kept as ±1/sqrt(p), the rest 0; gradient straight through to l2norm(x)."""
    a = mx.abs(x)
    thr = mx.sort(a, axis=-1)[..., -p:-p + 1]
    hard = mx.where(a >= thr, mx.sign(x), 0.0) / math.sqrt(p)
    soft = l2norm(x)
    return soft + mx.stop_gradient(hard - soft)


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

    def __call__(self, x):
        B, T, D = x.shape
        heads = lambda a: a.reshape(B, T, self.h, self.dh).transpose(0, 2, 1, 3)   # B,H,T,dh
        q, k, v = heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x))
        if self.tern_p:
            q, k = sparse_ternary(q, self.tern_p), sparse_ternary(k, self.tern_p)
        else:
            q, k = l2norm(q), l2norm(k)
        beta = mx.sigmoid(self.b_proj(x)).transpose(0, 2, 1)[..., None]           # B,H,T,1
        S = mx.zeros((B, self.h, self.dh, self.dh), dtype=x.dtype)               # key dim x value dim
        outs = []
        for t in range(T):
            kt, vt, qt, bt = k[:, :, t], v[:, :, t], q[:, :, t], beta[:, :, t]
            err = vt - mx.einsum("bhkv,bhk->bhv", S, kt)                         # v − Sᵀk
            S = S + mx.einsum("bhk,bhv->bhkv", bt * kt, err)                     # delta rule
            outs.append(mx.einsum("bhkv,bhk->bhv", S, qt))
        o = self.o_norm(mx.stack(outs, axis=2))
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, cfg, mixer, out_std, tern_p):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.dim, eps=EPS)
        self.attn = (Attention(cfg, mx.float32, out_std) if mixer == "attn"
                     else DeltaMemory(cfg, out_std, tern_p if mixer == "delta-tern" else 0))
        self.mlp_norm = nn.RMSNorm(cfg.dim, eps=EPS)
        self.mlp = MLP(cfg, mx.float32, out_std)

    def __call__(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class LM(nn.Module):
    def __init__(self, cfg, mixer, tern_p):
        super().__init__()
        out_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.embed.weight = mx.random.normal((cfg.vocab_size, cfg.dim)) * 0.02
        self.layers = [Block(cfg, mixer, out_std, tern_p) for _ in range(cfg.n_layers)]
        self.norm = nn.RMSNorm(cfg.dim, eps=EPS)

    def __call__(self, tokens):
        x = self.embed(tokens)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x) @ self.embed.weight.T


def loss_fn(model, x, y):
    return nn.losses.cross_entropy(model(x), y, reduction="mean")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mixer", required=True, choices=["attn", "delta", "delta-tern"])
    ap.add_argument("--tokens", type=float, default=1e5)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--tern-p", type=int, default=8, help="active positions per head for delta-tern")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-tokens", type=int, default=1 << 14)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = ModelConfig(vocab_size=8192, dim=a.dim, n_layers=a.layers, n_heads=a.heads,
                      ffn_dim=int(a.dim * 8 / 3) // 32 * 32, compute_dtype="float32")
    mx.random.seed(a.seed)
    model = LM(cfg, a.mixer, a.tern_p)
    mx.eval(model.parameters())
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    steps = math.ceil(a.tokens / (a.batch_size * a.seq_len))
    warmup = max(1, steps // 10)
    sched = optim.join_schedules([optim.linear_schedule(0, a.lr, warmup),
                                  optim.cosine_decay(a.lr, steps - warmup, a.lr * 0.1)], [warmup])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.1)

    state = [model.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, y):
        loss, grads = nn.value_and_grad(model, loss_fn)(model, x, y)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss

    val = TokenStream("valid")
    def evaluate():
        return float(np.mean([loss_fn(model, x, y).item()
                              for x, y in val.sequential(a.batch_size, a.seq_len, a.eval_tokens)]))

    train, rng = TokenStream("train"), np.random.default_rng(a.seed)
    print(f"{a.mixer}: {n_params / 1e6:.2f}M params, {steps} steps x {a.batch_size * a.seq_len} tokens", flush=True)
    t0, recent = time.perf_counter(), []
    for s in range(1, steps + 1):
        loss = step(*train.sample(rng, a.batch_size, a.seq_len))
        mx.eval(loss, state)
        recent.append(loss.item())
        if s % 10 == 0 or s == steps:
            print(f"step {s:4d} | train {np.mean(recent[-10:]):.3f} | {time.perf_counter() - t0:.0f}s", flush=True)
    print(f"RESULT mixer={a.mixer} seed={a.seed} tokens={steps * a.batch_size * a.seq_len} "
          f"val={evaluate():.4f} time={time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
