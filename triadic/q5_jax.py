"""Q5 CPU scaling check in JAX (MLX's CPU backend ran at ~0.4 GFLOP/s in the Linux container): the attn + triadic
FFN LM of triadic/train_memory.py (`--mixer attn --ffn tri`, its SparseTriFFN for `--sparse`) re-written in JAX, with
a WSD schedule so one run gives several token budgets: warmup 2%, constant lr, and for each budget B a branch that
decays the lr linearly to lr_min over the last 20% of B (branched from the stable run at 0.8 B), evaluated at B.
docs/research_q5_hybrid_pretrain.md.

Arms (`--ffn-dk F`, `--sparse N,K`, `--sparse-layers`, `--sparse-mode add|replace`, `--sparse-share`) as in
train_memory.py. One JSON line per run to --log: per budget the val loss (fixed first --eval-tokens of valid.bin).

usage (a separate venv with jax[cpu], numpy, tokenizers): python -m triadic.q5_jax --corpus pysrc --ffn-dk 32 \
    --sparse 256,8 --sparse-layers 1,2 --budgets 1e6,3e6,1e7 --log runs/q5/log.jsonl
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
sg = jax.lax.stop_gradient


def rmsnorm(x, w, eps=1e-5):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + eps) * w


def l2norm(x):
    return x / jnp.sqrt(jnp.sum(x * x, -1, keepdims=True) + 1e-6)


def rope(x):                                    # x (B, H, T, hd); MLX nn.RoPE(hd) default (traditional=False)
    hd, T = x.shape[-1], x.shape[-2]
    half = hd // 2
    inv = 10000.0 ** (-jnp.arange(half) / half)
    ang = jnp.arange(T)[:, None] * inv[None]
    c, s = jnp.cos(ang), jnp.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], -1)


def init(cfg, key):
    D, L, V, F = cfg.dim, cfg.layers, cfg.vocab, cfg.ffn_dk
    out_std = 0.02 / math.sqrt(2 * L)
    ks = iter(jax.random.split(key, 16 * L + 8))
    nrm = lambda shape, std: jax.random.normal(next(ks), shape, jnp.float32) * std
    lin = lambda i, o: jax.random.uniform(next(ks), (i, o), jnp.float32, -1, 1) / math.sqrt(i)   # nn.Linear init
    p = {"embed": nrm((V, D), 0.02), "norm": jnp.ones(D), "layers": []}
    for i in range(L):
        lp = {"attn_norm": jnp.ones(D), "mlp_norm": jnp.ones(D),
              "q": nrm((D, D), 0.02), "k": nrm((D, D), 0.02), "v": nrm((D, D), 0.02), "o": nrm((D, D), out_std)}
        sp = cfg.sparse and i in cfg.sparse_layers
        if not (sp and cfg.sparse_mode == "replace"):
            lp.update(fx=lin(D, F), fy=lin(D, F), C=nrm((F * F, D), out_std))
        if sp:
            n = cfg.sparse[0]
            lp.update(sx=lin(D, n), sy=lin(D, n), lgx=jnp.zeros(n), lgy=jnp.zeros(n))
            if not cfg.sparse_share:
                lp["SC"] = nrm((n * n, D), out_std)
        p["layers"].append(lp)
    if cfg.sparse and cfg.sparse_share:
        p["SC"] = nrm((cfg.sparse[0] ** 2, cfg.dim), out_std)
    return p


def tern_code(pre, k):
    """Ternary top-k of |pre / batch RMS| with signs, straight-through (sae.model.ste): (idx, values)."""
    pre = pre / (sg(jnp.sqrt(jnp.mean(pre * pre, 0, keepdims=True))) + 1e-6)
    _, idx = jax.lax.top_k(sg(jnp.abs(pre)), k)
    sel = jnp.take_along_axis(pre, idx, -1)
    t = sg(jnp.mean(jnp.abs(sel), -1, keepdims=True)) + 1e-6
    r = sel / t
    return idx, sg(jnp.where(sel >= 0, 1.0, -1.0)) + (r - sg(r))


def sparse_ffn(lp, h, C, n, k):
    B, T, D = h.shape
    hf = h.reshape(B * T, D)
    ix, vx = tern_code(hf @ lp["sx"], k)
    iy, vy = tern_code(hf @ lp["sy"], k)
    vx, vy = vx * jnp.exp(lp["lgx"])[ix], vy * jnp.exp(lp["lgy"])[iy]
    pair = (ix[:, :, None] * n + iy[:, None, :]).reshape(B * T, k * k)
    w = (vx[:, :, None] * vy[:, None, :]).reshape(B * T, k * k) / k
    o = jnp.einsum("bp,bpd->bd", w, C[pair])
    return math.sqrt(D) * o.reshape(B, T, D)


def forward(p, cfg, tok):
    x = p["embed"][tok]
    B, T, D = x.shape
    H = cfg.heads
    mask = jnp.tril(jnp.ones((T, T), bool))
    for i, lp in enumerate(p["layers"]):
        h = rmsnorm(x, lp["attn_norm"])
        heads = lambda a: a.reshape(B, T, H, -1).transpose(0, 2, 1, 3)
        q, kk, v = heads(h @ lp["q"]), heads(h @ lp["k"]), heads(h @ lp["v"])
        q, kk = rope(q), rope(kk)
        s = jnp.einsum("bhtd,bhsd->bhts", q, kk) / math.sqrt(D // H)
        a = jax.nn.softmax(jnp.where(mask, s, -1e30), -1)
        o = jnp.einsum("bhts,bhsd->bhtd", a, v).transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + o @ lp["o"]
        h = rmsnorm(x, lp["mlp_norm"])
        out = 0.0
        if "C" in lp:
            F = cfg.ffn_dk
            cx, cy = l2norm(h @ lp["fx"]), l2norm(h @ lp["fy"])
            xy = (cx[..., :, None] * cy[..., None, :]).reshape(B, T, F * F)
            out = math.sqrt(D) * (xy @ lp["C"])
        if "sx" in lp:
            out = out + sparse_ffn(lp, h, p["SC"] if cfg.sparse_share else lp["SC"], *cfg.sparse)
        x = x + out
    return rmsnorm(x, p["norm"]) @ p["embed"].T


def loss_fn(p, cfg, x, y):
    lg = forward(p, cfg, x)
    lse = jax.nn.logsumexp(lg, -1)
    return jnp.mean(lse - jnp.take_along_axis(lg, y[..., None], -1)[..., 0])


def flops(cfg):
    """Forward FLOPs per token, train_memory.forward_flops's count."""
    D, T, L, F = cfg.dim, cfg.seq_len, cfg.layers, cfg.ffn_dk
    dense = 4 * F * D + 2 * F * F * D
    ffn = 0
    for i in range(L):
        sp = cfg.sparse and i in cfg.sparse_layers
        ffn += (0 if sp and cfg.sparse_mode == "replace" else dense) + \
            (4 * cfg.sparse[0] * D + 2 * cfg.sparse[1] ** 2 * D if sp else 0)
    attn = L * (8 * D * D + 2 * T * D)
    return {"total": attn + ffn + 2 * cfg.vocab * D, "ffn": ffn, "attn": attn, "head": 2 * cfg.vocab * D}


def adamw(p, g, m, v, t, lr, wd_mask, b1=0.9, b2=0.999, eps=1e-8):
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
    c1, c2 = 1 - b1 ** t, 1 - b2 ** t
    p = jax.tree.map(lambda p, m, v, wd: p * (1 - lr * wd) - lr * (m / c1) / (jnp.sqrt(v / c2) + eps), p, m, v, wd_mask)
    return p, m, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="pysrc")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ffn-dk", type=int, default=32)
    ap.add_argument("--sparse", default="")
    ap.add_argument("--sparse-layers", default="")
    ap.add_argument("--sparse-mode", default="add", choices=["add", "replace"])
    ap.add_argument("--sparse-share", action="store_true")
    ap.add_argument("--sparse-wd", type=float, default=0.0)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-min", type=float, default=0.1, help="fraction of lr at the end of each decay branch")
    ap.add_argument("--budgets", default="1e6,3e6,1e7")
    ap.add_argument("--eval-tokens", type=int, default=1 << 17)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="")
    ap.add_argument("--log", required=True)
    cfg = ap.parse_args()
    from tokenizers import Tokenizer
    cfg.vocab = Tokenizer.from_file(str(DATA / cfg.corpus / "tokenizer.json")).get_vocab_size()
    cfg.sparse = tuple(map(int, cfg.sparse.split(","))) if cfg.sparse else None
    cfg.sparse_layers = [int(i) for i in cfg.sparse_layers.split(",")] if cfg.sparse_layers else list(range(cfg.layers))

    train = np.memmap(DATA / cfg.corpus / "train.bin", dtype=np.uint16, mode="r")
    valid = np.memmap(DATA / cfg.corpus / "valid.bin", dtype=np.uint16, mode="r")
    B, T = cfg.batch_size, cfg.seq_len
    per = B * T
    budgets = sorted(int(float(b)) for b in cfg.budgets.split(","))
    steps_of = lambda tok: max(1, round(tok / per))
    S = steps_of(budgets[-1])
    warm = max(1, round(0.02 * S))
    rng = np.random.default_rng(cfg.seed)
    starts_all = rng.integers(0, len(train) - T - 1, size=(S, B))       # the stream: the same for every arm
    batch = lambda s: (lambda w: (w[:, :-1], w[:, 1:]))(train[starts_all[s - 1][:, None] + np.arange(T + 1)].astype(np.int32))
    ev = valid[: (cfg.eval_tokens // per) * per + 1].astype(np.int32)
    ev_x = ev[:-1].reshape(-1, B, T)
    ev_y = ev[1:].reshape(-1, B, T)

    p = init(cfg, jax.random.PRNGKey(cfg.seed))
    n_params = sum(int(a.size) for a in jax.tree.leaves(p))
    is_cube = lambda path: path[-1].key == "SC" if hasattr(path[-1], "key") else False
    wd_mask = jax.tree_util.tree_map_with_path(lambda path, a: cfg.sparse_wd if is_cube(path) else 0.1, p)
    m = jax.tree.map(jnp.zeros_like, p)
    v = jax.tree.map(jnp.zeros_like, p)

    @jax.jit
    def step(p, m, v, t, lr, x, y):
        loss, g = jax.value_and_grad(loss_fn)(p, cfg, x, y)
        gn = jnp.sqrt(sum(jnp.sum(a * a) for a in jax.tree.leaves(g)))
        g = jax.tree.map(lambda a: a * jnp.minimum(1.0, 1.0 / (gn + 1e-6)), g)
        p, m, v = adamw(p, g, m, v, t, lr, wd_mask)
        return p, m, v, loss

    eval_loss = jax.jit(lambda p, x, y: loss_fn(p, cfg, x, y))
    evaluate = lambda p: float(np.mean([eval_loss(p, ev_x[i], ev_y[i]) for i in range(len(ev_x))]))
    lr_stable = lambda s: cfg.lr * min(1.0, s / warm)

    fl = flops(cfg)
    print(f"{cfg.name}: {n_params / 1e6:.2f}M params, {fl['total'] / 1e6:.3f}M fwd FLOPs/token (FFN {fl['ffn'] / 1e6:.3f}M), "
          f"{S} steps x {per}", flush=True)
    res, curve, t0 = {}, [], time.perf_counter()
    branch_at = {steps_of(b) - round(0.2 * steps_of(b)): b for b in budgets}
    s, recent = 0, []
    while s < S:
        if s in branch_at:                     # decay branch to budget b, then continue the stable run from here
            b = branch_at[s]
            Sb, s0 = steps_of(b), s
            q, mq, vq = p, m, v
            for sb in range(s0 + 1, Sb + 1):
                frac = (sb - s0) / (Sb - s0)
                lr = lr_stable(sb) * (1 - frac * (1 - cfg.lr_min))
                q, mq, vq, _ = step(q, mq, vq, sb, lr, *batch(sb))
            res[b] = evaluate(q)
            print(f"budget {b / 1e6:g}M: val {res[b]:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
            del q, mq, vq
            if s0 == S - round(0.2 * S):
                break
        s += 1
        p, m, v, loss = step(p, m, v, s, lr_stable(s), *batch(s))
        recent.append(float(loss) if s % 50 == 0 else None)
        if s % 200 == 0:
            curve.append([s * per, round(float(loss), 4)])
            print(f"step {s} | train {float(loss):.3f} | {time.perf_counter() - t0:.0f}s", flush=True)
    if budgets[-1] not in res:
        res[budgets[-1]] = evaluate(p)
    out = {"name": cfg.name, "args": {k: v for k, v in vars(cfg).items()}, "params": n_params, "flops": fl,
           "val": {str(b): round(res[b], 5) for b in budgets}, "time": round(time.perf_counter() - t0, 1),
           "train_curve": curve}
    print("RESULT", json.dumps(out["val"]), flush=True)
    os.makedirs(os.path.dirname(cfg.log) or ".", exist_ok=True)
    with open(cfg.log, "a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
