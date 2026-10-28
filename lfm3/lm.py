"""LFM3's architecture changes on a small book LM, JAX on CPU: which of them carry long context past the trained
length. Trains at --seq tokens, then evaluates at up to --eval-T (16x and more): loss by position bucket, and a
copy probe (a 64-token passage repeated d tokens later: the loss on the repeat shows whether the model reaches back d).

Layers (--layers, comma separated):
  glob   global causal attention, RoPE per --grope: full (every frequency), partial (the highest-frequency half
         rotated, the rest unrotated: LFM3's zero-tail layout), none (NoPE); base --gtheta
  swa    sliding-window attention, the last --window keys (+ --sinks first positions), full RoPE base --stheta
  conv   LFM2/3's gated short convolution: B, C, x = h W_in; y = C * conv_K(B * x); y W_out (depthwise, width --conv-k)
Options: --gate (a sigmoid gate per head on the attention output, from h), --qknorm (RMSNorm on q and k per head),
--sandwich (RMSNorm on each block's output too). Blocks are pre-norm, SwiGLU MLP, tied embedding.

Evaluation at long T runs every layer's attention in query chunks; `--yarn` adds the same evaluation with YaRN
tables on the global layers (by-parts interpolation over --seq, as docs/long_context.md, with its temperature).
usage: python -m lfm3.lm --layers glob,glob,glob,glob --steps 3000 --out runs/lfm3/base.json
"""

import argparse
import json
import math
import pickle
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax


def rmsnorm(x, g):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6) * g


def inv_freq(dh, theta, mode, scale=1.0, t0=512):
    """Per-pair angular frequencies (dh / 2). mode full / partial / none; scale > 1: YaRN for scale * t0 over t0."""
    f = theta ** (-np.arange(0, dh, 2) / dh)
    if scale > 1:   # YaRN by parts: wavelengths longer than t0 interpolated, short ones kept (docs/long_context.md)
        r = t0 / (2 * np.pi / f)
        g = np.clip((r - 1) / 31, 0, 1)
        f = (1 - g) * f / scale + g * f
    if mode == "partial":
        f[dh // 4:] = 0.0
    elif mode == "none":
        f[:] = 0.0
    return f.astype(np.float32)


def rope(x, pos, f):
    """x (B, T, H, dh), rotate-half layout; zero frequencies leave their pairs unrotated."""
    ang = pos[:, None] * f[None, :]                       # T, dh/2
    c, s = jnp.cos(ang)[None, :, None, :], jnp.sin(ang)[None, :, None, :]
    x1, x2 = jnp.split(x, 2, -1)
    return jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def attention(q, k, v, kind, a, chunk):
    """Causal softmax attention; swa: query i sees keys j with i - j < window, plus j < sinks. In query chunks."""
    B, T, H, dh = q.shape
    kpos = jnp.arange(T)

    def block(qs, i0):
        n = qs.shape[1]
        s = jnp.einsum("bthd,bshd->bhts", qs, k) / math.sqrt(dh)
        qpos = i0 + jnp.arange(n)
        m = kpos[None, :] <= qpos[:, None]
        if kind == "swa":
            m = m & ((qpos[:, None] - kpos[None, :] < a.window) | (kpos[None, :] < a.sinks))
        s = jnp.where(m, s, -1e30)
        return jnp.einsum("bhts,bshd->bthd", jax.nn.softmax(s, -1), v)

    if T <= chunk:
        return block(q, 0)
    nc = T // chunk
    qc = q.reshape(B, nc, chunk, H, dh).transpose(1, 0, 2, 3, 4)
    out = jax.lax.map(lambda t: block(t[0], t[1]), (qc, jnp.arange(nc) * chunk))
    return out.transpose(1, 0, 2, 3, 4).reshape(B, T, H, dh)


def attn_layer(p, h, kind, a, freqs, chunk, temp):
    B, T, D = h.shape
    H = a.heads
    dh = D // H
    hd = lambda z: z.reshape(B, T, H, dh)
    q, k, v = hd(h @ p["wq"]), hd(h @ p["wk"]), hd(h @ p["wv"])
    if a.qknorm:
        q, k = rmsnorm(q, p["qn"]), rmsnorm(k, p["kn"])
    pos = jnp.arange(T, dtype=jnp.float32)
    q, k = rope(q, pos, freqs), rope(k, pos, freqs)
    o = attention(q * temp, k, v, kind, a, chunk)
    if a.gate:
        o = o * jax.nn.sigmoid(h @ p["wg"])[..., None]
    return o.reshape(B, T, D) @ p["wo"]


def conv_layer(p, h, a):
    T = h.shape[1]
    b, c, x = jnp.split(h @ p["win"], 3, -1)
    y = b * x
    K = a.conv_k
    yp = jnp.pad(y, ((0, 0), (K - 1, 0), (0, 0)))
    y = sum(p["cw"][j] * yp[:, K - 1 - j:K - 1 - j + T] for j in range(K))
    return (c * y) @ p["wout"]


def init(a, vocab, key):
    D, H, L = a.dim, a.heads, len(a.kinds)
    ks = iter(jax.random.split(key, 16 * L + 4))
    nrm = lambda shape, std=0.02: jax.random.normal(next(ks), shape) * std
    out_std = 0.02 / math.sqrt(2 * L)
    F = int(D * 8 / 3) // 32 * 32
    layers = []
    for kind in a.kinds:
        if kind == "conv":
            p = {"win": nrm((D, 3 * D)), "wout": nrm((D, D), out_std),
                 "cw": jax.random.uniform(next(ks), (a.conv_k, D), minval=-1, maxval=1) / math.sqrt(a.conv_k)}
        else:
            p = {"wq": nrm((D, D)), "wk": nrm((D, D)), "wv": nrm((D, D)), "wo": nrm((D, D), out_std)}
            if a.qknorm:
                p.update(qn=jnp.ones(D // H), kn=jnp.ones(D // H))
            if a.gate:
                p["wg"] = nrm((D, H))
        p.update(n1=jnp.ones(D), n2=jnp.ones(D), w1=nrm((D, F)), w3=nrm((D, F)), w2=nrm((F, D), out_std))
        if a.sandwich:
            p.update(pn1=jnp.ones(D), pn2=jnp.ones(D))
        layers.append(p)
    return {"emb": nrm((vocab, D)), "norm": jnp.ones(D), "layers": layers}


def layer_freqs(a, yarn_scale=1.0):
    dh = a.dim // a.heads
    out = []
    for kind in a.kinds:
        if kind == "glob":
            out.append(inv_freq(dh, a.gtheta, a.grope, yarn_scale, a.seq))
        elif kind == "swa":
            out.append(inv_freq(dh, a.stheta, "full"))
        else:
            out.append(None)
    return out


def forward(params, tok, a, freqs, chunk=1 << 30, temp=1.0):
    x = params["emb"][tok]
    for p, kind, f in zip(params["layers"], a.kinds, freqs):
        h = rmsnorm(x, p["n1"])
        if kind == "conv":
            y = conv_layer(p, h, a)
        else:
            y = attn_layer(p, h, kind, a, f, chunk, temp if kind == "glob" else 1.0)
        if a.sandwich:
            y = rmsnorm(y, p["pn1"])
        x = x + y
        y = (jax.nn.silu(rmsnorm(x, p["n2"]) @ p["w1"]) * (rmsnorm(x, p["n2"]) @ p["w3"])) @ p["w2"]
        if a.sandwich:
            y = rmsnorm(y, p["pn2"])
        x = x + y
    return rmsnorm(x, params["norm"]) @ params["emb"].T


def token_nll(params, tok, a, freqs, chunk, temp):
    """Per-position NLL (B, T - 1) of tok[:, 1:]."""
    logits = forward(params, tok[:, :-1], a, freqs, chunk, temp)
    return -jnp.take_along_axis(jax.nn.log_softmax(logits, -1), tok[:, 1:, None], -1)[..., 0]


def buckets(T, t0):
    edges, e = [0], t0 // 2
    while e < T:
        edges.append(e)
        e *= 2
    return edges + [T]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", default="glob,glob,glob,glob,glob,glob")
    ap.add_argument("--data", default="data/lfm3_books")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--sinks", type=int, default=0)
    ap.add_argument("--conv-k", type=int, default=7)
    ap.add_argument("--grope", default="full", choices=["full", "partial", "none"])
    ap.add_argument("--gtheta", type=float, default=10000.0)
    ap.add_argument("--stheta", type=float, default=10000.0)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--qknorm", action="store_true")
    ap.add_argument("--sandwich", action="store_true")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-T", type=int, default=8192)
    ap.add_argument("--eval-windows", type=int, default=6)
    ap.add_argument("--copy-n", type=int, default=6, help="copy-probe samples per distance")
    ap.add_argument("--copy-frac", type=float, default=0.0,
                    help="training windows with a repeated passage (32 tokens of other text, twice in the window): "
                    "teaches copying within --seq, so the copy probe tests whether it reaches further")
    ap.add_argument("--copy-random", action="store_true",
                    help="the repeated passages are random tokens (only copying predicts the repeat)")
    ap.add_argument("--yarn", action="store_true", help="also evaluate with YaRN tables on the global layers")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="", help="the trained parameters: loaded if the file exists (training skipped), "
                    "else written after training")
    a = ap.parse_args()
    a.kinds = a.layers.split(",")
    assert all(k in ("glob", "swa", "conv") for k in a.kinds), a.kinds

    data = Path(a.data)
    train = np.fromfile(data / "train.bin", np.uint16).astype(np.int32)
    valid = np.fromfile(data / "valid.bin", np.uint16).astype(np.int32)
    rng = np.random.default_rng(a.seed)
    params = init(a, a.vocab, jax.random.PRNGKey(a.seed))
    nparam = sum(x.size for x in jax.tree_util.tree_leaves(params))
    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, min(100, a.steps // 2), a.steps, a.lr / 10)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.1))
    st = opt.init(params)
    freqs = layer_freqs(a)

    @jax.jit
    def step(params, st, tok):
        loss, g = jax.value_and_grad(lambda p: token_nll(p, tok, a, freqs, 1 << 30, 1.0).mean())(params)
        up, st = opt.update(g, st, params)
        return optax.apply_updates(params, up), st, loss

    vrng = np.random.default_rng(1234)
    vstarts = vrng.integers(0, len(valid) - a.seq - 1, 64)
    vwin = jnp.asarray(np.stack([valid[s:s + a.seq + 1] for s in vstarts]))
    short_eval = jax.jit(lambda p: token_nll(p, vwin, a, freqs, 1 << 30, 1.0).mean())

    print(f"layers {a.layers} params {nparam / 1e6:.2f}M", flush=True)
    t0 = time.time()
    log = []
    start = 1
    part = a.ckpt + ".partial" if a.ckpt else ""
    if a.ckpt and Path(a.ckpt).exists():
        with open(a.ckpt, "rb") as f:
            params, log = pickle.load(f)
        params = jax.tree_util.tree_map(jnp.asarray, params)
        start = a.steps + 1
        print(f"loaded {a.ckpt}: step {log[-1][0]} val {log[-1][2]:.4f}", flush=True)
    elif part and Path(part).exists():   # (resume: parameters, optimizer state, data rng, log)
        with open(part, "rb") as f:
            params, st, rs, log, done = pickle.load(f)
        params, st = (jax.tree_util.tree_map(jnp.asarray, x) for x in (params, st))
        rng.bit_generator.state = rs
        start = done + 1
        print(f"resumed {part} at step {done}", flush=True)

    def save(path, obj):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path + ".tmp", "wb") as f:
            pickle.dump(obj, f)
        Path(path + ".tmp").rename(path)

    for i in range(start, a.steps + 1):
        s = rng.integers(0, len(train) - a.seq - 1, a.batch)
        tok = np.stack([train[j:j + a.seq + 1] for j in s])
        for b in np.nonzero(rng.random(a.batch) < a.copy_frac)[0]:
            L = 32
            seg = (rng.integers(1, a.vocab, L) if a.copy_random else
                   train[(j := rng.integers(0, len(train) - L)):j + L])
            p1 = rng.integers(0, a.seq + 1 - 2 * L)
            p2 = rng.integers(p1 + L, a.seq + 2 - L)
            tok[b, p1:p1 + L] = seg
            tok[b, p2:p2 + L] = seg
        tok = jnp.asarray(tok)
        params, st, loss = step(params, st, tok)
        if i % 250 == 0 or i == a.steps:
            v = float(short_eval(params))
            log.append((i, float(loss), v))
            print(f"step {i} loss {float(loss):.4f} val {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if part and i < a.steps:
                tm = lambda x: jax.tree_util.tree_map(np.asarray, x)      # noqa: E731
                save(part, (tm(params), tm(st), rng.bit_generator.state, log, i))
    if a.ckpt and not Path(a.ckpt).exists():
        save(a.ckpt, (jax.tree_util.tree_map(np.asarray, params), log))
        Path(part).unlink(missing_ok=True)

    # long evaluation: the same windows for every arm (fixed rng), chunked attention, one window at a time
    T = a.eval_T
    lrng = np.random.default_rng(99)
    lstarts = lrng.integers(0, len(valid) - T - 1, a.eval_windows)
    edges = buckets(T, a.seq)
    copy_d = [d for d in (64, a.seq // 2, 2 * a.seq, 4 * a.seq, 8 * a.seq, 15 * a.seq, 31 * a.seq) if d + 128 + 64 <= T]
    crng = np.random.default_rng(7)
    copy_samples = []
    for d in copy_d:
        for _ in range(a.copy_n):
            s0 = int(crng.integers(0, len(valid) - 64 - d - 1))
            seg = valid[s0:s0 + 64]
            f0 = int(crng.integers(0, len(valid) - T - 1))
            seq = valid[f0:f0 + T + 1].copy()
            pre = T - 64 - d - 64          # the copy ends at T: both copies at positions past the trained length
            seq[pre:pre + 64] = seg
            seq[pre + 64 + d:pre + 128 + d] = seg
            copy_samples.append((d, pre, seq))

    results = {"args": {k: v for k, v in vars(a).items() if k != "kinds"}, "params": nparam, "log": log,
               "val_short": log[-1][2]}
    modes = [("plain", 1.0)] + ([("yarn", T / a.seq)] if a.yarn and "glob" in a.kinds and a.grope != "none" else [])
    for name, sc in modes:
        fr = layer_freqs(a, sc)
        temp = (0.1 * math.log(sc) + 1) ** 2 if sc > 1 else 1.0
        nll = jax.jit(lambda p, t: token_nll(p, t, a, fr, 512, temp))
        per = np.stack([np.asarray(nll(params, jnp.asarray(valid[s:s + T + 1])[None]))[0] for s in lstarts])
        bk = {f"{edges[j]}-{edges[j + 1]}": float(per[:, edges[j]:edges[j + 1]].mean()) for j in range(len(edges) - 1)}
        cp = {}
        for d in copy_d:
            first, second = [], []
            for dd, pre, seq in copy_samples:
                if dd != d:
                    continue
                l = np.asarray(nll(params, jnp.asarray(seq)[None]))[0]
                # predicting tokens 2..64 of each copy (positions pre + 1 .. pre + 63 of the targets)
                first.append(l[pre:pre + 63].mean())
                second.append(l[pre + 64 + d:pre + 64 + d + 63].mean())
            cp[str(d)] = {"first": float(np.mean(first)), "repeat": float(np.mean(second))}
        results[name] = {"buckets": bk, "all": float(per.mean()), "copy": cp}
        print(f"[{name}] T={T} all {per.mean():.4f} " + " ".join(f"{k}:{v:.3f}" for k, v in bk.items()), flush=True)
        print(f"[{name}] copy (first -> repeat): " +
              " ".join(f"d{d}:{v['first']:.2f}->{v['repeat']:.2f}" for d, v in cp.items()), flush=True)
    print("RESULT " + json.dumps({k: results[k] for k in ("val_short", *[m for m, _ in modes])}), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
