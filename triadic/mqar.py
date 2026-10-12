"""Multi-query associative recall (MQAR, Arora et al. 2023, "Zoology") with attention, triadic and hybrid mixers.

A sequence lists N key-value pairs "k1 v1 k2 v2 ... kN vN", then M of the keys again; at each queried key the
model must output that key's value. Keys are distinct within a sequence, keys and values are drawn from their
own vocabularies, and pairs are new in every sequence: everything is in context, nothing can be memorized.
Loss and accuracy on the queried keys only. Growing N tests how much a fixed-size triadic cube per head
(dk x dk x dh numbers) can hold against attention, which keeps every token.

The triadic mixer (reason.py's delta-rule cube, addresses (t, t-1) for `tri` or (content, position) for
`tripos`) is computed in parallel: the cube starts empty, so its writes u solve the triangular system
(I + diag(β) A) u = β v with A[t, s] = (kx_s·kx_t)(ky_s·ky_t) for s < t, and the read at t is
Σ_{s<=t} (kx_s·qx_t)(ky_s·qy_t) u_s, the same numbers as reason.py's step-by-step loop.

`--fused`: each pair is one position (key and value embeddings added) and each query one position (key +
a QUERY marker): recall becomes a lookup by content that one layer can learn, which isolates how many
associations a mixer can hold. (Unfused MQAR needs an induction step: in a smoke test a 2-layer attention
model stayed at chance-among-values for 12k steps, a 3-layer one reached 0.96 recall after ~5k.)
`--chunk C` (tripos): a fresh cube every C tokens, so memory grows with the context (one dk x dk x dh cube per
chunk, C times fewer states than attention's per-token keys and values). Writes stay within their chunk; a read
queries every started chunk's cube and mixes the reads by a softmax (learned sharpness per head) over each
cube's read energy |read|² (`--chunk-score read`, the default: computable from the cubes alone), so the query
picks the cubes that hold its key. `--chunk-score keys` scores by the key-match energy Σ_s sim(t, s)² instead,
which needs every stored token's keys (as much memory as attention): README section 32's first runs used it.
usage: python triadic/mqar.py --mixers attn,tripos --pairs 32 [--queries 16] [--steps 4000] [--fused]
"""

import argparse
import math
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reason import attn, code, mlp, rmsnorm  # noqa: E402


def tri_mixer_parallel(p, h, a, kind):
    B, T, D = h.shape
    H, dk, dh = a.heads, a.dk, D // a.heads
    hd = lambda z, e: z.reshape(B, T, H, e)
    if kind == "tripos":
        kx = code(hd(h @ p["wx"], dk), a.tern, 1.0)
        ky = code(jnp.broadcast_to(p["pk"][:T].reshape(1, T, H, dk), (B, T, H, dk)), a.tern, 1.0)
        qx, qy = code(hd(h @ p["wqx"], dk), a.tern, 1.0), code(hd(h @ p["wqy"], dk), a.tern, 1.0)
    else:
        prev = jnp.concatenate([jnp.zeros((B, 1, D)), h[:, :-1]], 1)
        kx, ky = code(hd(h @ p["wx"], dk), a.tern, 1.0), code(hd(prev @ p["wy"], dk), a.tern, 1.0)
        qx, qy = code(hd(h @ p["wqx"], dk), a.tern, 1.0), code(hd(prev @ p["wqy"], dk), a.tern, 1.0)
    v = hd(h @ p["wv"], dh).transpose(0, 2, 1, 3)                                  # B,H,T,dh
    beta = jax.nn.sigmoid(h @ p["wb"] + p["bb"]).transpose(0, 2, 1)[..., None]    # B,H,T,1
    sim = lambda x1, x2, y1, y2: jnp.einsum("bthk,bshk->bhts", x1, x2) * jnp.einsum("bthk,bshk->bhts", y1, y2)
    A = jnp.tril(sim(kx, kx, ky, ky), -1)                                          # [t, s], s < t
    C = a.chunk if kind == "tripos" else 0
    if C:                                                                          # one cube per chunk: no
        cid = jnp.arange(T) // C                                                   # writes across chunks
        A = A * (cid[:, None] == cid[None, :])
    M = jnp.eye(T) + beta * A
    u = jax.scipy.linalg.solve_triangular(M, beta * v, lower=True)                 # B,H,T,dh
    Q = jnp.tril(sim(qx, kx, qy, ky))                                              # read weights [t, s]
    if C:   # read every chunk's cube, weight the reads by a softmax over chunks of their key-match energy
        oh = jax.nn.one_hot(cid, (T + C - 1) // C)                                 # S, chunks
        R = jnp.einsum("bhts,sc,bhsv->bhtcv", Q, oh, u)                            # B,H,T,chunks,dh
        if getattr(a, "qbits", 0):   # evaluation: earlier chunks are read from their stored, quantized cubes
            Sc = jnp.einsum("bshi,bshj,bhsv,sc->bhcijv", kx, ky, u, oh)            # every chunk's full cube
            Sq = quantize(Sc, a.qbits)
            Sq = Sc + jax.lax.stop_gradient(Sq - Sc)                               # straight-through in training
            Rq = jnp.einsum("bhcijv,bthi,bthj->bhtcv", Sq, qx, qy)
            done = jnp.arange(oh.shape[1])[None, :] < cid[:, None]                 # [t, chunk]: complete at t
            R = jnp.where(done[None, None, :, :, None], Rq, R)                     # own chunk: exact, causal
        if a.chunk_score == "keys":   # needs every stored token's keys: not memory-honest, kept for comparison
            E = jnp.einsum("bhts,sc->bhtc", Q * Q, oh)
        else:                         # from the cubes alone: how strongly each cube's read responds
            E = jnp.sum(R * R, -1)
        live = jnp.arange(oh.shape[1])[None, :] <= cid[:, None]                    # [t, chunk]: started by t
        w = jax.nn.softmax(jnp.where(live, p["ct"][:, None, None] * E, -1e9), -1)
        out = jnp.einsum("bhtc,bhtcv->bhtv", w, R)
    else:
        out = jnp.einsum("bhts,bhsv->bhtv", Q, u)                                  # reads after each write
    o = rmsnorm(out.transpose(0, 2, 1, 3), p["on"])
    return o.reshape(B, T, D) @ p["wo"]


def quantize(S, bits):
    """Each cube (last three axes) stored in `bits` bits per cell: 2 = ternary cells times the cube's mean |cell|
    (absmean, as BitNet), more bits = symmetric uniform levels times max |cell|."""
    ax = (-3, -2, -1)
    if bits == 2:
        sc = jnp.mean(jnp.abs(S), ax, keepdims=True) + 1e-12
        return jnp.clip(jnp.round(S / sc), -1, 1) * sc
    L = 2 ** (bits - 1) - 1
    sc = jnp.max(jnp.abs(S), ax, keepdims=True) / L + 1e-12
    return jnp.round(S / sc) * sc


def attn_budget(p, h, a):
    """Attention under a memory budget: keys and values of only the last `window` tokens (--window), and/or
    stored in `kv_bits` bits (--kv-bits; per key and value vector: 2 = ternary times the mean |entry|, more =
    uniform levels times max |entry|), straight-through gradients as for the cubes."""
    B, T, D = h.shape
    H, dh = a.heads, D // a.heads
    hd = lambda z: z.reshape(B, T, H, dh)
    q, k, v = hd(h @ p["wq"]), hd(h @ p["wk"]), hd(h @ p["wv"])
    if a.kv_bits:
        qz = lambda z: z + jax.lax.stop_gradient(quantize_vec(z, a.kv_bits) - z)
        k, v = qz(k), qz(v)
    s = jnp.einsum("bthd,bshd->bhts", q, k) / math.sqrt(dh)
    t, u = jnp.arange(T)[:, None], jnp.arange(T)[None, :]
    keep = (u <= t) & ((t - u < a.window) if a.window else True)
    s = jnp.where(keep, s, -1e9)
    return jnp.einsum("bhts,bshd->bthd", jax.nn.softmax(s, -1), v).reshape(B, T, D) @ p["wo"]


def quantize_vec(z, bits):
    """Each vector (last axis) in `bits` bits per entry, as quantize() does per cube."""
    if bits == 2:
        sc = jnp.mean(jnp.abs(z), -1, keepdims=True) + 1e-12
        return jnp.clip(jnp.round(z / sc), -1, 1) * sc
    L = 2 ** (bits - 1) - 1
    sc = jnp.max(jnp.abs(z), -1, keepdims=True) / L + 1e-12
    return jnp.round(z / sc) * sc


def init(a, vocab, T, key):
    D, H, L, dk = a.dim, a.heads, len(a.mixer_list), a.dk
    ks = iter(jax.random.split(key, 64 * L + 8))
    nrm = lambda shape, std=0.02: jax.random.normal(next(ks), shape) * std
    out_std = 0.02 / math.sqrt(2 * L)
    F = int(D * 8 / 3) // 32 * 32
    layers = []
    for mixer in a.mixer_list:
        p = {"n1": jnp.ones(D), "n2": jnp.ones(D)}
        if mixer in ("tri", "tripos"):
            if mixer == "tripos":
                p["pk"] = nrm((T, H * dk), 1.0)
            p.update(wx=nrm((D, H * dk)), wy=nrm((D, H * dk)), wqx=nrm((D, H * dk)), wqy=nrm((D, H * dk)),
                     wv=nrm((D, D)), wb=nrm((D, H)), bb=jnp.zeros(H), on=jnp.ones(D // H), wo=nrm((D, D), out_std))
            if mixer == "tripos" and a.chunk:
                p["ct"] = jnp.full(H, 5.0)                    # sharpness of the softmax over chunk cubes
        else:
            p.update(wq=nrm((D, D)), wk=nrm((D, D)), wv=nrm((D, D)), wo=nrm((D, D), out_std))
        p.update(w1=nrm((D, F)), w3=nrm((D, F)), w2=nrm((F, D), out_std))
        layers.append(p)
    return {"emb": nrm((vocab, D)), "pos": nrm((T, D)), "norm": jnp.ones(D), "layers": layers}


def forward(params, tok, a):
    W = params["emb"]
    if tok.ndim == 3:   # fused: two token ids per position, embeddings added
        x = W[tok[..., 0]] + W[tok[..., 1]] + params["pos"][:tok.shape[1]]
    else:
        x = W[tok] + params["pos"][:tok.shape[1]]
    for p, mixer in zip(params["layers"], a.mixer_list):
        h = rmsnorm(x, p["n1"])
        if mixer in ("tri", "tripos"):
            x = x + tri_mixer_parallel(p, h, a, mixer)
        else:
            x = x + (attn_budget(p, h, a) if (a.window or a.kv_bits) else attn(p, h, a))
        x = x + mlp(p, rmsnorm(x, p["n2"]))
    return rmsnorm(x, params["norm"]) @ W.T


def batch(rng, a, B, N=None):
    """Tokens: 0 PAD, keys 1..K, values K+1..K+V. Returns tokens (B, T) and targets (B, T), -1 = no loss."""
    K, V, M = a.keys, a.values, a.queries
    N = N or a.pairs
    keys = np.argsort(rng.random((B, K)), 1)[:, :N] + 1
    vals = rng.integers(V, size=(B, N)) + K + 1
    q = np.argsort(rng.random((B, N)), 1)[:, :M]
    if a.fused:   # "k1+v1 ... kN+vN | q1+QUERY ...": a lookup by content, no induction step needed
        qmark = K + V + 1
        pairs = np.stack([keys, vals], 2)
        queries = np.stack([np.take_along_axis(keys, q, 1), np.full((B, q.shape[1]), qmark)], 2)
        tok = np.concatenate([pairs, queries], 1)
        tgt = np.full(tok.shape[:2], -1)
        tgt[:, N:] = np.take_along_axis(vals, q, 1)
        return jnp.asarray(tok, jnp.int32), jnp.asarray(tgt, jnp.int32)
    tok = np.concatenate([np.stack([keys, vals], 2).reshape(B, 2 * N), np.take_along_axis(keys, q, 1)], 1)
    tgt = np.full(tok.shape, -1)
    tgt[:, 2 * N:] = np.take_along_axis(vals, q, 1)
    return jnp.asarray(tok, jnp.int32), jnp.asarray(tgt, jnp.int32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mixers", default="attn,attn", help="per-layer mixers: attn, tri, tripos")
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--queries", type=int, default=16)
    ap.add_argument("--keys", type=int, default=128)
    ap.add_argument("--values", type=int, default=128)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dk", type=int, default=16)
    ap.add_argument("--tern", action="store_true")
    ap.add_argument("--fused", action="store_true", help="key and value embeddings added at one position per pair")
    ap.add_argument("--chunk", type=int, default=0, help="tripos: a new cube every CHUNK tokens, reads softmax-weighted over cubes")
    ap.add_argument("--chunk-score", default="read", choices=["read", "keys"],
                    help="cube weights from each cube's read energy |read|² (cubes only), or from Σ sim² over the stored keys")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=0, help="attention: keys and values of only the last WINDOW tokens")
    ap.add_argument("--kv-bits", type=int, default=0, help="attention: keys and values stored in this many bits "
                    "per entry (2 = ternary), straight-through gradients")
    ap.add_argument("--train-bits", type=int, default=0, help="train with completed chunk cubes stored in this "
                    "many bits per cell (2 = ternary), straight-through gradients")
    ap.add_argument("--eval-bits", default="", help="after training, recall with the chunk cubes stored in these "
                    "bits per cell, e.g. 8,4,3,2 (2 = ternary cells)")
    ap.add_argument("--curriculum", action="store_true", help="each batch draws its number of pairs from 8, 16, ..., "
                    "--pairs; recall is reported per size")
    a = ap.parse_args()
    a.mixer_list = a.mixers.split(",")
    a.qbits = a.train_bits
    T = (1 if a.fused else 2) * a.pairs + min(a.queries, a.pairs)
    vocab = 2 + a.keys + a.values
    rng = np.random.default_rng(a.seed)
    params = init(a, vocab, T, jax.random.PRNGKey(a.seed))
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    warm = min(200, a.steps // 10)
    sched = optax.join_schedules([optax.linear_schedule(0.0, a.lr, warm), optax.cosine_decay_schedule(a.lr, a.steps - warm)], [warm])
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.1))
    ost = opt.init(params)

    def loss_fn(params, tok, tgt):
        logits = forward(params, tok, a)
        m = tgt >= 0
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, jnp.maximum(tgt, 0))
        return (ce * m).sum() / m.sum()

    @jax.jit
    def step(params, ost, tok, tgt):
        l, g = jax.value_and_grad(loss_fn)(params, tok, tgt)
        u, ost = opt.update(g, ost, params)
        return optax.apply_updates(params, u), ost, l

    @jax.jit
    def acc(params, tok, tgt):
        m = tgt >= 0
        return ((forward(params, tok, a).argmax(-1) == tgt) * m).sum() / m.sum()

    sizes = [n for n in (8, 16, 32, 64, 128, 256, 512, 1024) if n < a.pairs] + [a.pairs] if a.curriculum else [a.pairs]
    erng = np.random.default_rng(10_000 + a.seed)
    evals = {n: [batch(erng, a, 256, n) for _ in range(2 if a.curriculum else 4)] for n in sizes}
    cube = a.dk * a.dk * (a.dim // a.heads)
    print(f"mixers={a.mixers} chunk={a.chunk} score={a.chunk_score} train_bits={a.train_bits} window={a.window} kv_bits={a.kv_bits} pairs={a.pairs} queries={a.queries} fused={int(a.fused)} T={T} tern={int(a.tern)} seed={a.seed} | "
          f"params {n_params / 1e3:.0f}k | cube per head {cube} numbers | {a.steps} steps x {a.batch}", flush=True)
    t0, recent, best = time.time(), [], 0.0
    for s in range(1, a.steps + 1):
        n = sizes[rng.integers(len(sizes))]
        params, ost, l = step(params, ost, *batch(rng, a, a.batch, n))
        recent.append(float(l))
        if s % a.eval_every == 0 or s == a.steps:
            per = {n: float(np.mean([acc(params, *e) for e in evals[n]])) for n in sizes}
            ac = per[a.pairs]
            best = max(best, ac)
            sz = " ".join(f"{n}:{v:.3f}" for n, v in per.items()) if a.curriculum else f"{ac:.3f}"
            print(f"step {s:5d} | loss {np.mean(recent[-100:]):.4f} | recall {sz} | {time.time() - t0:.0f}s", flush=True)
    print(f"RESULT mixers={a.mixers} chunk={a.chunk} score={a.chunk_score} train_bits={a.train_bits} window={a.window} kv_bits={a.kv_bits} pairs={a.pairs} fused={int(a.fused)} T={T} tern={int(a.tern)} seed={a.seed} params={n_params} "
          f"recall={ac:.3f} best={best:.3f} " + (" ".join(f"r{n}={v:.3f}" for n, v in per.items()) + " " if a.curriculum else "")
          + f"time={time.time() - t0:.0f}s", flush=True)
    for bits in [int(b) for b in a.eval_bits.split(",") if b]:
        from types import SimpleNamespace
        aq = SimpleNamespace(**{**vars(a), "qbits": bits})   # bits 0 = exact cubes

        @jax.jit
        def acc_q(params, tok, tgt):
            m = tgt >= 0
            return ((forward(params, tok, aq).argmax(-1) == tgt) * m).sum() / m.sum()
        per = {n: float(np.mean([acc_q(params, *e) for e in evals[n]])) for n in sizes}
        print(f"QUANT bits={bits} " + " ".join(f"r{n}={v:.3f}" for n, v in per.items()), flush=True)


if __name__ == "__main__":
    main()
