"""Multi-query associative recall (triadic/mqar.py's task and batches) with the fully linear mixers of
linear/mixers.py against softmax attention, JAX on CPU.

usage: python -m linear.mqar --mixers gdn,gdn --pairs 64 [--tern] [--vbits 2] [--curriculum] [--fused]
State per head (numbers, at the longest sequence): attention keeps a key and a value per token (2 dh T), a
linear mixer a dk x dv matrix whatever T is.
"""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from linear.mixers import forward, init, int_mixer
from triadic.mqar import batch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mixers", default="gdn,gdn", help="per layer: attn, fwp, delta, gdn, tgdn")
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--queries", type=int, default=16)
    ap.add_argument("--keys", type=int, default=128)
    ap.add_argument("--values", type=int, default=128)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--dk", type=int, default=32, help="key width per head (fwp, delta, gdn)")
    ap.add_argument("--dt", type=int, default=8, help="tgdn: each of the two codes' width (keys of dt² entries)")
    ap.add_argument("--tern", action="store_true", help="threshold-ternary q, k codes (straight-through)")
    ap.add_argument("--anneal", type=float, default=0.3, help="with --tern: blend the codes in over this fraction")
    ap.add_argument("--vbits", type=int, default=0, help="2: ternary values")
    ap.add_argument("--gate-init", default="mamba", choices=["mamba", "slow"], help="decay gate init (linear/mixers.py)")
    ap.add_argument("--qk-silu", action="store_true", help="SiLU after the convolution on q, k too (Gated DeltaNet)")
    ap.add_argument("--beta2", action="store_true", help="β in (0, 2)")
    ap.add_argument("--off", default="", help="ablations: parts left out of every linear mixer, of delta,gate,conv,ogate")
    ap.add_argument("--fused", action="store_true")
    ap.add_argument("--curriculum", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--int-eval", action="store_true", help="at the end, recall with the integer state update "
                    "(linear/intref.py; needs --tern)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.mixer_list = a.mixers.split(",")
    a.off = tuple(x for x in a.off.split(",") if x)
    T = (1 if a.fused else 2) * a.pairs + min(a.queries, a.pairs)
    vocab = 3 + a.keys + a.values
    rng = np.random.default_rng(a.seed)
    params = init(a, vocab, T, jax.random.PRNGKey(a.seed))
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    warm = min(200, a.steps // 10)
    sched = optax.join_schedules([optax.linear_schedule(0.0, a.lr, warm),
                                  optax.cosine_decay_schedule(a.lr, a.steps - warm)], [warm])
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.1))
    ost = opt.init(params)

    def loss_fn(params, tok, tgt, mix):
        m = tgt >= 0
        ce = optax.softmax_cross_entropy_with_integer_labels(forward(params, tok, a, mix), jnp.maximum(tgt, 0))
        return (ce * m).sum() / m.sum()

    @jax.jit
    def step(params, ost, tok, tgt, mix):
        l, g = jax.value_and_grad(loss_fn)(params, tok, tgt, mix)
        u, ost = opt.update(g, ost, params)
        return optax.apply_updates(params, u), ost, l

    @jax.jit
    def acc(params, tok, tgt):
        m = tgt >= 0
        return ((forward(params, tok, a, 1.0).argmax(-1) == tgt) * m).sum() / m.sum()

    sizes = ([n for n in (8, 16, 32, 64, 128, 256, 512) if n < a.pairs] + [a.pairs]) if a.curriculum else [a.pairs]
    erng = np.random.default_rng(10_000 + a.seed)
    evals = {n: [batch(erng, a, 128, n) for _ in range(4)] for n in sizes}
    dh = a.dim // a.heads
    states = {m: (2 * dh * T if m == "attn" else (a.dt ** 2 if m == "tgdn" else a.dk) * dh) for m in a.mixer_list}
    tag = (f"mixers={a.mixers} pairs={a.pairs} fused={int(a.fused)} T={T} dim={a.dim} dk={a.dk} dt={a.dt} "
           f"off={'+'.join(a.off) or '-'} tern={int(a.tern)} vbits={a.vbits} beta2={int(a.beta2)} qksilu={int(a.qk_silu)} gate={a.gate_init} seed={a.seed}")
    print(f"{tag} | params {n_params / 1e3:.0f}k | state per head {states} | {a.steps} x {a.batch}", flush=True)
    t0, recent, best = time.time(), [], 0.0
    for s in range(1, a.steps + 1):
        mix = min(1.0, s / max(1.0, a.anneal * a.steps)) if a.tern else 1.0
        params, ost, l = step(params, ost, *batch(rng, a, a.batch, sizes[rng.integers(len(sizes))]), mix)
        recent.append(float(l))
        if s % a.eval_every == 0 or s == a.steps:
            per = {n: float(np.mean([acc(params, *e) for e in evals[n]])) for n in sizes}
            best = max(best, per[a.pairs])
            print(f"step {s:5d} | loss {np.mean(recent[-100:]):.4f} | recall "
                  + " ".join(f"{n}:{v:.3f}" for n, v in per.items()) + f" | {time.time() - t0:.0f}s", flush=True)
    extra = ""
    if a.int_eval:
        def acc_int(tok, tgt):
            m = np.asarray(tgt) >= 0
            pred = np.asarray(forward(params, tok, a, 1.0, mixer_fn=int_mixer)).argmax(-1)
            return ((pred == np.asarray(tgt)) * m).sum() / m.sum()
        extra = " " + " ".join(f"int_r{n}={np.mean([acc_int(*e) for e in evals[n]]):.3f}" for n in sizes)
    print(f"RESULT {tag} params={n_params} recall={per[a.pairs]:.3f} best={best:.3f} "
          + " ".join(f"r{n}={v:.3f}" for n, v in per.items()) + extra + f" time={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
