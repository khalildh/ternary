"""A small TinyStories language model with each layer's mixer chosen from linear/mixers.py (softmax attention or a
fully linear one), JAX on CPU: val loss against tokens seen.

Data: a corpus directory with train.bin / valid.bin (uint16 ids, ternary/corpus.py's layout), default
data/ts_small (the first 60 MB of TinyStoriesV2 with a 4096-token BPE: python -m linear.prep_data).
usage: python -m linear.lm --mixers gdn,gdn,gdn,gdn [--tern] [--steps 2000]
"""

import argparse
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from linear.mixers import forward, init, int_mixer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mixers", default="gdn,gdn,gdn,gdn")
    ap.add_argument("--data", default="data/ts_small")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dk", type=int, default=32)
    ap.add_argument("--dt", type=int, default=8)
    ap.add_argument("--tern", action="store_true")
    ap.add_argument("--anneal", type=float, default=0.3)
    ap.add_argument("--vbits", type=int, default=0)
    ap.add_argument("--gate-init", default="mamba", choices=["mamba", "slow"], help="decay gate init (linear/mixers.py)")
    ap.add_argument("--qk-silu", action="store_true", help="SiLU after the convolution on q, k too (Gated DeltaNet)")
    ap.add_argument("--beta2", action="store_true")
    ap.add_argument("--off", default="")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--int-eval", action="store_true", help="at the end, val loss with the integer state update")
    ap.add_argument("--scheme", default="sum", choices=["alt", "rand", "sum", "layer"],
                    help="dual layers: which modes each step trains: alt / rand = all-softmax or all-linear, "
                    "alternating / at random; sum = both, losses averaged; layer = a random softmax / linear choice "
                    "per layer and its complement, averaged")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.mixer_list = a.mixers.split(",")
    a.off = tuple(x for x in a.off.split(",") if x)
    train = np.memmap(Path(a.data) / "train.bin", np.uint16, "r")
    valid = np.memmap(Path(a.data) / "valid.bin", np.uint16, "r")
    rng = np.random.default_rng(a.seed)
    vstarts = np.random.default_rng(1).integers(0, len(valid) - a.seq - 1, 64)
    vb = np.stack([valid[s:s + a.seq + 1] for s in vstarts]).astype(np.int32)

    params = init(a, a.vocab, a.seq, jax.random.PRNGKey(a.seed))
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    warm = min(100, a.steps // 10)
    sched = optax.join_schedules([optax.linear_schedule(0.0, a.lr, warm),
                                  optax.cosine_decay_schedule(a.lr, a.steps - warm, alpha=0.1)], [warm])
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b2=0.95, weight_decay=0.1))
    ost = opt.init(params)

    def loss_fn(params, xy, mix, **kw):
        logits = forward(params, xy[:, :-1], a, mix, **kw)
        return optax.softmax_cross_entropy_with_integer_labels(logits, xy[:, 1:]).mean()

    def mean_loss(params, xy, mix, modes_list):
        return sum(loss_fn(params, xy, mix, modes=m) for m in modes_list) / len(modes_list)

    @partial(jax.jit, static_argnames="modes_list")
    def step(params, ost, xy, mix, modes_list):
        l, g = jax.value_and_grad(mean_loss)(params, xy, mix, modes_list)
        u, ost = opt.update(g, ost, params)
        return optax.apply_updates(params, u), ost, l

    L = len(a.mixer_list)
    dual = "dual" in a.mixer_list

    def step_modes(s):
        if not dual:
            return (None,)
        alls, alll = "s" * L, "l" * L
        if a.scheme == "alt":
            return (alls if s % 2 else alll,)
        if a.scheme == "rand":
            return (alls if rng.random() < 0.5 else alll,)
        if a.scheme == "sum":
            return (alls, alll)
        m = "".join("s" if rng.random() < 0.5 else "l" for _ in range(L))
        return (m, m.translate(str.maketrans("sl", "ls")))

    val = jax.jit(lambda params, xy, modes: loss_fn(params, xy, 1.0, modes=modes), static_argnames="modes")
    vloss = lambda params, modes=None: float(np.mean([val(params, jnp.asarray(vb[i:i + 16]), modes)
                                                      for i in range(0, len(vb), 16)]))
    eval_modes = (["l" * L, "s" * L, "s" + "l" * (L - 1), "l" * (L - 1) + "s", ("sl" * L)[:L]] if dual else [None])
    tag = (f"mixers={a.mixers} dim={a.dim} heads={a.heads} dk={a.dk} dt={a.dt} off={'+'.join(a.off) or '-'} "
           f"tern={int(a.tern)} vbits={a.vbits} beta2={int(a.beta2)} qksilu={int(a.qk_silu)} gate={a.gate_init} seq={a.seq} seed={a.seed}" + (f" scheme={a.scheme}" if "dual" in a.mixer_list else ""))
    print(f"{tag} | params {n_params / 1e6:.2f}M | {a.steps} x {a.batch} x {a.seq}", flush=True)
    t0, recent = time.time(), []
    for s in range(1, a.steps + 1):
        starts = rng.integers(0, len(train) - a.seq - 1, a.batch)
        xy = jnp.asarray(np.stack([train[i:i + a.seq + 1] for i in starts]).astype(np.int32))
        mix = min(1.0, s / max(1.0, a.anneal * a.steps)) if a.tern else 1.0
        params, ost, l = step(params, ost, xy, mix, step_modes(s))
        recent.append(float(l))
        if s % a.eval_every == 0 or s == a.steps:
            vs = {m: vloss(params, m) for m in eval_modes}
            v = vs[eval_modes[0]]
            per = " ".join(f"val_{m} {x:.4f}" for m, x in vs.items()) if dual else f"val {v:.4f}"
            print(f"step {s:5d} | tokens {s * a.batch * a.seq / 1e6:.2f}M | train {np.mean(recent[-50:]):.4f} | "
                  f"{per} | {time.time() - t0:.0f}s", flush=True)
    extra = ""
    if a.int_eval:
        vi = float(np.mean([loss_fn(params, jnp.asarray(vb[i:i + 16]), 1.0, mixer_fn=int_mixer)
                            for i in range(0, len(vb), 16)]))
        extra = f" val_int={vi:.4f}"
    if dual:
        extra += " " + " ".join(f"val_{m}={x:.4f}" for m, x in vs.items())
    print(f"RESULT {tag} params={n_params} val={v:.4f}{extra} time={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
