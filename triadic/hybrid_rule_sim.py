"""Float (MLX) simulation of parameter rules on the hybrid (triadic/train_memory.py's model): AdamW against the
integer trainer's rule in float, on the same initialization and windows as the tern runs. It isolates the optimizer
from the integer arithmetic (docs/integer_hybrid.md "The rule").

    uv run python -m triadic.hybrid_rule_sim runs/hybrid-tern-init-d192 --tokens 2000000 --rule srm --lr 2e-3 --b1 0.875

Rules: adamw (MLX's AdamW, weight decay 0.1, no bias correction: train_memory.py's), sr (normalized SGD: per-row
running mean square of the gradient, beta 1 - 2^-7, including this step, bias-corrected; decoupled weight decay
lr / 10 on every tensor; the integer rule of docs/integer_params.md in float), srm (sr with momentum b1 on the
normalized gradient: the integer hybrid trainer's rule), and sr_el / srm_el (a per-element mean square). All use
clip_grad_norm(1.0) and, except adamw, the integer trainer's schedule (tern/intref_trainstep.py sched). Prints the
val loss (the first 64k valid tokens) at every 10% of the steps.
"""

import argparse
import math
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from ternary.corpus import TokenStream
from triadic import hybrid_ref as HR
from triadic import train_memory as tm

COS = [round((1 + math.cos(math.pi * j / 64)) / 2 * 65536) for j in range(65)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("init", help="a dir with cfg.npy, params.npy (float) and starts_2m.npy / starts_10m.npy")
    ap.add_argument("--tokens", type=int, default=2000000)
    ap.add_argument("--rule", default="srm", choices=["adamw", "sr", "srm", "sr_el", "srm_el"])
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--b1", type=float, default=0.875)
    a = ap.parse_args()
    cfg = HR.load_cfg(a.init)
    m = HR.with_params(cfg, np.load(a.init + "/params.npy"))
    B, T = cfg["B"], cfg["T"]
    N = B * T
    steps = (a.tokens + N - 1) // N
    warm = max(1, steps // 10)
    starts = np.load(a.init + ("/starts_2m.npy" if a.tokens <= 2000000 else "/starts_10m.npy"))
    tr = np.memmap("data/train.bin", dtype=np.uint16, mode="r")

    def sched(s):
        if s < warm:
            return ((s + 1) * 65536 // warm) / 65536
        f = min((s - warm) * 65536 // max(1, steps - warm), 65536)
        i = f // 1024
        c = COS[64] if i >= 64 else COS[i] - (COS[i] - COS[i + 1]) * (f - i * 1024) // 1024
        return (6554 + 58982 * c // 65536) / 65536

    if a.rule == "adamw":
        sch = optim.join_schedules([optim.linear_schedule(0, a.lr, warm),
                                    optim.cosine_decay(a.lr, steps - warm, a.lr * 0.1)], [warm])
        opt = optim.AdamW(learning_rate=sch, weight_decay=0.1)
    state = {}
    beta = 1 - 2 ** -7

    def step_sr(params, grads, s):
        lr = a.lr * sched(s)
        out = {}
        for k, g in grads.items():
            p = params[k]
            g2 = g.reshape(g.shape[0], -1) if g.ndim == 2 else g.reshape(1, -1)
            msq = (g2 * g2) if a.rule.endswith("_el") else mx.mean(g2 * g2, axis=1, keepdims=True)
            r2, c, mom = state.get(k, (mx.zeros_like(msq), 0.0, None))
            r2 = r2 * beta + (1 - beta) * msq
            c = c * beta + (1 - beta)
            z = g2 / mx.maximum(mx.sqrt(r2 / c), 1e-30)
            if a.rule.startswith("srm"):
                mom = z if mom is None else a.b1 * mom + (1 - a.b1) * z
                z = mom
            state[k] = (r2, c, mom)
            out[k] = p * (1 - lr * 0.1) - lr * z.reshape(p.shape)
        return out

    val = TokenStream("valid")
    t0 = time.time()
    for s in range(steps):
        st = starts[s * B:(s + 1) * B]
        w = np.stack([np.asarray(tr[x:x + T + 1], np.int64) for x in st])
        loss, g = nn.value_and_grad(m, tm.loss_fn)(m, mx.array(w[:, :-1]), mx.array(w[:, 1:]))
        g, _ = optim.clip_grad_norm(g, 1.0)
        if a.rule == "adamw":
            opt.update(m, g)
            mx.eval(m.parameters(), opt.state)
        else:
            m.update(tree_unflatten(list(step_sr(dict(tree_flatten(m.parameters())), dict(tree_flatten(g)), s).items())))
            mx.eval(m.parameters())
        if (s + 1) % max(1, steps // 10) == 0 or s + 1 == steps:
            ls = [tm.loss_fn(m, x, y).item() for x, y in val.sequential(B, T, 65536)]
            print(f"{a.rule} lr {a.lr} b1 {a.b1} step {s + 1} tokens {(s + 1) * N} val {np.mean(ls):.4f} "
                  f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
