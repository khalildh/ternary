"""Phase 2: latent-free ternary training with compressed state.

Phase 1 kept each trit as an fp32 parameter and its accumulator in fp32. Here the
persistent training state per ternary weight is

    trit         int8 in MLX (ideal packed: 1.6 bits, 5 trits per byte)
    accumulator  quantized to a few levels with stochastic rounding

and the trits only become floats transiently inside a step (to get dL/dW).
Accumulator formats (levels in [-L, L]; the flip threshold tau sits at level T):

    fp32   unquantized (Phase 1 behaviour)
    int8   L=127, T=63      8 bits
    int4   L=7,   T=3       4 bits
    trit2  L=4,   T=2       two balanced trits, log2(9) = 3.17 bits
    trit1  L=1,   T=0.5     one trit, 1.58 bits: a single step of pressure flips

    uv run python -m phase2.train --acc int8 --tokens 1e6 --name p2-int8
"""

import argparse
import json
import math
import time
from functools import partial

import mlx.core as mx
import mlx.optimizers as mlx_optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from phase0 import optim
from ternary.corpus import CORPUS, CORPUS_HELP, TokenStream, set_corpus, vocab_size
from phase0.model import PRESETS, ModelConfig, Transformer, loss_fn
from phase0.train import RUNS_DIR, FlipTracker, evaluate, peak_memory_gb

FORMATS = {"fp32": None, "int8": (127, 63), "int4": (7, 3), "trit2": (4, 2), "trit1": (1, 0.5)}
BITS = {"fp32": 32, "int8": 8, "int4": 4, "trit2": math.log2(9), "trit1": math.log2(3)}
TRIT_BITS = math.log2(243) / 5  # 1.585: 5 trits per byte


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acc", default="int8", choices=FORMATS)
    p.add_argument("--gamma", type=float, default=3e-3)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=1.5e-3, help="AdamW lr for the float params")
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--preset", default="100m", choices=PRESETS)
    p.add_argument("--tokens", type=float, default=1e6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=40)
    p.add_argument("--eval-tokens", type=int, default=131072)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--compute-dtype", default="bfloat16")
    p.add_argument("--corpus", default=CORPUS, help=CORPUS_HELP)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", required=True)
    args = p.parse_args()
    set_corpus(args.corpus)

    vocab = vocab_size()
    cfg = ModelConfig(**PRESETS[args.preset], vocab_size=vocab, ternary=True, latent_free=True,
                      compute_dtype=args.compute_dtype)
    mx.random.seed(args.seed)
    model = Transformer(cfg)  # same init as Phase 1 for the same seed
    trit_paths = sorted(model.ternary_weights())
    model.update(tree_unflatten([(k, w.astype(mx.int8)) for k, w in model.ternary_weights().items()]))
    mx.eval(model.parameters())
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    n_ternary = sum(w.size for w in model.ternary_weights().values())

    tokens_per_step = args.batch_size * args.seq_len
    total = math.ceil(args.tokens / tokens_per_step)
    warmup = min(args.warmup, total // 10 or 1)
    gamma = optim.cosine(args.gamma, total, warmup)
    fmt = FORMATS[args.acc]
    cdtype = getattr(mx, args.compute_dtype)

    def float_params():
        return tree_unflatten([(k, v) for k, v in tree_flatten(model.trainable_parameters()) if k not in trit_paths])

    opt = optim.AdamW(learning_rate=optim.cosine(args.lr, total, warmup), weight_decay=args.wd)
    opt.init(float_params())
    acc = {k: mx.zeros(model.ternary_weights()[k].shape, mx.float32 if fmt is None else mx.int8) for k in trit_paths}
    g2 = {k: mx.zeros((), mx.float32) for k in trit_paths}
    step_count = mx.zeros((), mx.float32)

    def loss_with(fparams, w, x, y):
        model.update(fparams)
        model.update(w)
        return loss_fn(model, x, y)

    grad_fn = mx.value_and_grad(loss_with, argnums=(0, 1))

    def trit_update(t, trit, a_state, r2, g, gam):
        g = g.astype(mx.float32)
        r2 = args.beta * r2 + (1 - args.beta) * mx.mean(mx.square(g))
        g_n = g / (mx.sqrt(r2 / (1 - args.beta ** t)) + 1e-12)
        if fmt is None:
            a = (1 - gam) * a_state + gam * g_n
        else:
            L, T = fmt
            q = args.tau / T
            a = (1 - gam) * a_state.astype(mx.float32) * q + gam * g_n
        tf = trit.astype(mx.float32)
        new = mx.clip(tf - mx.where(mx.abs(a) > args.tau, mx.sign(a), 0), -1, 1)
        a = mx.where(new != tf, 0.0, a)  # reset where the trit moved
        if fmt is not None:  # stochastic rounding back to the quantized levels
            a = mx.clip(mx.floor(a / q + mx.random.uniform(shape=a.shape)), -L, L).astype(mx.int8)
        return new.astype(mx.int8), a, r2

    state = [model.state, opt.state, acc, g2, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(x, y, t):
        trits = {k: model.ternary_weights()[k] for k in trit_paths}
        w = tree_unflatten([(k, trits[k].astype(cdtype)) for k in trit_paths])  # transient floats
        loss, (gf, gw) = grad_fn(float_params(), w, x, y)
        gf, _ = mlx_optim.clip_grad_norm(gf, 1.0)
        model.update(opt.apply_gradients(gf, float_params()))
        gw = dict(tree_flatten(gw))
        gam = gamma(t - 1)
        new_trits = []
        for k in trit_paths:
            new, acc[k], g2[k] = trit_update(t, trits[k], acc[k], g2[k], gw[k], gam)
            new_trits.append((k, new))
        model.update(tree_unflatten(new_trits))  # back to int8: floats are freed
        return loss

    rng = np.random.default_rng(args.seed)
    train, val = TokenStream("train"), TokenStream("valid")
    out = RUNS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(vars(args), model=vars(cfg), n_params=n_params), indent=2))
    log = open(out / "log.jsonl", "w")
    flips = FlipTracker(model)
    print(f"{args.name}: {n_params / 1e6:.1f}M params ({n_ternary / 1e6:.1f}M ternary), acc={args.acc}, {total} steps")

    train_time, tokens = 0.0, 0

    def record(step):
        val_loss = evaluate(model, val, args)
        row = dict(step=step, tokens=tokens, train_time_s=round(train_time, 2), val_loss=val_loss,
                   val_ppl=math.exp(val_loss), peak_mem_gb=round(peak_memory_gb(), 3), **flips.update())
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"step {step:5d} | val {val_loss:.4f} (ppl {row['val_ppl']:.2f}) | {train_time / 60:.1f} min "
              f"| flips {row['flip_rate']:.4%} zeros {row['zero_frac']:.1%}")
        return val_loss

    record(0)
    for step in range(1, total + 1):
        x, y = train.sample(rng, args.batch_size, args.seq_len)
        t0 = time.perf_counter()
        step_count = step_count + 1
        loss = train_step(x, y, step_count)
        mx.eval(loss, state)
        train_time += time.perf_counter() - t0
        tokens += tokens_per_step
        if not math.isfinite(loss.item()):
            print(f"step {step}: loss is {loss.item()}, stopping")
            break
        if step % args.eval_every == 0 and step != total:
            record(step)
    final_val = record(step)

    # Persistent training state, per parameter of the whole model.
    float_bytes = sum(v.nbytes for _, v in tree_flatten(float_params()))
    trit_bytes = sum(model.ternary_weights()[k].nbytes for k in trit_paths)
    acc_bytes = sum(a.nbytes for a in acc.values())
    opt_bytes = optim.state_bytes(opt)
    n_float = n_params - n_ternary
    ideal_ternary = n_ternary * (TRIT_BITS + BITS[args.acc]) / 8
    summary = dict(
        run=args.name, acc=args.acc, n_params=n_params, n_ternary_params=n_ternary, steps=step, tokens=tokens,
        final_val_loss=final_val, final_val_ppl=math.exp(final_val), train_time_h=train_time / 3600,
        tokens_per_s=tokens / train_time, peak_mem_gb=peak_memory_gb(),
        bytes_per_param=dict(
            total=(float_bytes + opt_bytes + trit_bytes + acc_bytes) / n_params,  # as stored in MLX
            ternary_stored=(trit_bytes + acc_bytes) / n_ternary,
            ternary_ideal=ideal_ternary / n_ternary,  # trits packed 5/byte, accumulator at its bit width
            float_params=(float_bytes + opt_bytes) / max(n_float, 1),
            whole_model_ideal=(float_bytes + opt_bytes + ideal_ternary) / n_params,
        ),
        note="persistent state only; per-step transient floats and gradients are not included",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["bytes_per_param"], indent=2), f"\nfinal val {final_val:.4f}, peak {peak_memory_gb():.2f} GB")


if __name__ == "__main__":
    main()
