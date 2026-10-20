"""Phase 2 trainer with the fused trit update (phase2/fused.py).

Same algorithm, data, schedules, logging and summary as phase2/train.py; only the
step differs: each BitLinear's weight gradient is consumed by the trit update inside
the backward pass, so at most one layer's float weights and dW exist at a time.

    uv run python -m phase2.train_fused --acc int8 --tokens 1e6 --name p2f-int8
    uv run python -m phase2.train_fused --acc trit2 --err-dw ternary --err-dx int8 --name p2f-tern
    uv run python -m phase2.train_fused --bench 10 --batch-size 4           # peak memory, fused
    uv run python -m phase2.train_fused --bench 10 --batch-size 4 --mode unfused
"""

import argparse
import json
import math
import time

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from phase0 import optim
from ternary.corpus import CORPUS, CORPUS_HELP, TokenStream, set_corpus, vocab_size
from phase0.model import PRESETS, ModelConfig
from phase0.train import RUNS_DIR, FlipTracker, evaluate, peak_memory_gb
from phase2.fused import FORMATS, ROUNDINGS, make_model, setup

BITS = {"fp32": 32, "int8": 8, "int4": 4, "trit2": math.log2(9), "trit1": math.log2(3)}
TRIT_BITS = math.log2(243) / 5  # 1.585: 5 trits per byte
MODES = {"fused": dict(fused=True), "unfused": dict(fused=False), "fused-noorder": dict(fused=True, order=False)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="fused", choices=MODES)
    p.add_argument("--acc", default="int8", choices=FORMATS)
    p.add_argument("--err-dw", default="float", choices=["float", "int8", "ternary"],
                   help="stochastic per-token quantization of the output error for dW (fused only)")
    p.add_argument("--err-dx", default="float", choices=["float", "int8"],
                   help="stochastic per-token quantization of the output error for dx (fused only)")
    p.add_argument("--dw-frac", type=float, default=1.0,
                   help="dW from a random fraction of the tokens, scaled by 1/frac (docs/dw_variants.md)")
    p.add_argument("--dw-tern", default="none", choices=["none", "thresh", "stoch"],
                   help="ternarize e and x before the dW outer product (docs/dw_variants.md)")
    p.add_argument("--dw-every", type=int, default=1,
                   help="update each layer's trits every k steps, staggered (docs/dw_variants.md)")
    p.add_argument("--acc-rounding", default="sr", choices=ROUNDINGS,
                   help="rounding of the trit accumulator to its levels (docs/rounding.md)")
    p.add_argument("--res-bits", type=int, default=0,
                   help="rtn-ef: store the residual in steps of 2^-bits of a level (0: float32)")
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
    p.add_argument("--compute-dtype", default="bfloat16")
    p.add_argument("--corpus", default=CORPUS, help=CORPUS_HELP)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bench", type=int, default=0, help="run N steps, print peak memory and speed, write nothing")
    p.add_argument("--name")
    args = p.parse_args()
    set_corpus(args.corpus)
    if not args.bench and not args.name:
        p.error("--name is required unless --bench")

    vocab = vocab_size()
    cfg = ModelConfig(**PRESETS[args.preset], vocab_size=vocab, ternary=True, latent_free=True,
                      compute_dtype=args.compute_dtype)
    model = make_model(cfg, args.seed)  # same init as phase2/train.py for the same seed
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    n_ternary = sum(w.size for w in model.ternary_weights().values())

    tokens_per_step = args.batch_size * args.seq_len
    total = args.bench or math.ceil(args.tokens / tokens_per_step)
    warmup = min(args.warmup, total // 10 or 1)
    train_step, state, lf, opt = setup(
        model, acc=args.acc, gamma=optim.cosine(args.gamma, total, warmup), tau=args.tau, beta=args.beta,
        lr=optim.cosine(args.lr, total, warmup), wd=args.wd, err_dw=args.err_dw, err_dx=args.err_dx,
        dw_frac=args.dw_frac, dw_tern=args.dw_tern, dw_every=args.dw_every, rounding=args.acc_rounding,
        res_bits=args.res_bits, **MODES[args.mode])
    mx.eval(state)
    step_count = mx.zeros((), mx.float32)
    rng = np.random.default_rng(args.seed)
    train = TokenStream("train")

    if args.bench:
        mx.reset_peak_memory()  # peak includes the persistent state allocated above
        times = []
        for _ in range(args.bench):
            x, y = train.sample(rng, args.batch_size, args.seq_len)
            t0 = time.perf_counter()
            step_count = step_count + 1
            loss = train_step(x, y, step_count)
            mx.eval(loss, state)
            times.append(time.perf_counter() - t0)
        dt = float(np.median(times[2:] or times))
        persistent = sum(v.nbytes for _, v in tree_flatten(state[:4]))
        print(json.dumps(dict(mode=args.mode, acc=args.acc, preset=args.preset, batch=args.batch_size,
                              seq=args.seq_len, n_params=n_params, peak_gb=round(peak_memory_gb(), 4),
                              persistent_gb=round(persistent / 1e9, 4), ms_per_step=round(dt * 1e3, 1),
                              loss=round(loss.item(), 4))))
        return

    val = TokenStream("valid")
    out = RUNS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(vars(args), model=vars(cfg), n_params=n_params), indent=2))
    log = open(out / "log.jsonl", "w")
    flips = FlipTracker(model)
    print(f"{args.name}: {n_params / 1e6:.1f}M params ({n_ternary / 1e6:.1f}M ternary), acc={args.acc}, "
          f"mode={args.mode}, err_dw={args.err_dw}, err_dx={args.err_dx}, {total} steps")

    train_time, tokens = 0.0, 0
    last = dict(step=0, same=0.0)

    def acc_same_frac(step):
        """Fraction of accumulator updates since the last record whose rounded level did not change."""
        same = sum(v.item() for v in lf.nsame.values())
        frac = (same - last["same"]) / max(n_ternary * (step - last["step"]), 1)
        last.update(step=step, same=same)
        return frac

    def record(step):
        val_loss = evaluate(model, val, args)
        row = dict(step=step, tokens=tokens, train_time_s=round(train_time, 2), val_loss=val_loss,
                   val_ppl=math.exp(val_loss), peak_mem_gb=round(peak_memory_gb(), 3),
                   acc_same_frac=acc_same_frac(step), **flips.update())
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"step {step:5d} | val {val_loss:.4f} (ppl {row['val_ppl']:.2f}) | {train_time / 60:.1f} min "
              f"| flips {row['flip_rate']:.4%} zeros {row['zero_frac']:.1%} acc same {row['acc_same_frac']:.1%}")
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

    trit_paths = {f"{n}.weight" for n in lf.names}
    float_bytes = sum(v.nbytes for k, v in tree_flatten(model.trainable_parameters()) if k not in trit_paths)
    trit_bytes = sum(w.nbytes for w in model.ternary_weights().values())
    acc_bytes = sum(a.nbytes for a in lf.acc.values()) + sum(r.nbytes for r in lf.res.values())
    opt_bytes = optim.state_bytes(opt)
    n_float = n_params - n_ternary
    res_bits = (args.res_bits or 32) if args.acc_rounding == "rtn-ef" else 0
    ideal_ternary = n_ternary * (TRIT_BITS + BITS[args.acc] + res_bits) / 8
    summary = dict(
        run=args.name, mode=args.mode, acc=args.acc, acc_rounding=args.acc_rounding, res_bits=args.res_bits, err_dw=args.err_dw, err_dx=args.err_dx, n_params=n_params, n_ternary_params=n_ternary, steps=step,
        tokens=tokens, final_val_loss=final_val, final_val_ppl=math.exp(final_val), train_time_h=train_time / 3600,
        tokens_per_s=tokens / train_time, peak_mem_gb=peak_memory_gb(),
        bytes_per_param=dict(
            total=(float_bytes + opt_bytes + trit_bytes + acc_bytes) / n_params,
            ternary_stored=(trit_bytes + acc_bytes) / n_ternary,
            ternary_ideal=ideal_ternary / n_ternary,
            float_params=(float_bytes + opt_bytes) / max(n_float, 1),
            whole_model_ideal=(float_bytes + opt_bytes + ideal_ternary) / n_params,
        ),
        note="persistent state only; fused mode keeps at most one layer's transient float weights and dW",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["bytes_per_param"], indent=2), f"\nfinal val {final_val:.4f}, peak {peak_memory_gb():.2f} GB")


if __name__ == "__main__":
    main()
