"""The brief's hypothesis test: at a fixed memory budget, train the largest model each method fits
for the same wall-clock time and compare val loss.

Methods (models from phase2/max_model.py's family: width d, n_layers = n_heads = d/64):

    float-adamw   fp32 weights + AdamW               (phase0/train.py --run float-adamw settings)
    bitnet        fp32 latent weights + AdamW, STE   (phase0/train.py --run ternary-bitnet settings)
    lf-fused      int8 trits + trit2 accumulator, trit update inside the backward
                  (phase2/train_fused.py --acc trit2 --gamma 3e-3 --tau 0.05)

The largest d per method comes from `python -m phase2.max_model --budgets B --batch-size b`.
Here each run gets a wall-clock budget of training time (evaluation excluded, as in
phase0/train.py). Schedules need a step count, so a short calibration process first measures
the step time (--bench), the run sets total steps = minutes / step time, and it also stops
early if the time runs out. mx.set_memory_limit(budget) is set during training (MLX's limit is
soft; the true peak is reported). No flip tracking (its trit snapshot would cost memory).

Status: NOT RUN YET on the GPU (only CPU smoke tests at d=128). Planned use: probe the largest d per
method with `python -m phase2.max_model --budgets 2 --batch-size 1 --methods float-adamw bitnet lf-fused`,
then train each for the same minutes and compare final val loss.

    uv run python -m phase2.equal_memory --method lf-fused --dim 896 --batch-size 1 \\
        --budget 2 --minutes 25 --name em-lf
    uv run python -m phase2.equal_memory --method bitnet --dim 704 --bench 20   # seconds per step
"""

import argparse
import json
import math
import subprocess
import sys
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as mlx_optim
import numpy as np
from mlx.utils import tree_flatten
from tokenizers import Tokenizer

from phase0 import optim
from phase0.data import DATA_DIR, TokenStream
from phase0.model import ModelConfig, Transformer, loss_fn
from phase0.train import RUNS, RUNS_DIR, evaluate, make_optimizer, peak_memory_gb
from phase2.fused import make_model, setup
from phase2.max_model import family

METHODS = ["float-adamw", "bitnet", "lf-fused"]


def build(method, d, vocab, total, warmup, args):
    """Model plus step(x, y) -> loss and the state list to evaluate."""
    ternary = method != "float-adamw"
    cfg = ModelConfig(**family(d), vocab_size=vocab, ternary=ternary, latent_free=method == "lf-fused")
    if method == "lf-fused":
        model = make_model(cfg, args.seed)
        step3, state, _, _ = setup(model, acc="trit2", gamma=optim.cosine(args.gamma, total, warmup), tau=args.tau,
                                   beta=0.99, lr=optim.cosine(1.5e-3, total, warmup), wd=0.1, fused=True)
        t = [mx.zeros((), mx.float32)]

        def step(x, y):
            t[0] = t[0] + 1
            return step3(x, y, t[0])

        return model, step, state
    mx.random.seed(args.seed)
    model = Transformer(cfg)
    mx.eval(model.parameters())
    opt = make_optimizer(RUNS["ternary-bitnet" if ternary else "float-adamw"], total, warmup, model)
    opt.init(model.trainable_parameters())
    state = [model.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, y):
        loss, grads = nn.value_and_grad(model, loss_fn)(model, x, y)
        grads, _ = mlx_optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss

    return model, step, state


def calibrate(args):
    """Median seconds per step, measured in a separate process (so the real run starts fresh)."""
    cmd = [sys.executable, "-m", "phase2.equal_memory", "--method", args.method, "--dim", str(args.dim),
           "--batch-size", str(args.batch_size), "--seq-len", str(args.seq_len), "--budget", str(args.budget),
           "--bench", str(args.calib_steps)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if r.returncode or not lines:
        raise SystemExit(f"calibration failed:\n{r.stderr[-2000:]}")
    return json.loads(lines[-1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--dim", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--budget", type=float, default=0.0, help="memory budget in GB (mx.set_memory_limit); 0 = none")
    p.add_argument("--minutes", type=float, default=25.0, help="training wall-clock (evaluation excluded)")
    p.add_argument("--gamma", type=float, default=3e-3)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--evals", type=int, default=15, help="number of evaluations spread over the run")
    p.add_argument("--eval-tokens", type=int, default=131072)
    p.add_argument("--calib-steps", type=int, default=40)
    p.add_argument("--s-per-step", type=float, help="skip calibration, plan steps with this step time")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bench", type=int, default=0, help="run N steps on real data, print s/step and peak, write nothing")
    p.add_argument("--name")
    args = p.parse_args()
    if not args.bench and not args.name:
        p.error("--name is required unless --bench")

    vocab = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json")).get_vocab_size()
    tokens_per_step = args.batch_size * args.seq_len
    calib = None
    if args.bench:
        total = 1000  # schedules don't affect speed or memory
    else:
        calib = dict(s_per_step=args.s_per_step) if args.s_per_step else calibrate(args)
        total = max(10, int(args.minutes * 60 / calib["s_per_step"]))
    warmup = min(args.warmup, total // 10 or 1)

    model, step, state = build(args.method, args.dim, vocab, total, warmup, args)
    mx.eval(state)
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    persistent = mx.get_active_memory()
    if args.budget:
        mx.set_memory_limit(int(args.budget * 1e9))
    mx.reset_peak_memory()
    rng = np.random.default_rng(args.seed)
    train = TokenStream("train")

    if args.bench:
        times = []
        for _ in range(args.bench):
            x, y = train.sample(rng, args.batch_size, args.seq_len)
            t0 = time.perf_counter()
            loss = step(x, y)
            mx.eval(loss, state)
            times.append(time.perf_counter() - t0)
        print(json.dumps(dict(method=args.method, dim=args.dim, n_params=n_params, batch=args.batch_size,
                              s_per_step=float(np.median(times[3:] or times)), persistent_gb=persistent / 1e9,
                              peak_gb=peak_memory_gb(), loss=loss.item())))
        return

    val = TokenStream("valid")
    out = RUNS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(vars(args), family=family(args.dim), n_params=n_params, total_steps=total, warmup=warmup,
               calibration=calib)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    log = open(out / "log.jsonl", "w")
    print(f"{args.name}: {args.method} d={args.dim} {n_params / 1e6:.1f}M params, batch {args.batch_size}, "
          f"{total} steps planned ({calib['s_per_step'] * 1e3:.0f} ms/step), {args.minutes} min", flush=True)

    limit = args.minutes * 60
    eval_every = max(1, total // args.evals)
    train_time, tokens, recent = 0.0, 0, []

    def record(step_i):
        val_loss = evaluate(model, val, args)
        row = dict(step=step_i, tokens=tokens, train_time_s=round(train_time, 2), val_loss=val_loss,
                   val_ppl=math.exp(val_loss), peak_mem_gb=round(peak_memory_gb(), 4),
                   train_loss=float(np.mean(recent)) if recent else None)
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"step {step_i:6d} | val {val_loss:.4f} | train {row['train_loss'] or 0:.4f} | "
              f"{train_time / 60:.1f} min | {tokens / 1e6:.2f}M tok | peak {row['peak_mem_gb']:.2f} GB", flush=True)
        return val_loss

    record(0)
    step_i, stop = 0, "steps"
    for step_i in range(1, total + 1):
        x, y = train.sample(rng, args.batch_size, args.seq_len)
        t0 = time.perf_counter()
        loss = step(x, y)
        mx.eval(loss, state)
        train_time += time.perf_counter() - t0
        tokens += tokens_per_step
        recent.append(loss.item())
        if not math.isfinite(recent[-1]):
            stop = "nan"
            break
        if train_time >= limit:
            stop = "time"
            break
        if step_i % eval_every == 0 and step_i != total:
            record(step_i)
            recent = []
    final_val = record(step_i)
    summary = dict(run=args.name, method=args.method, dim=args.dim, n_params=n_params, batch=args.batch_size,
                   budget_gb=args.budget, steps=step_i, planned_steps=total, stopped_by=stop, tokens=tokens,
                   train_time_min=train_time / 60, tokens_per_s=tokens / train_time, final_val_loss=final_val,
                   persistent_gb=persistent / 1e9, peak_mem_gb=peak_memory_gb())
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
