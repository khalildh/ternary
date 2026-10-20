"""Phase 3, the brief's hypothesis test: at a fixed memory budget, train the largest model each
method fits for the same wall-clock time and compare val loss. Design: docs/equal_memory.md.

Methods (models from phase2/max_model.py's family: width d, n_layers = n_heads = d/64):

    float-adamw   fp32 weights + AdamW               (phase0/train.py RUNS["float-adamw"])
    bitnet        fp32 latent weights + AdamW, STE   (phase0/train.py RUNS["ternary-bitnet"])
    lf-fused      int8 trits + trit2 accumulator, trit update inside the backward
                  (phase2/train_fused.py --acc trit2, gamma 3e-3, tau 0.05, AdamW 1.5e-3 floats)

One run = one (method, d, seed). Fairness rules implemented here:

- Wall clock. Each run trains for --minutes of *training* time: only the step calls (forward,
  backward, update, mx.eval) are timed; evaluation, data loading and the first step (graph
  tracing / compilation, timed separately as first_step_s) are excluded.
- Schedules follow the time budget. Learning-rate, weight-decay and gamma schedules are
  functions of progress = training time used / time budget (not of a planned step count), so
  every run warms up over the same fraction of its time and finishes its decay exactly when its
  time runs out, however fast its steps are and however the machine's load changes.
- Same data. All methods read data/train.bin with the same tokenizer, the same batch shape and
  the same seeded sampler (numpy default_rng(seed) start positions), so for a given seed every
  method sees the same token stream (a slower method sees a prefix of it). Validation is the
  same fixed first --eval-tokens of data/valid.bin for every run.
- Seed. --seed sets the model init (mx.random.seed before construction), MLX's random stream
  (lf-fused's stochastic rounding) and the data order. MLX on the GPU is still not bit-
  reproducible (docs/reproducibility.md), so seeds give a spread, not exact replays.
- Memory. mx.set_memory_limit(budget) is set before the model is built. MLX's limit is soft,
  so the true peak is recorded: the training peak (persistent state included) and, separately,
  the evaluation peak. summary.json says within_budget = train peak <= budget * (1 + --tol); the
  0.5 % default only absorbs the soft limit's jitter (model sizes are chosen with no tolerance).
- Logging. Every --eval-every-s seconds of training time, log.jsonl gets a row with the val
  loss, training time, tokens seen, steps, mean train loss since the previous row, lr, and
  peaks and the 1-minute load average, so curves can be compared at any time point, by time or
  by tokens.

    uv run python -m phase2.equal_memory --method lf-fused --dim 896 --budget 2 --minutes 5 --seed 0 \\
        --name b2-lf-fused-s0
    uv run python -m phase2.equal_memory --method bitnet --dim 640 --budget 2 --bench 20   # s/step, peak

Runner: phase2/run_equal_memory.py. Analysis: phase2/analyze_equal_memory.py.
"""

import argparse
import json
import math
import os
import platform
import re
import subprocess
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as mlx_optim
import numpy as np
from mlx.utils import tree_flatten

from phase0 import optim
from ternary.corpus import CORPUS, CORPUS_HELP, TokenStream, corpus_dir, set_corpus, vocab_size
from phase0.model import ModelConfig, Transformer, loss_fn
from phase0.train import RUNS, RUNS_DIR
from phase2.fused import make_model, setup
from phase2.max_model import family

METHODS = ["float-adamw", "bitnet", "lf-fused"]
OUT_DIR = RUNS_DIR / "equal_memory"
SCHED_N = 10_000  # schedules are built for SCHED_N "steps" and evaluated at progress * SCHED_N

# Per-method hyperparameters: the tuned phase0 / phase2 settings (docs/equal_memory.md).
HPARAMS = {
    "float-adamw": dict(lr=RUNS["float-adamw"]["lr"], wd=RUNS["float-adamw"]["wd"], schedule="cosine"),
    "bitnet": dict(lr=RUNS["ternary-bitnet"]["lr"], wd=RUNS["ternary-bitnet"]["wd"], schedule="bitnet"),
    "lf-fused": dict(lr=1.5e-3, wd=0.1, schedule="cosine", acc="trit2", gamma=3e-3, tau=0.05, beta=0.99),
}


def gpu_util():
    """GPU utilization in % (ioreg's "Device Utilization %", macOS; None elsewhere)."""
    try:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], capture_output=True, text=True,
                             timeout=10).stdout
        m = re.search(r'"Device Utilization %"=(\d+)', out)
        return int(m.group(1)) if m else None
    except (OSError, subprocess.SubprocessError):
        return None


def machine_state(samples=3):
    """Load averages and the median GPU utilization of `samples` readings 1 s apart."""
    gpus = []
    for i in range(samples):
        if i:
            time.sleep(1)
        gpus.append(gpu_util())
    valid = sorted(g for g in gpus if g is not None)
    return dict(load_avg=[round(x, 2) for x in os.getloadavg()], gpu_util_pct=valid[len(valid) // 2] if valid else None,
                gpu_samples=gpus, time=time.time())


def by_progress(make, prog):
    """A schedule of the step built by make(total, warmup) -> schedule, re-indexed by prog["p"]
    (training time used / time budget, in [0, 1]); the step argument is ignored."""
    base = make(SCHED_N)
    return lambda step: base(prog["p"] * SCHED_N)


def build(method, d, vocab, prog, args):
    """Model, step(x, y) -> loss, the state list to evaluate, and a function giving the current
    schedule values (for logging)."""
    hp = HPARAMS[method]
    warm = round(args.warmup_frac * SCHED_N)
    cosine = lambda peak: by_progress(lambda n: optim.cosine(peak, n, warm), prog)  # noqa: E731
    ternary = method != "float-adamw"
    cfg = ModelConfig(**family(d), vocab_size=vocab, ternary=ternary, latent_free=method == "lf-fused")
    if method == "lf-fused":
        model = make_model(cfg, args.seed)  # seeds mx.random, then builds the model
        gamma, lr = cosine(hp["gamma"]), cosine(hp["lr"])
        step3, state, _, _ = setup(model, acc=hp["acc"], gamma=gamma, tau=hp["tau"], beta=hp["beta"], lr=lr,
                                   wd=hp["wd"], fused=True, compile=False)
        state = state + [prog]  # prog is read inside the step, so it must be a compile input
        step3 = partial(mx.compile, inputs=state, outputs=state)(step3)
        t = [mx.zeros((), mx.float32)]

        def step(x, y):
            t[0] = t[0] + 1
            return step3(x, y, t[0])

        def sched():
            return dict(lr=lr(None).item(), gamma=gamma(None).item())

        return model, step, state, sched
    mx.random.seed(args.seed)
    model = Transformer(cfg)
    mx.eval(model.parameters())
    if hp["schedule"] == "bitnet":
        lr = by_progress(lambda n: optim.bitnet_lr(hp["lr"], n, warm), prog)
        wd = by_progress(lambda n: optim.bitnet_wd(hp["wd"], n), prog)
    else:
        lr, wd = cosine(hp["lr"]), hp["wd"]
    opt = optim.AdamW(learning_rate=lr, weight_decay=wd)
    opt.init(model.trainable_parameters())
    state = [model.state, opt.state, mx.random.state, prog]

    @partial(mx.compile, inputs=state, outputs=state[:3])
    def step(x, y):
        loss, grads = nn.value_and_grad(model, loss_fn)(model, x, y)
        grads, _ = mlx_optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss

    def sched():
        return dict(lr=lr(None).item(), wd=wd(None).item() if callable(wd) else wd)

    return model, step, state, sched


def evaluate(model, val, args):
    """Mean loss over the fixed first eval_tokens of valid.bin (the windows do not depend on
    the eval batch size, so the value does not either, up to float rounding)."""
    losses = [loss_fn(model, x, y).item() for x, y in val.sequential(args.eval_batch, args.seq_len, args.eval_tokens)]
    return float(np.mean(losses))


def data_info():
    files = {f: corpus_dir() / f for f in ("train.bin", "valid.bin", "tokenizer.json")}
    return {k: dict(bytes=p.stat().st_size) for k, p in files.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--dim", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--budget", type=float, default=0.0, help="memory budget in GB (mx.set_memory_limit); 0 = none")
    p.add_argument("--tol", type=float, default=0.005, help="within_budget: train peak <= budget * (1 + tol)")
    p.add_argument("--minutes", type=float, default=5.0, help="training wall-clock (evaluation excluded)")
    p.add_argument("--warmup-frac", type=float, default=0.05, help="warmup, as a fraction of the time budget")
    p.add_argument("--eval-every-s", type=float, default=30.0, help="evaluate every this many seconds of training")
    p.add_argument("--eval-tokens", type=int, default=131072)
    p.add_argument("--eval-batch", type=int, default=1)
    p.add_argument("--corpus", default=CORPUS, help=CORPUS_HELP)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bench", type=int, default=0, help="run N steps on real data, print s/step and peak, write nothing")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--name")
    args = p.parse_args()
    set_corpus(args.corpus)
    if not args.bench and not args.name:
        p.error("--name is required unless --bench")

    start_state = machine_state()
    if args.budget:
        mx.set_memory_limit(int(args.budget * 1e9))
    vocab = vocab_size()
    tokens_per_step = args.batch_size * args.seq_len
    prog = {"p": mx.array(0.0, mx.float32)}
    model, step, state, sched = build(args.method, args.dim, vocab, prog, args)
    mx.eval(state)
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    persistent = mx.get_active_memory()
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
                              s_per_step=float(np.median(times[3:] or times)), first_step_s=times[0],
                              persistent_gb=persistent / 1e9, peak_gb=mx.get_peak_memory() / 1e9,
                              loss=loss.item(), machine=start_state)))
        return

    val = TokenStream("valid")
    out = os.path.join(args.out_dir, args.name)
    os.makedirs(out, exist_ok=True)
    cfg = dict(vars(args), family=family(args.dim), n_params=n_params, hparams=HPARAMS[args.method],
               tokens_per_step=tokens_per_step, vocab=vocab, data=data_info(), persistent_gb=persistent / 1e9,
               machine_start=start_state, mlx=mx.__version__, python=platform.python_version())
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    log = open(os.path.join(out, "log.jsonl"), "w")
    print(f"{args.name}: {args.method} d={args.dim} {n_params / 1e6:.1f}M params, batch {args.batch_size}x"
          f"{args.seq_len}, {args.minutes} min, budget {args.budget} GB, seed {args.seed}, "
          f"load {start_state['load_avg']}, gpu {start_state['gpu_util_pct']}%", flush=True)

    limit = args.minutes * 60
    train_time, tokens, steps, recent, step_times = 0.0, 0, 0, [], []
    peaks = dict(train=persistent, eval=0)
    first_step_s = None

    def record():
        peaks["train"] = max(peaks["train"], mx.get_peak_memory())
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        val_loss = evaluate(model, val, args)
        eval_s = time.perf_counter() - t0
        peaks["eval"] = max(peaks["eval"], mx.get_peak_memory())
        mx.reset_peak_memory()
        row = dict(step=steps, tokens=tokens, train_time_s=round(train_time, 3), val_loss=val_loss,
                   train_loss=float(np.mean(recent)) if recent else None, **sched(),
                   train_peak_gb=round(peaks["train"] / 1e9, 4), eval_s=round(eval_s, 2),
                   load1=round(os.getloadavg()[0], 2))
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"step {steps:6d} | val {val_loss:.4f} | train {row['train_loss'] or 0:.4f} | lr {row['lr']:.2e} | "
              f"{train_time:6.1f} s | {tokens / 1e6:.2f}M tok | peak {row['train_peak_gb']:.3f} GB | "
              f"eval {eval_s:.1f} s", flush=True)
        recent.clear()
        return val_loss

    record()
    next_eval, stop = args.eval_every_s, "time"
    while train_time < limit:
        x, y = train.sample(rng, args.batch_size, args.seq_len)
        prog["p"] = mx.array(min(train_time / limit, 1.0), mx.float32)
        t0 = time.perf_counter()
        loss = step(x, y)
        mx.eval(loss, state)
        dt = time.perf_counter() - t0
        steps += 1
        tokens += tokens_per_step
        if first_step_s is None:
            first_step_s = dt  # tracing + compilation: not charged to the time budget
        else:
            train_time += dt
            step_times.append(dt)
        recent.append(loss.item())
        if not math.isfinite(recent[-1]):
            stop = "nan"
            break
        if train_time >= next_eval and train_time < limit:
            record()
            next_eval += args.eval_every_s
    final_val = record()
    end_state = machine_state()
    train_peak = peaks["train"] / 1e9
    summary = dict(run=args.name, method=args.method, dim=args.dim, n_params=n_params, seed=args.seed,
                   batch=args.batch_size, seq_len=args.seq_len, budget_gb=args.budget, minutes=args.minutes,
                   steps=steps, tokens=tokens, stopped_by=stop, train_time_s=train_time,
                   first_step_s=first_step_s, s_per_step_median=float(np.median(step_times)) if step_times else None,
                   tokens_per_s=tokens / train_time if train_time else None, final_val_loss=final_val,
                   persistent_gb=persistent / 1e9, train_peak_gb=train_peak, eval_peak_gb=peaks["eval"] / 1e9,
                   within_budget=(not args.budget) or train_peak <= args.budget * (1 + args.tol),
                   machine_start=start_state, machine_end=end_state)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if not summary["within_budget"]:
        print(f"WARNING: train peak {train_peak:.3f} GB is over the {args.budget} GB budget", flush=True)


if __name__ == "__main__":
    main()
