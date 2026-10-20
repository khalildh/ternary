"""The equal-memory payoff: the largest model each method can train inside a memory budget.

Methods (all on the phase0 Llama-style transformer, bf16 compute, tied fp32 embeddings):

    float-adamw   fp32 weights + AdamW                       (phase0/train.py --run float-adamw)
    bitnet        fp32 latent weights + AdamW, ternary STE   (phase0/train.py --run ternary-bitnet)
    lf-unfused    int8 trits + int8 accumulator              (phase2/train.py)
    lf-fused      same, trit update inside the backward      (phase2/train_fused.py)

Models come from one family indexed by width d (multiple of 64): n_layers = n_heads = d/64,
ffn = 8d/3 rounded to 64 (d=768 is the 100m preset). Each probe runs in its own process,
sets mx.set_memory_limit(budget) (MLX then waits for in-flight GPU work to free memory
before allocating past it; the limit is soft, so the probe still records the true peak),
trains a few steps on random tokens and reports the peak (persistent state included).
A model "fits" if its peak stays within the budget. The search grows d geometrically
until a probe fails (skipping probes whose extrapolated peak is far above budget, to
protect the machine), then bisects.

    uv run python -m phase2.max_model --budgets 8 16 --batch-size 1   # the table
    uv run python -m phase2.max_model --peaks                         # 100m peaks per method
    uv run python -m phase2.max_model --probe lf-fused --dim 1024     # one probe
"""

import argparse
import json
import math
import subprocess
import sys
import time
from functools import partial

from ternary.paths import RUNS

METHODS = ["float-adamw", "bitnet", "lf-unfused", "lf-fused"]
VOCAB = 8192


def family(d):
    return dict(dim=d, n_layers=max(2, d // 64), n_heads=d // 64, ffn_dim=round(8 * d / 3 / 64) * 64)


def n_params(d, vocab=VOCAB):
    f = family(d)
    per_layer = 4 * d * d + 3 * d * f["ffn_dim"] + 2 * d
    extra = f["ffn_dim"] + d  # subln (ternary only; ignored in the count difference)
    return vocab * d + f["n_layers"] * (per_layer + extra) + d


def probe(method, d, batch, seq, steps, budget_gb, tight_gb=None):
    """Train `steps` steps; return peak memory (bytes) and parameter count. Runs in-process."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as mlx_optim
    import numpy as np
    from mlx.utils import tree_flatten

    from phase0.model import ModelConfig, Transformer, loss_fn
    from phase0.train import RUNS, make_optimizer
    from phase0 import optim
    from phase2.fused import make_model, setup

    ternary = method != "float-adamw"
    cfg = ModelConfig(**family(d), vocab_size=VOCAB, ternary=ternary, latent_free=method.startswith("lf"))
    if method.startswith("lf"):
        model = make_model(cfg)
        step3, state, _, _ = setup(model, acc="int8", gamma=optim.cosine(3e-3, 1000, 10),
                                   lr=optim.cosine(1.5e-3, 1000, 10), fused=method == "lf-fused")
        t = [mx.zeros(())]

        def step(x, y):
            t[0] = t[0] + 1
            return step3(x, y, t[0])
    else:
        mx.random.seed(0)
        model = Transformer(cfg)
        mx.eval(model.parameters())
        spec = RUNS["ternary-bitnet" if ternary else "float-adamw"]
        opt = make_optimizer(spec, 1000, 10, model)
        opt.init(model.trainable_parameters())
        state = [model.state, opt.state, mx.random.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(x, y):
            loss, grads = nn.value_and_grad(model, loss_fn)(model, x, y)
            grads, _ = mlx_optim.clip_grad_norm(grads, 1.0)
            opt.update(model, grads)
            return loss

    mx.eval(state)
    persistent = mx.get_active_memory()
    if tight_gb is not None:
        mx.set_memory_limit(int(persistent + tight_gb * 1e9))
    elif budget_gb:
        mx.set_memory_limit(int(budget_gb * 1e9))
    mx.reset_peak_memory()
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for _ in range(steps):
        x = mx.array(rng.integers(0, VOCAB, (batch, seq + 1)), mx.uint16)
        loss = step(x[:, :-1].astype(mx.int32), x[:, 1:].astype(mx.int32))
        mx.eval(loss, state)
    return dict(method=method, dim=d, n_params=sum(v.size for _, v in tree_flatten(model.parameters())),
                batch=batch, seq=seq, persistent_gb=persistent / 1e9, peak_gb=mx.get_peak_memory() / 1e9,
                s_per_step=(time.perf_counter() - t0) / steps, loss=loss.item())


def run_probe(method, d, args, budget_gb):
    cmd = [sys.executable, "-m", "phase2.max_model", "--probe", method, "--dim", str(d), "--batch-size",
           str(args.batch_size), "--seq-len", str(args.seq_len), "--steps", str(args.steps), "--budget", str(budget_gb)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.probe_timeout)
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if r.returncode or not lines:
        return dict(method=method, dim=d, error=(r.stderr or r.stdout)[-300:])
    return json.loads(lines[-1])


def search(method, budget_gb, args, log):
    """Largest d (multiple of 64) whose probe peak <= budget."""
    ok, bad, last = None, None, None  # last: (n_params, peak) of the largest passing probe
    results = {}

    def try_d(d):
        if last is not None:  # extrapolate memory linearly in parameters from the last passing probe
            pred = last[1] * n_params(d) / last[0]
            if pred > max(1.3 * budget_gb, budget_gb + 2) or pred > args.max_gb:
                r = dict(method=method, dim=d, skipped=f"predicted {pred:.1f} GB")
                log(r)
                return False
        r = run_probe(method, d, args, budget_gb)
        r["budget_gb"] = budget_gb
        log(r)
        results[d] = r
        return "peak_gb" in r and r["peak_gb"] <= budget_gb

    d = args.start_dim
    while True:  # grow
        if try_d(d):
            ok, last = d, (results[d]["n_params"], results[d]["peak_gb"])
            d = max(d + 64, int(d * 1.25) // 64 * 64)
        else:
            bad = d
            break
    if ok is None:
        return None, results
    while bad - ok > 64:  # bisect
        mid = (ok + bad) // 2 // 64 * 64
        if try_d(mid):
            ok, last = mid, (results[mid]["n_params"], results[mid]["peak_gb"])
        else:
            bad = mid
    return results[ok], results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--probe", choices=METHODS)
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--budget", type=float, default=0.0, help="GB; 0 = MLX default limit")
    p.add_argument("--tight", type=float, help="probe: memory limit = persistent state + this many GB")
    p.add_argument("--budgets", type=float, nargs="+", default=[8, 16])
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--start-dim", type=int, default=512)
    p.add_argument("--max-gb", type=float, default=20.0, help="never run a probe predicted above this")
    p.add_argument("--probe-timeout", type=int, default=600)
    p.add_argument("--peaks", action="store_true", help="peak memory of each method on the 100m model (d=768)")
    p.add_argument("--out", default=str(RUNS / "max_model.jsonl"))
    args = p.parse_args()

    if args.probe:
        print(json.dumps(probe(args.probe, args.dim, args.batch_size, args.seq_len, args.steps, args.budget,
                               args.tight)))
        return

    out = open(args.out, "a")

    def log(r):
        out.write(json.dumps(r) + "\n")
        out.flush()
        print(json.dumps(r), flush=True)

    if args.peaks:
        for m in args.methods:
            r = run_probe(m, args.dim, args, 0)
            log(r)
        return

    table = {}
    for budget in args.budgets:
        for m in args.methods:
            best, _ = search(m, budget, args, log)
            table[(m, budget)] = best
            log(dict(result=True, method=m, budget_gb=budget, best=best))
    print(f"\nlargest trainable model, batch {args.batch_size} x seq {args.seq_len}:")
    print(f"{'method':12s}" + "".join(f"  {b:>5.0f} GB: params (d, peak)" for b in args.budgets))
    for m in args.methods:
        row = f"{m:12s}"
        for b in args.budgets:
            r = table[(m, b)]
            row += f"  {r['n_params'] / 1e6:8.0f}M (d={r['dim']}, {r['peak_gb']:.1f} GB)" if r else "  none"
        print(row)


if __name__ == "__main__":
    main()
