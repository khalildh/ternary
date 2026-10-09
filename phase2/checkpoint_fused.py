"""Activation checkpointing per transformer block, for the fused latent-free trainer and the baselines.

At batch 16 the activations, not the training state, dominate peak memory, so latent-free's
smaller state buys little. `checkpoint_blocks(model)` wraps every Block in
mlx.nn.utils.checkpoint (mx.checkpoint over the block's inputs and parameters): the forward
keeps only each block's input, and the backward recomputes the block before differentiating
it. The fused trit update (phase2/fused.py) still runs inside each BitLinear's vjp, which is
now called while the recomputed block is differentiated.

Status: NOT RUN YET on the GPU (correctness test: tests/test_checkpoint_fused.py; CPU smoke bench).

    uv run python -m phase2.checkpoint_fused --method lf-fused --batch-size 16 --ckpt   # one bench
    uv run python -m phase2.checkpoint_fused --sweep --batches 8 16                     # the table
"""

import argparse
import json
import subprocess
import sys

import mlx.nn as nn

from phase0.model import Block


class CheckpointedBlock(Block):
    def __call__(self, x):
        return nn.utils.checkpoint(self, Block.__call__.__get__(self))(x)


def checkpoint_blocks(model):
    """Recompute each Block in the backward pass instead of storing its activations."""
    for block in model.layers:
        block.__class__ = CheckpointedBlock
    return model


def bench(method, dim, batch, seq, steps, ckpt, seed=0):
    import time

    import mlx.core as mx
    import numpy as np
    from tokenizers import Tokenizer

    from phase0.data import DATA_DIR, TokenStream
    from phase0.train import peak_memory_gb
    from phase2.equal_memory import build

    vocab = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json")).get_vocab_size()
    args = argparse.Namespace(gamma=3e-3, tau=0.05, seed=seed)
    model, step, state = build(method, dim, vocab, 1000, 10, args)
    if ckpt:
        checkpoint_blocks(model)
    mx.eval(state)
    persistent = mx.get_active_memory()
    mx.reset_peak_memory()
    rng = np.random.default_rng(seed)
    train = TokenStream("train")
    times, losses = [], []
    for _ in range(steps):
        x, y = train.sample(rng, batch, seq)
        t0 = time.perf_counter()
        loss = step(x, y)
        mx.eval(loss, state)
        times.append(time.perf_counter() - t0)
        losses.append(loss.item())
    s = float(np.median(times[3:] or times))
    return dict(method=method, dim=dim, batch=batch, seq=seq, ckpt=ckpt, persistent_gb=round(persistent / 1e9, 3),
                peak_gb=round(peak_memory_gb(), 3), s_per_step=round(s, 4), tokens_per_s=round(batch * seq / s),
                losses=[round(l, 4) for l in losses])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", default="lf-fused", choices=["float-adamw", "bitnet", "lf-fused"])
    p.add_argument("--dim", type=int, default=768, help="phase2/max_model.py family width (768 = the 100m preset)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--ckpt", action="store_true")
    p.add_argument("--sweep", action="store_true", help="every method x batch x ckpt, one process each")
    p.add_argument("--batches", type=int, nargs="+", default=[8, 16])
    p.add_argument("--out", default="runs/checkpoint_fused.jsonl")
    args = p.parse_args()

    if not args.sweep:
        print(json.dumps(bench(args.method, args.dim, args.batch_size, args.seq_len, args.steps, args.ckpt)))
        return
    out = open(args.out, "a")
    for b in args.batches:
        for m in ["float-adamw", "bitnet", "lf-fused"]:
            for ck in [False, True]:
                cmd = [sys.executable, "-m", "phase2.checkpoint_fused", "--method", m, "--dim", str(args.dim),
                       "--batch-size", str(b), "--seq-len", str(args.seq_len), "--steps", str(args.steps)]
                r = subprocess.run(cmd + (["--ckpt"] if ck else []), capture_output=True, text=True, timeout=900)
                lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
                row = json.loads(lines[-1]) if lines else dict(method=m, batch=b, ckpt=ck, error=r.stderr[-400:])
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
