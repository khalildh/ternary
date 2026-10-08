"""Benchmark the backward kernels against the forward matvec: uv run python -m tern.bench_train

Builds one tern program that calls train_bench (tern/rt_train.c) per kernel and shape; each
figure is the best of 5 batches of >= 1 ms, single-threaded, inputs packed outside the timing. GOPS counts
2 * out * in * T (a multiply-accumulate is 2 ops, as for float GEMMs)."""

import subprocess
import sys
import tempfile
from pathlib import Path

from .compiler import build

OPS = {0: "forward W x (matvec_batch)", 1: "dx: W^T copy + fwd kernel", 2: "dx: matvec_t (walk)",
       3: "dW: outer_acc, ternary e, int8 x", 4: "dW: outer_acc, int16 s*x (4 digits)",
       5: "dW: outer_acc8 int8 e (SDOT, multiplies)", 6: "fused outer_acc + update",
       7: "unfused outer_acc + trit_update"}
SHAPES = [(768, 768), (2048, 768), (768, 2048)]  # (out, in)
TOKENS = [1, 16, 512]


def main(ops=tuple(OPS)):
    cases = [(op, o, i, t) for (o, i) in SHAPES for t in TOKENS for op in ops]
    lines = []
    for op, o, i, t in cases:
        iters = 5
        lines.append(f"print({op}, {o}, {i}, {t}, train_bench({op}, {o}, {i}, {t}, {iters}))")
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "bench"
        build("\n".join(lines) + "\n", exe)
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    print(f"| kernel | out x in | T | ns / call | GOPS |")
    print("|---|---|---|---:|---:|")
    for line in out.splitlines():
        op, o, i, t, ns = map(int, line.split())
        gops = 2 * o * i * t / ns
        print(f"| {OPS[op]} | {o}x{i} | {t} | {ns:,} | {gops:.1f} |")


if __name__ == "__main__":
    main(tuple(int(a) for a in sys.argv[1:]) or tuple(OPS))
