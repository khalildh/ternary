"""Benchmark the backward kernels against the forward matvec: uv run python -m tern.bench_train

Builds one tern program that calls train_bench (tern/rt_train.c) per kernel and shape; each
figure is the best of 5 batches of >= 1 ms, inputs packed outside the timing. GOPS counts
2 * out * in * T (a multiply-accumulate is 2 ops, as for float GEMMs).

  uv run python -m tern.bench_train [ops...] [--threads 1,10] [--runs 3]

--threads runs the program once per TERN_THREADS value (default: 1 and the default thread
count) and adds a speedup column; --runs repeats each and keeps the best figure (the machine
may be shared)."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from .compiler import build

OPS = {0: "forward W x (matvec_batch)", 1: "dx: W^T copy + fwd kernel", 2: "dx: matvec_t (walk)",
       3: "dW: outer_acc, ternary e, int8 x", 4: "dW: outer_acc, int16 s*x (4 digits)",
       5: "dW: outer_acc8 int8 e (SDOT, multiplies)", 6: "fused outer_acc + update",
       7: "unfused outer_acc + trit_update"}
SHAPES = [(768, 768), (2048, 768), (768, 2048)]  # (out, in)
TOKENS = [1, 16, 512]


def default_threads():
    out = subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True).stdout
    return int(out.strip() or os.cpu_count() or 1)


def main(ops=tuple(OPS), threads=None, runs=1):
    threads = threads or [1, default_threads()]
    cases = [(op, o, i, t) for (o, i) in SHAPES for t in TOKENS for op in ops]
    lines = [f"print({op}, {o}, {i}, {t}, train_bench({op}, {o}, {i}, {t}, 5))" for op, o, i, t in cases]
    best = {}  # (threads, case) -> ns
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "bench"
        build("\n".join(lines) + "\n", exe)
        for _ in range(runs):
            for n in threads:
                env = dict(os.environ, TERN_THREADS=str(n))
                out = subprocess.run([str(exe)], capture_output=True, text=True, check=True, env=env).stdout
                for line in out.splitlines():
                    op, o, i, t, ns = map(int, line.split())
                    key = (n, (op, o, i, t))
                    best[key] = min(best.get(key, ns), ns)
    head = " | ".join(f"ns / call ({n} thr) | GOPS" for n in threads)
    print(f"| kernel | out x in | T | {head} |" + (" speedup |" if len(threads) > 1 else ""))
    print("|---|---|---|" + "---:|---:|" * len(threads) + ("---:|" if len(threads) > 1 else ""))
    for case in cases:
        op, o, i, t = case
        cells = " | ".join(f"{best[(n, case)]:,} | {2 * o * i * t / best[(n, case)]:.1f}" for n in threads)
        sp = f" {best[(threads[0], case)] / best[(threads[-1], case)]:.2f}x |" if len(threads) > 1 else ""
        print(f"| {OPS[op]} | {o}x{i} | {t} | {cells} |{sp}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ops", nargs="*", type=int)
    ap.add_argument("--threads", type=lambda s: [int(v) for v in s.split(",")])
    ap.add_argument("--runs", type=int, default=1)
    a = ap.parse_args()
    main(tuple(a.ops) or tuple(OPS), a.threads, a.runs)
