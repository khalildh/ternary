"""Benchmark the GPU (Metal) ternary matmul against the CPU NEON kernel.

    uv run python -m tern.bench_metal [--reps 5] [--shapes 768x768,2048x768,768x2048] [--tokens 1,16,512]

For each shape (rows x cols) and token count T, a compiled tern program times
matmul_cpu / matmul_gpu / matmul_t_cpu / matmul_t_gpu (us per call, including
dispatch and synchronization for the GPU) and checks GPU == CPU bit for bit. Each
cell is "fastest single call / mean per call", the best of --reps runs. The GPU is
shared: other processes using it (e.g. MLX training) slow the GPU numbers down, the
mean far more than the fastest call; contending processes are listed.
"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .compiler import build

def contention():
    r = subprocess.run(["pgrep", "-fl", "phase2|phase0"], capture_output=True, text=True)
    return [line for line in r.stdout.splitlines() if line.strip()]


def run(rows, cols, T, reps, tmp):
    d = Path(tmp)
    rng = np.random.default_rng(rows * 31 + cols * 7 + T)
    np.save(d / "w.npy", rng.integers(-1, 2, (rows, cols)).astype(np.int8))
    np.save(d / "x.npy", rng.integers(-128, 128, T * cols).astype(np.int64))
    np.save(d / "e.npy", rng.integers(-128, 128, T * rows).astype(np.int64))
    n = max(3, min(200, int(2e8 // (rows * cols * T))))
    src = f"""
let w = load_trits("{d}/w.npy")
let x = load_ints("{d}/x.npy")
let e = load_ints("{d}/e.npy")
fn time(which, n) {{
    let i = 0
    let best = INT_MAX
    let total = 0
    while i < n {{
        let t0 = clock_ns()
        if which == 0 {{ matmul_cpu(w, x) }} else {{ if which == 1 {{ matmul_gpu(w, x) }} else {{
            if which == 2 {{ matmul_t_cpu(w, e) }} else {{ matmul_t_gpu(w, e) }} }} }}
        let dt = clock_ns() - t0
        best = min(best, dt)
        total = total + dt
        i = i + 1
    }}
    print(best, total / n)
}}
save_ints("{d}/a.npy", matmul_cpu(w, x))
save_ints("{d}/b.npy", matmul_gpu(w, x))
save_ints("{d}/c.npy", matmul_t_cpu(w, e))
save_ints("{d}/d.npy", matmul_t_gpu(w, e))
time(0, {n})
time(1, {n})
time(2, {n})
time(3, {n})
"""
    build(src, d / "bench")
    best = None
    for _ in range(reps):
        out = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(d / "bench")], capture_output=True,
                             text=True, check=True, env=os.environ).stdout
        t = [int(v) / 1000 for v in out.split()]
        best = t if best is None else [min(a, b) for a, b in zip(best, t)]
    exact = (np.array_equal(np.load(d / "a.npy"), np.load(d / "b.npy"))
             and np.array_equal(np.load(d / "c.npy"), np.load(d / "d.npy")))
    return best, exact


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--shapes", default="768x768,2048x768,768x2048")
    p.add_argument("--tokens", default="1,16,512")
    a = p.parse_args()
    busy = contention()
    print("GPU contention:", "; ".join(busy) if busy else "none seen")
    print("us per call, fastest / mean; speedup = cpu / gpu on the fastest call")
    print(f"{'shape':>10} {'T':>4} | {'W X cpu':>15} {'W X gpu':>15} {'speedup':>7} | "
          f"{'W^T E cpu':>15} {'W^T E gpu':>15} {'speedup':>7} | exact")
    for shape in a.shapes.split(","):
        rows, cols = map(int, shape.split("x"))
        for T in map(int, a.tokens.split(",")):
            with tempfile.TemporaryDirectory() as tmp:
                t, exact = run(rows, cols, T, a.reps, tmp)
            cell = [f"{t[2 * i]:7.0f} / {t[2 * i + 1]:5.0f}" for i in range(4)]
            print(f"{shape:>10} {T:>4} | {cell[0]:>15} {cell[1]:>15} {t[0] / t[2]:6.2f}x | "
                  f"{cell[2]:>15} {cell[3]:>15} {t[4] / t[6]:6.2f}x | {exact}")


if __name__ == "__main__":
    main()
