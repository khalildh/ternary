"""Benchmark the data-parallel BitLinear step: uv run python -m tern.bench_dp [T] [reps]

One compiled program per shape: random ternary W (out x in, ptrit), ternary errors E and int8 activations X
for T tokens. Times one training step (dX = E W and G from bitlinear_grad_dp, then the tern trit update
examples/trit_update.tern `update`) with 1..10 CPU workers and bitlinear_grad_dp_gpu (CPU workers + the GPU as
one more), against the same step with tensor ops (dX = E @ W, G = E^T @ (s X): the multicore kernels,
TERN_THREADS) and the same update. Each figure is the median of `reps` steps after one warm-up step (step 1
has an extra statistics pass). Machine load matters (see `uptime`): the figures are wall clock."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .compiler import build

SHAPES = [(768, 768), (2048, 768), (768, 2048), (2048, 2048)]  # (out, in)
WORKERS = list(range(1, 11))
GPU_WORKERS = [1, 4, 8]
EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

PROGRAM = """import trit_update as U
let d = args()[0]
let reps = parse_int(args()[1])
let W = load_tensor(d + "/w.npy", "ptrit", 2)
let E = load_tensor(d + "/e.npy", "trit", 2)
let X = load_tensor(d + "/x.npy", "int8", 2)
let s = load_tensor(d + "/s.npy", "int64", 1)
let S = U.state(W, 1)
let T = shape(E)[0]

fn median(v: ints) -> int {
    let l = []
    for x in v { push(l, x) }
    sort(l)
    return l[len(l) / 2]
}
fn grad(w, gpu) {
    if gpu { return bitlinear_grad_dp_gpu(W, E, s, X, w) }
    return bitlinear_grad_dp(W, E, s, X, w)
}
fn step(w, gpu) {
    if w == 0 {   # the reference: tensor ops
        let dx = E @ W
        let f = U.update(W, S, transpose(E) @ (cast(X, "int64") * reshape(s, [T, 1])), 2000, 100)
    } else {
        let f = U.update(W, S, grad(w, gpu).g, 2000, 100)
    }
}
fn bench(w, gpu) -> int {
    let ts = ints_zeros(reps)
    for k in 0..reps {
        let t0 = clock_ns()
        step(w, gpu)
        ts[k] = clock_ns() - t0
    }
    return median(ts)
}
step(0, false)
"""


def program():
    lines = [PROGRAM, "print(0, 0, bench(0, false))"]
    lines += [f"print({w}, 0, bench({w}, false))" for w in WORKERS]
    lines += [f"print({w}, 1, bench({w}, true))" for w in GPU_WORKERS]
    return "\n".join(lines) + "\n"


def main(T=512, reps=10):
    rng = np.random.default_rng(0)
    print(f"load: {os.getloadavg()[0]:.1f} {os.getloadavg()[1]:.1f} {os.getloadavg()[2]:.1f}, cpus {os.cpu_count()}")
    print(f"T = {T}; steps/s (ms per step); reference = tensor ops (E @ W, E^T @ (s X)) + the same update\n")
    head = ["ref"] + [f"{w}" for w in WORKERS] + [f"{w}+gpu" for w in GPU_WORKERS]
    print("| out x in | " + " | ".join(head) + " |")
    print("|---|" + "---:|" * len(head))
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / "bench"
        build(program(), exe, str(EXAMPLES / "bench_dp.tern"))
        for out, n_in in SHAPES:
            np.save(f"{d}/w.npy", rng.integers(-1, 2, (out, n_in)).astype(np.int8))
            np.save(f"{d}/e.npy", rng.integers(-1, 2, (T, out)).astype(np.int8))
            np.save(f"{d}/x.npy", rng.integers(-128, 128, (T, n_in)).astype(np.int8))
            np.save(f"{d}/s.npy", np.ones(T, np.int64))
            res = subprocess.run([str(exe), d, str(reps)], capture_output=True, text=True, check=True).stdout
            ns = [int(line.split()[2]) for line in res.splitlines()]
            print(f"| {out}x{n_in} | " + " | ".join(f"{1e9 / v:.1f} ({v / 1e6:.1f})" for v in ns) + " |", flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
