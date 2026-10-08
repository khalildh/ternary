"""Benchmark the data-parallel BitLinear step: uv run python -m tern.bench_dp [T] [reps]

One compiled program per shape: random ternary W (out x in), ternary errors E and int8
activations X for T tokens. Times one training step (dX = W^T E plus the integer trit update)
as bitlinear_backward_dp with 1..10 CPU workers and bitlinear_backward_dp_gpu (CPU workers +
the GPU as one more), against the single-threaded reference matvec_t + trit_update_fused.
Each figure is the best of `reps` steps after one warm-up step (step 1 has an extra
statistics pass). Machine load matters (see `uptime`): the figures are wall clock."""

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


def program(d, reps):
    lines = [f'let W = load_trits("{d}/w.npy")', f'let E = load_trits("{d}/e.npy")', f'let Ei = load_ints("{d}/ei.npy")',
             f'let X = load_ints("{d}/x.npy")', f'let s = load_ints("{d}/s.npy")', "let S = train_state(W, 1)",
             "let z = trit_update_fused(W, S, E, s, X, 2000, 100)",
             "fn best_ref(reps) {", "    let best = INT_MAX", "    let k = 0", "    while k < reps {",
             "        let t0 = clock_ns()", "        let dx = matvec_t(W, Ei)",
             "        let f = trit_update_fused(W, S, E, s, X, 2000, 100)",
             "        best = min(best, clock_ns() - t0)", "        k = k + 1", "    }", "    return best", "}",
             "fn best_dp(w, gpu, reps) {", "    let best = INT_MAX", "    let k = 0", "    while k < reps {",
             "        let t0 = clock_ns()",
             "        if gpu { let dx = bitlinear_backward_dp_gpu(W, S, E, s, X, 2000, 100, w) } else {"
             " let dx = bitlinear_backward_dp(W, S, E, s, X, 2000, 100, w) }",
             "        best = min(best, clock_ns() - t0)", "        k = k + 1", "    }", "    return best", "}",
             f"print(0, 0, best_ref({reps}))"]
    lines += [f"print({w}, 0, best_dp({w}, false, {reps}))" for w in WORKERS]
    lines += [f"print({w}, 1, best_dp({w}, true, {reps}))" for w in GPU_WORKERS]
    return "\n".join(lines) + "\n"


def main(T=512, reps=3):
    rng = np.random.default_rng(0)
    print(f"load: {os.getloadavg()[0]:.1f} {os.getloadavg()[1]:.1f} {os.getloadavg()[2]:.1f}, cpus {os.cpu_count()}")
    print(f"T = {T}; steps/s (ms per step); reference = single-threaded matvec_t + trit_update_fused\n")
    head = ["ref"] + [f"{w}" for w in WORKERS] + [f"{w}+gpu" for w in GPU_WORKERS]
    print("| out x in | " + " | ".join(head) + " |")
    print("|---|" + "---:|" * len(head))
    for out, n_in in SHAPES:
        with tempfile.TemporaryDirectory() as d:
            np.save(f"{d}/w.npy", rng.integers(-1, 2, (out, n_in)).astype(np.int8))
            e = rng.integers(-1, 2, (T, out)).astype(np.int8)
            np.save(f"{d}/e.npy", e)
            np.save(f"{d}/ei.npy", e.reshape(-1).astype(np.int64))
            np.save(f"{d}/x.npy", rng.integers(-128, 128, T * n_in).astype(np.int64))
            np.save(f"{d}/s.npy", np.ones(T, np.int64))
            exe = Path(d) / "bench"
            build(program(d, reps), exe)
            res = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
        ns = [int(line.split()[2]) for line in res.splitlines()]
        print(f"| {out}x{n_in} | " + " | ".join(f"{1e9 / v:.1f} ({v / 1e6:.0f})" for v in ns) + " |", flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
