"""Where Core ML's planner stops sending a GEMM to the CPU: MLComputePlan's preferred device per M (rows) for the
model's projection shapes, the W8A8 conv and the score matmul."""
from anelib import *
from bench_py import prog_of
from probe_scores import prog_scores

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for (K, N) in [(768, 2304), (768, 768), (768, 160)]:
        W = rng.integers(-8, 9, (K, N))
        row = []
        for M in [1, 8, 32, 64, 128, 256, 512, 1024]:
            pkg, mc = save_compile(convert(prog_of(M, K, N, W, "w8a8")), f"thr_{M}_{K}_{N}")
            row.append(f"M={M}: {[o[1] for o in plan(mc) if o[0].endswith('conv')][0]}")
        print(f"w8a8 conv K={K} N={N}: " + ", ".join(row), flush=True)
    row = []
    for (Hh, Tq, Tk) in [(1, 1, 1024), (8, 1, 4096), (8, 16, 1024), (8, 64, 1024), (1, 256, 256), (1, 512, 512),
                         (1, 1024, 1024), (8, 128, 1024)]:
        pkg, mc = save_compile(convert(prog_scores(Hh, Tq, Tk)), f"thr_s_{Hh}_{Tq}_{Tk}")
        row.append(f"{Hh}x{Tq}x{Tk}: {[o[1] for o in plan(mc) if o[0].endswith('matmul')][0]}")
    print("scores matmul H x Tq x Tk: " + ", ".join(row))
