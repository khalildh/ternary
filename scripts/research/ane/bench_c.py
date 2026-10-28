"""Builds the benchmark models (coremltools) and times them through the C shim (bench_ane.c): the ANE's
throughput without Python's conversions. Prints one row per model and compute unit."""
import subprocess, sys
from anelib import *
from bench_py import prog_of
from probe_scores import prog_scores

BENCH = os.path.join(OUT, "bench_ane")


def build_tools():
    shim = os.path.join(ROOT, "examples", "ane", "ane_shim.m")
    lib = os.path.join(OUT, "libane_shim.dylib")
    subprocess.run(["clang", "-fobjc-arc", "-dynamiclib", "-O2", "-framework", "Foundation", "-framework", "CoreML",
                    "-framework", "CoreVideo", "-o", lib, shim], check=True)
    subprocess.run(["clang", "-O2", "-o", BENCH, os.path.join(os.path.dirname(__file__), "bench_ane.c"), lib,
                    f"-Wl,-rpath,{OUT}"], check=True)


def time_c(mc, units=0, runs=20, surf=1):
    r = subprocess.run([BENCH, mc, str(units), str(runs), str(surf)], capture_output=True, text=True)
    if r.returncode:
        return None, r.stderr.strip()
    return float(r.stdout.split()[0]), r.stdout.strip()


if __name__ == "__main__":
    build_tools()
    rng = np.random.default_rng(0)
    which = sys.argv[1:] or ["gemm", "scores"]
    if "gemm" in which:
        for (M, K, N) in [(512, 768, 2304), (2048, 768, 2304), (4096, 768, 2304), (16384, 768, 2304),
                          (4096, 768, 768), (4096, 768, 160), (4096, 6400, 768), (1, 768, 2304), (8, 768, 2304)]:
            W = rng.integers(-8, 9, (K, N))
            for mode in ["fp16", "w8a8"]:
                pkg, mc = save_compile(convert(prog_of(M, K, N, W, mode)), f"cb_{mode}_{M}_{K}_{N}")
                pl = sorted({o[1] for o in plan(mc)})
                for surf in [1, 0]:
                    t, s = time_c(mc, 0, 20 if M >= 512 else 200, surf)
                    print(f"gemm M={M:6d} K={K:5d} N={N:5d} {mode:5s} {pl} surf={surf}: "
                          + (f"{t*1e3:8.3f} ms {M*K*N/t/1e12:6.2f} TMAC/s" if t else s), flush=True)
    if "pieces" in which or "quick" in which:
        # the checked 4-piece scheme in one call: x's two base-16 digits stacked along the rows (2M), W's two
        # along the outputs (2N): 4x the MACs of the M x K x N product it stands for
        shapes = [(4096, 768, 2304), (8192, 768, 2304), (4096, 768, 768), (4096, 768, 160)]
        for (M, K, N) in shapes[:1] if "quick" in which else shapes:
            W = rng.integers(-8, 9, (K, 2 * N))
            pkg, mc = save_compile(convert(prog_of(2 * M, K, 2 * N, W, "w8a8")), f"cp_{M}_{K}_{N}")
            pl = sorted({o[1] for o in plan(mc)})
            t, s = time_c(mc, 0, 20, 1)
            print(f"pieces M={M:6d} K={K:5d} N={N:5d} (call {2*M}x{K}x{2*N}) {pl}: "
                  + (f"{t*1e3:8.3f} ms, {M*K*N/t/1e12:6.2f} TMAC/s of the exact product" if t else s), flush=True)
    if "quick" in which:
        W = rng.integers(-8, 9, (768, 2304))
        pkg, mc = save_compile(convert(prog_of(16384, 768, 2304, W, "w8a8")), "cq_w8a8")
        t, s = time_c(mc, 0, 20, 1)
        print(f"gemm 16384x768x2304 w8a8: {t*1e3:8.3f} ms {16384*768*2304/t/1e12:6.2f} TMAC/s", flush=True)
        pkg, mc = save_compile(convert(prog_scores(8, 1024, 4096)), "cq_scores")
        t, s = time_c(mc, 0, 10, 1)
        print(f"scores 8x1024x4096: {t*1e3:8.3f} ms {8*1024*4096*96/t/1e12:6.2f} TMAC/s", flush=True)
    if "scores" in which:
        for (Hh, Tq, Tk) in [(8, 512, 2048), (8, 1024, 4096), (4, 2048, 8192), (1, 4096, 16384), (8, 256, 8192)]:
            pkg, mc = save_compile(convert(prog_scores(Hh, Tq, Tk)), f"cs_{Hh}_{Tq}_{Tk}")
            pl = sorted({o[1] for o in plan(mc)})
            for surf in [1, 0]:
                t, s = time_c(mc, 0, 10, surf)
                print(f"scores H={Hh} Tq={Tq} Tk={Tk} {pl} surf={surf}: "
                      + (f"{t*1e3:8.3f} ms {Hh*Tq*Tk*96/t/1e12:6.2f} TMAC/s {Hh*Tq*Tk*2/t/1e9:6.1f} GB/s out" if t else s),
                      flush=True)
