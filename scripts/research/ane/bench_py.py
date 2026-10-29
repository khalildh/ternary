"""ANE matmul throughput through coremltools' predict (includes Python's fp16 conversions and copies):
x (M, K) @ W (K, N) as a 1x1 conv, fp16 weights / int8 weights / int8 weights and int8 activations (W8A8)."""
import sys
from anelib import *


def prog_of(M, K, N, W, mode):
    Wt = W.T.reshape(N, K, 1, 1)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, M), dtype=F16)], opset_version=ct.target.macOS15)
    def prog(x):
        if mode == "w8a8":
            q = mb.quantize(input=x, scale=np.float16(1), zero_point=np.int8(0), output_dtype="int8")
            x = mb.dequantize(input=q, scale=np.float16(1), zero_point=np.int8(0))
        w = wconst(Wt, None if mode == "fp16" else "int8")
        return mb.conv(x=x, weight=w)
    return prog


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    shapes = [(4096, 768, 2304), (4096, 768, 768), (4096, 6400, 768), (16384, 768, 2304)]
    for (M, K, N) in shapes:
        W = rng.integers(-8, 9, (K, N))
        X = rng.integers(-8, 9, (M, K))
        xin = to_chw(X).astype(np.float16)
        for mode in ["fp16", "w8", "w8a8"]:
            pkg, mc = save_compile(convert(prog_of(M, K, N, W, mode)), f"bench_{mode}_{M}_{K}_{N}")
            pl = sorted({o[1] for o in plan(mc)})
            m = ct.models.MLModel(pkg, compute_units=CU["ne"])
            f = lambda: m.predict({"x": xin})
            t = timeit(f, 5)
            print(f"M={M:6d} K={K:5d} N={N:5d} {mode:5s} plan {pl}: {t*1e3:8.2f} ms  "
                  f"{M*K*N/t/1e12:6.2f} TMAC/s", flush=True)
