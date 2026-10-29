"""What does the ANE compute in a 1x1 conv (= matmul)? Accumulator width and range, output rounding.
Each row of X is one probe vector, W is all ones (so a row's output is the row's sum, every product exact);
the shapes are large enough that Core ML places the op on the ANE (checked with MLComputePlan)."""
import sys
from anelib import *

M, K, N = 4096, 2560, 512


def run_rows(rows, cu="ne", cast32=False, Wcol=None, name="arith"):
    X = np.zeros((M, K))
    for i, r in enumerate(rows):
        X[i, :len(r)] = r
    W = np.ones((K, N)) if Wcol is None else np.repeat(Wcol[:, None], N, 1)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, M), dtype=F16)], opset_version=ct.target.macOS15)
    def prog(x):
        y = mb.conv(x=x, weight=wconst(W.T.reshape(N, K, 1, 1), None))
        return mb.cast(x=y, dtype="fp32") if cast32 else y
    pkg, mc = save_compile(convert(prog, cu), f"{name}_{cu}_{cast32}")
    pl = [o[1] for o in plan(mc, cu) if o[0].endswith("conv")]
    m = ct.models.MLModel(pkg, compute_units=CU[cu])
    out = m.predict({"x": to_chw(X).astype(np.float16)})
    R = from_chw(list(out.values())[0]).astype(np.float64)
    return pl, R[:len(rows), 0], (X @ W)[:len(rows), 0]


P15 = 2.0 ** 15
PROBES = [
    ("2^10+1-2^10", [1024, 1, -1024]),
    ("2^11+1-2^11", [2048, 1, -2048]),
    ("2^12+1-2^12", [4096, 1, -4096]),
    ("2^13+1-2^13", [8192, 1, -8192]),
    ("2^14+1-2^14", [16384, 1, -16384]),
    ("2^15+1-2^15", [P15, 1, -P15]),
    ("1+2^14-2^14", [1, 16384, -16384]),
    ("2^14-2^14+1", [16384, -16384, 1]),
    ("2^15+2^15-2^15 (=2^15, partial 2^16)", [P15, P15, -P15]),
    ("4*2^15-4*2^15+3 (partial 2^17)", [P15] * 4 + [-P15] * 4 + [3]),
    ("2^15+2^15-2^15-2^15+1", [P15, P15, -P15, -P15, 1]),
    ("2047 = 2047", [2047]),
    ("2049 = 2049", [2049]),
    ("2048+1 (output 2049)", [2048, 1]),
    ("4097 as 4096+1", [4096, 1]),
    ("30001 as 30000+1", [30000, 1]),
    ("65504", [65504]),
    ("65504 as 32768+32736", [32768, 32736]),
    ("65519 as 32768+32751", [32768, 32751]),
    ("-65504", [-65504]),
    ("1000 ones", [1] * 1000),
    ("2049 ones", [1] * 2049),
    ("511 x 127 = 64897", [127] * 511),
]

if __name__ == "__main__":
    cus = sys.argv[1:] or ["ne", "cpu", "gpu"]
    for cu in cus:
        for cast32 in [False, True]:
            pl, got, want = run_rows([r for _, r in PROBES], cu, cast32)
            print(f"== {cu} cast32={cast32} plan {pl}")
            for (name, _), g, w in zip(PROBES, got, want):
                print(f"   {name:40s} want {w:9.0f} got {g:9.0f} {'' if g == w else '  <-- '}")
