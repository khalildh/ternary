"""The ANE's int8 path (W8A8: activations quantized to int8 in the graph, int8 weights): does it accumulate
in integers (exact past 2^15) and what comes out? Rows of X are probes against one W column pattern."""
import sys
from anelib import *

M, K, N = 4096, 2560, 512


def model_int8(W, act8=True, cast32=False):
    Wt = W.T.reshape(N, K, 1, 1)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, M), dtype=F16)], opset_version=ct.target.macOS15)
    def prog(x):
        if act8:
            q = mb.quantize(input=x, scale=np.float16(1), zero_point=np.int8(0), output_dtype="int8")
            x = mb.dequantize(input=q, scale=np.float16(1), zero_point=np.int8(0))
        w = mb.constexpr_blockwise_shift_scale(data=Wt.astype(np.int8), scale=np.ones((1, 1, 1, 1), np.float16))
        y = mb.conv(x=x, weight=w)
        return mb.cast(x=y, dtype="fp32") if cast32 else y
    return prog


def run(rows, W, name, act8=True, cast32=False, cu="ne"):
    X = np.zeros((M, K))
    for i, r in enumerate(rows):
        X[i, :len(r)] = r
    pkg, mc = save_compile(convert(model_int8(W, act8, cast32), cu), name)
    pl = [(o[0], o[1]) for o in plan(mc, cu)]
    m = ct.models.MLModel(pkg, compute_units=CU[cu])
    out = m.predict({"x": to_chw(X).astype(np.float16)})
    R = from_chw(list(out.values())[0]).astype(np.float64)
    return pl, R[:len(rows)], (X @ W)[:len(rows)]


if __name__ == "__main__":
    W = np.ones((K, N))
    W[:, 1] = 127                      # column 1: every product x * 127
    W[:, 2] = -1
    rows = [
        ("127,127,1,-127,-127 (x127: partial 32258*127)", [127, 127, 1, -127, -127]),
        ("[127]*3,-127*3,+1", [127] * 3 + [-127] * 3 + [1]),
        ("16 x 127 (2032; x127 = 258064)", [127] * 16),
        ("17 x 127 (2159)", [127] * 17),
        ("1 then 2047 ones", [1] * 2048),
        ("2048+1", [1] * 2049),
        ("300 x 127 - 300 x 127 + 1", [127] * 300 + [-127] * 300 + [1]),
    ]
    for act8 in [True, False]:
        for cast32 in [False, True]:
            pl, got, want = run([r for _, r in rows], W, f"int8_{act8}_{cast32}", act8, cast32)
            print(f"== act8={act8} cast32={cast32} plan {pl}")
            for (name, _), g, w in zip(rows, got, want):
                print(f"   {name:46s} " + "  ".join(
                    f"c{j}: want {w[j]:9.0f} got {g[j]:9.0f}{'' if g[j] == w[j] else ' <--'}" for j in range(3)))
