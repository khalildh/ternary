"""The int8 (W8A8) path's accumulator: int32 or float32? Partial sums past 2^24 (127^2 * 1100 = 17.7M ..
127^2 * 3000 = 48M), then cancelled down to a small odd remainder. float32 accumulation loses the remainder's low
bits past 2^24; int32 keeps them."""
from anelib import *
from bench_py import prog_of

if __name__ == "__main__":
    M, K, N = 4096, 6400, 512
    W = np.full((K, N), 127, np.int64)
    rows, want = [], []
    X = np.zeros((M, K), np.int64)
    for i, h in enumerate([500, 1000, 1040, 1100, 1500, 2000, 3000, 3190]):
        for j, rem in enumerate([1, 3, 7]):
            r = 3 * i + j
            X[r, :h] = 127
            X[r, h:h + rem] = 1               # + 127 rem, while the partial is at 127^2 h
            X[r, h + rem:2 * h + rem] = -127
            rows.append((h, rem))
    want = X @ W
    pkg, mc = save_compile(convert(prog_of(M, K, N, W, "w8a8")), "acc32")
    print("plan", sorted({o[1] for o in plan(mc)}))
    m = ct.models.MLModel(pkg, compute_units=CU["ne"])
    r = from_chw(list(m.predict({"x": to_chw(X).astype(np.float16)}).values())[0]).astype(np.float64)
    for k, (h, rem) in enumerate(rows):
        print(f"partial 127^2*{h} = {127 * 127 * h:9d} (2^{np.log2(127 * 127 * h):.2f}) + {127 * rem}: "
              f"want {want[k, 0]} got {r[k, 0]:.0f} {'' if r[k, 0] == want[k, 0] else '<--'}")
