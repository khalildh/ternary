"""Random and adversarial integer GEMMs on the ANE against exact numpy products: is the per-element check
"finite and |r| <= 2047 => r is the true integer" sound, for the fp16 path and the int8 (W8A8) path?
X (M, K) and W (K, N) are int8 (|v| <= 127) from several distributions; rows 0..7 are adversarial (380 products
+127 * 127, then 380 of -127 * 127, then 127 (r + 1): partial sums up to 6.1M, a result <= 1016)."""
import sys
from anelib import *
from bench_py import prog_of

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    M, K, N = 4096, 768, 768
    for dist in ["uniform127", "digits8", "gauss30"]:
        if dist == "uniform127":
            X = rng.integers(-127, 128, (M, K)); W = rng.integers(-127, 128, (K, N))
        elif dist == "digits8":
            X = rng.integers(-8, 9, (M, K)); W = rng.integers(-8, 9, (K, N))
        else:
            X = np.clip(np.rint(rng.normal(0, 30, (M, K))), -127, 127)
            W = np.clip(np.rint(rng.normal(0, 30, (K, N))), -127, 127)
        X = X.astype(np.int64); W = W.astype(np.int64)
        W[:, 0] = 127                       # adversarial column
        h = K // 2 - 4
        for r in range(8):
            X[r, :h] = 127
            X[r, h:2 * h] = -127
            X[r, 2 * h:] = 0
            X[r, 2 * h] = r + 1             # y = 127 (r + 1) after partial sums up to 127^2 h = 6.1M
        want = X @ W
        for mode in ["fp16", "w8a8"]:
            pkg, mc = save_compile(convert(prog_of(M, K, N, W, mode)), f"rand_{dist}_{mode}")
            pl = sorted({o[1] for o in plan(mc)})
            m = ct.models.MLModel(pkg, compute_units=CU["ne"])
            r = from_chw(list(m.predict({"x": to_chw(X).astype(np.float16)}).values())[0]).astype(np.float64)
            claim = np.isfinite(r) & (np.abs(r) <= 2047)
            wrong_claimed = int((claim & (r != want)).sum())
            true_small = np.abs(want) <= 2047
            print(f"{dist:10s} {mode:5s} {pl}: |y|<=2047 true {true_small.mean():.4f}, claimed {claim.mean():.4f}, "
                  f"claimed but wrong {wrong_claimed}, true-small but not exact {int((true_small & (r != want)).sum())}, "
                  f"adversarial rows exact {bool(np.all(r[:8, 0] == want[:8, 0]))} (want {want[:8, 0].tolist()[:3]}.. got {r[:8, 0].tolist()[:3]}..)",
                  flush=True)
