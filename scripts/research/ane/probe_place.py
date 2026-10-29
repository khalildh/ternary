"""Where does Core ML place a matmul / 1x1 conv, and is the result exact? (docs/ane.md "Access")"""
import sys
from anelib import *

rng = np.random.default_rng(0)
for (M, K, N) in [(256, 768, 768), (4096, 768, 768)]:
    W = rng.integers(-1, 2, (K, N))
    X = rng.integers(-2, 3, (M, K))
    for kind in ["matmul", "conv"]:
        for wq in [None, "int8"]:
            prog = matmul_const(M, K, N, W, wq) if kind == "matmul" else conv_const(M, K, N, W, wq)
            pkg, mc = save_compile(convert(prog), f"place_{kind}_{wq}_{M}")
            pl = [o for o in plan(mc) if o[0].endswith(("matmul", "conv"))]
            row = [f"{kind:6s} w={str(wq):5s} M={M}", f"plan {pl[0][1]} (supported {pl[0][2]})"]
            for cu in ["ne", "cpu", "gpu"]:
                mm = ct.models.MLModel(pkg, compute_units=CU[cu])
                xin = X if kind == "matmul" else to_chw(X)
                f = lambda: predict(mm, {"x": xin})
                t = timeit(f, 10)
                r = f()
                r = r if kind == "matmul" else from_chw(r)
                row.append(f"{cu} {t*1e3:.2f} ms {'exact' if np.array_equal(r, X @ W) else 'DIFF'}")
            print(" | ".join(row), flush=True)
