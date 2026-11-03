import sys, time, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
from tern import wcomp
for n in (256, 512, 1024):
    W = wcomp.random_trits(n, n, seed=0)
    for m in (("rsr", {}), ("cse", {}), ("rsr+cse", {"b": 4})):
        if n == 1024 and m[0] != "rsr": continue
        t = time.perf_counter(); p = wcomp.compile(W, m[0], **m[1]); dt = time.perf_counter() - t
        print(n, m[0], "adds/w %.3f" % (p.adds / n / n), "compile %.2fs" % dt, flush=True)
# flip experiment: rsr with fixed b; flips per step 0.07%
n = 512; W = wcomp.random_trits(n, n, seed=1); rng = np.random.default_rng(0)
p0 = wcomp.compile(W, "rsr", b=5)
for frac in (0.0004, 0.001):
    k = int(frac * n * n); idx = rng.choice(n * n, k, replace=False)
    W2 = W.copy().reshape(-1); W2[idx] = [rng.choice([v for v in (-1, 0, 1) if v != x]) for x in W2[idx]]
    W2 = W2.reshape(n, n)
    rows = len(set(idx // n)); blocks = len(set(zip(idx // n, (idx % n) // 5)))
    p1 = wcomp.compile(W2, "rsr", b=5)
    print(f"flips {k} ({frac:.2%}): rows touched {rows}/{n}, (row,block) terms touched {blocks}; rsr adds {p0.adds}->{p1.adds}")
