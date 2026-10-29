"""Cheaper backward maps on the integer hybrid spec (tern/intref_hybrid.py), monkeypatched; scratch only."""
import sys, time, json, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
from tern import intref_hybrid as IH
from tern import intref_bwd as B
variant, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
V, D, NL, H, F, KVQ, Bb, T = 64, 64, 2, 2, 8, 1, 8, 32
cfg = IH.Cfg(V, D, NL, H, F, KVQ, Bb, T)
rng = np.random.default_rng(seed)
# data: order-1 Markov chain (4 successors per token) for the first half of each window, then the first half repeated
succ = np.random.default_rng(1000).integers(0, V, (V, 4))
def window(r):
    h = [r.integers(V)]
    for _ in range(T // 2):
        h.append(succ[h[-1], r.integers(4)])
    w = h[:T // 2 + 1] + h[1:T // 2 + 1]
    return np.array(w[:T + 1])
def batch(r):
    ws = np.stack([window(r) for _ in range(Bb)])
    return ws[:, :-1].reshape(-1), ws[:, 1:].reshape(-1)
parts = [rng.normal(0, 0.05, V * D)]
for _ in range(NL):
    parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
              1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.02, F * F * D)]
parts.append(1 + rng.normal(0, 0.1, D))
par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
tr = IH.Trainer(cfg, par, seed=seed, steps=steps, warmup=max(1, steps // 20))
srng = np.random.default_rng(seed + 77)

def sr_rows(x, L, axis):
    """unbiased stochastic rounding of x (int64) to L levels per row (axis=-1) / column (axis=0) of max|x|; dequantized."""
    x = np.asarray(x, np.float64)
    m = np.maximum(np.abs(x).max(axis=axis, keepdims=True), 1)
    v = np.abs(x) * L / m
    q = np.floor(v) + (srng.random(x.shape) < (v - np.floor(v)))
    return np.rint(np.sign(x) * q * m / L).astype(np.int64)

orig_dw, orig_dx, orig_attn = IH.lin_dw, IH.lin_dx, IH.attn_bwd
if variant == "dw_t3":      # ternary unbiased SR errors per output channel for dW
    IH.lin_dw = lambda dY, a, X8, A, s, c, cube_sqd=0: orig_dw(
        sr_rows(np.asarray(dY, np.int64) * np.asarray(a, np.int64)[:, None], 1, 0) // np.maximum(np.asarray(a, np.int64)[:, None], 1),
        a, X8, A, s, c, cube_sqd)
if variant == "dw_thresh":  # deterministic thresholded ternary error codes, no per-token magnitudes (dw_variants' thresh)
    def dw_thresh(dY, a, X8, A, s, c, cube_sqd=0):
        u = np.asarray(dY, np.int64) * np.asarray(a, np.int64)[:, None]
        code = np.sign(u) * (np.abs(u) > 0.5 * np.abs(u).mean())
        big = 1 << 20
        return orig_dw(code * big, np.ones_like(np.asarray(a)), X8, A, s, c, cube_sqd)
    IH.lin_dw = dw_thresh
if variant == "dx_t3":      # ternary unbiased SR errors per token for dX (all linears, head, cube)
    IH.lin_dx = lambda dY, e, W8, s, c, cube_sqd=0: orig_dx(sr_rows(dY, 1, -1), e, W8, s, c, cube_sqd)
if variant in ("attn_q8", "attn_t3"):   # narrow dO into attention's backward (per row SR)
    L = 127 if variant == "attn_q8" else 1
    IH.attn_bwd = lambda q, k, v, dO, c: orig_attn(q, k, v, sr_rows(dO, L, -1), c)

r_eval = np.random.default_rng(999)
ev = [batch(r_eval) for _ in range(8)]
def evaluate():
    ls = np.stack([np.asarray(tr.forward(t, g)["loss"], np.float64).reshape(Bb, T) for t, g in ev]) / 65536
    return float(ls.mean()), float(ls[:, :, :T // 2].mean()), float(ls[:, :, T // 2:].mean())
log = []
t0 = time.time()
for s in range(steps):
    tok, tgt = batch(rng)
    i = tr.step(tok, tgt)
    if (s + 1) % (steps // 4) == 0:
        log.append((s + 1, *evaluate()))
print(json.dumps({"variant": variant, "seed": seed, "log": log, "sec": time.time() - t0, "sat": int(i["sat"])}))
