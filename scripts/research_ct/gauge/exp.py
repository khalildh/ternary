"""Structured W_xy variants on the integer hybrid spec (monkeypatched trainer state after each step); scratch only."""
import sys, time, json, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
from tern import intref_hybrid as IH
variant, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
V, D, NL, H, F, KVQ, Bb, T = 64, 64, 2, 2, 8, 1, 8, 32
cfg = IH.Cfg(V, D, NL, H, F, KVQ, Bb, T)
rng = np.random.default_rng(seed)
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

# the structures, imposed on the int16 master P (and row scales e) of every layer's W_xy after each step
perm = np.arange(F)[::-1]; sgn = np.where(np.arange(F) % 2 == 0, 1, -1)       # S: a fixed signed permutation
mask = np.zeros((2 * F, D), np.int64)                                          # block-diagonal: row i sees half (i % 2)
for i in range(2 * F):
    mask[i, (i % 2) * (D // 2):(i % 2 + 1) * (D // 2)] = 1
maskG = np.zeros((2 * F, D), np.int64)                                         # sparse: a fixed random D/4 per row
for i in range(2 * F):
    maskG[i, np.random.default_rng(500 + i).choice(D, D // 4, replace=False)] = 1
def impose():
    for l in range(NL):
        st = tr.st[f"{l}.xy"]
        if variant == "tied":           # P_y = S P_x
            st.P[F:] = sgn[:, None] * st.P[perm]; st.e[F:] = st.e[perm]
        elif variant == "block":
            st.P *= mask
        elif variant == "sparse4":
            st.P *= maskG
impose()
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
    impose()
    if (s + 1) % (steps // 4) == 0:
        log.append((s + 1, *evaluate()))
print(json.dumps({"variant": variant, "seed": seed, "log": log, "sec": time.time() - t0, "sat": int(i["sat"])}))
