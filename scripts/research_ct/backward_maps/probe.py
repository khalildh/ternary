import sys, time, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
from tern import intref_hybrid as IH
cfg = IH.Cfg(64, 64, 2, 2, 8, 1, 4, 32)
rng = np.random.default_rng(0)
V, D, NL, H, F, _, B, T = 64, 64, 2, 2, 8, 1, 4, 32
parts = [rng.normal(0, 0.05, V * D)]
for _ in range(NL):
    parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
              1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.02, F * F * D)]
parts.append(1 + rng.normal(0, 0.1, D))
par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
tr = IH.Trainer(cfg, par, seed=0, steps=100, warmup=5)
tok = rng.integers(0, V, (B*T,)); tgt = rng.integers(0, V, (B*T,))
t0=time.time(); i = tr.step(tok, tgt); print(time.time()-t0, {k:v for k,v in i.items() if k!='G'})
t0=time.time(); f = tr.forward(tok, tgt); print(time.time()-t0, f["loss"])
