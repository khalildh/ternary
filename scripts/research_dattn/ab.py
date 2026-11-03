"""A/B of depth attention on the integer hybrid's spec trainer (tern/intref_hybrid.py), TinyStories."""
import argparse, json, time, numpy as np
from tern import intref_hybrid as IH
ap = argparse.ArgumentParser()
ap.add_argument("--data"); ap.add_argument("--out")
ap.add_argument("--dattn", type=int, default=0); ap.add_argument("--dmix", default="softmax")
ap.add_argument("--D", type=int, default=128); ap.add_argument("--NL", type=int, default=4)
ap.add_argument("--H", type=int, default=4); ap.add_argument("--F", type=int, default=24)
ap.add_argument("--B", type=int, default=8); ap.add_argument("--T", type=int, default=128)
ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--warmup", type=int, default=50)
ap.add_argument("--eval_every", type=int, default=250); ap.add_argument("--eval_tokens", type=int, default=65536)
ap.add_argument("--dquant", type=int, default=1)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--data_seed", type=int, default=7)
a = ap.parse_args()
V = 2048
cfg = IH.Cfg(V, a.D, a.NL, a.H, a.F, 4, a.B, a.T)
rng = np.random.default_rng(a.seed)      # examples/hybrid_model.tern init_params's distributions
D, F, NL = a.D, a.F, a.NL
os_ = 0.02 / np.sqrt(2 * NL)
parts = [rng.normal(0, 0.02, V * D)]
for _ in range(NL):
    parts += [np.ones(D), rng.normal(0, 0.02, 3 * D * D), rng.normal(0, os_, D * D), np.ones(D),
              rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, os_, F * F * D)]
parts.append(np.ones(D))
par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
tr = IH.Trainer(cfg, par, seed=a.seed, steps=a.steps, warmup=a.warmup, dattn=a.dattn, dmix=a.dmix)
train = np.fromfile(f"{a.data}/train.bin", np.uint16).astype(np.int64)
val = np.fromfile(f"{a.data}/val.bin", np.uint16).astype(np.int64)
tr.dquant = a.dquant
drng = np.random.default_rng(a.data_seed)
log = []
t0 = time.time(); run = []
for s in range(1, a.steps + 1):
    st = drng.integers(0, len(train) - a.T - 1, a.B)
    w = np.stack([train[i:i + a.T + 1] for i in st])
    info = tr.step(w[:, :-1].reshape(-1), w[:, 1:].reshape(-1))
    run.append(info["loss"] / info["n"] / 65536)
    if s % a.eval_every == 0 or s == a.steps:
        tot, n = tr.evaluate(val, a.eval_tokens)
        rec = dict(step=s, train=float(np.mean(run[-a.eval_every:])), val=tot / n / 65536, sec=time.time() - t0,
                   sat=info["sat"])
        log.append(rec); print(json.dumps(rec), flush=True)
json.dump(dict(args=vars(a), log=log), open(a.out, "w"))
