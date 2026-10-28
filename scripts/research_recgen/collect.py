"""Exact integer activations of layers 2, 6, 10 of a next6 checkpoint on the pilot's held-out windows.

    run.sh scripts/research_recgen/collect.py [--step 317449] [--n 4096] [--subset dev]

Writes runs/recgen/acts_<step>[_<subset>].npz: windows (n, 64) token ids, split (n,) 0 = A (the judge reads it) /
1 = B (held out: explanations are scored on it), and per layer L: codes_L (n*64, 160) float16 (a^ = c8 ac / 2^32, the
l2-normalized code halves x | y) and heads_L (n*64, 8) float32 (|O_h|, each head's output norm before the output
projection, real units). --subset dev: only the first 1024 B windows (the development traces' fixed contexts).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as K  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--step", type=int, default=K.FINAL)
ap.add_argument("--n", type=int, default=4096)
ap.add_argument("--subset", default="")
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()

W = K.windows(a.n, seed=0)
split = (np.random.default_rng(1).random(a.n) < 0.3).astype(np.int8)       # ~30% held out (B)
idx = np.arange(a.n)
if a.subset == "dev":
    idx = np.nonzero(split == 1)[0][:1024]
W, split = W[idx], split[idx]
n = len(W)
ck = K.Ckpt(a.step, max(K.LAYERS) + 1)
F, H, D = ck.cfg.F, ck.cfg.H, ck.cfg.D
DH = D // H
codes = {l: np.zeros((n * K.WLEN, 2 * F), np.float16) for l in K.LAYERS}
heads = {l: np.zeros((n * K.WLEN, H), np.float32) for l in K.LAYERS}
t0 = time.time()
for b0 in range(0, n, a.batch):
    b1 = min(n, b0 + a.batch)
    out = ck.forward(W[b0:b1], K.LAYERS, want_heads=True)
    r0, r1 = b0 * K.WLEN, b1 * K.WLEN
    for l in K.LAYERS:
        codes[l][r0:r1] = out[l]["codes"]
        O = out[l]["O"].astype(np.float64).reshape(-1, H, DH) / 65536.0
        heads[l][r0:r1] = np.sqrt((O ** 2).sum(-1))
    if b0 % (a.batch * 32) == 0:
        el = time.time() - t0
        print(f"{b1}/{n} windows {el:.0f}s (eta {el / b1 * (n - b1):.0f}s) rss {K.rss_gb():.2f} GB", flush=True)
name = f"acts_{a.step}" + (f"_{a.subset}" if a.subset else "")
np.savez(K.OUT / f"{name}.npz", windows=W, split=split, idx=idx,
         **{f"codes_{l}": codes[l] for l in K.LAYERS}, **{f"heads_{l}": heads[l] for l in K.LAYERS})
print(f"wrote {K.OUT / name}.npz in {time.time() - t0:.0f}s, rss {K.rss_gb():.2f} GB")
