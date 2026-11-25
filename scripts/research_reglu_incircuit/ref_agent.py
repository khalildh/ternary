"""The tick schedule (tfs/reglu_tick_ref.py) against intref_hybrid.Trainer at the agent's shape (docs/reglu_incircuit_learn.md,
"Exactness"): k steps of identical ticks over the addressed memory vs k Trainer steps, every parameter and rule state
compared after every step. From a random model, or (--ckpt DIR) from a native checkpoint of examples/hybrid_int_train.tern
with its whole optimizer state (as tfs/reglu_selfimprove_ref.py loads step_06000). The batches are random tokens with
IGNORE targets and latent shift rows after block 2.

    uv run python scripts/research_reglu_incircuit/ref_agent.py [--ckpt DIR] [--steps 2] [--seed 10]

Python: the reference and the Trainer are Python specs."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from tern import intref_hybrid as H
from tfs import reglu_tick_ref as TR

I64 = np.int64


def load(cfg, step, sh):
    par = {}
    for n, _, _ in H.mat_names(cfg):
        par[n], par[n + '.e'] = np.load(step / f'{n}.npy').astype(I64), np.load(step / f'{n}.e.npy').astype(I64)
    for n in H.gain_names(cfg):
        par[n] = np.load(step / f'{n}.npy').astype(I64).reshape(-1)
    tr = H.Trainer(cfg, par, seed=sh.seed, steps=sh.steps, warmup=sh.warmup, lr=sh.lr)
    for n, st in tr.st.items():
        st.m = np.load(step / f'{n}.m.npy').astype(np.int16).reshape(st.P.shape)
        hi = np.load(step / f'{n}.r2hi.npy').astype(object).reshape(-1)
        lo = np.load(step / f'{n}.r2lo.npy').astype(object).reshape(-1)
        st.norm.r2 = [(int(h) << 62) + int(l_) for h, l_ in zip(hi, lo)]
        c, t = (int(v) for v in np.load(step / f'{n}.ct.npy').reshape(-1))
        st.norm.c, st.t = c, t
    tr.t = tr.st['E'].t
    return tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt')
    ap.add_argument('--steps', type=int, default=2)
    ap.add_argument('--seed', type=int, default=10)
    ap.add_argument('--kw', type=int, default=4)
    a = ap.parse_args()
    cfg = H.Cfg(85, 128, 4, 4, 8, 4, 16, 40)
    sh = TR.Shape(cfg, latent=1, kw=a.kw, steps=6200, warmup=20, lr=4294967, seed=a.seed)
    if a.ckpt:
        tr = load(cfg, Path(a.ckpt), sh)
    else:
        rng = np.random.default_rng(a.seed)
        par = {}
        for n, r, c in H.mat_names(cfg):
            par[n], par[n + '.e'] = H.quantize_rows(rng.normal(0, 0.5, (r, c)))
        for n in H.gain_names(cfg):
            par[n] = (1 << 16) + rng.integers(-4096, 4097, cfg.D)
        tr = H.Trainer(cfg, par, seed=sh.seed, steps=sh.steps, warmup=sh.warmup, lr=sh.lr)
    M = TR.init_memory(sh, tr)
    rng = np.random.default_rng(1000 + a.seed)
    out = dict(shape=[85, 128, 4, 4, 8, 4, 16, 40], ckpt=a.ckpt, ticks=sh.ticks, steps=[])
    for _ in range(a.steps):
        tok, tgt = rng.integers(0, 85, cfg.N), rng.integers(0, 85, cfg.N)
        tgt[rng.random(cfg.N) < 0.5] = H.IGNORE
        shift = rng.integers(-(1 << 20), 1 << 20, (cfg.N, 128)) * (rng.random((cfg.N, 1)) < 0.1)
        info = TR.trainer_step(sh, tr, tok, tgt, shift)
        TR.load_batch(M, tok, tgt, shift)
        t0 = time.time()
        TR.run_step(sh, M)
        out['steps'].append(dict(t=tr.t, gmul=int(info['gmul']), lr=int(info['lr']), differ=TR.differ(sh, M, tr),
                                 ref_s=round(time.time() - t0, 1)))
        print(json.dumps(out['steps'][-1]), flush=True)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
