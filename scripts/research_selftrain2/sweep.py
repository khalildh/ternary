"""Step 2b's shape sweep, outside the circuit (docs/verified_selftrain.md "Step 2b"): intref_hybrid.Trainer (the spec
the circuit is exact to) on fuzzer v2's TRAIN stream, scored on TRAIN and DEV only (the sealed set is not read here).

    uv run python scripts/research_selftrain2/sweep.py --K 4,5,8 --D 4,8,16 --F 2,4 --steps 1000,4000 --seeds 3 \
        --out docs/results/verified_selftrain/sweep.json

Python: it drives the Python spec (tern/intref_hybrid.py), which tern cannot load.
"""
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
import common as CM  # noqa: E402

from tern import intref_hybrid as HY  # noqa: E402
from tfs import selftrain2_spec as S2  # noqa: E402


def run(job):
    K, D, F, H, steps, seed, lrm, wfrac = job
    sp = S2.split(K)
    warm = max(1, int(steps * wfrac))
    cfg, tr = CM.make(K, D, F, H, seed, steps, warm, lr=HY.LR * lrm)
    t0 = time.time()
    pts = sorted({steps // 4, steps // 2, steps})
    curve, n = [], 0
    for p in pts:
        CM.train_stream(tr, K, sp['train'], seed, n, p - n)
        n = p
        tr_s, dv = CM.score(tr, K, sp['train']), CM.score(tr, K, sp['dev'])
        curve.append(dict(step=p, train_acc=tr_s['correct'], train_nats=tr_s['nats'], dev_acc=dv['correct'],
                          dev_nats=dv['nats'], dev_pred=dv['pred']))
    return dict(K=K, D=D, F=F, H=H, steps=steps, seed=seed, lr_mult=lrm, warmup=warm, n_train=len(sp['train']),
                n_dev=len(sp['dev']), curve=curve, sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--K', default='4,5,8')
    ap.add_argument('--D', default='4,8,16')
    ap.add_argument('--F', default='2,4')
    ap.add_argument('--H', type=int, default=2)
    ap.add_argument('--steps', default='1000,4000')
    ap.add_argument('--lr', default='1')
    ap.add_argument('--wfrac', type=float, default=0.05)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    ints = lambda s: [int(x) for x in s.split(',')]  # noqa: E731
    jobs = [(K, D, F, a.H, st, s, lr, a.wfrac) for K, D, F, st, lr, s in
            itertools.product(ints(a.K), ints(a.D), ints(a.F), ints(a.steps), ints(a.lr),
                                                     range(a.seed0, a.seed0 + a.seeds))]
    with Pool(a.procs) as p:
        res = []
        for r in p.imap_unordered(run, jobs):
            c = r['curve'][-1]
            print(f"K{r['K']} D{r['D']} F{r['F']} st{r['steps']} lr{r['lr_mult']} s{r['seed']}: train "
                  f"{c['train_acc']}/{r['n_train']} dev {c['dev_acc']}/{r['n_dev']} dev_nats {c['dev_nats']:.2f} "
                  f"({r['sec']:.0f}s)", flush=True)
            res.append(r)
    res.sort(key=lambda r: (r['K'], r['D'], r['F'], r['steps'], r['lr_mult'], r['seed']))
    base = {K: dict(dev=S2.baselines(K, S2.split(K)['train'], S2.split(K)['dev']),
                    train=S2.baselines(K, S2.split(K)['train'], S2.split(K)['train'])) for K in ints(a.K)}
    with open(a.out, 'w') as f:
        json.dump(dict(args=vars(a), baselines=base, runs=res), f, indent=1)


if __name__ == '__main__':
    main()
