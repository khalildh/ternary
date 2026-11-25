"""Step 2c's sweep, outside the circuit (docs/verified_selftrain.md "Step 2c: a loop that learns"):
intref_hybrid.Trainer (the spec the circuit is exact to) on fuzzer v3's TRAIN stream, plain training (no judge),
scored on TRAIN (a fixed sample) and DEV only: the sealed set is never read here.

    uv run python scripts/research_selftrain3/sweep.py --kind col,lsb,msb --N 100 --D 8,16 --F 4 --steps 40000 \
        --seeds 2 --out docs/results/verified_selftrain/step2c/sweep1.json

A job is kind:N:mask:D:F:H:NL:steps:lr_mult:wfrac:seed. Python: it drives the Python spec (tern/intref_hybrid.py),
which tern cannot load.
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
from tfs import selftrain3_spec as S3  # noqa: E402

TRAIN_SAMPLE = 2000


def run(job):
    kind, N, mask, D, F, H, NL, steps, lrm, wfrac, seed, npts = job
    fmt = S3.Fmt(N=N, kind=kind, mask=mask)
    sp = S3.split(N)
    trs = sp['train'][:TRAIN_SAMPLE]
    warm = max(1, int(steps * wfrac))
    tr = CM.make(fmt, D, F, H, NL, seed, steps, warm, lr=int(HY.LR * lrm))
    t0 = time.time()
    pts = sorted({steps * (i + 1) // npts for i in range(npts)})
    curve, n = [], 0
    for p in pts:
        CM.train_stream(tr, fmt, sp['train'], seed, n, p - n)
        n = p
        a, d = CM.score(tr, fmt, trs), CM.score(tr, fmt, sp['dev'])
        curve.append(dict(step=p, train_acc=a['correct'], train_nats=a['nats'], dev_acc=d['correct'],
                          dev_nats=d['nats'], dev_digit=d['digit_acc']))
    return dict(fmt=fmt.name(), kind=kind, N=N, mask=mask, D=D, F=F, H=H, NL=NL, steps=steps, seed=seed,
                lr_mult=lrm, warmup=warm, n_train=len(trs), n_dev=len(sp['dev']), curve=curve,
                sec=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', default='col')
    ap.add_argument('--N', default='100')
    ap.add_argument('--mask', default='1')
    ap.add_argument('--D', default='8,16')
    ap.add_argument('--F', default='4')
    ap.add_argument('--H', default='2')
    ap.add_argument('--NL', default='1')
    ap.add_argument('--steps', default='40000')
    ap.add_argument('--lr', default='1')
    ap.add_argument('--wfrac', default='0.05')
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--points', type=int, default=4)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    ints = lambda s: [int(x) for x in s.split(',')]  # noqa: E731
    flts = lambda s: [float(x) for x in s.split(',')]  # noqa: E731
    jobs = [(k, N, m, D, F, H, NL, st, lr, wf, s, a.points) for k, N, m, D, F, H, NL, st, lr, wf, s in
            itertools.product(a.kind.split(','), ints(a.N), ints(a.mask), ints(a.D), ints(a.F), ints(a.H),
                              ints(a.NL), ints(a.steps), flts(a.lr), flts(a.wfrac),
                              range(a.seed0, a.seed0 + a.seeds))]
    res = []
    with Pool(a.procs) as p:
        for r in p.imap_unordered(run, jobs):
            c = r['curve'][-1]
            print(f"{r['fmt']} D{r['D']} F{r['F']} H{r['H']} L{r['NL']} st{r['steps']} lr{r['lr_mult']} "
                  f"w{r['warmup']} s{r['seed']}: train {c['train_acc']}/{r['n_train']} dev {c['dev_acc']}/{r['n_dev']}"
                  f" dev_nats {c['dev_nats']:.2f} digit {c['dev_digit']:.3f} curve "
                  f"{[x['dev_acc'] for x in r['curve']]} ({r['sec']:.0f}s)", flush=True)
            res.append(r)
    res.sort(key=lambda r: (r['fmt'], r['D'], r['F'], r['H'], r['NL'], r['steps'], r['lr_mult'], r['seed']))
    base = {}
    for k, N, m in itertools.product(a.kind.split(','), ints(a.N), ints(a.mask)):
        fmt = S3.Fmt(N=N, kind=k, mask=m)
        sp = S3.split(N)
        base[fmt.name()] = dict(dev=S3.baselines(fmt, sp['train'], sp['dev']))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(dict(args=vars(a), baselines=base, runs=res), f, indent=1)


if __name__ == '__main__':
    main()
