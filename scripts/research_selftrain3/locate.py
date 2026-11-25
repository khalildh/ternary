"""Find the first tick where step 2c's circuit and its reference loop differ, from a tick both reached equal
(docs/verified_selftrain.md "Step 2c", exactness): the reference runs to tick n0, the circuit starts from the
reference's state there, then both tick in lockstep until the first state that differs; prints the names and values
that differ and the window trained on.

    uv run python scripts/research_selftrain3/locate.py --model-seed 20 --n0 48000 --ticks 2000

Python: it drives the Python lowering, its C evaluator and the Python spec.
"""
import argparse
import json
import time

import numpy as np

from tfs import selftrain3 as L3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-seed', type=int, default=20)
    ap.add_argument('--n0', type=int, default=48000)
    ap.add_argument('--ticks', type=int, default=2000)
    ap.add_argument('--steps', type=int, default=80000)
    ap.add_argument('--warmup', type=int, default=4000)
    ap.add_argument('--g-max', type=int, default=1 << 24, help="the gains' domain (Q16; run 1: 2^20 = 1048576)")
    ap.add_argument('--scan', type=int, default=0, help='1: the reference only: the first tick whose candidate state '
                    'leaves the circuit\'s declared domain (tfs/reglu_hybrid.ports), and the max |gain| per 2000 ticks')
    ap.add_argument('--score-at', type=int, default=0, help='N: the reference to tick N, its candidate scored on DEV '
                    'and SEALED (the report: a checkpoint the loop adopted)')
    ap.add_argument('--out')
    a = ap.parse_args()
    lc = L3.LoopConfig(N=100, kind='colr', D=8, F=4, H=2, steps=a.steps, warmup=a.warmup, g_max=a.g_max)
    if a.scan:
        return scan(lc, a)
    if a.score_at:
        from tfs import selftrain3_judge as J
        ref = L3.RefInstance(lc, L3.new_trainer(lc, a.model_seed), 0)
        for _ in range(a.score_at):
            ref.tick()
        ts = L3.trainer_part(ref.state(), 'cand')
        out = dict(model_seed=a.model_seed, tick=a.score_at, cand_t=int(ts['t']),
                   dev=J.brief(J.dev_score(lc, ts)), **J.report(lc, ts))
        print(json.dumps(out), flush=True)
        if a.out:
            json.dump(out, open(a.out, 'w'), indent=1)
        return
    t0 = time.time()
    lp = L3.Loop(lc)
    ref = L3.RefInstance(lc, L3.new_trainer(lc, a.model_seed), 0)
    for _ in range(a.n0):
        ref.tick()
    print(f'reference at tick {a.n0} ({time.time() - t0:.0f}s)', flush=True)
    x = lp.flat(ref.state())
    out = dict(model_seed=a.model_seed, n0=a.n0, first=None)
    for k in range(a.ticks):
        prev = ref.state()
        ref.tick()
        x, _ = lp.tick_flat(x)
        cs, rs = lp.unflat(x), ref.state()
        bad = L3.compare(rs, cs)
        if bad or int(cs['dom']):
            det = {}
            for nm in bad[:12]:
                r_, c_ = np.asarray(rs[nm]).reshape(-1), np.asarray(cs[nm]).reshape(-1)
                idx = np.nonzero(r_ != c_)[0][:6]
                det[nm] = dict(idx=idx.tolist(), ref=r_[idx].tolist(), circ=c_[idx].tolist())
            out['first'] = dict(tick=a.n0 + k, names=bad, dom=int(cs['dom']), detail=det,
                                window=dict(tok=prev['tok'].tolist(), tgt=prev['tgt'].tolist()),
                                cand_t=int(prev['cand.t']))
            print(json.dumps(out['first'], default=int), flush=True)
            break
    else:
        print(f'no difference over ticks {a.n0}..{a.n0 + a.ticks}', flush=True)
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1, default=int)


def scan(lc, a):
    from tfs import reglu_hybrid as RH
    bounds = {n: (lo, hi) for n, _, lo, hi in RH.ports(lc.hybrid) if n not in ('dom',) + RH.BATCH}
    gains = lc.hybrid.gains()
    ref = L3.RefInstance(lc, L3.new_trainer(lc, a.model_seed), 0)
    out = dict(model_seed=a.model_seed, first_exit=None, exits=0, gain_max=[])
    gm = 0
    for k in range(a.ticks):
        ref.tick()
        if k % 50 and out['first_exit'] is not None:
            continue
        ts = RH.trainer_state(lc.hybrid, ref.cand)
        gm = max([gm] + [int(abs(ts[f'{g}.P']).max()) for g in gains])
        bad = [n for n, (lo, hi) in bounds.items() if (ts[n] < lo).any() or (ts[n] > hi).any()]
        if bad and out['first_exit'] is None:
            out['first_exit'] = dict(tick=k + 1, cand_t=int(ts['t']), names=bad,
                                     values={n: [int(ts[n].min()), int(ts[n].max())] for n in bad})
            print(json.dumps(out['first_exit']), flush=True)
        if (k + 1) % 2000 == 0:
            out['gain_max'].append(gm)
            gm = 0
    print(json.dumps(dict(model_seed=a.model_seed, gain_max_per_round=out['gain_max'])), flush=True)
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
