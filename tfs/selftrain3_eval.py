"""Runs of step 2c's loop (docs/verified_selftrain.md, "Step 2c: a loop that learns"; tfs/selftrain3.py, the judge
tfs/selftrain3_judge.py).

    run       the loop with the judge on one backend: `circuit` (the ReGLU program on its C evaluator) or `ref` (the
              reference composed from the spec). The candidate (stream 0) trains continuously; at every checkpoint
              (R ticks) the judge scores it against cur on dev; on a selection pass the confirmation replicates (fresh
              streams, from cur) are started if there are none and caught up to the candidate's step count; they
              persist until the next adoption (ticked only when a confirmation needs them: the same states as
              ticking them beside the candidate). Each round's state hashes are logged, so two runs, one per
              backend, are compared round by round (`compare`).
    compare   two `run` logs: every state hash of every round equal, the same decisions
    lockstep  both backends side by side, every state compared after every tick and after every host write

    uv run python -m tfs.selftrain3_eval run --backend circuit --model-seed 20 --out final_circuit_s20.json

Python, not tern: it drives the Python lowering, its C evaluator and the Python spec.
"""
import argparse
import copy
import json
import resource
import time
from pathlib import Path

import numpy as np

from . import selftrain3 as L3
from . import selftrain3_judge as J
from . import selftrain3_spec as S3


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1 << 20)


def lc_of(a):
    return L3.LoopConfig(N=a.N, kind=a.kind, mask=a.mask, R=a.R, D=a.D, F=a.F, H=a.H, steps=a.steps,
                         warmup=a.warmup, lr_mult=a.lr_mult, g_max=a.g_max)


# ---------------------------------------------------------------- backends: one instance each


class RefInst:
    def __init__(self, lc, cur, inst):
        self.r = L3.RefInstance(lc, cur, inst)

    def ticks(self, k):
        return [self.r.tick() for _ in range(k)]

    def state(self):
        return self.r.state()

    def adopt(self):
        self.r.cur = copy.deepcopy(self.r.cand)

    def replicate(self, inst):
        """a fresh instance on stream inst whose candidate starts from this instance's cur (empty buffer)."""
        o = RefInst.__new__(RefInst)
        o.r = L3.RefInstance(self.r.lc, self.r.cur, inst)
        return o


class CircInst:
    def __init__(self, lp, lc, cur, inst):
        self.lp, self.lc = lp, lc
        self.x = lp.flat(L3.initial_state(lc, cur, inst))
        lay = lp.in_layout
        self.pairs = [((a, b), lay['cur.' + n[5:]][:2]) for n, (a, b, *_) in lay.items() if n.startswith('cand.')]

    def ticks(self, k):
        out = []
        for _ in range(k):
            self.x, task = self.lp.tick_flat(self.x)
            out.append(tuple(int(v) for v in task))
        return out

    def state(self):
        return self.lp.unflat(self.x)

    def adopt(self):
        x = self.x.copy()
        for (a, b), (c, d) in self.pairs:
            x[c:d] = self.x[a:b]
        self.x = x

    def replicate(self, inst):
        o = CircInst.__new__(CircInst)
        o.lp, o.lc, o.pairs = self.lp, self.lc, self.pairs
        s = {k: np.array(v) for k, v in self.lp.unflat(self.x).items()}
        for k in list(s):
            if k.startswith('cur.'):
                s['cand.' + k[4:]] = s[k].copy()
        T = self.lc.fmt.T
        s.update(n=np.array(0), full=np.array(0), inst=np.array(inst), dom=np.array(0), tok=np.zeros(T, np.int64),
                 tgt=np.zeros(T, np.int64))
        o.x = self.lp.flat(s)
        return o


def make_inst(backend, lp, lc, cur, inst):
    return RefInst(lc, cur, inst) if backend == 'ref' else CircInst(lp, lc, cur, inst)


# ---------------------------------------------------------------- the loop with the judge


class DomainExit(RuntimeError):
    """a state left the circuit's declared domain: the circuit would clamp it (dom > 0) and stop being the spec's
    trainer, so the run is not exact and stops."""


def check_domain(lc, st, where):
    """dom = 0 and every value inside the ports' bounds (the reference computes no dom: the bounds are checked)."""
    ex = L3.domain_exits(lc, st)
    if int(st['dom']) or ex:
        raise DomainExit(f'{where}: dom {int(st["dom"])}, outside the domain: {ex}')


def run_loop(lc, backend, rounds, model_seed, lp=None, report_every=5, log=print, sealed=True, strict=True):
    cur0 = L3.new_trainer(lc, model_seed)
    main = make_inst(backend, lp, lc, cur0, 0)
    pinned = J.pins(lc)
    ledger = J.Ledger()
    res = dict(config=lc.as_dict(), backend=backend, model_seed=model_seed, pins=pinned, rounds=[], reports=[],
               dom_max=0)
    sp = S3.split(lc.N)

    def rep_of(ts):
        out = dict(dev=J.brief(J.dev_score(lc, ts)))
        if sealed:
            out.update(J.report(lc, ts))
        return out
    res['initial'] = rep_of(L3.trainer_part(main.state(), 'cur'))
    t0 = time.time()
    adopted, reps, nsets, rep_ticks = 0, None, 0, 0
    for rnd in range(rounds):
        J.check_pins(lc, pinned)
        main.ticks(lc.R)
        st = main.state()
        res['dom_max'] = max(res['dom_max'], int(st['dom']))
        if strict:                                # dom > 0 or a value outside the domain: a hard failure
            check_domain(lc, st, f'round {rnd}')
        cur = J.dev_score(lc, L3.trainer_part(st, 'cur'))
        cand = J.dev_score(lc, L3.trainer_part(st, 'cand'))
        ok, det = J.select(cur, cand)
        e = dict(round=rnd, judge_version=J.JUDGE_VERSION, **pinned, cur=dict(correct=cur['correct'],
                 loss_q16=cur['loss_q16']), cand=dict(correct=cand['correct'], loss_q16=cand['loss_q16']),
                 cand_t=int(st['cand.t']), cur_t=int(st['cur.t']), selected=ok, **det,
                 state_hash=J.state_hash(st), cur_hash=J.state_hash(st, 'cur'))
        adopt = False
        if ok:
            if reps is None:                       # fresh streams, from cur
                streams = J.confirm_streams(nsets)
                nsets += 1
                reps = [main.replicate(s) for s in streams]
                e['replicates_started'] = dict(streams=streams, steps_since_cur=int(st['cand.t']) - int(st['cur.t']))
            for r in reps:                         # caught up to the candidate's steps (lazily: they matter only here)
                rs = r.state()
                k = int(st['cand.t']) - int(rs['cand.t']) + (1 - int(rs['full']))   # (a fresh one's first tick
                r.ticks(k)                                                          # only fills the buffer)
                rep_ticks += k
            rsts = [r.state() for r in reps]
            res['dom_max'] = max([res['dom_max']] + [int(s['dom']) for s in rsts])
            if strict:
                for s in rsts:
                    check_domain(lc, s, f'round {rnd}, replicate stream {int(s["inst"])}')
            assert all(int(s['cand.t']) == int(st['cand.t']) for s in rsts)
            rsc = [J.dev_score(lc, L3.trainer_part(s, 'cand')) for s in rsts]
            adopt, cdet = J.confirm(cur, cand, rsc)
            e.update(cdet, replicate_streams=[int(s['inst']) for s in rsts],
                     replicate_hashes=[J.state_hash(s) for s in rsts])
        e['adopt'] = adopt
        if adopt:
            main.adopt()
            adopted += 1
            reps = None
            e['write'] = dict(what='cur.* := cand.*', new_cur_hash=J.state_hash(main.state(), 'cur'))
        ent = ledger.add(**e)
        res['rounds'].append(ent)
        log(f"round {rnd}: t {e['cand_t']} cur {cur['correct']} cand {cand['correct']} (+{det['fixed']} "
            f"-{det['broke']}, bar {det['bar'] * cur['n']:.1f}) sel {ok} conf {e.get('confirm_gains')} adopt {adopt}"
            f" ({time.time() - t0:.0f}s)", flush=True)
        if (rnd + 1) % report_every == 0 or rnd == rounds - 1:
            st = main.state()
            cs = L3.trainer_part(st, 'cur')
            rep = dict(round=rnd, adoptions=adopted, cur_t=int(cs['t']), cur=rep_of(cs))
            if rnd == rounds - 1:                 # the candidate = plain training of the same seed and stream
                rep['cand'] = rep_of(L3.trainer_part(st, 'cand'))
                rep['cand_t'] = int(st['cand.t'])
            res['reports'].append(rep)
            c = rep['cur']
            log(f"[report r{rnd}] cur.t {rep['cur_t']} dev {c['dev']['correct']}/{c['dev']['n']}"
                + (f" sealed {c['sealed']['correct']}/{c['sealed']['n']}" if sealed else ''), flush=True)
    res.update(adoptions=adopted, ledger_ok=J.Ledger.check(ledger.entries), ledger_head=ledger.head,
               run_s=round(time.time() - t0, 1), final=res['reports'][-1], main_ticks=rounds * lc.R,
               replicate_ticks=rep_ticks, n=dict(train=len(sp['train']), dev=len(sp['dev']),
                                                 sealed=len(sp['sealed'])))
    return res


# ---------------------------------------------------------------- lockstep exactness


def lockstep(lc, lp, rounds, model_seed, log=print):
    """Both backends tick by tick: every state compared after every tick and every host write; replicates started
    from cur on fresh streams and compared too. Writes are forced on some rounds (to exercise them)."""
    cur0 = L3.new_trainer(lc, model_seed)
    ref, cir = RefInst(lc, cur0, 0), CircInst(lp, lc, cur0, 0)
    out = dict(ticks=0, exact=0, mismatches=[], writes=0, dom_max=0, replicate_ticks=0)

    def cmp(r, c, where):
        bad = L3.compare(r.state(), c.state())
        out['ticks'] += 1
        out['exact'] += not bad
        if bad:
            out['mismatches'].append(dict(where=where, names=bad[:6]))
        out['dom_max'] = max(out['dom_max'], int(c.state()['dom']))

    for rnd in range(rounds):
        for _ in range(lc.R):
            tr, tc = ref.ticks(1), cir.ticks(1)
            if tr != tc:
                out['mismatches'].append(dict(round=rnd, task=(tr, tc)))
            cmp(ref, cir, (rnd, 'main'))
        rr, rc = ref.replicate(2000 + rnd), cir.replicate(2000 + rnd)
        cmp(rr, rc, (rnd, 'replicate start'))
        for _ in range(min(lc.R, 200) + 1):
            rr.ticks(1)
            rc.ticks(1)
            cmp(rr, rc, (rnd, 'replicate'))
            out['replicate_ticks'] += 1
        if rnd % 2 == 0:
            ref.adopt()
            cir.adopt()
            out['writes'] += 1
            cmp(ref, cir, (rnd, 'write'))
        log(f"lockstep round {rnd}: {out['exact']}/{out['ticks']} exact, writes {out['writes']}, dom {out['dom_max']}",
            flush=True)
    return out


# ---------------------------------------------------------------- commands


def build(lc):
    t0 = time.time()
    lp = L3.Loop(lc)
    from .reglu_learn import gate_kinds
    from .reglu_learn_eval import program_sha
    info = dict(gates=lp.gates, kinds=gate_kinds(lp.net), stages=lp.stage_counts(),
                state_values=len(lp.net.program['fw']), build_s=round(time.time() - t0, 1),
                program_sha256=program_sha(lp.net), build_peak_mb=peak_mb())
    x = lp.flat(L3.initial_state(lc, L3.new_trainer(lc, 0), 0))
    t1 = time.time()
    for _ in range(20):
        x, _ = lp.tick_flat(x)
    info['tick_ms'] = round(1000 * (time.time() - t1) / 20, 2)
    return lp, info


def run_cmd(a):
    lc = lc_of(a)
    lp, info = (build(lc) if a.backend == 'circuit' else (None, {}))
    print(json.dumps(info), flush=True)
    res = run_loop(lc, a.backend, a.rounds, a.model_seed, lp=lp, report_every=a.report_every, sealed=bool(a.sealed))
    sp = S3.split(a.N)
    res.update(build=info, peak_mb=peak_mb(), baselines=dict(dev=S3.baselines(lc.fmt, sp['train'], sp['dev']),
                                                             sealed=S3.baselines(lc.fmt, sp['train'], sp['sealed'])))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str) + '\n')
    print(json.dumps(dict(adoptions=res['adoptions'], final=res['final'], dom_max=res['dom_max'])), flush=True)


def compare_cmd(a):
    x, y = (json.loads(Path(p).read_text()) for p in (a.a, a.b))
    n = min(len(x['rounds']), len(y['rounds']))
    bad, hashes = [], 0
    for r in range(n):
        ex, ey = x['rounds'][r], y['rounds'][r]
        for k in ('state_hash', 'replicate_hashes', 'adopt', 'cur_hash', 'gain', 'confirm_gains'):
            if ex.get(k) != ey.get(k):
                bad.append((r, k))
        hashes += 1 + len(ex.get('replicate_hashes', []))
    out = dict(rounds=n, state_hashes_compared=hashes, mismatches=bad,
               ledger_heads_equal=x['ledger_head'] == y['ledger_head'] if n == len(x['rounds']) == len(y['rounds'])
               else None)
    print(json.dumps(out))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + '\n')


def lockstep_cmd(a):
    lc = lc_of(a)
    lp, info = build(lc)
    print(json.dumps(info), flush=True)
    res = dict(config=lc.as_dict(), build=info, seeds={})
    for s in a.model_seeds.split(','):
        res['seeds'][s] = lockstep(lc, lp, a.rounds, int(s))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'lockstep'):
        p = sub.add_parser(name)
        p.add_argument('--N', type=int, default=100)
        p.add_argument('--kind', default='colc')
        p.add_argument('--mask', type=int, default=1)
        p.add_argument('--D', type=int, default=8)
        p.add_argument('--F', type=int, default=4)
        p.add_argument('--H', type=int, default=2)
        p.add_argument('--R', type=int, default=2000)
        p.add_argument('--steps', type=int, default=40000)
        p.add_argument('--warmup', type=int, default=2000)
        p.add_argument('--lr-mult', type=float, default=1.0)
        p.add_argument('--rounds', type=int, default=20)
        p.add_argument('--model-seed', type=int, default=0)
        p.add_argument('--model-seeds', default='0,1')
        p.add_argument('--backend', default='circuit', choices=('circuit', 'ref'))
        p.add_argument('--report-every', type=int, default=5)
        p.add_argument('--sealed', type=int, default=1, help='0: do not score the sealed set (tuning runs)')
        p.add_argument('--g-max', type=int, default=1 << 24, help="the gains' domain (Q16; step 2c run 1 used 2^20)")
        p.add_argument('--out', required=True)
    p = sub.add_parser('compare')
    p.add_argument('a')
    p.add_argument('b')
    p.add_argument('--out')
    a = ap.parse_args()
    dict(run=run_cmd, lockstep=lockstep_cmd, compare=compare_cmd)[a.cmd](a)


if __name__ == '__main__':
    main()
