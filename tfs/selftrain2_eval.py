"""Runs of step 2b's loop (docs/verified_selftrain.md, "Step 2b: the hybrid in the loop"; tfs/selftrain2.py, the judge
tfs/selftrain2_judge.py).

    lockstep  the circuit and the reference loop side by side, every state of every instance compared after every
              tick and after every host write (exactness)
    run       the loop with the judge on one backend: `circuit` (the ReGLU program on its C evaluator) or `ref` (the
              reference composed from the spec). Each round's per-instance state hashes are logged, so two runs, one
              per backend, are compared round by round (`compare`): the whole learning run is checked for exactness
              without slowing the circuit run down
    compare   two `run` logs: every state hash of every round equal, the same decisions
    export    the program for wire_stark and the states of one round of real instances (R + 1 consecutive states
              with no host write between them), plus the tampered states

    uv run python -m tfs.selftrain2_eval run --backend circuit --rounds 160 --out docs/results/verified_selftrain/v2_s0.json

Python, not tern: it drives the Python lowering, its C evaluator and the Python spec.
"""
import argparse
import copy
import json
import resource
import time
from pathlib import Path

import numpy as np

from . import selftrain2 as L2
from . import selftrain2_judge as J
from . import selftrain2_spec as S2

SEL = 3            # selection instances (fuzz streams 0..SEL-1)


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1 << 20)


def lc_of(a):
    return L2.LoopConfig(K=a.K, R=a.R, D=a.D, F=a.F, steps=a.steps, warmup=a.warmup)


# ---------------------------------------------------------------- backends: one instance each


class RefInst:
    def __init__(self, lc, cur, inst):
        self.r = L2.RefInstance(lc, cur, inst)

    def ticks(self, k):
        return [self.r.tick() for _ in range(k)]

    def state(self):
        return self.r.state()

    def set_cur(self, other):
        self.r.cur = copy.deepcopy(other.r.cand)


class CircInst:
    def __init__(self, lp, lc, cur, inst):
        s = L2.initial_state(lc, cur, inst)
        self.lp, self.x = lp, lp.flat(s)
        self.cand = [(a, b) for n, (a, b, *_) in lp.in_layout.items() if n.startswith('cand.')]
        self.cur = [(lp.in_layout['cur.' + n[5:]][0], lp.in_layout['cur.' + n[5:]][1])
                    for n, (a, b, *_) in lp.in_layout.items() if n.startswith('cand.')]

    def ticks(self, k):
        out = []
        for _ in range(k):
            self.x, task = self.lp.tick_flat(self.x)
            out.append(tuple(int(v) for v in task))
        return out

    def state(self):
        return self.lp.unflat(self.x)

    def set_cur(self, other):
        x = self.x.copy()
        for (a, b), (c, d) in zip(self.cand, self.cur):
            x[c:d] = other.x[a:b]
        self.x = x


def make_inst(backend, lp, lc, cur, inst):
    return RefInst(lc, cur, inst) if backend == 'ref' else CircInst(lp, lc, cur, inst)


# ---------------------------------------------------------------- the loop with the judge


def run_loop(lc, backend, rounds, model_seed, lp=None, report_every=10, log=print, sealed=True):
    cur0 = L2.new_trainer(lc, model_seed)
    sel = [make_inst(backend, lp, lc, cur0, i) for i in range(SEL)]
    pinned = J.pins(lc)
    ledger = J.Ledger()
    st0 = sel[0].state()
    res = dict(config=lc.as_dict(), backend=backend, model_seed=model_seed, pins=pinned, rounds=[], reports=[],
               dom_max=0)
    rep_of = (lambda ts: J.report(lc, ts)) if sealed else (lambda ts: dict(sealed=dict(correct=-1, n=0, nats=-1.0),
                                                                                train=J.score_tasks(lc, ts, S2.split(lc.K)['train'])))
    res['initial'] = dict(dev=J.dev_score(lc, L2.trainer_part(st0, 'cur')), **rep_of(L2.trainer_part(st0, 'cur')))
    t0 = time.time()
    adopted = 0
    for rnd in range(rounds):
        J.check_pins(lc, pinned)
        for s in sel:
            s.ticks(lc.R)
        sts = [s.state() for s in sel]
        res['dom_max'] = max([res['dom_max']] + [int(s['dom']) for s in sts])
        cur = J.dev_score(lc, L2.trainer_part(sts[0], 'cur'))
        cands = [J.dev_score(lc, L2.trainer_part(s, 'cand')) for s in sts]
        ok, det = J.select(cur, cands)
        e = dict(round=rnd, judge_version=J.JUDGE_VERSION, **pinned, cur=dict(loss_q16=cur['loss_q16'],
                 correct=cur['correct']), cands=[dict(loss_q16=c['loss_q16'], correct=c['correct']) for c in cands],
                 selected=ok, **det, state_hashes=[J.state_hash(s) for s in sts], cur_hash=J.state_hash(sts[0], 'cur'),
                 cand_t=int(sts[0]['cand.t']))
        adopt = False
        if ok:
            cs = J.confirm_streams(rnd)
            conf = []
            for c in cs:
                ci = _confirm_inst(backend, lp, lc, sel[0], c)
                ci.ticks(lc.R + 1)
                cst = ci.state()
                res['dom_max'] = max(res['dom_max'], int(cst['dom']))
                conf.append(J.dev_score(lc, L2.trainer_part(cst, 'cand')))
                e.setdefault('confirm_hashes', []).append(J.state_hash(cst))
            adopt, cdet = J.confirm(cur, conf)
            e.update(cdet, confirm_streams=cs)
        e['adopt'] = adopt
        if adopt:
            for s in sel[1:]:
                s.set_cur(sel[0])
            sel[0].set_cur(sel[0])
            adopted += 1
            e['write'] = dict(what=f'cur.* := cand.* of instance {J.ADOPT_INSTANCE}',
                              new_cur_hash=J.state_hash(sel[0].state(), 'cur'))
        ent = ledger.add(**e)
        if (rnd + 1) % report_every == 0 or rnd == rounds - 1:
            cs = L2.trainer_part(sel[0].state(), 'cur')
            rep = dict(round=rnd, adoptions=adopted, cur_t=int(cs['t']), dev=J.dev_score(lc, cs), **rep_of(cs))
            res['reports'].append(rep)
            log(f"[report r{rnd}] cur.t {rep['cur_t']} dev {rep['dev']['correct']}/{rep['dev']['n']} "
                f"{rep['dev']['nats']:.3f}  sealed {rep['sealed']['correct']}/{rep['sealed']['n']} "
                f"{rep['sealed']['nats']:.3f}  train {rep['train']['correct']}/{rep['train']['n']}", flush=True)
        res['rounds'].append(ent)
        log(f"round {rnd}: cur {cur['loss_q16']} ({cur['correct']}/{cur['n']}) cands {[c['loss_q16'] for c in cands]}"
            f" mean {det['mean']:.0f} bar {det['bar']:.0f} sel {ok} conf {e.get('confirm_gain_q16')} adopt {adopt}"
            f" ({time.time() - t0:.0f}s)", flush=True)
    res['adoptions'] = adopted
    res['ledger_ok'] = J.Ledger.check(ledger.entries)
    res['ledger_head'] = ledger.head
    res['run_s'] = round(time.time() - t0, 1)
    res['final'] = res['reports'][-1]
    return res


def _confirm_inst(backend, lp, lc, src, inst):
    """A fresh instance on stream inst from the current weights of src, set to run one whole round: phase R - 1 and
    an empty buffer, so its first tick only fuzzes and the next R ticks train R steps from cur."""
    if backend == 'ref':
        ci = RefInst.__new__(RefInst)
        ci.r = L2.RefInstance(lc, src.r.cur, inst)
        ci.r.phase = lc.R - 1
        return ci
    ci = CircInst.__new__(CircInst)
    ci.lp, ci.cand, ci.cur = lp, src.cand, src.cur
    s = lp.unflat(src.x)
    s = {k: np.array(v) for k, v in s.items()}
    for k in list(s):
        if k.startswith('cur.'):
            s['cand.' + k[4:]] = s[k].copy()
    s.update(n=np.array(0), phase=np.array(lc.R - 1), full=np.array(0), inst=np.array(inst), dom=np.array(0),
             tok=np.zeros(3, np.int64), tgt=np.zeros(3, np.int64))
    ci.x = lp.flat(s)
    return ci


# ---------------------------------------------------------------- lockstep exactness


def lockstep(lc, lp, rounds, model_seed, log=print):
    """Both backends tick by tick: every state compared after every tick and every host write. The judge decides on
    the reference's states (they are equal)."""
    cur0 = L2.new_trainer(lc, model_seed)
    ref = [RefInst(lc, cur0, i) for i in range(SEL)]
    cir = [CircInst(lp, lc, cur0, i) for i in range(SEL)]
    out = dict(ticks=0, exact=0, mismatches=[], writes=0, dom_max=0, confirm_ticks=0)

    def cmp(r, c, where):
        bad = L2.compare(r.state(), c.state())
        out['ticks'] += 1
        out['exact'] += not bad
        if bad:
            out['mismatches'].append(dict(where=where, names=bad[:6]))
        out['dom_max'] = max(out['dom_max'], int(c.state()['dom']))

    for rnd in range(rounds):
        for _ in range(lc.R):
            for i in range(SEL):
                tr, tc = ref[i].ticks(1), cir[i].ticks(1)
                if tr != tc:
                    out['mismatches'].append(dict(round=rnd, inst=i, task=(tr, tc)))
                cmp(ref[i], cir[i], (rnd, i))
        sts = [r.state() for r in ref]
        cur = J.dev_score(lc, L2.trainer_part(sts[0], 'cur'))
        cands = [J.dev_score(lc, L2.trainer_part(s, 'cand')) for s in sts]
        ok, _ = J.select(cur, cands)
        if rnd % 2 == 0 or ok:              # the confirmation path: fresh streams, compared tick by tick
            cr, cc = _confirm_inst('ref', None, lc, ref[0], 2000 + rnd), _confirm_inst('circuit', lp, lc, cir[0],
                                                                                        2000 + rnd)
            for _ in range(lc.R + 1):
                cr.ticks(1)
                cc.ticks(1)
                cmp(cr, cc, (rnd, 'confirm'))
                out['confirm_ticks'] += 1
        if ok or rnd % 3 == 1:              # the host's write (also forced on some rounds, to exercise it)
            for g in (ref, cir):
                for s in g[1:]:
                    s.set_cur(g[0])
                g[0].set_cur(g[0])
            out['writes'] += 1
            for i in range(SEL):
                cmp(ref[i], cir[i], (rnd, i, 'write'))
        log(f"lockstep round {rnd}: {out['exact']}/{out['ticks']} exact, writes {out['writes']}, dom {out['dom_max']}",
            flush=True)
    return out


# ---------------------------------------------------------------- commands


def build(lc):
    t0 = time.time()
    lp = L2.Loop(lc)
    from .reglu_learn import gate_kinds
    from .reglu_learn_eval import program_sha
    info = dict(gates=lp.gates, kinds=gate_kinds(lp.net), stages=lp.stage_counts(),
                state_values=len(lp.net.program['fw']), build_s=round(time.time() - t0, 1),
                program_sha256=program_sha(lp.net), build_peak_mb=peak_mb())
    x = lp.flat(L2.initial_state(lc, L2.new_trainer(lc, 0), 0))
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
    res.update(build=info, peak_mb=peak_mb(), baselines=dict(
        dev=S2.baselines(a.K, S2.split(a.K)['train'], S2.split(a.K)['dev']),
        sealed=S2.baselines(a.K, S2.split(a.K)['train'], S2.split(a.K)['sealed'])))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str) + '\n')
    print(json.dumps(dict(adoptions=res['adoptions'], final=res['final'], dom_max=res['dom_max'])), flush=True)


def compare_cmd(a):
    x, y = (json.loads(Path(p).read_text()) for p in (a.a, a.b))
    n = min(len(x['rounds']), len(y['rounds']))
    bad = []
    hashes = 0
    for r in range(n):
        ex, ey = x['rounds'][r], y['rounds'][r]
        for k in ('state_hashes', 'confirm_hashes', 'adopt', 'cur_hash', 'gain_q16'):
            if ex.get(k) != ey.get(k):
                bad.append((r, k))
        hashes += len(ex['state_hashes']) + len(ex.get('confirm_hashes', []))
    out = dict(rounds=n, state_hashes_compared=hashes, mismatches=bad, ledger_heads_equal=x['ledger_head'] ==
               y['ledger_head'] if n == len(x['rounds']) == len(y['rounds']) else None)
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
    for name in ('run', 'lockstep', 'export'):
        p = sub.add_parser(name)
        p.add_argument('--K', type=int, default=16)
        p.add_argument('--D', type=int, default=8)
        p.add_argument('--F', type=int, default=4)
        p.add_argument('--R', type=int, default=250)
        p.add_argument('--steps', type=int, default=40000)
        p.add_argument('--warmup', type=int, default=2000)
        p.add_argument('--rounds', type=int, default=160)
        p.add_argument('--model-seed', type=int, default=0)
        p.add_argument('--model-seeds', default='0,1')
        p.add_argument('--backend', default='circuit', choices=('circuit', 'ref'))
        p.add_argument('--report-every', type=int, default=10)
        p.add_argument('--sealed', type=int, default=1, help='0: do not score the sealed set (tuning runs)')
        p.add_argument('--window', type=int, default=12, help='export: ticks per exported stretch')
        p.add_argument('--out', required=True)
    p = sub.add_parser('compare')
    p.add_argument('a')
    p.add_argument('b')
    p.add_argument('--out')
    a = ap.parse_args()
    dict(run=run_cmd, lockstep=lockstep_cmd, compare=compare_cmd, export=export_cmd)[a.cmd](a)


def export_cmd(a):
    """The program (wire_stark format) and real states: 3 selection instances run round 0 (the judge between rounds,
    as in `run`), then W ticks of round 1. Files: r0_i{i}.states (the last W + 1 states of round 0) and
    r1_i{i}.states (the W + 1 states from the start of round 1: after the host's write, if the judge adopted); the
    tampered claims about r1_i0."""
    from .packed_reglu import PackedNetwork, pack
    from .reglu_stark_export import write_program
    from .reglu_learn_eval import write_states
    lc = lc_of(a)
    lp, info = build(lc)
    net = lp.net
    ns, ny = len(net.program['fw']), len(net.program['yw'])
    net.layout = {'state': dict(start=0, stop=ns, shape=[ns], dtype='int64')}
    net.observer_layout = {'obs': dict(start=ns, stop=ny, shape=[ny - ns], dtype='int64')}
    net.initial = {'state': np.zeros(ns, np.int64)}
    packed = PackedNetwork(pack(net))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sha = write_program(packed, out.with_suffix('.rprog'))
    W = a.window
    cur0 = L2.new_trainer(lc, a.model_seed)
    sel = [CircInst(lp, lc, cur0, i) for i in range(SEL)]
    tails = [[] for _ in sel]
    for k in range(lc.R):
        for i, s in enumerate(sel):
            if k >= lc.R - W - 1:
                tails[i].append(s.x.copy())
            s.ticks(1)
    for i, s in enumerate(sel):
        tails[i].append(s.x.copy())
    sts = [s.state() for s in sel]
    cur = J.dev_score(lc, L2.trainer_part(sts[0], 'cur'))
    ok, det = J.select(cur, [J.dev_score(lc, L2.trainer_part(x, 'cand')) for x in sts])
    adopt = False
    if ok:
        conf = []
        for c in J.confirm_streams(0):
            ci = _confirm_inst('circuit', lp, lc, sel[0], c)
            ci.ticks(lc.R + 1)
            conf.append(J.dev_score(lc, L2.trainer_part(ci.state(), 'cand')))
        adopt = J.confirm(cur, conf)[0]
    if adopt:
        for s in sel[1:]:
            s.set_cur(sel[0])
        sel[0].set_cur(sel[0])
    heads = [[s.x.copy()] for s in sel]
    for _ in range(W):
        for i, s in enumerate(sel):
            s.ticks(1)
            heads[i].append(s.x.copy())
    files = []
    for i in range(SEL):
        for nm, st in ((f'r0_i{i}', tails[i]), (f'r1_i{i}', heads[i])):
            for t in range(len(st) - 1):                  # the prover's executor agrees with the flat one
                assert np.array_equal(packed.step(st[t])[:ns], st[t + 1])
            write_states(out / f'{nm}.states', list(st))
            files.append(str(out / f'{nm}.states'))
    st = np.stack(heads[0])
    lo = lp.in_layout['cand.E.P'][0]
    Wf = st.copy()
    Wf[3, lo] += 1
    write_states(out / 'wrongfinal.states', list(Wf))
    a0, a1 = lp.in_layout['tok'][:2]
    b0, b1 = lp.in_layout['tgt'][:2]
    H = st[1].copy()
    cur_task = tuple(int(v) for v in H[a0:a1])
    alt = next(t for t in S2.split(lc.K)['train'] if (t[0], S2.sub_tok(lc.K) if t[1] else S2.add_tok(lc.K), t[2])
               != cur_task)
    H[a0:a1], H[b0:b1] = S2.serialize(lc.K, *alt)
    write_states(out / 'hostwrite.states', [H, packed.step(H)[:ns].copy()])
    tamper = dict(wrongfinal=dict(row=3, index=int(lo)),
                  hostwrite=dict(from_row=1, old=[st[1][a0:a1].tolist(), st[1][b0:b1].tolist()],
                                 new=[H[a0:a1].tolist(), H[b0:b1].tolist()]))
    meta = dict(program=str(out.with_suffix('.rprog')), rprog_sha256=sha, build=info, state_values=ns, states=files,
                config=lc.as_dict(), model_seed=a.model_seed, window=W, round0=dict(selected=ok, adopt=adopt, **det),
                phases_r1=[int(x[lp.in_layout['phase'][0]]) for x in heads[0]], tamper=tamper)
    (out / 'export.json').write_text(json.dumps(meta, indent=1, default=str) + '\n')
    print(json.dumps({k: v for k, v in meta.items() if k != 'states'}, indent=1, default=str))


if __name__ == '__main__':
    main()
