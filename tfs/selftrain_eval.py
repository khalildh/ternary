"""Runs of the verified self-training loop, step 1 (docs/verified_selftrain.md; tfs/selftrain.py, tfs/selftrain_judge.py).

    loop    the circuit and the reference loop in lockstep (every state after every tick compared), the judge between
            rounds; exactness, dom, the judge's ledger and what the model learned on the held-out calc tasks
    export  the program in wire_stark's format and the states of real rounds (one file per round and instance: R + 1
            consecutive states with no host write between them), for reglu-calibrate / reglu-prove / reglu-verify

    uv run python -m tfs.selftrain_eval loop --inst 5 --rounds 30 --out docs/results/verified_selftrain/loop.json
    uv run python -m tfs.selftrain_eval export --inst 3 --rounds 3 --out build/selftrain/st

Python, not tern: it drives the Python lowering, its C evaluator and the Python spec.
"""
import argparse
import copy
import hashlib
import json
import resource
import tempfile
import time
from pathlib import Path

import numpy as np

from . import reglu_block as RB
from . import selftrain as ST
from . import selftrain_judge as J
from .reglu_learn import gate_kinds


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1 << 20)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_loop(lc, n_inst, rounds, model_seed=0, loop=None, record=False, judge=True, log=print):
    """The circuit and the reference in lockstep. Returns a result dict (and, with record, the flat states of every
    round of every instance: rec[r][i] = (R + 1, n_state))."""
    lp = loop or ST.Loop(lc)
    cfg = lc.block
    res = dict(ticks=0, exact_ticks=0, mismatches=[], dom_max=0, rounds=[])
    rec = []
    with tempfile.TemporaryDirectory() as d:
        cur = ST.new_trainer(cfg, model_seed, d)
        refs = [ST.RefInstance(lc, cur, i) for i in range(n_inst)]
        sts = [r.state() for r in refs]
        ledger = J.Ledger()
        pinned = J.own_hash()
        res['initial'] = J.score(cfg, ST.trainer_part(sts[0], 'cur'))
        flips = 0
        for rnd in range(rounds):
            rr = [[lp.flat(s)] for s in sts] if record else None
            for _ in range(lc.R):
                for i in range(n_inst):
                    task = refs[i].tick()
                    sts[i], obs = lp.tick(sts[i])
                    bad = ST.compare(refs[i].state(), sts[i])
                    res['ticks'] += 1
                    res['exact_ticks'] += not bad
                    if bad:
                        res['mismatches'].append(dict(round=rnd, inst=i, n=int(sts[i]['n']), names=bad[:8]))
                    if tuple(int(v) for v in obs['task']) != task:
                        res['mismatches'].append(dict(round=rnd, inst=i, task=task))
                    res['dom_max'] = max(res['dom_max'], int(sts[i]['dom']))
                    if record:
                        rr[i].append(lp.flat(sts[i]))
            if record:
                rec.append([np.stack(x) for x in rr])
            flips += sum(int(sts[0][f'cand.flips.{k}']) - int(sts[0][f'cur.flips.{k}']) for k in RB.LINEARS)
            if judge:
                sts, e = J.judge_round(cfg, rnd, sts, ledger, pinned)
                if e['adopt']:
                    src = refs[J.ADOPT_INSTANCE].cand
                    for r in refs:
                        r.cur = copy.deepcopy(src)      # the reference mirrors the host's write
                for i in range(n_inst):
                    bad = ST.compare(refs[i].state(), sts[i])
                    if bad:
                        res['mismatches'].append(dict(round=rnd, inst=i, after_write=True, names=bad[:8]))
                res['rounds'].append(e)
                log(f"round {rnd}: cur {e['cur']['loss_q16']} ({e['cur']['correct']}/15)  cands "
                    f"{[c['loss_q16'] for c in e['cands']]}  gain mean {e['mean']:.0f} bar {e['bar']:.0f}  "
                    f"adopt {e['adopt']}  cand.t {int(sts[0]['cand.t'])} cur.t {int(sts[0]['cur.t'])}", flush=True)
        res['final'] = J.score(cfg, ST.trainer_part(sts[0], 'cur'))
        res['adoptions'] = sum(e['adopt'] for e in res['rounds'])
        res['ledger_ok'] = J.Ledger.check(ledger.entries)
        res['ledger_head'] = ledger.head
        res['inst0_flips_in_cand_vs_cur_summed'] = flips
    return (res, rec) if record else res


def loop_cmd(a):
    lc = ST.LoopConfig(R=a.R)
    t0 = time.time()
    lp = ST.Loop(lc)
    built = time.time() - t0
    from .reglu_learn_eval import program_sha
    info = dict(config=lc.as_dict(), gates=lp.gates, kinds=gate_kinds(lp.net), stages=lp.stage_counts(),
                state_values=len(lp.net.program['fw']), build_s=round(built, 1), program_sha256=program_sha(lp.net),
                judge_sha256=file_sha(Path(J.__file__)), selftrain_sha256=file_sha(Path(ST.__file__)),
                inst=a.inst, rounds_n=a.rounds, model_seed=a.model_seed)
    print(json.dumps({k: v for k, v in info.items()}, indent=1), flush=True)
    t1 = time.time()
    res = run_loop(lc, a.inst, a.rounds, a.model_seed, loop=lp)
    info.update(res, run_s=round(time.time() - t1, 1), peak_mb=peak_mb())
    t2 = time.time()
    s = {k: v for k, v in ST.RefInstance(lc, ST.new_trainer(lc.block, 0, tempfile.mkdtemp()), 0).state().items()}
    for _ in range(5):
        s, _ = lp.tick(s)
    info['tick_ms'] = round(1000 * (time.time() - t2) / 5, 2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(info, indent=1, default=str) + '\n')
    print(json.dumps(dict(exact=f"{res['exact_ticks']}/{res['ticks']}", dom_max=res['dom_max'],
                          adoptions=res['adoptions'], initial=res['initial'], final=res['final'])))


def export_cmd(a):
    from .packed_reglu import PackedNetwork, pack
    from .reglu_stark_export import write_program
    from .reglu_learn_eval import write_states, program_sha
    lc = ST.LoopConfig(R=a.R)
    lp = ST.Loop(lc)
    net = lp.net
    ns, ny = len(net.program['fw']), len(net.program['yw'])
    net.layout = {'state': dict(start=0, stop=ns, shape=[ns], dtype='int64')}
    net.observer_layout = {'obs': dict(start=ns, stop=ny, shape=[ny - ns], dtype='int64')}
    net.initial = {'state': np.zeros(ns, np.int64)}
    packed = PackedNetwork(pack(net))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sha = write_program(packed, out.with_suffix('.rprog'))
    res, rec = run_loop(lc, a.inst, a.rounds, a.model_seed, loop=lp, record=True)
    assert not res['mismatches'] and res['dom_max'] == 0, res['mismatches'][:3]
    files = []
    for r, per in enumerate(rec):
        for i, st in enumerate(per):
            for t in range(len(st) - 1):            # the prover's executor agrees with the flat one
                assert np.array_equal(packed.step(st[t])[:ns], st[t + 1])
            f = out / f'r{r}_i{i}.states'
            write_states(f, list(st))
            files.append(str(f))
    layout = {n: [int(x) for x in v[:2]] for n, v in lp.in_layout.items()}
    tamper = {}
    if len(rec) > 1:
        # wrong claims about round 1 of instance 0: (1) its S_3 with one candidate weight value + 1 as the claimed
        # final state; (2) a host write inside the stretch: S_1 with the buffer replaced by another valid example
        # (2 - 0 = 2, in the fuzzer's support but not what it drew), and the honest tick from there (it has a proof
        # of its own, which does not chain to the proof of tick 0); (3) S_1 with only the label rewritten (its tick
        # leaves the calibrated widths: provable only after recalibrating, see the doc)
        st = rec[1][0]
        W = st.copy()
        lo = lp.in_layout['cand.E8'][0]
        W[3, lo] += 1
        write_states(out / 'wrongfinal.states', list(W))
        a0, a1 = lp.in_layout['tok'][:2]
        b0, b1 = lp.in_layout['tgt'][:2]
        H = st[1].copy()
        H[a0:a1], H[b0:b1] = ST.serialize(2, 1, 0, 2)
        write_states(out / 'hostwrite.states', [H, packed.step(H)[:ns].copy()])
        Hl = st[1].copy()
        Hl[b1 - 1] = (Hl[b1 - 1] + 1) % 5
        write_states(out / 'hostwrite_label.states', [Hl, packed.step(Hl)[:ns].copy()])
        tamper = dict(wrongfinal=dict(row=3, index=int(lo)),
                      hostwrite=dict(from_row=1, old=[st[1][a0:a1].tolist(), st[1][b0:b1].tolist()],
                                     new=[H[a0:a1].tolist(), H[b0:b1].tolist()]),
                      hostwrite_label=dict(from_row=1, index=int(b1 - 1), old=int(st[1][b1 - 1]), new=int(Hl[b1 - 1])))
    info = dict(program=str(out.with_suffix('.rprog')), rprog_sha256=sha, program_sha256=program_sha(net),
                gates=gate_kinds(net), state_values=ns, states=files, config=lc.as_dict(), layout=layout,
                adoptions=res['adoptions'], rounds=[dict(round=e['round'], adopt=e['adopt']) for e in res['rounds']],
                tamper=tamper)
    (out / 'export.json').write_text(json.dumps(info, indent=1) + '\n')
    print(json.dumps({k: v for k, v in info.items() if k not in ('states', 'layout')}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('loop', 'export'):
        p = sub.add_parser(name)
        p.add_argument('--inst', type=int, default=5)
        p.add_argument('--rounds', type=int, default=30)
        p.add_argument('--R', type=int, default=8)
        p.add_argument('--model-seed', type=int, default=0)
        p.add_argument('--out', required=True)
    a = ap.parse_args()
    dict(loop=loop_cmd, export=export_cmd)[a.cmd](a)


if __name__ == '__main__':
    main()
