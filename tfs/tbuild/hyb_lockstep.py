"""One CPU training step of the integer hybrid (examples/hybrid_int_model.tern cpu_forward, cpu_backward,
cpu_update, through the entry tfs/tbuild/hyb_wrap.tern hstep) compiled by tlower into ReGLU gates, against the
tern interpreter on the same entry and against tern/intref_hybrid.py's Trainer.step: the loss, the clipping factor,
the clip count and every parameter and rule state after the step, at a one-layer shape.

    uv run python -m tfs.tbuild.hyb_lockstep OUT [--cases N] [--seed S]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from tern import intref_hybrid as IH
from tern.intref_trainstep import sched
from tfs.tbuild import tlower_exec as X

ROOT = Path(__file__).resolve().parents[2]
WRAP = ROOT / 'tfs' / 'tbuild' / 'hyb_wrap.tern'

CFG = [8, 8, 1, 2, 2, 1, 1, 2]                  # V D NL H F KVQ B T
QMAX16 = 32512
E_MAX = 536870911                               # (the row scales: [1, 2^29); the trainer stops at 2^29)
GAIN = (0, 1 << 17)                             # (the gains: Q16 below 2.0, the norms' units' declared domain)
STEPS, WARM = 10, 2                             # (the schedule the step's lr is taken from: its first step)

MATS = ['E', '0.qkv', '0.o', '0.xy', '0.C']
GAINS = ['0.ga', '0.gm', 'gf']


def params(cfg=None):
    """The entry's parameters: the shape, every matrix (int16 master, row scales), the gains, the batch, the lr."""
    cfg = cfg or CFG
    V, D, NL, H, F, KVQ, B, T = cfg
    def m(n, r, c):
        return [(n, ('T', 'int16', [r, c], -QMAX16, QMAX16)), (n + 'e', ('T', 'int64', [r], 1, E_MAX))]
    ps = [('cv', ('L', cfg))]
    ps += m('E', V, D) + [('ga', ('T', 'int64', [D], *GAIN))] + m('qkv', 3 * D, D) + m('o', D, D)
    ps += [('gm', ('T', 'int64', [D], *GAIN))] + m('xy', 2 * F, D) + m('C', D, F * F)
    ps += [('gf', ('T', 'int64', [D], *GAIN)), ('tok', ('T', 'int64', [B * T], 0, V - 1)),
           ('tgt', ('T', 'int64', [B * T], 0, V - 1)), ('lr', (0, IH.LR))]
    return ps


def compile_step(out, entry='hstep', cfg=None):
    """hstep (or hfwd: the forward and loss, hbwd: with the backward) compiled in fn mode"""
    return X.compile_tick(WRAP, entry, params(cfg), Path(out) / entry, fn=True, timeout=7200,
                          env=dict(os.environ, TERN_PATH='examples'))


def train_params(steps, cfg=None):
    """htrain's: hstep's model, then the batches (steps rows), the step count and the schedule"""
    cfg = cfg or CFG
    V, N = cfg[0], cfg[6] * cfg[7]
    ps = [p for p in params(cfg) if p[0] not in ('tok', 'tgt', 'lr')]
    return ps + [('toks', ('T', 'int64', [steps, N], 0, V - 1)), ('tgts', ('T', 'int64', [steps, N], 0, V - 1)),
                 ('steps', ('K', steps)), ('total', ('K', STEPS)), ('warm', ('K', WARM))]


def compile_train(out, steps, state_file=None):
    """htrain in the tick form: one step per tick, budget steps + 1. The state's declared domains (a value past one
    counts into dom): the row scales [1, 2^29) (the trainer stops at 2^29), the gains [0, 2^17] (the norms' units'
    declaration rests on it)"""
    if state_file is None:
        state_file = Path(out) / 'state.doms'
        Path(out).mkdir(parents=True, exist_ok=True)
        # (the leaves under both names: the entry's parameters are the model's cells, the walk's first path)
        lines = [f'P.mats[{i}].e 1 {E_MAX}' for i in range(len(MATS))]
        lines += [f'{n}e 1 {E_MAX}' for n in ('E', 'qkv', 'o', 'xy', 'C')]
        lines += [f'P.gains[{i}].g {GAIN[0]} {GAIN[1]}' for i in range(len(GAINS))]
        lines += [f'{n} {GAIN[0]} {GAIN[1]}' for n in ('ga', 'gm', 'gf')]
        state_file.write_text('\n'.join(lines) + '\n')
    extra = [f'budget={steps + 1}', f'state={state_file}']
    return X.compile_tick(WRAP, 'htrain', train_params(steps), Path(out) / 'htrain', fn=False, timeout=7200,
                          env=dict(os.environ, TERN_PATH='examples'), extra=extra)


# (the state registers of each tensor: the entry's parameters are the model's cells, reached first by their names)
MREG = {'E': ('s.E', 's.Ee'), '0.qkv': ('s.P.mats[1].P', 's.P.mats[1].e'), '0.o': ('s.P.mats[2].P', 's.P.mats[2].e'),
        '0.xy': ('s.P.mats[3].P', 's.P.mats[3].e'), '0.C': ('s.C', 's.Ce')}
GREG = {'0.ga': 's.P.gains[0].g', '0.gm': 's.P.gains[1].g', 'gf': 's.P.gains[2].g'}   # (gain_of copies its vector)


def train_case(seed, steps):
    """case's model with steps random batches"""
    cfg, par, args = case(seed)
    V, N = CFG[0], CFG[6] * CFG[7]
    rng = np.random.default_rng(seed + 1000)
    w = rng.integers(0, V, size=(steps, N + 1))
    targs = {k: v for k, v in args.items() if k not in ('tok', 'tgt', 'lr')}
    targs['toks'], targs['tgts'] = w[:, :-1].astype(np.int64), w[:, 1:].astype(np.int64)
    return cfg, par, targs


def tick_lockstep(prog, seed, steps, out):
    """htrain in the tick form: after every tick the model and the rule's states (P, e, momentum, c, t of every
    matrix and gain) against Trainer stepped as many times (the first step is the prologue's, on the first tick),
    and at the end the returned state against the interpreter's htrain"""
    cfg, par, targs = train_case(seed, steps)
    ex = X.TickExec(prog)
    for k, v in targs.items():
        if k not in ('steps', 'total', 'warm'):
            ex.set_reg(k, v)
    tr = IH.Trainer(cfg, {k: v.copy() for k, v in par.items()}, seed=0, steps=STEPS, warmup=WARM)
    tr.step(targs['toks'][0], targs['tgts'][0])
    done = 1
    bad = []

    def reg(n):
        return np.asarray(ex.regs[ex.ri[n]:ex.ri[n] + ex.rsize[n]], np.int64)
    for _tick in range(steps + 2):
        o = ex.tick()
        assert not ex.faults.any(), dict(zip(X.FAULTS, ex.faults.tolist()))
        if o['go'] == 1:
            tr.step(targs['toks'][done], targs['tgts'][done])
            done += 1
            st = tr.state()
            for i, n in enumerate(MATS):
                pr, er = MREG[n]
                for nm, got, want in [('P', reg(pr), st[n]), ('e', reg(er), st[n + '.e']),
                                      ('M', reg(f's.P.mats[{i}].M'), st[n + '.m']),
                                      ('c t', np.concatenate([reg(f's.P.mats[{i}].st.c'), reg(f's.P.mats[{i}].st.t')]),
                                       st[n + '.ct'])]:
                    if not np.array_equal(got.reshape(-1), np.asarray(want, np.int64).reshape(-1)):
                        bad.append(f'step {done}: {n} {nm}')
            for i, n in enumerate(GAINS):
                for nm, got, want in [('g', reg(GREG[n]), st[n]), ('M', reg(f's.P.gains[{i}].M'), st[n + '.m']),
                                      ('c t', np.concatenate([reg(f's.P.gains[{i}].st.c'), reg(f's.P.gains[{i}].st.t')]),
                                       st[n + '.ct'])]:
                    if not np.array_equal(got.reshape(-1), np.asarray(want, np.int64).reshape(-1)):
                        bad.append(f'step {done}: {n} {nm}')
        if o['done'] == 1:
            if int(ex.regs[ex.ri['dom']]) != 0:
                bad.append(f'dom {int(ex.regs[ex.ri["dom"]])}')
            cells = np.asarray(o['result'], np.int64).reshape(-1).tolist()
            got, at = [], 0
            for e in X._split_top(prog['rtype'][0]):
                n = X._cells(e)
                got.append(cells[at:at + n])
                at += n
            want = interpreter_train(prog, targs, Path(out).resolve())
            if got != want:
                bad.append('end: the returned state differs from the interpreter\'s')
            ref = reference_state(tr)
            if [flat(w) for w in ref] != got[3:]:
                bad.append('end: the returned state differs from the reference')
            return done, bad
    bad.append('no done tick')
    return done, bad


def reference_state(tr):
    s = tr.state()
    out = []
    for n in MATS + GAINS:
        c, t = (int(x) for x in s[n + '.ct'])
        out += [s[n]] + ([s[n + '.e']] if n in MATS else []) + [s[n + '.m'], s[n + '.r2hi'], s[n + '.r2lo'], c, t]
    return out


def interpreter_train(prog, targs, d):
    """htrain in the interpreter: its tuple's elements, flat"""
    kinds = [e.split(';')[0] for e in X._split_top(prog['rtype'][0])]
    call = ', '.join(X._tern_value(n, p, targs.get(n)) for n, p in prog['params'])
    src = f'import hyb_wrap as W\nlet r = W.htrain({call})\n'
    for i, kd in enumerate(kinds):
        src += f'print("=I {i}", r.{i})\n' if kd == 'int' else f'save_tensor("{d}/t_{i}.npy", r.{i})\n'
    f = Path(d) / 'drive_train.tern'
    f.write_text(src)
    env = dict(os.environ, TERN_PATH=os.pathsep.join([str(WRAP.parent), str(ROOT / 'examples')]))
    r = subprocess.run([sys.executable, '-m', 'tern', str(f)], cwd=ROOT, capture_output=True, text=True, timeout=7200,
                       env=env)
    if r.returncode:
        raise RuntimeError(f'interpreter failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')
    ints = {int(ln.split()[1]): int(ln.split()[2]) for ln in r.stdout.splitlines() if ln.startswith('=I ')}
    return [[ints[i]] if kd == 'int' else np.load(f'{d}/t_{i}.npy').astype(np.int64).reshape(-1).tolist()
            for i, kd in enumerate(kinds)]


def case(seed):
    """Random float parameters (tests/test_hybrid_int.py make_dir's), their integers (IH.from_float), a batch."""
    V, D, NL, H, F, KVQ, B, T = CFG
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.05, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D),
                  rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*CFG)
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    w = rng.integers(0, V, size=B * T + 1)
    tok, tgt = w[:-1].astype(np.int64), w[1:].astype(np.int64)
    lr = (IH.LR * sched(0, STEPS, WARM)) >> 16
    args = {'tok': tok, 'tgt': tgt, 'lr': lr}
    for n, a in zip(['E', 'qkv', 'o', 'xy', 'C'], MATS):
        args[n], args[n + 'e'] = np.asarray(par[a], np.int64), np.asarray(par[a + '.e'], np.int64)
    for n, a in zip(['ga', 'gm', 'gf'], GAINS):
        args[n] = np.asarray(par[a], np.int64)
    return cfg, par, args


def reference(cfg, par, args):
    """Trainer.step's integers in hstep's order"""
    tr = IH.Trainer(cfg, {k: v.copy() for k, v in par.items()}, seed=0, steps=STEPS, warmup=WARM)
    i = tr.step(args['tok'], args['tgt'])
    s = tr.state()
    out = [int(i['loss']), int(i['gmul']), int(i['clips'])]
    for n in MATS + GAINS:
        c, t = (int(x) for x in s[n + '.ct'])
        vals = [s[n]] + ([s[n + '.e']] if n in MATS else []) + [s[n + '.m'], s[n + '.r2hi'], s[n + '.r2lo'], c, t]
        out += vals
    return out


def circuit(prog, args):
    """the circuit's tuple elements, flat (dom 0 and no executor fault asserted)"""
    ex = X.TickExec(prog)
    for k, v in args.items():
        ex.set_reg(k, v)
    o = ex.tick()
    assert not ex.faults.any(), dict(zip(X.FAULTS, ex.faults.tolist()))
    assert int(ex.regs[ex.ri['dom']]) == 0, 'dom'
    cells = np.asarray(o['result'], np.int64).reshape(-1).tolist()
    out, at = [], 0
    for e in X._split_top(prog['rtype'][0]):
        n = X._cells(e)
        out.append(cells[at:at + n])
        at += n
    return out


def interpreter(prog, cases, d):
    """hstep in the interpreter on each case: its tuple's elements, flat (tensors through save_tensor: print shows
    only a large tensor's shape)"""
    kinds = [e.split(';')[0] for e in X._split_top(prog['rtype'][0])]
    src = 'import hyb_wrap as W\n'
    for kc, args in enumerate(cases):
        call = ', '.join(X._tern_value(n, p, args.get(n)) for n, p in prog['params'])
        src += f'let r{kc} = W.hstep({call})\n'
        for i, kd in enumerate(kinds):
            if kd == 'int':
                src += f'print("=I {kc} {i}", r{kc}.{i})\n'
            else:
                src += f'save_tensor("{d}/c{kc}_{i}.npy", r{kc}.{i})\n'
    f = Path(d) / 'drive.tern'
    f.write_text(src)
    env = dict(os.environ, TERN_PATH=os.pathsep.join([str(WRAP.parent), str(ROOT / 'examples')]))
    r = subprocess.run([sys.executable, '-m', 'tern', str(f)], cwd=ROOT, capture_output=True, text=True, timeout=7200,
                       env=env)
    if r.returncode:
        raise RuntimeError(f'interpreter failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')
    ints = {}
    for ln in r.stdout.splitlines():
        if ln.startswith('=I '):
            _, kc, i, v = ln.split()
            ints[(int(kc), int(i))] = int(v)
    out = []
    for kc in range(len(cases)):
        row = []
        for i, kd in enumerate(kinds):
            row.append([ints[(kc, i)]] if kd == 'int' else np.load(f'{d}/c{kc}_{i}.npy').astype(np.int64).reshape(-1).tolist())
        out.append(row)
    return out


def flat(v):
    if isinstance(v, (int, np.integer)):
        return [int(v)]
    return [int(x) for x in np.asarray(v).reshape(-1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('out')
    ap.add_argument('--cases', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    prog = compile_step(a.out)
    print('gates', prog['gates'])
    cases = [case(a.seed + k) for k in range(a.cases)]
    names = ['loss', 'gmul', 'clips']
    for n in MATS + GAINS:
        names += [n + k for k in (['', '.e'] if n in MATS else ['']) + ['.m', '.r2hi', '.r2lo', '.c', '.t']]
    got = [circuit(prog, c[2]) for c in cases]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    want_i = interpreter(prog, [c[2] for c in cases], Path(a.out).resolve())
    bad = 0
    for k in range(len(cases)):
        assert len(got[k]) == len(want_i[k]) == len(names), (len(got[k]), len(want_i[k]), len(names))
        for n, v, w in zip(names, got[k], want_i[k]):
            if v != w:
                bad += 1
                print(f'case {k}: {n}: circuit {v[:6]} vs the interpreter {w[:6]}')
    print(f'circuit vs interpreter on {len(cases)} cases: ' + ('equal' if bad == 0 else f'{bad} differences'))
    for k, (cfg, par, args) in enumerate(cases):
        want = reference(cfg, par, args)
        g = got[k]
        assert len(want) == len(g), (len(want), len(g))
        for n, w, v in zip(names, want, g):
            if flat(w) != flat(v):
                bad += 1
                print(f'case {k}: {n} differs: {flat(v)[:6]} vs the reference {flat(w)[:6]}')
    print('reference: ' + ('equal' if bad == 0 else f'{bad} differences'))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
