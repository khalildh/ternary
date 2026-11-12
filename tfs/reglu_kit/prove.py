"""Intervention to proof in one call (docs/reglu_kit.md): a tick-boundary state patch, the patched state file and its
commitment, the per-tick STARK proofs of wire_stark (docs/wire_stark.md, "Per-tick proofs"), their verification, and
the same for the unpatched control.

Only state patches are provable: a state edit before tick t is a run of the shipped program from another state, and
the STARK proves exactly that program. A mid-tick wire patch overrides a gate's output, so it evaluates a different
program; proving it would need a proof of a program nobody shipped, and the kit refuses it (MidTickPatch).

Python, not tern: it drives the circuit (tfs/reglu_kit/core.py) and the Rust prover as subprocesses; the claim (which
state entries the two start states differ in) is computed by kit.tern from the states files the verifier binds.
"""
import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np
from ternary.paths import ROOT
from .core import Task, KitError, MidTickPatch, name, role_of
from .search import tern, OUT

STARK = ROOT / 'build' / 'reglu_stark'
DTYPE_RANGE = {'bool': (0, 1), 'int8': (-128, 127), 'int32': (-2 ** 31, 2 ** 31 - 1), 'int64': (-2 ** 63, 2 ** 63 - 1)}


def wire_stark():
    exe = ROOT / 'wire_stark' / 'target' / 'release' / 'wire_stark'
    if not exe.exists():
        subprocess.run(['cargo', 'build', '--release'], cwd=ROOT / 'wire_stark', check=True)
    return exe


def write_states(path, states):
    from tfs.reglu_lens2 import write_states as w
    w(path, states)


def write_ports(net, path):
    lines = [f"{k}\t{v['start']}\t{v['stop']}\t{','.join(map(str, v['shape']))}" for k, v in net.layout.items()]
    Path(path).write_text('\n'.join(lines) + '\n')


def claim(ports, a, b):
    """kit.tern claim: {port: (count, [layer.slot (1-based block) ...])} and the total."""
    rows = tern('claim', ports, a, b)
    out = {}
    total = 0
    for r in rows:
        if r[0] == 'port':
            where = [w for w in r[3].split(';') if w] if len(r) > 3 else []
            if r[1] not in ('KT', 'KS', 'VT', 'VS'):
                where = []
            if where:   # kit.tern reports the cache's first index 0-based (the layer): name blocks 1-4
                where = ['%d.%s' % (int(w.split('.')[0]) + 1, w.split('.')[1]) for w in where]
            out[r[1]] = dict(count=int(r[2]), entries=where)
        elif r[0] == 'claim':
            total = int(r[1])
    return dict(differ=total, ports=out)


def sequences(kit, task, tick, edits, ticks):
    """S_{tick-1} (unpatched) and S'_{tick-1} (edited), each run `ticks` microticks on the packed program; every next
    state is its raw output prefix (what the prover checks), and must equal the Run shell's narrowed feedback."""
    from tfs.packed_reglu import PackedNetwork
    net = kit.net
    s0 = kit.trace(task).flat(tick).copy()
    p0 = s0.copy()
    for i, v in edits.items():
        p0[i] = v
    for k, v in net.layout.items():
        lo, hi = DTYPE_RANGE[v['dtype']]
        seg = p0[v['start']:v['stop']]
        if seg.min() < lo or seg.max() > hi:
            raise KitError(f'the patched state puts port {k} outside its dtype {v["dtype"]}: the verifier rejects such '
                           'a state ("S_0 is outside the port dtypes")')
    plain = PackedNetwork(net.packed)
    out = {}
    for tag, s in (('control', s0), ('patched', p0)):
        seq = [s]
        for _ in range(ticks):
            raw = np.asarray(plain.step(seq[-1])[:len(s)], np.int64).copy()
            if not np.array_equal(raw, net.flat(net.typed(raw))):
                raise KitError(f'{tag}: a next state is not lossless under the port dtypes; its proof would not chain')
            seq.append(raw)
        out[tag] = np.stack(seq)
    return out


def run(cmd, log=None, env=None):
    t0 = time.time()
    r = subprocess.run(['nice', *map(str, cmd)], capture_output=True, text=True, env=env)
    if log:
        log.write(' '.join(map(str, cmd)) + f'\n# exit {r.returncode}, {time.time() - t0:.1f} s\n{r.stdout}{r.stderr[-2000:]}\n')
        log.flush()
    return r


def prove_patch(kit, task, tick, spec, mode='resample', donor=None, value=None, ticks=2, out=None, rprog=None,
                widths=None, setup=None, threads=4, prove=True, control=True, log=print):
    """Patch the state at a tick boundary, write the two state files, commit them, check the widths cover them, then
    (prove=True) prove both chains tick by tick, verify them, and check that the patched proofs do not verify from
    the control's start. Returns the report (also report.json in `out`)."""
    task = Task.parse(task)
    units = kit.unit(spec)
    wires = [u.spec for u in units if u.where == 'wire']
    if wires:
        raise MidTickPatch(
            f'{", ".join(wires)}: a mid-tick wire patch overrides gate outputs during tick {tick}, so the run evaluates '
            'a different program than the shipped one, and the per-tick STARK proves only the shipped program '
            '(program hash H). It cannot be proved. Patch the state at a tick boundary instead: a state unit '
            '(mem:P, cache:B.P[.H][.K|V], reg:NAME, state:PORT[...]) edits S_{t-1} before tick t, which is a run of '
            'the shipped program from another state and is provable.')
    if ticks < 1:
        raise KitError('ticks must be at least 1')
    t0 = time.time()
    out = Path(out or OUT / 'prove')
    out.mkdir(parents=True, exist_ok=True)
    rprog = Path(rprog or STARK / 'inline.rprog')
    widths = Path(widths or STARK / 'inline.widths')
    setup = Path(setup or widths.with_suffix('.setup'))
    net = kit.net
    edits, _ = kit.intervention(task, tick, spec, mode, donor, value)
    if not edits:
        raise KitError('the intervention edits no state value')
    seq = sequences(kit, task, tick, edits, ticks)
    for tag, s in seq.items():
        write_states(out / f'{tag}.states', s)
    ports = out / 'ports.tsv'
    write_ports(net, ports)
    start = claim(ports, out / 'patched.states:0', out / 'control.states:0')
    end = claim(ports, out / f'patched.states:{ticks}', out / f'control.states:{ticks}')
    first, last = tick - 1, tick - 1 + ticks
    rep = dict(task=task.key, unit=spec, mode=mode, donor=None if donor is None else Task.parse(donor).key,
               tick=tick, phase='%d:%s' % role_of(tick), from_state=first, to_state=last, ticks=ticks,
               statement=f'the program with hash H and widths H_w, started from the state committed by r(S\'_{first}), '
                         f'runs {ticks} ticks to the state committed by r(S\'_{last})',
               start_states_differ=start, end_states_differ=end, edits=len(edits))
    ans = kit.trace(task).answer_position()
    tp = int(net.port_index('t', ans))
    # t[ans] is written by the begin tick of position ans (6 ans + 1): read it when the chain reaches that state
    rep['readout'] = {tag: (name(s[-1][tp]) if last >= 6 * ans + 1 else None) for tag, s in seq.items()}
    rep['readout_position'] = ans
    if not rprog.exists():
        from tfs.reglu_stark_export import write_program
        log(f'writing {rprog} (136.7 MB)')
        write_program(net, rprog)
    if not widths.exists():
        raise KitError(f'no widths at {widths}: calibrate them on runs that cover this one (docs/wire_stark.md): '
                       f'wire_stark reglu-calibrate {rprog} leaf.states chain.states {out}/patched.states '
                       f'{out}/control.states --out WIDTHS --slack 20, then reglu-setup')
    W = wire_stark()
    logf = (out / 'run.log').open('a')
    commits = {}
    for tag in ('patched', 'control'):
        r = run([W, 'reglu-commit', rprog, widths, out / f'{tag}.states', '--check', '--quiet'], logf)
        try:
            c = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise KitError(f'reglu-commit failed: {r.stdout[-400:]} {r.stderr[-400:]}')
        commits[tag] = dict(start=c['roots'][0], end=c['roots'][-1], roots=c['roots'], misfits=c['misfits'],
                            next_states_equal=c['next_states_equal'])
        rep['program_sha256'], rep['widths_sha256'] = c['program'], c['widths_sha256']
    rep['commitments'] = commits
    bad = {t: c['misfits'] for t, c in commits.items() if c['misfits'] or not c['next_states_equal']}
    if bad:
        rep['covered'] = False
        (out / 'report.json').write_text(json.dumps(rep, indent=1) + '\n')
        raise KitError(f'the widths {widths.name} do not cover these runs ({bad} values outside their width codes): '
                       'the proofs would not verify. Recalibrate on runs including these: wire_stark reglu-calibrate '
                       f'{rprog} <leaf.states chain.states ...> {out}/patched.states {out}/control.states --out '
                       'WIDTHS --slack 20, then reglu-setup PROG WIDTHS --out SETUP (47 s, 3 GB).')
    rep['covered'] = True
    log(f"commitments: patched {commits['patched']['start'][:16]} -> {commits['patched']['end'][:16]}, "
        f"control {commits['control']['start'][:16]} -> {commits['control']['end'][:16]}; widths cover both")
    if prove:
        if not setup.exists():
            raise KitError(f'no setup at {setup}: wire_stark reglu-setup {rprog} {widths} --out {setup}')
        env = dict(os.environ, WIRE_STARK_THREADS=str(threads))
        rep['proofs'] = {}
        for tag in ('patched', 'control') if control else ('patched',):
            d = out / f'{tag}p'
            tp0 = time.time()
            r = run([W, 'reglu-prove', rprog, widths, setup, out / f'{tag}.states', '--from', 0, '--to', ticks,
                     '--dir', d, '--quiet', '--resume'], logf, env)
            if r.returncode != 0:
                raise KitError(f'reglu-prove {tag} failed: {r.stderr[-600:]}')
            lines = [json.loads(l) for l in r.stdout.splitlines() if l.startswith('{')]
            rep['proofs'][tag] = dict(seconds=round(time.time() - tp0, 1), ticks=lines,
                                      files=[str(d / f'tick_{t:04d}.proof') for t in range(ticks)])
            log(f'proved {tag}: {ticks} ticks in {time.time() - tp0:.0f} s')
        rep['verify'] = {}
        for tag in rep['proofs']:
            files = rep['proofs'][tag]['files']
            r = run([W, 'reglu-verify', rprog, widths, setup, *files, '--initial', out / f'{tag}.states:0',
                     '--final', out / f'{tag}.states:{ticks}', '--quiet'], logf)
            rep['verify'][tag] = (r.stdout.strip().splitlines() or [''])[-1]
        if control:
            r = run([W, 'reglu-verify', rprog, widths, setup, *rep['proofs']['patched']['files'], '--initial',
                     out / 'control.states:0', '--final', out / f'patched.states:{ticks}', '--quiet'], logf)
            rep['verify']['patched_proofs_from_control_start'] = (r.stdout.strip().splitlines() or [''])[-1]
        rep['accepted'] = all(v.startswith('ACCEPT') for k, v in rep['verify'].items() if k in ('patched', 'control'))
        rep['negative_rejected'] = rep['verify'].get('patched_proofs_from_control_start', 'REJECT').startswith('REJECT')
    rep['seconds'] = round(time.time() - t0, 1)
    (out / 'report.json').write_text(json.dumps(rep, indent=1) + '\n')
    return rep
