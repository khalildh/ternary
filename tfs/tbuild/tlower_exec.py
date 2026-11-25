"""Runs a tick program compiled by tfs/tbuild/tlower.tern on the C executor with addressed memory (tfs/reglu_mem.c),
and checks it in lockstep against the tern interpreter's run of the same source (docs/tern_to_reglu.md).

    prog = compile_tick('tfs/tbuild/prog_prng_walk.tern', 'walk', PARAMS, out_dir)
    ticks, res = run_ticks(prog, {'seed': 7, 'thr': 40, 'want': 9, 'n': 30}, {'tbl': [...]})
    states, value = interp_trace(prog, args)        # the interpreter: the loop's state at every condition check

Python, not tern: it spawns the tern build and the interpreter (tern has no process builtin) and binds the C
executor through ctypes (tern can't load C).
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from tfs.reglu_mem import lib, a64, ptr, I64P, FAULTS
import ctypes

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / 'tfs' / 'tbuild' / 'tlower_cli.tern'
ORDER = ('initial', 'fw', 'ow', 'lp', 'li', 'lc', 'gp', 'gi', 'gc', 'yw')


def compile_tick(src, entry, params, out_dir, compiled=True, timeout=900):
    """params: [(name, (lo, hi))] for ints, [(name, ('@', size, lo, hi))] for regions, in the entry's order."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    args = [str(src), entry, str(out_dir)]
    for n, p in params:
        args.append(f'{n}=@{p[1]}:{p[2]}:{p[3]}' if p[0] == '@' else f'{n}={p[0]}:{p[1]}')
    if compiled:
        cmd = [str(_cli_binary()), *args]
    else:
        cmd = [sys.executable, '-m', 'tern', str(CLI), *args]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f'tlower failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}')
    prog = load(out_dir)
    prog['src'], prog['entry'], prog['params'] = Path(src), entry, params
    prog['log'] = r.stdout.strip()
    return prog


def _cli_binary():
    """tlower_cli.tern compiled by ternc once per source change (build/tlower/<hash>/), renamed into place, so
    parallel tests never write the same binary."""
    import hashlib
    import os
    h = hashlib.sha256()
    for f in sorted((ROOT / 'tfs' / 'tbuild').glob('*.tern')):
        h.update(f.name.encode() + f.read_bytes())
    d = ROOT / 'build' / 'tlower' / h.hexdigest()[:16]
    exe = d / 'tlower_cli'
    if not exe.exists():
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f'tlower_cli.{os.getpid()}.tmp'
        r = subprocess.run([sys.executable, '-m', 'tern.compiler', str(CLI), '-o', str(tmp)], cwd=ROOT,
                           capture_output=True, text=True, timeout=900)
        if r.returncode:
            raise RuntimeError(f'ternc failed on tlower_cli.tern:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}')
        tmp.replace(exe)
    return exe


def load(d):
    d = Path(d)
    prog = {k: np.load(d / f'{k}.npy') for k in ORDER}
    regs, regions, ports, obs = [], [], [], []
    for line in (d / 'layout.txt').read_text().splitlines():
        f = line.split(' ')
        if f[0] == 'reg':
            regs.append(dict(name=f[1], lo=int(f[2]), hi=int(f[3]), chk=int(f[4]), inp=int(f[5]), out=int(f[6])))
        elif f[0] == 'region':
            regions.append(dict(name=f[1], size=int(f[2]), lo=int(f[3]), hi=int(f[4])))
        elif f[0] == 'port':
            ports.append(dict(region=f[1], addr=f[2], lo=int(f[3]), hi=int(f[4])))
        elif f[0] == 'obs':
            obs.append(f[1])
        elif f[0] == 'state':
            prog['state'] = f[1:] if len(f) > 1 and f[1] else []
        elif f[0] in ('budget', 'while'):
            prog[f[0]] = int(f[1])
        elif f[0] == 'size':
            prog['gates'], prog['wires'], prog['edges'] = map(int, f[1:4])
    prog.update(regs=regs, regions=regions, ports=ports, obs=obs)
    return prog


class TickExec:
    """The C executor bound to one tick program: registers, memory regions, read ports (single-threaded)."""

    def __init__(self, prog):
        self.prog = p = prog
        regs = p['regs']
        self.ri = {r['name']: i for i, r in enumerate(regs)}
        rix = {r['name']: i for i, r in enumerate(p['regions'])}
        self.roff, at = {}, 0
        rg = []
        for r in p['regions']:
            self.roff[r['name']] = at
            rg.append([at, r['size'], r['lo'], r['hi']])
            at += r['size']
        self.mem = np.zeros(max(at, 1), np.int64)
        pi, po, benign, fa, ya = [], [], [], 0, 0
        for i, r in enumerate(regs):
            if r['inp']:
                pi.append([fa, fa + 1, 0, i, 0, 0, -1, -1, 0, r['lo'], r['hi']])
                fa += 1
        for q in p['ports']:
            pi.append([fa, fa + 1, 1, 0, rix[q['region']], self.ri[q['addr']], -1, -1, len(benign), q['lo'], q['hi']])
            benign.append(min(max(0, q['lo']), q['hi']))
            fa += 1
        for i, r in enumerate(regs):
            if r['out']:
                po.append([ya, ya + 1, 0, i, 0, 0, 0])
                ya += 1
        self.obs_at = {}
        for name in p['obs']:
            po.append([ya, ya + 1, 2, 0, 0, 0, 0])
            self.obs_at[name] = ya
            ya += 1
        assert fa == len(p['fw']) and ya == len(p['yw']), (fa, len(p['fw']), ya, len(p['yw']))
        lo = a64([r['lo'] for r in regs])
        hi = a64([r['hi'] for r in regs])
        chk = a64([r['chk'] for r in regs])
        self._arr = [a64(p[k]) for k in ORDER]
        self._arr += [lo, hi, chk, a64(pi), a64(po), a64(rg or [[0, 0, 0, 0]]), a64([[-1, 0, 0]]),
                      a64([[0, 0, 0, 0, 0]]), a64([0]), a64(benign or [0])]
        dims = a64([len(p['initial']), len(p['fw']), len(p['ow']), len(p['yw']), len(regs), len(pi), len(po),
                    len(rg), 0, 0, self.ri['dom'], 1, 1024, 64])
        arrp = (I64P * len(self._arr))(*[ptr(x) for x in self._arr])
        self._ctx = lib().reglu_mem_new(ptr(dims), arrp)
        if not self._ctx:
            raise MemoryError('reglu_mem_new')
        self.regs = np.zeros(len(regs), np.int64)
        for i, r in enumerate(regs):                # every checked register starts inside its domain
            self.regs[i] = min(max(0, r['lo']), r['hi'])
        self.out = np.zeros(len(p['yw']), np.int64)
        self.faults = np.zeros(len(FAULTS), np.int64)

    def __del__(self):
        if getattr(self, '_ctx', None):
            lib().reglu_mem_free(self._ctx)
            self._ctx = None

    def region(self, name):
        r = next(x for x in self.prog['regions'] if x['name'] == name)
        a = self.roff[name]
        return self.mem[a:a + r['size']]

    def tick(self):
        f = np.zeros(len(FAULTS), np.int64)
        rc = lib().reglu_mem_tick(self._ctx, ptr(self.regs), ptr(self.mem), 0, ptr(f))
        if rc:
            raise ArithmeticError(f'reglu_mem tick error {rc} (op {lib().reglu_mem_err_op(self._ctx)})')
        self.faults += f
        lib().reglu_mem_outputs(self._ctx, ptr(self.out))
        return {n: int(self.out[i]) for n, i in self.obs_at.items()}


def run_ticks(prog, args, mem=None, max_ticks=None):
    """Runs ticks until done = 1. Past the budget (the decreases bound + 1 passes, + the first tick) it raises: a
    loop that runs longer is a fault, never a truncated result. Returns (observers per tick, result, executor)."""
    ex = TickExec(prog)
    for k, v in args.items():
        ex.regs[ex.ri[k]] = v
    for k, v in (mem or {}).items():
        ex.region(k)[:] = v
    cap = prog['budget'] + 2 if max_ticks is None else max_ticks
    ticks = []
    while True:
        if len(ticks) >= cap:
            raise RuntimeError(f'pass budget exhausted: {cap} ticks without done')
        o = ex.tick()
        o['dom'] = int(ex.regs[ex.ri['dom']])
        ticks.append(o)
        if o['done'] == 1:
            return ticks, o['result'], ex


def interp_trace(prog, args, mem=None, timeout=600):
    """The interpreter's run of the source: the entry loop's state at every evaluation of its condition, and the
    entry's value. The source is run as it is, with one call added to the loop's condition that prints the state
    (`while _tl_obs(state...) && (COND) {`)."""
    src = prog['src'].read_text().split('\n')
    ln = prog['while'] - 1
    m = re.match(r'^(\s*)while (.*)\{\s*$', src[ln])
    if not m:
        raise ValueError(f'the while at line {ln + 1} must keep its condition on one line: {src[ln]!r}')
    st = prog['state']
    src[ln] = f'{m.group(1)}while _tl_obs({", ".join(st)}) && ({m.group(2).strip()}) {{'
    call = []
    for n, p in prog['params']:
        v = (mem or {}).get(n) if p[0] == '@' else args[n]
        call.append('[' + ', '.join(str(int(x)) for x in v) + ']' if p[0] == '@' else str(int(v)))
    src.append(f'fn _tl_obs({", ".join(st)}) -> logic {{')
    src.append(f'    print("@", {", ".join(st)})' if st else '    print("@")')
    src.append('    return true')
    src.append('}')
    src.append(f'print("=", {prog["entry"]}({", ".join(call)}))')
    with tempfile.TemporaryDirectory(prefix='tlower_') as d:
        f = Path(d) / prog['src'].name
        f.write_text('\n'.join(src) + '\n')
        r = subprocess.run([sys.executable, '-m', 'tern', str(f)], cwd=ROOT, capture_output=True, text=True,
                           timeout=timeout)
    if r.returncode:
        raise RuntimeError(f'interpreter failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')
    states, value = [], None
    for line in r.stdout.splitlines():
        f = line.split()
        if f and f[0] == '@':
            states.append([int(x) for x in f[1:]])
        elif f and f[0] == '=':
            value = int(f[1])
    return states, value


def lockstep(prog, args, mem=None):
    """The circuit against the interpreter, tick by tick: tick k >= 1 starts from the interpreter's k-th state (the
    state at its k-th condition check), the tick with done = 1 is the last check, its result is the entry's value,
    and dom stays 0 with no executor fault. Returns a summary dict; raises AssertionError on any mismatch."""
    ticks, res, ex = run_ticks(prog, args, mem)
    states, value = interp_trace(prog, args, mem)
    assert len(ticks) == len(states) + 1, (len(ticks), len(states))
    assert ticks[0]['go'] == 0 and ticks[0]['done'] == 0
    for k, s in enumerate(states):
        got = [ticks[k + 1]['cur.' + n] for n in prog['state']]
        assert got == s, (k + 1, got, s)
        assert ticks[k + 1]['go'] == (1 if k + 1 < len(states) else 0), (k + 1, ticks[k + 1])
        assert ticks[k + 1]['dom'] == 0, (k + 1, ticks[k + 1])
    assert res == value, (res, value)
    assert not ex.faults.any(), dict(zip(FAULTS, ex.faults.tolist()))
    return dict(ticks=len(ticks), passes=len(states) - 1, result=res)
