"""Runs a tick program compiled by tfs/tbuild/tlower.tern on the C executor with addressed memory (tfs/reglu_mem.c),
and checks it in lockstep against the tern interpreter's run of the same source (docs/tern_to_reglu.md).

    prog = compile_tick('tfs/tbuild/prog_prng_walk.tern', 'walk', PARAMS, out_dir)
    ticks, res = run_ticks(prog, {'seed': 7, 'thr': 40, 'want': 9, 'n': 30}, {'tbl': [...]})
    states, value = interp_trace(prog, args)        # the interpreter: the loop's state at every condition check

Python, not tern: it spawns the tern build and the interpreter (tern has no process builtin) and binds the C
executor through ctypes (tern can't load C).
"""
import os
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


def _param_arg(n, p):
    if p[0] in ('@', '@T'):
        return f'{n}={p[0]}:{p[1]}:{p[2]}:{p[3]}'.replace('@:', '@')
    if p[0] == 'K':
        return f'{n}=K:{p[1]}'
    if p[0] == 'IM':                                    # the builtin model: ('IM', description file)
        return f'{n}=IM:{p[1]}'
    if p[0] == 'L':                                     # a constant list of ints
        return f'{n}=L:' + ','.join(str(int(x)) for x in p[1])
    if p[0] == 'S':                                     # a string (a path)
        return f'{n}=S'
    if p[0] == 'C':                                     # a constant tensor: ('C', dtype, shape, values)
        import hashlib
        vals = ' '.join(str(int(x)) for x in np.asarray(p[3]).reshape(-1))
        f = ROOT / 'build' / 'tlower' / 'const' / (hashlib.sha256(vals.encode()).hexdigest()[:16] + '.txt')
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_text(vals)
            tmp.rename(f)
        return f'{n}=C:{p[1]}:' + 'x'.join(map(str, p[2])) + f':{f}'
    if p[0] == 'T':
        s = 'x'.join(map(str, p[2]))
        return f'{n}=T:{p[1]}:{s}' + (f':{p[3]}:{p[4]}' if len(p) > 3 else '')
    return f'{n}={p[0]}:{p[1]}'


def compile_tick(src, entry, params, out_dir, compiled=True, timeout=900, fn=False, env=None, extra=()):
    """params: [(name, (lo, hi))] for ints, [(name, ('@', size, lo, hi))] for regions, [(name, ('T', dtype, shape
    [, lo, hi]))] for tensors, in the entry's order. fn: entry is a plain function (one tick, its value)."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    args = [str(src), entry, str(out_dir)] + [_param_arg(n, p) for n, p in params]
    if fn:
        args.append('fn=1')
    args += list(extra)
    if compiled:
        cmd = [str(_cli_binary()), *args]
    else:
        cmd = [sys.executable, '-m', 'tern', str(CLI), *args]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=env)
    if r.returncode:
        raise RuntimeError(f'tlower failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}')
    prog = load(out_dir)
    prog['src'], prog['entry'], prog['params'] = Path(src), entry, params
    prog['tern_path'] = (env or {}).get('TERN_PATH', '')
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
    regs, regions, ports, obs, wports, garr = [], [], [], [], [], []
    for line in (d / 'layout.txt').read_text().splitlines():
        f = line.split(' ')
        if f[0] == 'reg':
            regs.append(dict(name=f[1], lo=int(f[2]), hi=int(f[3]), chk=int(f[4]), inp=int(f[5]), out=int(f[6]),
                             size=int(f[7])))
        elif f[0] == 'region':
            regions.append(dict(name=f[1], size=int(f[2]), lo=int(f[3]), hi=int(f[4]), tens=int(f[5])))
        elif f[0] == 'port':
            ports.append(dict(region=f[1], addr=f[2], lo=int(f[3]), hi=int(f[4]), n=int(f[5])))
        elif f[0] == 'wport':
            wports.append(dict(region=f[1], addr=f[2], val=f[3], en=f[4]))
        elif f[0] == 'obs':
            obs.append((f[1], int(f[2])))
        elif f[0] == 'rtype':
            prog['rtype'] = f[1:]
        elif f[0] == 'garr':
            garr.append((f[1], int(f[2]), int(f[3])))
        elif f[0] == 'state':
            prog['state'] = f[1:] if len(f) > 1 and f[1] else []
        elif f[0] in ('budget', 'while'):
            prog[f[0]] = int(f[1])
        elif f[0] == 'size':
            prog['gates'], prog['wires'], prog['edges'] = map(int, f[1:4])
    prog.update(regs=regs, regions=regions, ports=ports, obs=obs, wports=wports, garr=garr)
    return prog


class TickExec:
    """The C executor bound to one tick program: registers, memory regions, read ports (single-threaded)."""

    def __init__(self, prog):
        self.prog = p = prog
        regs = p['regs']
        self.ri, self.rsize, at = {}, {}, 0
        for r in regs:
            self.ri[r['name']], self.rsize[r['name']] = at, r['size']
            at += r['size']
        nregs = at
        rix = {r['name']: i for i, r in enumerate(p['regions'])}
        self.roff, at = {}, 0
        rg = []
        for r in p['regions']:
            self.roff[r['name']] = at
            rg.append([at, r['size'], r['lo'], r['hi']])
            at += r['size']
        self.mem = np.zeros(max(at, 1), np.int64)
        pi, po, benign, fa, ya = [], [], [], 0, 0
        for r in regs:
            if r['inp']:
                pi.append([fa, fa + r['inp'], 0, self.ri[r['name']], 0, 0, -1, -1, 0, r['lo'], r['hi']])
                fa += r['inp']
        for q in p['ports']:
            pi.append([fa, fa + q['n'], 1, 0, rix[q['region']], self.ri[q['addr']], -1, -1, len(benign), q['lo'], q['hi']])
            benign.extend([min(max(0, q['lo']), q['hi'])] * q['n'])
            fa += q['n']
        for r in regs:
            if r['out']:
                po.append([ya, ya + r['out'], 0, self.ri[r['name']], 0, 0, 0])
                ya += r['out']
        self.obs_at = {}
        at = ya
        for name, n in p['obs']:
            self.obs_at[name] = (at, n)
            at += n
        wr = {w['val']: w for w in p['wports']}
        for name, n in p['obs']:
            if name in wr:
                w = wr[name]
                po.append([ya, ya + n, 1, 0, rix[w['region']], self.ri[w['addr']], self.obs_at[w['en']][0]])
            else:
                po.append([ya, ya + n, 2, 0, 0, 0, 0])
            ya += n
        assert fa == len(p['fw']) and ya == len(p['yw']), (fa, len(p['fw']), ya, len(p['yw']))
        lo = a64([r['lo'] for r in regs for _ in range(r['size'])])
        hi = a64([r['hi'] for r in regs for _ in range(r['size'])])
        chk = a64([r['chk'] for r in regs for _ in range(r['size'])])
        self._arr = [a64(p[k]) for k in ORDER]
        self._arr += [lo, hi, chk, a64(pi), a64(po), a64(rg or [[0, 0, 0, 0]]), a64([[-1, 0, 0]]),
                      a64([[0, 0, 0, 0, 0]]), a64([0]), a64(benign or [0])]
        dims = a64([len(p['initial']), len(p['fw']), len(p['ow']), len(p['yw']), nregs, len(pi), len(po),
                    len(rg), 0, 0, self.ri['dom'], 1, 1024, 64])
        arrp = (I64P * len(self._arr))(*[ptr(x) for x in self._arr])
        self._ctx = lib().reglu_mem_new(ptr(dims), arrp)
        if not self._ctx:
            raise MemoryError('reglu_mem_new')
        self.regs = np.zeros(nregs, np.int64)
        for r in regs:                              # every checked register starts inside its domain
            a = self.ri[r['name']]
            self.regs[a:a + r['size']] = min(max(0, r['lo']), r['hi'])
        for q, i, v in p.get('garr', []):            # the module-global arrays' initial values
            self.regs[self.ri[f'g.{q}.{i}']] = v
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
        return {n: int(self.out[i]) if k == 1 else self.out[i:i + k].copy() for n, (i, k) in self.obs_at.items()}

    def set_reg(self, name, v):
        a = self.ri[name]
        n = self.rsize[name]
        flat = np.asarray(v, dtype=object).reshape(-1)
        if len(flat) < n:                                    # an int128: limb-major 36-bit limbs
            nl = n // len(flat)
            flat = [(int(x) >> (36 * j)) & ((1 << 36) - 1) for j in range(nl) for x in flat]
        self.regs[a:a + n] = np.asarray([int(x) for x in flat], np.int64)


def run_ticks(prog, args, mem=None, max_ticks=None):
    """Runs ticks until done = 1. Past the budget (the decreases bound + 1 passes, + the first tick) it raises: a
    loop that runs longer is a fault, never a truncated result. Returns (observers per tick, result, executor)."""
    ex = TickExec(prog)
    for k, v in args.items():
        ex.set_reg(k, v)
    for k, v in (mem or {}).items():
        ex.region(k)[:] = v
    cap = prog['budget'] + 2 if max_ticks is None else max_ticks
    ticks = []
    while True:
        if len(ticks) >= cap:
            raise RuntimeError(f'pass budget exhausted: {cap} ticks without done')
        o = ex.tick()
        o['dom'] = int(ex.regs[ex.ri['dom']])
        o['mem'] = {r['name']: ex.region(r['name']).tolist() for r in prog['regions']}
        o['glob'] = [int(ex.regs[ex.ri[f'g.{q}.{i}']]) for q, i, _v in prog.get('garr', [])]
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
    rg = [r['name'] for r in prog['regions']]
    src[ln] = f'{m.group(1)}while _tl_obs({", ".join(st + rg)}) && ({m.group(2).strip()}) {{'
    call = []
    for n, p in prog['params']:
        if p[0] in ('@', '@T'):
            lit = '[' + ', '.join(str(int(x)) for x in (mem or {})[n]) + ']'
            call.append(f'tensor({lit}, "int64")' if p[0] == '@T' else lit)
        else:
            call.append(_tern_value(n, p, args.get(n)))
    src.append(f'fn _tl_obs({", ".join(st + rg)}) -> logic {{')
    src.append(f'    print("@", {", ".join(st)})' if st else '    print("@")')
    for r in rg:
        src.append(f'    print("@@", "{r}", {r})')
    if prog.get('garr'):
        src.append('    print("@G", ' + ', '.join(f'{q}[{i}]' for q, i, _v in prog['garr']) + ')')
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
    states, value, mems, globs = [], None, [], []
    for line in r.stdout.splitlines():
        f = line.split()
        if f and f[0] == '@G':
            globs.append([int(x) for x in f[1:]])
            continue
        if f and f[0] == '@':
            states.append([int(x) for x in f[1:]])
            mems.append({})
        elif f and f[0] == '@@':
            rest = line.split(None, 2)[2]
            if rest.startswith('<'):
                rest = rest.split(':', 1)[1]
            mems[-1][f[1]] = [int(x) for x in re.findall(r'-?\d+', rest)]
        elif f and f[0] == '=':
            value = int(f[1])
    if prog.get('garr'):
        return states, value, mems, globs
    if prog['regions']:
        return states, value, mems
    return states, value


def lockstep(prog, args, mem=None):
    """The circuit against the interpreter, tick by tick: tick k >= 1 starts from the interpreter's k-th state (the
    state at its k-th condition check), the tick with done = 1 is the last check, its result is the entry's value,
    and dom stays 0 with no executor fault. Returns a summary dict; raises AssertionError on any mismatch."""
    ticks, res, ex = run_ticks(prog, args, mem)
    tr = interp_trace(prog, args, mem)
    states, value = tr[0], tr[1]
    mems = tr[2] if len(tr) > 2 and prog['regions'] else None
    globs = tr[3] if len(tr) > 3 else None
    assert len(ticks) == len(states) + 1, (len(ticks), len(states))
    assert ticks[0]['go'] == 0 and ticks[0]['done'] == 0
    for k, s in enumerate(states):
        got = [ticks[k + 1]['cur.' + n] for n in prog['state']]
        assert got == s, (k + 1, got, s)
        assert ticks[k + 1]['go'] == (1 if k + 1 < len(states) else 0), (k + 1, ticks[k + 1])
        assert ticks[k + 1]['dom'] == 0, (k + 1, ticks[k + 1])
        if mems is not None:
            assert ticks[k]['mem'] == mems[k], (k, ticks[k]['mem'], mems[k])
        if globs is not None:
            assert ticks[k]['glob'] == globs[k], ('globals', k, ticks[k]['glob'], globs[k])
    if mems is not None:
        assert ticks[-1]['mem'] == mems[-1], ('final', ticks[-1]['mem'], mems[-1])
    assert res == value, (res, value)
    assert not ex.faults.any(), dict(zip(FAULTS, ex.faults.tolist()))
    return dict(ticks=len(ticks), passes=len(states) - 1, result=res)


def _tern_value(n, p, v):
    if p[0] == 'K':
        return str(int(p[1]))
    if p[0] == 'L':                                      # (a constant list of ints)
        return '[' + ', '.join(str(int(x)) for x in p[1]) + ']'
    if p[0] == 'C':
        a = np.asarray(p[3], np.int64).reshape(-1)
        return f'reshape(tensor([{", ".join(str(int(x)) for x in a)}], "{p[1]}"), {list(p[2])})'
    if p[0] == 'T' and p[1] == 'int128':                   # 36-bit limbs (literals stop at INT_MAX)
        a = [int(x) for x in np.asarray(v, dtype=object).reshape(-1)]
        sh = list(p[2])
        def lim(j):
            return f'cast(tensor([{", ".join(str((x >> (36 * j)) & ((1 << 36) - 1)) for x in a)}], "int64"), "int128")'
        nl = max(1, -(-max(int(x).bit_length() for x in a) // 36)) if a else 1
        e = ' + '.join(f'shl({lim(j)}, {36 * j})' for j in range(nl))
        return f'reshape({e}, {sh})'
    if p[0] == 'T':
        a = np.asarray(v, np.int64).reshape(p[2])
        return f'reshape(tensor([{", ".join(str(int(x)) for x in a.reshape(-1))}], "{p[1]}"), {list(p[2])})'
    return str(int(v))


def _parse_value(text):
    """an int or a printed tensor: (dtype or None, shape, flat values)."""
    if text.startswith(('(', '[')) or re.match(r'^[A-Za-z_]', text):   # a tuple, list or record: the ints in order
        flat = re.sub(r'<tensor \w+ \[[\d, ]*\]:', '', text)
        flat = re.sub(r'\b[A-Za-z_]\w*\b', '', flat)
        return 'tuple', (), [int(x) for x in re.findall(r'-?\d+', flat)]
    m = re.match(r'^<tensor (\w+) \[([\d, ]*)\]: (.*)>$', text)
    if not m:
        return None, (), [int(text)]
    shape = tuple(int(x) for x in m.group(2).split(',') if x.strip())
    return m.group(1), shape, [int(x) for x in re.findall(r'-?\d+', m.group(3))]


def _tern_env(prog):
    """TERN_PATH with the source's own directory (the interpreter runs a copy elsewhere) and the caller's"""
    import os
    e = dict(os.environ)
    extra = [str((ROOT / d).resolve()) for d in prog.get('tern_path', '').split(os.pathsep) if d]
    e['TERN_PATH'] = os.pathsep.join(x for x in [str((ROOT / prog['src']).resolve().parent), *extra,
                                                 e.get('TERN_PATH', '')] if x)
    return e


def _split_top(t):
    """the elements of 'tuple(a,b(c,d),...)' at the top level"""
    inner, out, depth, cur = t[t.index('(') + 1:-1], [], 0, ''
    for ch in inner:
        if ch == ',' and depth == 0:
            out.append(cur)
            cur = ''
            continue
        depth += (ch == '(') - (ch == ')')
        cur += ch
    if cur:
        out.append(cur)
    return out


def _cells(t):
    """the number of result cells of a type (an element of a tuple type: ';'-separated fields)"""
    if t.startswith('tuple('):
        return sum(_cells(e) for e in _split_top(t))
    f = t.split(';')
    size = int(np.prod([int(x) for x in f[2].split('x') if x])) if len(f) > 2 and f[2] else 1
    if f[0] == 'int':
        return 1
    if f[0] == 'tensor':
        return size
    return int(f[1]) * size


def _combine1(t, flat):
    if t.startswith('tuple('):
        out, at = [], 0
        for e in _split_top(t):
            n = _cells(e)
            out += _combine1(e, flat[at:at + n])
            at += n
        return out
    f = t.split(';')
    if f[0] == 'wide':
        nl = int(f[1])
        m = len(flat) // nl
        return [sum(int(flat[j * m + i]) << (36 * j) for j in range(nl)) for i in range(m)]
    return list(flat)


def _combine(rt, flat):
    """the circuit's result cells as the interpreter prints the value: int128 limbs joined"""
    return _combine1(';'.join(rt), flat)


def fn_lockstep(prog, cases):
    """A function compiled with fn=True against the interpreter, on each argument dict of cases: equal value (dtype,
    shape, elements), dom 0, no executor fault. One interpreter run for all cases. Returns the values (flat)."""
    bad = {n for n in timing_outputs(prog) if n == 'result' or n.startswith('g.')}
    if bad:
        raise RuntimeError(f'compared outputs depend on clock_ns: {sorted(bad)}')
    got = []
    for args in cases:
        ex = TickExec(prog)
        for k, v in args.items():
            ex.set_reg(k, v)
        o = ex.tick()
        assert not ex.faults.any(), dict(zip(FAULTS, ex.faults.tolist()))
        assert int(ex.regs[ex.ri['dom']]) == 0, ('dom', args)
        got.append(_combine(prog['rtype'], np.asarray(o['result'], np.int64).reshape(-1).tolist()) +
                   [int(ex.regs[ex.ri[f'g.{q}.{i}']]) for q, i, _v in prog.get('garr', [])])
    src = prog['src'].read_text() + '\n'
    for args in cases:
        call = ', '.join(_tern_value(n, p, args.get(n)) for n, p in prog['params'])
        for q, i, v in prog.get('garr', []):            # (each case from the arrays' initial values)
            src += f'{q}[{i}] = {v}\n'
        src += f'print("=", {prog["entry"]}({call}))\n'
        if prog.get('garr'):
            src += 'print("=G", ' + ', '.join(f'{q}[{i}]' for q, i, _v in prog['garr']) + ')\n'
    with tempfile.TemporaryDirectory(prefix='tlower_') as d:
        f = Path(d) / prog['src'].name
        f.write_text(src)
        r = subprocess.run([sys.executable, '-m', 'tern', str(f)], cwd=ROOT, capture_output=True, text=True, timeout=600,
                           env=_tern_env(prog))
    if r.returncode:
        raise RuntimeError(f'interpreter failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')
    lines = [ln[2:] for ln in r.stdout.splitlines() if ln.startswith('= ')]
    glines = [[int(x) for x in ln.split()[1:]] for ln in r.stdout.splitlines() if ln.startswith('=G ')]
    assert len(lines) == len(cases), (len(lines), len(cases))
    rt = prog['rtype']
    for kc, (args, g, line) in enumerate(zip(cases, got, lines)):
        dt, shape, want = _parse_value(line)
        if rt[0].startswith('tuple('):
            assert dt == 'tuple', (dt, rt)
        elif rt[0] == 'wide':
            assert dt == 'int128', (dt, rt)
        elif rt[0] == 'tensor':
            assert dt == rt[1], (dt, rt)
            assert shape == tuple(int(x) for x in rt[2].split('x') if x), (shape, rt)
        else:
            assert dt is None, (dt, rt)
        ng = len(prog.get('garr', []))
        if ng:
            assert g[len(g) - ng:] == glines[kc], ('globals', prog['entry'], args, g[len(g) - ng:], glines[kc])
        if g[:len(g) - ng] != want:
            gv = g[:len(g) - ng]
            d = [i for i in range(min(len(gv), len(want))) if gv[i] != want[i]]
            raise AssertionError(f'{prog["entry"]} case {kc}: {len(d)} of {len(want)} values differ (lengths '
                                 f'{len(gv)}, {len(want)}); first at {d[:8]}: circuit {[gv[i] for i in d[:8]]}, '
                                 f'interpreter {[want[i] for i in d[:8]]}')
    ng = len(prog.get('garr', []))
    return [g[:len(g) - ng] for g in got]


def timing_outputs(prog, prefixes=('clock.',)):
    """The outputs (registers' next values and observers) that depend on an input register whose name starts with
    one of prefixes (clock_ns's inputs): by reachability over the program's gates. A compared output in it is
    refused by the locksteps (its value would depend on the time)."""
    fw, ow, lp, li, gp, gi, yw = (prog[k] for k in ('fw', 'ow', 'lp', 'li', 'gp', 'gi', 'yw'))
    tainted = set()
    at = 0
    for r in prog['regs']:
        if any(r['name'].startswith(q) for q in prefixes):
            tainted.update(int(w) for w in fw[at:at + r['inp']])
        at += r['inp']
    for i in range(len(ow)):
        if tainted and (any(int(w) in tainted for w in li[lp[i]:lp[i + 1]]) or
                        any(int(w) in tainted for w in gi[gp[i]:gp[i + 1]])):
            tainted.add(int(ow[i]))
    names, at = set(), 0
    for r in prog['regs']:
        if any(int(w) in tainted for w in yw[at:at + r['out']]):
            names.add(r['name'])
        at += r['out']
    for name, n in prog['obs']:
        if any(int(w) in tainted for w in yw[at:at + n]):
            names.add(name)
        at += n
    return names

