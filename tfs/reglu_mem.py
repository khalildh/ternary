"""The executor with addressed memory for the in-circuit learning tick: the C runtime tfs/reglu_mem.c bound to one tick
program (tfs/reglu_tick.py) and its layout (tfs/reglu_mem_layout.py). See reglu_mem.c for a tick's semantics.

    ex = MemExec(sh)                       # builds the tick, the register file and the memory
    ex.load_ref(M)                         # the reference memory (tfs/reglu_tick_ref.py) as version traj
    ex.tick(skip=True)                     # one tick; returns this tick's faults
    ex.region('Gw'), ex.regs['tau']        # memory and registers

Python: the ctypes binding of the C runtime (as tfs/reglu_cpu.py) and the tables it reads, which come from the Python
lowering; tern can't load either.
"""
import ctypes
import functools
import hashlib
import os
import subprocess
import sys

import numpy as np

from ternary.paths import ROOT
from . import reglu_mem_layout as ML
from . import reglu_tick as TK

MAX_THREADS = 4          # the executor's threads (the machine is shared)
FAULTS = ('read_oob', 'write_oob', 'protected', 'range', 'overlap', 'domain')
SKIPPABLE = ('F', 'H', 'B', 'DW', 'U', 'Z')
I64P = ctypes.POINTER(ctypes.c_int64)


@functools.lru_cache(maxsize=1)
def lib():
    src = ROOT / 'tfs/reglu_mem.c'
    key = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    d = ROOT / 'build/reglu_mem'
    d.mkdir(parents=True, exist_ok=True)
    so = d / f'{key}.so'
    if not so.exists():
        tmp = so.with_name(f'{key}.{os.getpid()}.tmp.so')
        subprocess.run(['clang', '-O3', '-std=c11', '-fPIC', '-dynamiclib' if sys.platform == 'darwin' else '-shared',
                        str(src), '-o', str(tmp)], check=True)
        tmp.replace(so)
    L = ctypes.CDLL(str(so))
    L.reglu_mem_new.argtypes = [I64P, ctypes.POINTER(I64P)]
    L.reglu_mem_new.restype = ctypes.c_void_p
    L.reglu_mem_free.argtypes = [ctypes.c_void_p]
    L.reglu_mem_tick.argtypes = [ctypes.c_void_p, I64P, I64P, ctypes.c_int64, I64P]
    L.reglu_mem_tick.restype = ctypes.c_int
    L.reglu_mem_outputs.argtypes = [ctypes.c_void_p, I64P]
    L.reglu_mem_stats.argtypes = [ctypes.c_void_p, I64P]
    L.reglu_mem_err_op.argtypes = [ctypes.c_void_p]
    L.reglu_mem_err_op.restype = ctypes.c_int64
    L.reglu_mem_levels.argtypes = [ctypes.c_void_p, I64P, I64P, ctypes.c_int64]
    L.reglu_mem_levels.restype = ctypes.c_int64
    return L


def a64(x):
    return np.ascontiguousarray(np.asarray(x, np.int64).reshape(-1))


def ptr(x):
    return x.ctypes.data_as(I64P)


def unit_ranges(circ):
    """{unit: (first op, end op, exported wires)} of the skippable units, checked: each unit's ops are one contiguous
    range, and they read only inputs, constants, the S unit's wires and their own (so skipping one leaves every other
    unit's values unchanged). Exports: a unit's wires read outside it or emitted as outputs."""
    p = circ.net.program
    ow, lp, li, gp, gi, yw = (p[k] for k in ('ow', 'lp', 'li', 'gp', 'gi', 'yw'))
    no = len(ow)
    spans = circ.spans
    starts = np.array([s for _, s in spans])
    names = [n for n, _ in spans]
    st = np.searchsorted(starts, circ.retained[ow], side='right') - 1        # each op's stage
    stage = np.array([names[k] for k in st]) if no else np.array([])
    op_of = np.full(len(p['initial']), -1, np.int64)
    op_of[ow] = np.arange(no)
    out = {}
    for u in SKIPPABLE:
        idx = np.flatnonzero(stage == u)
        if not len(idx):
            continue
        a, b = int(idx[0]), int(idx[-1]) + 1
        assert b - a == len(idx), f'{u}: ops not contiguous'
        src = np.concatenate([li[lp[a]:lp[b]], gi[gp[a]:gp[b]]])
        so = op_of[src]
        ext = so[(so >= 0) & ((so < a) | (so >= b))]
        assert np.all(stage[ext] == 'S'), f'{u} reads another unit: {set(stage[ext])}'
        mine = ow[a:b]
        inside = np.zeros(len(p['initial']), bool)
        inside[mine] = True
        ra = np.concatenate([li[:lp[a]], li[lp[b]:], gi[:gp[a]], gi[gp[b]:], yw])
        out[u] = (a, b, np.unique(ra[inside[ra]]))
    return out


class MemExec:
    def __init__(self, sh, circ=None, traj=ML.CAND, threads=1, min_width=1024, min_chunk=64):
        """threads: the executor's threads (capped at MAX_THREADS; 1: the single-threaded executor); min_width: the
        narrowest dependency level split across them; min_chunk: the fewest ops the threads take at a time."""
        self.sh, self.lay = sh, ML.Layout(sh)
        self.circ = circ if circ is not None else TK.tick_circuit(sh)
        c, lay = self.circ, self.lay
        p = c.net.program
        # registers: the program's register inputs and outputs (a vector register takes consecutive slots)
        size = {}
        for lay_ in (c.in_layout, c.out_layout):
            for n, (a, b, *_r) in lay_.items():
                if n.startswith('reg.'):
                    assert size.setdefault(n[4:], b - a) == b - a, n
        self.reg_names, self.ri, self.rsize, at = list(size), {}, size, 0
        for n in self.reg_names:
            self.ri[n] = at
            at += size[n]
        nregs = at
        lo, hi, chk = np.zeros(nregs, np.int64), np.zeros(nregs, np.int64), np.zeros(nregs, np.int64)
        for n, (a, b, s, l_, h_) in c.in_layout.items():
            if n.startswith('reg.'):
                i = self.ri[n[4:]]
                lo[i:i + b - a], hi[i:i + b - a], chk[i:i + b - a] = l_, h_, 1
        # regions: a region's write range is the hull of the domains of the ports that read it
        self.rnames = list(lay.regions)
        rix = {r: i for i, r in enumerate(self.rnames)}
        rlo = {r: None for r in self.rnames}
        rhi = dict(rlo)
        for n, spec in lay.reads.items():
            if n not in c.in_layout:
                raise ValueError(f'binding {n} has no port')
            _, _, _, l_, h_ = c.in_layout[n]
            r = spec['region']
            rlo[r] = l_ if rlo[r] is None else min(rlo[r], l_)
            rhi[r] = h_ if rhi[r] is None else max(rhi[r], h_)
        for n, spec in lay.writes.items():
            r = spec['region']
            if rlo[r] is None:
                _, _, _, l_, h_ = c.out_layout[n]
                rlo[r], rhi[r] = l_, h_
        self.rrange = {r: (int(rlo[r] or 0), int(rhi[r] or 0)) for r in self.rnames}
        offs, at = {}, 0
        for r in self.rnames:
            offs[r] = at
            at += lay.size(r)
        self.roff = offs
        rg = [[offs[r], lay.size(r), *self.rrange[r]] for r in self.rnames]
        prot = [[rix[r], a, b] for r in self.rnames for a, b in lay.protected(r)]
        self.mem = np.zeros(at, np.int64)
        # input ports
        pi, benign = [], []
        units = {u: i for i, u in enumerate(SKIPPABLE)}
        for n, (a, b, s, l_, h_) in c.in_layout.items():
            if n.startswith('reg.'):
                pi.append([a, b, 0, self.ri[n[4:]], 0, 0, -1, -1, 0, l_, h_])
                continue
            spec = lay.reads[n]
            ln = lay.size(spec['region'])
            assert b - a <= ln, (n, b - a, ln)
            u = n.split('.')[0]
            zp = self.ri['zp.' + n] if spec['zp'] is not None else -1
            pi.append([a, b, 1, 0, rix[spec['region']], self.ri['addr.' + n], zp, units.get(u, -1), len(benign), l_, h_])
            benign.extend([min(max(0, l_), h_)] * (b - a))
        self.pi = pi
        # output ports
        po = []
        for n, (a, b, s, l_, h_) in c.out_layout.items():
            if n.startswith('reg.'):
                po.append([a, b, 0, self.ri[n[4:]], 0, 0, 0])
            elif n in lay.writes:
                w = c.out_layout['wen.' + n][0]
                po.append([a, b, 1, 0, rix[lay.writes[n]['region']], self.ri['waddr.' + n], w])
            else:
                po.append([a, b, 2, 0, 0, 0, 0])
        missing = set(lay.writes) - set(c.out_layout)
        assert not missing, missing
        # units
        ur = unit_ranges(c)
        un, ex = [], []
        for u in SKIPPABLE:
            if u in ur:
                a, b, x = ur[u]
                un.append([a, b, self.ri['en.' + u], len(ex), len(ex) + len(x)])
                ex.extend(x.tolist())
        un.sort(key=lambda r: r[0])
        self.units = ur
        self._arr = [a64(p[k]) for k in ('initial', 'fw', 'ow', 'lp', 'li', 'lc', 'gp', 'gi', 'gc', 'yw')]
        self._arr += [a64(lo), a64(hi), a64(chk), a64(pi), a64(po), a64(rg), a64(prot or [[-1, 0, 0]]),
                      a64(un or [[0, 0, 0, 0, 0]]), a64(ex or [0]), a64(benign or [0])]
        dims = a64([len(p['initial']), len(p['fw']), len(p['ow']), len(p['yw']), nregs, len(pi), len(po),
                    len(rg), len(prot), len(un), self.ri['dom'], min(max(int(threads), 1), MAX_THREADS),
                    int(min_width), int(min_chunk)])
        self.threads = min(max(int(threads), 1), MAX_THREADS)
        arrp = (I64P * len(self._arr))(*[ptr(x) for x in self._arr])
        self._ctx = lib().reglu_mem_new(ptr(dims), arrp)
        if not self._ctx:
            raise MemoryError('reglu_mem_new')
        self.regs = np.zeros(nregs, np.int64)
        self.set_regs(traj=traj, mode=0, tau=0, wver=traj)
        if 'a.intervention_target' in self.ri:          # (compile_graph's initial state)
            self.set_regs(**{'a.intervention_target': 1})
        self.prime()
        self.faults = np.zeros(len(FAULTS), np.int64)
        self.ny = len(p['yw'])

    def prime(self):
        """the address, zero-page and write-address registers for the current task registers (the Python twin of what
        the previous tick's S unit computes; for a state the host wrote, e.g. the first tick)."""
        regs = {n: self.reg(n) for n in self.reg_names if self.rsize[n] == 1}
        for n, spec in self.lay.reads.items():
            self.set_regs(**{'addr.' + n: ML.addr_of(spec, regs)})
            if spec['zp'] is not None:
                self.set_regs(**{'zp.' + n: int(ML.cond_of(spec['zp'], regs))})
        for n, spec in self.lay.writes.items():
            self.set_regs(**{'waddr.' + n: ML.addr_of(spec, regs)})

    def __del__(self):
        if getattr(self, '_ctx', None):
            lib().reglu_mem_free(self._ctx)
            self._ctx = None

    # ------------------------------------------------------------ state
    def set_regs(self, **kw):
        for k, v in kw.items():
            self.regs[self.ri[k]:self.ri[k] + self.rsize[k]] = v

    def reg(self, k):
        v = self.regs[self.ri[k]:self.ri[k] + self.rsize[k]]
        return int(v[0]) if self.rsize[k] == 1 else v.copy()

    def region(self, r):
        """a writable view of region r."""
        a = self.roff[r]
        return self.mem[a:a + self.lay.size(r)].reshape(self.lay.regions[r])

    def set_range(self, r, lo, hi):
        """change region r's write range (for tests of the range check)."""
        i = self.rnames.index(r)
        rg = self._arr[15].reshape(-1, 4)
        rg[i, 2], rg[i, 3] = lo, hi

    def load_ref(self, M, traj=ML.CAND):
        """every region from the reference memory M (versioned regions: version traj), the judge's mode request = 1."""
        for r in self.rnames:
            self.region(r)[...] = self.lay.ref_region(M, r, traj, self.region(r))
        self.region('judge')[0] = 1
        self.set_regs(t=int(M['t']), dom=0)

    # ------------------------------------------------------------ running
    def tick(self, skip=False):
        f = np.zeros(len(FAULTS), np.int64)
        rc = lib().reglu_mem_tick(self._ctx, ptr(self.regs), ptr(self.mem), int(bool(skip)), ptr(f))
        if rc:
            more = f': registers outside their domains {self.reg_misses()}' if rc == 10 else ''
            if rc in (1, 2, 3):
                more = f': int64 overflow at op {self.err_op()}'
            raise ArithmeticError(f'reglu_mem tick error {rc}{more}')
        self.faults += f
        return dict(zip(FAULTS, f.tolist()))

    def reg_misses(self):
        lo, hi, chk = self._arr[10], self._arr[11], self._arr[12]
        bad = np.flatnonzero(chk.astype(bool) & ((self.regs < lo) | (self.regs > hi)))
        name = {}
        for n in self.reg_names:
            for k in range(self.rsize[n]):
                name[self.ri[n] + k] = n if self.rsize[n] == 1 else f'{n}[{k}]'
        return [(name[i], int(self.regs[i]), int(lo[i]), int(hi[i])) for i in bad]

    def stats(self):
        """cumulative seconds in ticks, in the program's evaluation, in wide levels (threads > 1); the levels run wide
        and narrow."""
        o = np.zeros(5, np.int64)
        lib().reglu_mem_stats(self._ctx, ptr(o))
        return dict(tick_s=o[0] / 1e9, eval_s=o[1] / 1e9, wide_s=o[2] / 1e9, wide_levels=int(o[3]),
                    narrow_levels=int(o[4]))

    def err_op(self):
        """the op of the last tick's int64 overflow (the first in program order), -1 if none."""
        return int(lib().reglu_mem_err_op(self._ctx))

    def levels(self):
        """the threaded schedule: per segment (first op, end op, levels, ops in levels at least min_width wide), and
        every level's width (threads > 1 only)."""
        nseg = 2 * len(self.units) + 2
        seg = np.zeros(4 * nseg, np.int64)
        width = np.zeros(len(self.circ.net.program['ow']) + 1, np.int64)
        r = lib().reglu_mem_levels(self._ctx, ptr(seg), ptr(width), len(width))
        if r < 0:
            return None
        ns, nl = divmod(int(r), 1000000)
        return seg[:4 * ns].reshape(ns, 4), width[:nl]

    def outputs(self):
        y = np.zeros(self.ny, np.int64)
        lib().reglu_mem_outputs(self._ctx, ptr(y))
        return {n: y[a:b].reshape(s) for n, (a, b, s, _, _) in self.circ.out_layout.items()}

    def start(self, skip=False):
        """the idle tick that turns the judge's mode request into the first training tick's registers."""
        assert self.reg('mode') == 0
        return self.tick(skip)


def diff_regions(ex, M, regions=None, traj=ML.CAND):
    """the regions of the executor's memory that differ from the reference memory M (the judge's region excepted)."""
    bad = []
    for r in regions if regions is not None else ex.rnames:
        if r == 'judge':
            continue
        if not np.array_equal(ex.region(r), ex.lay.ref_region(M, r, traj, ex.region(r))):
            bad.append(r)
    return bad


def regions_of_ref_key(lay, key):
    """the executor regions holding reference memory key `key` (a region name of tfs/reglu_tick_ref.py's memory)."""
    if '/' not in key:
        return [key]
    k, n = key.split('/', 1)
    kind = 'g' if n in lay.gains else 'c' if n in lay.ctens else 'w'
    if k in ('P', 'm'):
        return [k + kind]
    if k == 'W8':
        return ['W8' + kind]
    if k == 'e':
        return ['e' + kind]
    if k == 'r2':
        return ['r2lo/' + kind, 'r2hi/' + kind]
    if k == 'c':
        return ['c']
    if k in ('G', 'k', 'M'):
        return [k + kind]
    if k in ('pm', 'nm'):
        return [k + '/' + ('E' if n == 'E' else n.split('.')[1])]
    if k == 'gacc':
        return ['gacc']
    if k == 'S2':
        return ['S2' + kind]
    raise KeyError(key)


def domain_misses(ex):
    """the enabled memory ports whose block (at this tick's address registers) has a cell outside the port's domain
    (a diagnosis of a domain fault: the executor only counts them)."""
    out = []
    units = {u: i for i, u in enumerate(SKIPPABLE)}
    for n, (a, b, s, lo, hi) in ex.circ.in_layout.items():
        if n.startswith('reg.'):
            continue
        u = n.split('.')[0]
        if u in units and not ex.reg('en.' + u):
            continue
        spec = ex.lay.reads[n]
        if spec['zp'] is not None and ex.reg('zp.' + n):
            continue
        off = ex.reg('addr.' + n)
        blk = ex.region(spec['region']).reshape(-1)[off:off + b - a]
        if len(blk) == b - a and ((blk < lo) | (blk > hi)).any():
            out.append((n, off, int(blk.min()), int(blk.max()), lo, hi))
    return out
