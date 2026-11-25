"""The Python side of the tern builder (tfs/tbuild/*.tern): run a tern build, read the program arrays it saved, and
hash them as tfs/packed_reglu.program_digest hashes a Network's program, so a tern build and the Python lowering
(the reference) compare hash for hash.

Python, not tern: it spawns the tern build (tern has no process builtin) and calls the Python reference builder.
"""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tfs.packed_reglu import program_digest

ROOT = Path(__file__).resolve().parents[2]
ORDER = ('initial', 'fw', 'ow', 'lp', 'li', 'lc', 'gp', 'gi', 'gc', 'yw')


def load_dir(d):
    return {k: np.load(Path(d) / f'{k}.npy') for k in ORDER}


def digest(program):
    return program_digest(SimpleNamespace(program={k: np.ascontiguousarray(program[k], np.int64) for k in ORDER}))


def run_tern(src, args, compiled=False, timeout=600, env=None):
    """Run a tern program (interpreted, or compiled with ternc); returns its stdout."""
    src = str(src)
    if compiled:
        cmd = [sys.executable, '-m', 'tern.compiler', src, '--run', '--', *map(str, args)]
    else:
        cmd = [sys.executable, '-m', 'tern', src, *map(str, args)]
    e = dict(os.environ, **(env or {}))
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=e)
    if r.returncode:
        raise RuntimeError(f'tern build failed ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}')
    return r.stdout


def load_layout(d):
    """(in_layout, out_layout, spans, builder size) as tfs/reglu_tick.LazyCircuit records them, from layout.txt."""
    ins, outs, spans, size = {}, {}, [], None
    for line in (Path(d) / 'layout.txt').read_text().splitlines():
        f = line.split(' ')
        if f[0] in ('in', 'out'):
            shape = tuple(int(x) for x in f[6].split(',')) if len(f) > 6 and f[6] else ()
            (ins if f[0] == 'in' else outs)[f[1]] = (int(f[2]), int(f[3]), shape, int(f[4]), int(f[5]))
        elif f[0] == 'span':
            spans.append((f[1], int(f[2])))
        elif f[0] == 'size':
            size = int(f[1])
    return ins, outs, spans, size


TICK = ROOT / 'tfs' / 'tbuild' / 'tick.tern'


def build_tick(sh, out_dir=None, compiled=True, timeout=3600):
    """tfs/reglu_tick.tick_circuit(sh) built by the tern builder: a LazyCircuit (net, in_layout, out_layout, gates,
    wires, edges, spans, size, retained; benign / run / stage_counts / port_cells work as on the Python build). The
    program arrays stay in out_dir (a temporary directory by default)."""
    import tempfile
    import time
    from tfs.flat_reglu import Network
    from tfs.reglu_tick import LazyCircuit
    from tfs.tbuild import spec
    d = Path(out_dir or tempfile.mkdtemp(prefix='tbuild_'))
    d.mkdir(parents=True, exist_ok=True)
    spec.write(sh, d / 'spec.txt')
    t0 = time.time()
    log = run_tern(TICK, [d / 'spec.txt', d], compiled=compiled, timeout=timeout)
    prog = load_dir(d)
    c = LazyCircuit.__new__(LazyCircuit)
    c.in_layout, c.out_layout, c.spans, c.size = load_layout(d)
    c.net = Network(prog, {'x': np.zeros(len(prog['fw']), np.int64)}, {}, {}, dict(format='reglu-tick-v0'))
    c.gates = len(prog['ow'])
    c.retained = np.load(d / 'retained.npy')
    c.wires = len(prog['initial'])
    c.edges = len(prog['li']) + len(prog['gi'])
    c.build_s = time.time() - t0
    c.build_log = log.strip()
    c.dir = d
    return c
