"""Faster exact CPU execution of packed recurrent ReGLU archives (tfs/packed_reglu_fast.c).

IncrementalPackedNetwork  a PackedNetwork whose step recomputes only the gates downstream of a changed wire (the wires
                          persist between calls; a microtick changes the inputs of about 30% of the gates)
run_parallel              many conversations at once, one incremental executor per thread

They give packed_reglu.c's results and errors bit for bit; docs/tfs_packed_reglu_fast.md has the measurements.
"""
import ctypes
import functools
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import numpy as np
from ternary.paths import ROOT
from .packed_reglu import PackedNetwork, U32, U8, I64

@functools.lru_cache(maxsize=1)
def library():
    src = Path(__file__).with_name('packed_reglu_fast.c')
    tag = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    directory = ROOT / 'build/packed_reglu_fast'
    directory.mkdir(parents=True, exist_ok=True)
    lib = directory / (tag + '.so')
    if not lib.exists():
        fd, name = tempfile.mkstemp(suffix='.so', dir=directory)
        os.close(fd)
        tmp = Path(name)
        try:
            subprocess.run(['clang', '-O3', '-std=c11', '-fPIC', '-dynamiclib' if sys.platform == 'darwin' else '-shared',
                            str(src), '-o', str(tmp)], check=True)
            tmp.replace(lib)
        finally:
            tmp.unlink(missing_ok=True)
    so = ctypes.CDLL(str(lib))
    so.inc_new.argtypes = [ctypes.c_int64] * 4 + [U32, I64, U32, U32, U32, U32, U8, U32, U32, U8]
    so.inc_new.restype = ctypes.c_void_p
    so.inc_step.argtypes = [ctypes.c_void_p, ctypes.c_int64, U32, I64, I64, I64]
    so.inc_step.restype = ctypes.c_int
    so.inc_free.argtypes = [ctypes.c_void_p]
    so.inc_free.restype = None
    U16, P32 = ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint32)
    so.inc_counters.argtypes = [ctypes.c_void_p, U16, ctypes.c_int64, P32, P32, P32]
    so.inc_counters.restype = None
    so.inc_keep.argtypes = [ctypes.c_void_p, P32, P32, P32]
    so.inc_keep.restype = ctypes.c_int
    so.inc_live.argtypes = [ctypes.c_void_p]
    so.inc_live.restype = ctypes.POINTER(ctypes.c_uint8)
    return so


class IncrementalPackedNetwork(PackedNetwork):
    """PackedNetwork with persistent wires: a step evaluates only the gates whose inputs changed since the previous
    step (the first step, and the first after an error, evaluate all of them). `evaluated` is the last step's count."""

    def __init__(self, p):
        super().__init__(p)
        q = self.packed
        self._lock = threading.Lock()
        self._h = library().inc_new(int(q['wire_count'][0]), len(q['fw']), len(q['ow']), len(q['constant_index']),
                                    *self.ptrs[:10])
        if not self._h:
            raise MemoryError('incremental ReGLU state')
        self._yw = q['yw'].ctypes.data_as(U32)
        self._stats = np.zeros(1, np.int64)
        self.evaluated = 0
        nw, edges = int(q['wire_count'][0]), len(q['li']) + len(q['gi'])
        self.state_bytes = 8 * nw + 4 * (nw + 1) + 4 * edges + 8 * ((len(q['ow']) + 63) // 64)

    def step(self, flat):
        flat = np.ascontiguousarray(flat, dtype=np.int64)
        p = self.packed
        if flat.shape != (len(p['fw']),):
            raise ValueError('State ABI shape')
        out = np.empty(len(p['yw']), np.int64)
        with self._lock:
            if not self._h:
                raise ValueError('closed')
            status = library().inc_step(self._h, len(out), self._yw, flat.ctypes.data_as(I64), out.ctypes.data_as(I64),
                                        self._stats.ctypes.data_as(I64))
            self.evaluated = int(self._stats[0])
        if status:
            raise ArithmeticError(f'Packed ReGLU overflow/allocation error {status}')
        return out

    def counters(self, groups, ngroups):
        """Turn on the per-group counters and the kept analysis (space/reglu_live; groups: a group id per gate, uint16).
        After each step, self.counts holds per group: ev, ch, nz, keep, keepo, chkeep (packed_reglu_fast.c), and
        live() the per-wire kept bits (1 next state, 2 observers)."""
        P32 = ctypes.POINTER(ctypes.c_uint32)
        self._groups = np.ascontiguousarray(groups, np.uint16)
        if self._groups.shape != (len(self.packed['ow']),) or (len(self._groups) and self._groups.max() >= ngroups):
            raise ValueError('a group id per gate, below ngroups')
        self._counts = np.zeros((6, ngroups), np.uint32)
        self.counts = dict(zip(('ev', 'ch', 'nz', 'keep', 'keepo', 'chkeep'), self._counts))
        c = [self._counts[k].ctypes.data_as(P32) for k in range(6)]
        with self._lock:
            library().inc_counters(self._h, self._groups.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), ngroups, *c[:3])
            if library().inc_keep(self._h, *c[3:]):
                raise MemoryError('kept analysis')

    def live(self):
        """The per-wire kept bits of the last step (a copy)."""
        with self._lock:
            p = library().inc_live(self._h)
            return np.ctypeslib.as_array(p, (int(self.packed['wire_count'][0]),)).copy()

    def close(self):
        with self._lock:
            if self._h:
                library().inc_free(self._h)
                self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def run_parallel(net, prompts, limit=None, threads=None):
    """Run.run for many prompts on `threads` threads, each with its own IncrementalPackedNetwork over net's arrays
    (the native step releases the GIL): the Runs, in prompt order. Each thread's executor holds its own wires
    (IncrementalPackedNetwork.state_bytes)."""
    from concurrent.futures import ThreadPoolExecutor
    from .recurrent_actor import Run

    threads = threads or min(len(prompts), os.cpu_count() or 1)
    nets = [IncrementalPackedNetwork(net.packed) for _ in range(threads)]
    runs = [None] * len(prompts)

    def work(k):
        for i in range(k, len(prompts), threads):
            r = Run(nets[k])
            r.run(prompts[i], limit)
            r.graph = net
            runs[i] = r

    try:
        with ThreadPoolExecutor(threads) as ex:
            for f in [ex.submit(work, k) for k in range(threads)]:
                f.result()
    finally:
        for n in nets:
            n.close()
    return runs
