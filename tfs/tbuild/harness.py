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
