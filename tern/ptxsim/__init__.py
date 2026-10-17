"""A simulator for the subset of NVIDIA PTX that tern's gpu kernels compile to (docs/cuda.md).

    from tern import ptxsim
    ptxsim.run(ptx_text, entry, grid=(gx, gy, gz), block=(tx, ty, tz), params=[...])

Each item of `params` matches one PTX parameter of the entry: a numpy array for a buffer (a .u64
address; updated in place), a Python int for an integer parameter, a float for .f32 / .f64.
Errors (bad PTX, unsupported instructions, out-of-bounds or unaligned accesses, collective misuse,
deadlocks, results the PTX ISA leaves undefined) raise PtxError naming the instruction and thread.

The instructions follow the PTX ISA definitions; see tests/test_ptxsim.py for the corner cases.
TERN_PTXSIM_TRACE=1 prints every executed instruction (with its lane count) to stderr.
"""

import os
from collections import OrderedDict

from .parse import PtxError, parse

__all__ = ["run", "PtxError", "parse_module", "program"]

_modules = OrderedDict()
_programs = OrderedDict()
_CACHE = 32


def parse_module(text):
    m = _modules.get(text)
    if m is None:
        m = parse(text)
        _modules[text] = m
        if len(_modules) > _CACHE:
            _modules.popitem(last=False)
    else:
        _modules.move_to_end(text)
    return m


def program(text, entry):
    """The decoded program of one entry (cached by module text and entry name)."""
    from .machine import Program
    trace = bool(os.environ.get("TERN_PTXSIM_TRACE"))
    key = (text, entry, trace)
    p = _programs.get(key)
    if p is None:
        p = Program(parse_module(text), entry, trace=trace)
        _programs[key] = p
        if len(_programs) > _CACHE:
            _programs.popitem(last=False)
    else:
        _programs.move_to_end(key)
    return p


def run(ptx_text, entry, grid=(1, 1, 1), block=(1, 1, 1), params=(), max_steps=None):
    """Run one launch of `entry`. Buffers (numpy arrays) in params are updated in place.
    Returns a dict of statistics (basic-block steps, waves)."""
    from .launch import launch
    return launch(program(ptx_text, entry), grid, block, params, max_steps=max_steps)
