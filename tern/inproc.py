"""Calling tern code from Python, in-process (docs/selfhost.md).

    from tern.inproc import tern_fn
    check = tern_fn("prove", "check_text")      # the tern function prove.check_text (tern/std/prove.tern)
    check(text)                                 # -> its result, as the interpreter's values (str, int, list, ...)

The parts of tern's implementation written in tern (the prover, the rule pass) run in one Interpreter per
process, created on first use: a file that never needs them pays nothing. The modules are imported from
tern/std/ (whatever the current directory or TERN_PATH hold), each once; their module-level state lives as long
as the process.
"""

import sys

from .std import STD_DIR

_STATE = {}


def _interp():
    it = _STATE.get("interp")
    if it is None:
        from .interp import Interpreter
        it = Interpreter(out=lambda line: None)
        _STATE["interp"] = it
        _STATE["loaded"] = set()
    return it


def tern_fn(module, name):
    """A Python callable running the top-level function `name` of the std module `module` (tern/std/MODULE.tern)
    in the shared interpreter; arguments and results are the interpreter's values."""
    from .interp import RECURSION_LIMIT
    it = _interp()
    if module not in _STATE["loaded"]:
        it.run(f"import {module}\n", path=str(STD_DIR / f"_inproc_{module}.tern"))  # imports resolve in tern/std
        _STATE["loaded"].add(module)
    f = it.globals.vars[f"{module}.{name}"]

    def call(*args):
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, RECURSION_LIMIT))
        try:
            return it.call(f, list(args), None)
        finally:
            sys.setrecursionlimit(limit)
    return call
