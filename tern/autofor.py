"""`auto parallel for i in lo..hi { body }` / `auto gpu parallel for ...`: a parallel loop whose backend is chosen
by measurement (LANGUAGE.md §18, docs/adapt.md); `let s = auto gpu parallel sum i in lo..hi { ... }` (also min
max all any, or an assignment `s = ...`): a reduction on the CPU cores or the GPU, chosen the same way.

Lowered at parse time to

    let %lo = lo; let %hi = hi
    let %b = backend.pick("line:col", %hi - %lo, ncand)
    let %t = clock_ns()
    if %b == 0 { for i in %lo..%hi body }                  # sequential
    else if %b == 1 { parallel for i in %lo..%hi body }    # all CPU cores
    else { gpu parallel for i in %lo..%hi body }           # Metal (auto gpu only)
    backend.record("line:col", %hi - %lo, %b, clock_ns() - %t)

The body is the same in every branch (a copy each), so it must satisfy the parallel-loop rules (and the GPU's,
with `gpu`), which make every branch compute the same result: the choice changes only the time
(tern/std/backend.tern has the policy). The std module is imported under the private name _lrn_backend.
"""

import copy

from . import parser as P


def at_auto_reduce(p):
    """`let NAME = auto [gpu] parallel OP` or `NAME = auto [gpu] parallel OP`: an auto reduction (a statement)."""
    k = 1 if p.at("keyword", "let") else 0
    if p.toks[p.i + k].kind != "name" or not p.peek_op(k + 1, "=") or not p.at_word("auto", k + 2):
        return False
    g = 1 if p.at_word("gpu", k + 3) else 0
    return p.at_word("parallel", k + 3 + g) and any(p.at_word(op, k + 4 + g) for op in P.REDUCTIONS)


def parse_reduce(p):
    """`let s = auto gpu parallel OP i in lo..hi { body }`: OP over the CPU cores or the GPU, chosen by measured
    time like `auto parallel for` (the two forms combine exactly the same values: tern/parallel.py)."""
    is_let = p.at("keyword", "let")
    if is_let:
        p.advance()
    target = p.advance()
    p.advance()  # =
    pos = p.advance().pos  # auto
    if not p.at_word("gpu", 0):
        from .runtime import TernError
        raise TernError("auto parallel reductions choose between the CPU cores and the GPU: write "
                        "`auto gpu parallel ...`", pos)
    red = p.par_reduce()
    p.uses_auto = True
    p.auto_count = getattr(p, "auto_count", 0) + 1
    pre = f"_lrnA{p.auto_count}"
    site = f"{pos[0]}:{pos[1]}"
    n = f"{pre}_hi - {pre}_lo"
    bind = f"let {target.value}" if is_let else target.value
    src = "\n".join([
        f"let {pre}_lo = _lrnPLO",
        f"let {pre}_hi = _lrnPHI",
        f'let {pre}_b = _lrn_backend.pick_from("{site}", {n}, 1, 3)',
        f"let {pre}_t = clock_ns()",
        f"{bind} = match {pre}_b {{",
        f"    1 => parallel {red.op} {red.var} in {pre}_lo..{pre}_hi {{ _lrnPBODY }}",
        f"    _ => gpu parallel {red.op} {red.var} in {pre}_lo..{pre}_hi {{ _lrnPBODY }}",
        "}",
        f'_lrn_backend.record("{site}", {n}, {pre}_b, clock_ns() - {pre}_t)',
    ])
    stmts = P.Parser(src).program().stmts
    return [_subst(s, pos, red) for s in stmts]


def at_auto(p):
    return p.at_word("auto", 0) and ((p.at_word("parallel", 1) and p.at_word("for", 2)) or
                                     (p.at_word("gpu", 1) and p.at_word("parallel", 2) and p.at_word("for", 3)))


def parse(p):
    pos = p.advance().pos  # auto
    gpu = p.at_word("gpu", 0)
    if gpu:
        p.advance()
    loop = p.par_for("gpu" if gpu else "cpu")
    p.uses_auto = True
    p.auto_count = getattr(p, "auto_count", 0) + 1
    pre = f"_lrnA{p.auto_count}"
    site = f"{pos[0]}:{pos[1]}"
    ncand = 3 if gpu else 2
    n = f"{pre}_hi - {pre}_lo"
    src = "\n".join([
        f"let {pre}_lo = _lrnPLO",
        f"let {pre}_hi = _lrnPHI",
        f'let {pre}_b = _lrn_backend.pick("{site}", {n}, {ncand})',
        f"let {pre}_t = clock_ns()",
        f"if {pre}_b == 0 {{",
        f"    for {loop.var} in {pre}_lo..{pre}_hi {{ _lrnPBODY }}",
        f"}} else if {pre}_b == 1 {{",
        f"    parallel for {loop.var} in {pre}_lo..{pre}_hi {{ _lrnPBODY }}",
        "} else {",
        f"    gpu parallel for {loop.var} in {pre}_lo..{pre}_hi {{ _lrnPBODY }}" if gpu else "",
        "}",
        f'_lrn_backend.record("{site}", {n}, {pre}_b, clock_ns() - {pre}_t)',
    ])
    stmts = P.Parser(src).program().stmts
    return [_subst(s, pos, loop) for s in stmts]


def _subst(obj, pos, loop):
    from dataclasses import fields, is_dataclass
    if isinstance(obj, P.Name) and obj.name in ("_lrnPLO", "_lrnPHI"):
        return copy.deepcopy(loop.lo if obj.name == "_lrnPLO" else loop.hi)
    if isinstance(obj, P.Block) and len(obj.stmts) == 1 and isinstance(obj.stmts[0], P.Name) \
            and obj.stmts[0].name == "_lrnPBODY":
        return copy.deepcopy(loop.body)
    if is_dataclass(obj) and not isinstance(obj, type):
        if isinstance(obj, P.Node):
            obj.pos = pos
        for f in fields(obj):
            setattr(obj, f.name, _subst(getattr(obj, f.name), pos, loop))
        return obj
    if isinstance(obj, list):
        return [_subst(x, pos, loop) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_subst(x, pos, loop) for x in obj)
    return obj
