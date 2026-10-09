"""Delta debugging over a generated program tree (tern/fuzz/gen.py).

Passes, repeated until nothing shrinks: delete chunks of statements in every block (ddmin
style, halving chunk sizes), unwrap `if` / `while` into their bodies, and replace each
expression by the simplest expression of its type or by one of its same-typed sub-expressions.
A candidate is kept only if `interesting(src)` holds, which re-runs the type checker and both
implementations, so the result stays well-typed and keeps the same kind of mismatch.
"""

import time

from . import gen as G


def _blocks(stmts, out):
    out.append(stmts)
    for s in stmts:
        for b in s.blocks:
            _blocks(b, out)
    return out


def _exprs_of(stmts, out):
    for s in stmts:
        for p in s.parts:
            if isinstance(p, G.Expr):
                _walk(p, out)
        for b in s.blocks:
            _exprs_of(b, out)
    return out


def _walk(e, out):
    out.append(e)
    for k in e.kids():
        _walk(k, out)


class Budget(Exception):
    pass


def minimize(tree, gen, interesting, max_seconds=600, max_tests=600):
    """Shrink tree in place; returns (source, info of the last interesting run, tests run)."""
    t0 = time.time()
    tests = [0]
    best = [None]
    seen = {}

    def test():
        if time.time() - t0 > max_seconds or tests[0] >= max_tests:
            raise Budget()
        src = G.render(tree)
        if src in seen:
            return seen[src]
        tests[0] += 1
        ok, info = interesting(src)
        seen[src] = ok
        if ok:
            best[0] = info
        return ok

    def pass_delete():
        changed = False
        for block in _blocks(tree, []):
            n = len(block)
            chunk = max(1, n // 2)
            while chunk >= 1:
                i = 0
                while i < len(block):
                    sl = block[i:i + chunk]
                    keep = [s for s in sl if s.fixed]
                    if len(keep) == len(sl):
                        i += chunk
                        continue
                    block[i:i + chunk] = keep
                    if test():
                        changed = True
                        i += len(keep)
                    else:
                        block[i:i + len(keep)] = sl
                        i += chunk
                if chunk == 1:
                    break
                chunk //= 2
        return changed

    def pass_unwrap():
        changed = False
        for block in _blocks(tree, []):
            i = 0
            while i < len(block):
                s = block[i]
                if s.kind in ("if", "while") and not s.fixed:
                    for b in s.blocks:
                        repl = list(b)
                        if s.kind == "while":
                            repl = [G.Stmt("line", [f"let {s.var} = 0"])] + repl
                        block[i:i + 1] = repl
                        if test():
                            changed = True
                            break
                        block[i:i + len(repl)] = [s]
                i += 1
        return changed

    def pass_exprs():
        changed = False
        for e in _exprs_of(tree, []):
            old = e.parts
            cands = []
            s = gen.simplest(e.ty)
            if s is not None:
                cands.append(s.parts)
            for k in e.kids():
                if k.ty == e.ty:
                    cands.append(k.parts)
            for c in cands:
                if "".join(p if isinstance(p, str) else p.render() for p in c) == e.render():
                    continue
                e.parts = list(c)
                if test():
                    changed = True
                    break
                e.parts = old
        return changed

    try:
        progress = True
        while progress:
            progress = pass_delete()
            progress = pass_unwrap() or progress
            progress = pass_exprs() or progress
    except Budget:
        pass
    return G.render(tree), best[0], tests[0]
