"""Static proofs about tern functions: `theorem` statements and loop `invariant`s (LANGUAGE.md §34, docs/adapt.md).

    fn sum_to(n) {
        let s = 0
        for i in 0..n {
            invariant 2 * s == i * i - i       # checked at run time like an assert; used here for induction
            s = s + i
        }
        return s
    }
    theorem gauss(n) {
        requires n >= 0
        ensures 2 * sum_to(n) == n * n - n
    }

A theorem is checked when the file is parsed (by the interpreter, the compiler and tern.check alike): it is
**proved** for every 40-trit value of its variables that satisfies `requires`, or the file does not load. The
error is a counterexample (the theorem is false), or the reason the prover could not decide it.

The prover is written in tern: tern/std/prove.tern (symbolic execution into polynomials over Z/3^40 with sym's
normal forms, induction for loops and recursion, Fourier-Motzkin, counterexample search; its header explains
what a proof is). This module keeps what belongs to the Python parser: parsing and lowering `theorem`,
`invariant` and `decreases`, and check_theorems, which hands the theorems and the functions they reach to the tern
prover in the AST interchange format (tern/astdump.py, read by tern/std/sexpr.tern; docs/selfhost.md), in-process
(tern/inproc.py), and turns its verdict into a TernError at the right position.

Verdicts are deterministic, so they are cached by a hash of the handed-over text and of the prover's sources: in
memory, and on disk in ~/.cache/tern/proofs (TERN_PROOF_CACHE: another directory, or `off`). A file without
theorems never starts the prover.
"""

import hashlib
import os
from pathlib import Path

from . import parser as P
from .runtime import TernError


def P_walk(n):
    """Every node under n (n first), in a stack order: the last field's subtree first."""
    from dataclasses import fields, is_dataclass
    stack = [n]
    while stack:
        x = stack.pop()
        if isinstance(x, P.Node):
            yield x
        if is_dataclass(x) and not isinstance(x, type):
            for f in fields(x):
                v = getattr(x, f.name)
                if isinstance(v, list):
                    stack.extend(v)
                elif is_dataclass(v):
                    stack.append(v)


# ------------------------------------------------------------------ checking theorems (tern/std/prove.tern)

# What a verdict depends on besides the text: the prover and what runs it.
PROVER_SOURCES = ("std/prove.tern", "std/sym.tern", "std/sexpr.tern", "std/prelude.tern", "std/strings.tern",
                  "std/map.tern", "interp.py")
_memo = {}
_sources = []  # the digest of PROVER_SOURCES (once per process)


def _theorem_parts(th):
    return th.requires + th.ensures + ([th.decreases] if th.decreases is not None else [])


def theorem_text(theorems, stmts):
    """The theorems and the file's functions they reach (calls, transitively), in the AST interchange format."""
    from .astdump import _str, dump
    funcs = {}
    for s in stmts:
        if isinstance(s, P.Func):
            funcs[s.name] = s  # (the last definition of a name)
    todo = [n.name for th in theorems for part in _theorem_parts(th) for n in P_walk(part) if isinstance(n, P.Name)]
    keep = set()
    while todo:
        name = todo.pop()
        if name in funcs and name not in keep:
            keep.add(name)
            todo += [n.name for n in P_walk(funcs[name]) if isinstance(n, P.Name)]
    parts = [dump(f) for name, f in funcs.items() if name in keep]
    for th in theorems:
        parts.append(f"(Theorem@{th.pos[0]}:{th.pos[1]} {_str(th.name)} {dump(th.params)} {dump(th.requires)} "
                     f"{dump(th.ensures)} {dump(th.decreases)})")
    return "[" + " ".join(parts) + "]", [funcs[name] for name in funcs if name in keep]


def _cache_dir():
    spec = os.environ.get("TERN_PROOF_CACHE", "")
    if spec.lower() in ("off", "0", "no"):
        return None
    return Path(spec) if spec else Path.home() / ".cache" / "tern" / "proofs"


def _key(text):
    if not _sources:
        h = hashlib.sha256()
        here = Path(__file__).resolve().parent
        for name in PROVER_SOURCES:
            h.update((here / name).read_bytes())
        _sources.append(h.hexdigest())
    return hashlib.sha256((_sources[0] + text).encode()).hexdigest()


def verdict(text):
    """The tern prover's verdict on theorem_text: "" (every theorem proved) or "LINE COL message" (cached)."""
    key = _key(text)
    if key in _memo:
        return _memo[key]
    d = _cache_dir()
    path = d / key if d is not None else None
    if path is not None and path.exists():
        try:
            out = path.read_text()
            _memo[key] = out
            return out
        except OSError:
            pass
    from .inproc import tern_fn
    out = tern_fn("prove", "check_text")(text)
    _memo[key] = out
    if path is not None:
        try:
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / f".{key}.{os.getpid()}"
            tmp.write_text(out)
            os.replace(tmp, path)
        except OSError:
            pass
    return out


def check_theorems(theorems, stmts):
    """Prove every theorem, or raise a TernError for the first one that isn't proved (false, with a counterexample,
    or not provable, with the reason), at the position the prover names."""
    text, funcs = theorem_text(theorems, stmts)
    out = verdict(text)
    if not out:
        return
    line, col, msg = out.split(" ", 2)
    where = {}
    for root in funcs + [part for th in theorems for part in _theorem_parts(th)]:
        for n in P_walk(root):
            where.setdefault(n.pos[:2], n.pos)
    for th in theorems:
        where.setdefault(th.pos[:2], th.pos)
    at = (int(line), int(col))
    raise TernError(msg, where.get(at, at))


# ------------------------------------------------------------------ invariants and theorems (parser hooks)


def at_invariant(p):
    """`invariant EXPR` as a statement (invariant stays an ordinary name elsewhere)."""
    if not p.at_word("invariant", 0):
        return False
    nxt = p.toks[p.i + 1]
    return not (nxt.kind in ("newline", "eof") or (nxt.kind == "op" and nxt.value in ("=", "(", ".", "[", ")", ",", "}")))


def parse_invariant(p):
    """`invariant cond` -> assert(cond, "invariant ..."), marked so the prover finds the condition."""
    t = p.advance()
    start = p.i
    cond = p.expression()
    text = " ".join(str(x.value) for x in p.toks[start:p.i] if x.value is not None)
    call = P.Call(t.pos, P.Name(t.pos, "assert"), [cond, P.Literal(t.pos, f"invariant {text} failed")])
    call.invariant = cond
    return call


def invariant_of(s):
    return getattr(s, "invariant", None)


def at_decreases(p):
    """`decreases EXPR` as a statement in a loop body (decreases stays an ordinary name elsewhere)."""
    if not p.at_word("decreases", 0):
        return False
    nxt = p.toks[p.i + 1]
    return not (nxt.kind in ("newline", "eof") or (nxt.kind == "op" and nxt.value in ("=", "(", ".", "[", ")", ",", "}")))


def parse_decreases(p):
    """`decreases m` -> assert(m >= 0, ...) (checked at run time), marked so the prover finds the measure."""
    t = p.advance()
    start = p.i
    m = p.expression()
    text = " ".join(str(x.value) for x in p.toks[start:p.i] if x.value is not None)
    call = P.Call(t.pos, P.Name(t.pos, "assert"), [P.Binary(t.pos, ">=", m, P.Literal(t.pos, 0)),
                                                   P.Literal(t.pos, f"decreases {text}: the measure is negative")])
    call.decreases = m
    return call


def decreases_of(s):
    return getattr(s, "decreases", None)


class Theorem:
    def __init__(self, pos, name, params, requires, ensures, decreases=None):
        self.pos, self.name, self.params, self.requires, self.ensures = pos, name, params, requires, ensures
        self.decreases = decreases


def at_theorem(p):
    return p.at_word("theorem", 0) and p.toks[p.i + 1].kind == "name" and p.peek_op(2, "(")


def parse_theorem(p):
    pos = p.advance().pos
    name = p.expect("name").value
    p.expect("op", "(")
    params = p.comma_list(")", lambda: p.expect("name").value)
    p.expect("op", "{")
    p.skip_newlines()
    requires, ensures, decreases = [], [], None
    while not p.at_op("}"):
        if p.at_word("decreases", 0):
            p.advance()
            decreases = p.expression()
        elif p.at_word("requires", 0):
            p.advance()
            requires.append(p.expression())
        elif p.at_word("ensures", 0):
            p.advance()
            e = p.expression()
            if not (isinstance(e, P.Binary) and e.op == "=="):
                raise TernError(f"theorem {name}: ensures takes an equation (a == b)", e.pos)
            ensures.append(e)
        else:
            raise TernError(f"theorem {name}: expected requires, ensures or decreases, got {p.tok.value!r}", p.tok.pos)
        p.end_statement()
    p.advance()
    if not ensures:
        raise TernError(f"theorem {name}: state what it proves (ensures a == b)", pos)
    if p.depth:
        raise TernError("theorems are only allowed at the top level of a file", pos)
    p.theorems = getattr(p, "theorems", []) + [Theorem(pos, name, params, requires, ensures, decreases)]
    return []
