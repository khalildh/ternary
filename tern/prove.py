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

**What a proof is.** tern's int `+ - *` and `<< k` wrap to 40 trits: they are the ring operations of Z/3^40. The
prover executes the functions symbolically: values are polynomials over Z/3^40 in the theorem's variables (and one
fresh variable per loop), with the same wrapping, so two polynomials with equal normal forms are equal for every
input, wrap-around included. An `if` forks the execution into paths (both sides of a condition it can't decide); a
call is inlined (not recursion); `for i in lo..hi` is proved by induction: every variable the body assigns needs
an invariant `c * v == E` at the top of the body (c not a multiple of 3, which makes c invertible mod 3^40: the
invariant gives v at iteration i), proved on entry (i = lo) and preserved by the body (from i to i + 1); after
the loop v is E at i = hi when lo < hi, else its value on entry. Each `ensures` must hold on every path whose
conditions (with `requires`) can be satisfied.

**Path conditions** are used only when that is certain: comparisons between a variable and a constant (or two
constants) give intervals for the variable, and comparisons between two variables give equalities (a >= b with
b >= a: a is b, substituted) and contradictions (a < b with a >= b); an empty interval drops the path, and when the intervals confine every
variable of an obligation to a few points (at most 100000), the obligation is checked at each of them (n == 0 on
the path where `for i in 0..n` runs no iteration). Anything else stays possible (the claim must then hold there
too), which can make a true theorem unprovable, never a false one proved.

**Counterexamples.** When a path's obligation is not identically 0, the same executor runs concretely (every
value a constant, loops iterated) at probe values of the variables (small ints, powers of 3, the wrap boundary)
that satisfy `requires`, and a failing input is reported.

Supported: int literals, variables, `+ - *`, `<<` by a literal, unary `-`, comparisons and `&` in conditions,
`let`, assignment, `if` / `else`, `return`, calls of top-level functions of the same file, `for` over a range,
`invariant`. Anything else (division, lists, floats, `while`, recursion, ...) is reported as outside the prover.
"""

import itertools

from . import parser as P
from .runtime import INT_MAX, TernError, wrap

MOD = 3**40


class Unsupported(Exception):
    def __init__(self, msg, pos):
        super().__init__(msg)
        self.msg, self.pos = msg, pos


# ------------------------------------------------------------------ polynomials over Z/3^40


class Poly:
    """{monomial: coefficient}: a monomial is a sorted tuple of variable names (with repetition)."""
    __slots__ = ("t",)

    def __init__(self, terms=None):
        self.t = {m: c for m, c in (terms or {}).items() if c}

    @staticmethod
    def const(c):
        return Poly({(): wrap(c)})

    @staticmethod
    def var(name):
        return Poly({(name,): 1})

    def __add__(self, o):
        t = dict(self.t)
        for m, c in o.t.items():
            t[m] = wrap(t.get(m, 0) + c)
        return Poly(t)

    def __neg__(self):
        return Poly({m: wrap(-c) for m, c in self.t.items()})

    def __sub__(self, o):
        return self + (-o)

    def __mul__(self, o):
        t = {}
        for (m1, c1), (m2, c2) in itertools.product(self.t.items(), o.t.items()):
            m = tuple(sorted(m1 + m2))
            t[m] = wrap(t.get(m, 0) + c1 * c2)
        return Poly(t)

    def scale(self, k):
        return Poly({m: wrap(c * k) for m, c in self.t.items()})

    def is_zero(self):
        return not self.t

    def constant(self):
        """The int value if the polynomial is constant, else None."""
        if not self.t:
            return 0
        if len(self.t) == 1 and () in self.t:
            return self.t[()]
        return None

    def as_var(self):
        """The variable name if the polynomial is exactly one variable, else None."""
        if len(self.t) == 1:
            (m, c), = self.t.items()
            if len(m) == 1 and c == 1:
                return m[0]
        return None

    def vars(self):
        return {v for m in self.t for v in m}

    def subst(self, name, p):
        out = Poly()
        for m, c in self.t.items():
            term = Poly.const(c)
            for v in m:
                term = term * (p if v == name else Poly.var(v))
            out = out + term
        return out

    def eval(self, env):
        total = 0
        for m, c in self.t.items():
            v = c
            for x in m:
                v = wrap(v * env[x])
            total = wrap(total + v)
        return total

    def __str__(self):
        if not self.t:
            return "0"
        parts = []
        for m, c in sorted(self.t.items(), key=lambda mc: (-len(mc[0]), mc[0])):
            body = " ".join(f"{_show_var(v)}^{m.count(v)}" if m.count(v) > 1 else _show_var(v) for v in sorted(set(m)))
            num, den = _fraction(c)
            mag = abs(num)
            coef = str(mag) if den == 1 else f"{mag}/{den}"
            term = coef if not m else (body if coef == "1" else f"({coef}){body}" if den != 1 else f"{coef}{body}")
            parts.append(("- " if num < 0 else "+ ") + term)
        s = " ".join(parts)
        return s[2:] if s.startswith("+ ") else "-" + s[2:]


def _show_var(v):
    return v.split("#")[0]


def _fraction(c):
    """A coefficient of Z/3^40 as num/den with a small den not divisible by 3 (1/2 is the residue
    -6078832729528464400), when one has a small numerator; else (c, 1)."""
    if abs(c) < 10**6:
        return c, 1
    for den in (2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 20, 22, 25, 28, 32, 40, 64):
        num = wrap(c * den)
        if abs(num) < 10**6:
            return num, den
    return c, 1


def inverse(c):
    """c^-1 in Z/3^40 (c not a multiple of 3), as a balanced 40-trit int."""
    return wrap(pow(c, -1, MOD))


# ------------------------------------------------------------------ conditions (only to drop impossible paths)

FLIP = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}
MIRROR = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}


def feasible(conds):
    """False only when the conditions (op, a, b) certainly can't all hold: per variable, the interval allowed by
    comparisons with constants is empty, or a comparison of two constants is false."""
    return intervals(conds) is not None and equalities(conds) is not None


def equalities(conds):
    """{u: v} for variables the conditions make equal (u == v, or u <= v together with u >= v), or None when two
    of them contradict each other (u < v with u >= v, or u != v with u == v)."""
    rel = {}
    for op, a, b in conds:
        u, v = a.as_var(), b.as_var()
        if u is None or v is None or u == v:
            continue
        if u > v:
            u, v, op = v, u, MIRROR[op]
        rel.setdefault((u, v), set()).add(op)
    eq = {}
    for (u, v), ops in rel.items():
        le = ops & {"<=", "<", "=="}
        ge = ops & {">=", ">", "=="}
        if ("<" in ops and ge) or (">" in ops and le) or ("!=" in ops and "==" in ops):
            return None
        if le and ge or "==" in ops:
            if "!=" in ops:
                return None
            eq[v] = u
    return eq


def intervals(conds):
    """{variable: (lo, hi)} allowed by the comparisons of variables with constants, or None when the conditions
    certainly can't all hold (an empty interval, or a false comparison of two constants)."""
    lo, hi, ne = {}, {}, {}
    for op, a, b in conds:
        ca, cb = a.constant(), b.constant()
        if ca is not None and cb is not None:
            if not _cmp(op, ca, cb):
                return False
            continue
        va, vb = a.as_var(), b.as_var()
        if va is not None and cb is not None:
            v, k = va, cb
        elif vb is not None and ca is not None:
            v, k, op = vb, ca, MIRROR[op]
        else:
            continue
        lo.setdefault(v, -INT_MAX)
        hi.setdefault(v, INT_MAX)
        if op == "<":
            hi[v] = min(hi[v], k - 1)
        elif op == "<=":
            hi[v] = min(hi[v], k)
        elif op == ">":
            lo[v] = max(lo[v], k + 1)
        elif op == ">=":
            lo[v] = max(lo[v], k)
        elif op == "==":
            lo[v], hi[v] = max(lo[v], k), min(hi[v], k)
        else:
            ne.setdefault(v, set()).add(k)
    for v in lo:
        if lo[v] > hi[v]:
            return None
        if lo[v] == hi[v] and lo[v] in ne.get(v, ()):
            return None
    return {v: (lo[v], hi[v]) for v in lo}


def zero_on(d, conds, limit=100000):
    """Is d zero at every point the conditions allow? True only when shown: d is 0 as a polynomial, or every
    variable of d is confined to a finite interval (at most `limit` points in all) and d is 0 at each point."""
    if d.is_zero():
        return True
    for v, u in (equalities(conds) or {}).items():
        d = d.subst(v, Poly.var(u))
    if d.is_zero():
        return True
    box = intervals(conds) or {}
    names = sorted(d.vars())
    if any(v not in box for v in names):
        return False
    size = 1
    for v in names:
        size *= box[v][1] - box[v][0] + 1
    if size > limit:
        return False
    return all(d.eval(dict(zip(names, pt))) == 0
               for pt in itertools.product(*(range(box[v][0], box[v][1] + 1) for v in names)))


def _cmp(op, a, b):
    return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "==": a == b, "!=": a != b}[op]


# ------------------------------------------------------------------ symbolic execution


class Path:
    """One execution path: conditions, variables (name -> Poly), and the returned value once it returned."""
    __slots__ = ("conds", "env", "ret")

    def __init__(self, conds, env, ret=None):
        self.conds, self.env, self.ret = conds, env, ret

    def fork(self):
        return Path(list(self.conds), dict(self.env), self.ret)


class Executor:
    """Runs functions on Polys. concrete: every value is a constant (decide every branch, iterate loops)."""

    def __init__(self, funcs, concrete=False):
        self.funcs = funcs
        self.concrete = concrete
        self.depth = []
        self.fresh = 0
        self.steps = 0

    def tick(self, pos):
        self.steps += 1
        if self.steps > 200000:
            raise Unsupported("too many steps (a long loop in a concrete run)", pos)

    # -- expressions: a list of (path, value)
    def expr(self, n, path):
        if isinstance(n, P.Literal) and isinstance(n.value, int) and not isinstance(n.value, bool):
            return [(path, Poly.const(n.value))]
        if isinstance(n, P.Name):
            if n.name in path.env:
                return [(path, path.env[n.name])]
            if n.name == "INT_MAX":
                return [(path, Poly.const(INT_MAX))]
            raise Unsupported(f"'{n.name}' is not an int variable of the function", n.pos)
        if isinstance(n, P.Unary) and n.op == "-":
            return [(p, -v) for p, v in self.expr(n.operand, path)]
        if isinstance(n, P.Binary) and n.op in ("+", "-", "*"):
            out = []
            for p1, a in self.expr(n.left, path):
                for p2, b in self.expr(n.right, p1):
                    out.append((p2, a + b if n.op == "+" else a - b if n.op == "-" else a * b))
            return out
        if isinstance(n, P.Binary) and n.op == "<<" and isinstance(n.right, P.Literal) \
                and isinstance(n.right.value, int) and n.right.value >= 0:
            return [(p, a.scale(3 ** n.right.value)) for p, a in self.expr(n.left, path)]
        if isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name in self.funcs \
                and n.func.name not in path.env:
            return self.call(self.funcs[n.func.name], n, path)
        raise Unsupported(f"{_what(n)} is outside the prover (int + - * << -, calls of this file's functions)",
                          n.pos)

    def call(self, f, n, path):
        if f.name in self.depth:
            raise Unsupported(f"{f.name}() is recursive", n.pos)
        if len(n.args) != len(f.params):
            raise Unsupported(f"{f.name}() takes {len(f.params)} arguments", n.pos)
        arg_paths = [(path, [])]
        for a in n.args:
            arg_paths = [(p2, vals + [v]) for p, vals in arg_paths for p2, v in self.expr(a, p)]
        out = []
        self.depth.append(f.name)
        try:
            for p, vals in arg_paths:
                inner = Path(p.conds, dict(zip(f.params, vals)))
                for q in self.block(f.body.stmts, [inner]):
                    if q.ret is None:
                        raise Unsupported(f"{f.name}() can end without `return` a value", f.pos)
                    out.append((Path(q.conds, p.env), q.ret))
        finally:
            self.depth.pop()
        return out

    # -- conditions: a list of (path, truth) with the condition recorded on symbolic paths
    def cond(self, n, path):
        if isinstance(n, P.Binary) and n.op in FLIP:
            out = []
            for p1, a in self.expr(n.left, path):
                for p2, b in self.expr(n.right, p1):
                    ca, cb = a.constant(), b.constant()
                    if ca is not None and cb is not None:
                        out.append((p2, _cmp(n.op, ca, cb)))
                        continue
                    if self.concrete:
                        raise Unsupported("a condition that is not a constant in a concrete run", n.pos)
                    t, f = p2.fork(), p2.fork()
                    t.conds.append((n.op, a, b))
                    f.conds.append((FLIP[n.op], a, b))
                    out += [(t, True), (f, False)]
            return out
        if isinstance(n, P.Binary) and n.op == "&":
            out = []
            for p1, x in self.cond(n.left, path):
                for p2, y in self.cond(n.right, p1):  # & evaluates both sides (no short circuit)
                    out.append((p2, x and y))
            return out
        if isinstance(n, P.LogicLit) and n.value != 0:
            return [(path, n.value > 0)]
        if self.concrete:
            raise Unsupported(f"{_what(n)} as a condition", n.pos)
        return [(path.fork(), True), (path.fork(), False)]  # not understood: both sides stay possible

    # -- statements
    def block(self, stmts, paths):
        for s in stmts:
            nxt = []
            for p in paths:
                if p.ret is not None:
                    nxt.append(p)
                else:
                    nxt += self.stmt(s, p)
            paths = [p for p in nxt if self.concrete or feasible(p.conds)]
        return paths

    def stmt(self, s, path):
        self.tick(s.pos)
        if isinstance(s, P.Let) and s.ann is None or isinstance(s, P.Assign):
            if isinstance(s, P.Assign) and s.name not in path.env:
                raise Unsupported(f"assigns '{s.name}', which is not a local int", s.pos)
            out = []
            for p, v in self.expr(s.value, path):
                p = p.fork()
                p.env[s.name] = v
                out.append(p)
            return out
        if isinstance(s, P.Return) and s.value is not None:
            out = []
            for p, v in self.expr(s.value, path):
                p = p.fork()
                p.ret = v
                out.append(p)
            return out
        if isinstance(s, P.If):
            out = []
            for p, truth in self.cond(s.cond, path):
                if truth:
                    out += self.scoped(s.then.stmts, p)
                elif s.orelse is not None:
                    out += self.scoped(s.orelse.stmts if isinstance(s.orelse, P.Block) else [s.orelse], p)
                else:
                    out.append(p)
            return out
        if isinstance(s, P.For) and s.hi is not None:
            return self.loop(s, path)
        if invariant_of(s) is not None:
            return [path]  # checked by the loop rule (and at run time)
        raise Unsupported(f"{_what(s)} is outside the prover", s.pos)

    def scoped(self, stmts, path):
        """A nested block: its lets end at the block's end (assignments to outer variables stay)."""
        outer = set(path.env)
        out = []
        for p in self.block(stmts, [path]):
            p.env = {k: v for k, v in p.env.items() if k in outer}
            out.append(p)
        return out

    # -- for i in lo..hi: induction on the invariants
    def loop(self, s, path):
        out = []
        for p1, lo in self.expr(s.lo, path):
            for p2, hi in self.expr(s.hi, p1):
                if self.concrete:
                    out += self.run_loop(s, p2, lo.constant(), hi.constant())
                else:
                    out += self.induct(s, p2, lo, hi)
        return out

    def run_loop(self, s, path, lo, hi):
        paths = [path]
        for i in range(lo, hi):
            nxt = []
            for p in paths:
                if p.ret is not None:
                    nxt.append(p)
                    continue
                q = p.fork()
                q.env[s.var] = Poly.const(i)
                for inv in self.invariants(s):
                    for r, truth in self.cond(inv, q):
                        if not truth:
                            raise Unsupported(f"the invariant fails at {s.var} = {i}", inv.pos)
                for r in self.scoped(s.body.stmts, q):
                    r.env.pop(s.var, None)
                    nxt.append(r)
            paths = nxt
        return paths

    def invariants(self, s):
        return [invariant_of(x) for x in s.body.stmts if invariant_of(x) is not None]

    def induct(self, s, path, lo, hi):
        assigned = sorted(_assigned(s.body.stmts) & set(path.env))
        for x in s.body.stmts:
            if _has_exit(x):
                raise Unsupported("a loop proved by induction can't return / break / continue", x.pos)
        self.fresh += 1
        i = f"{s.var}#{self.fresh}"
        iv = Poly.var(i)
        solved = {}  # v -> Poly of i (and of variables not assigned in the loop)
        for inv in self.invariants(s):
            if not (isinstance(inv, P.Binary) and inv.op == "=="):
                continue  # only equations are used for induction (others are run-time checks)
            env = dict(path.env)
            env[s.var] = iv
            for v, e in solved.items():
                env[v] = e
            for v in assigned:
                if v not in solved:
                    env[v] = Poly.var(f"{v}#{self.fresh}")
            (_, a), = self.single(self.expr(inv.left, Path([], env)), inv)
            (_, b), = self.single(self.expr(inv.right, Path([], env)), inv)
            d = a - b
            v, e = _solve(d, {f"{u}#{self.fresh}": u for u in assigned if u not in solved}, inv.pos)
            if v is None:
                raise Unsupported("an invariant must determine one variable the loop assigns: "
                                  "`invariant c * v == expression` with c not a multiple of 3", inv.pos)
            solved[v] = e
        missing = [v for v in assigned if v not in solved]
        if missing:
            raise Unsupported(f"the loop assigns {', '.join(missing)}: give each an invariant "
                              f"`invariant c * {missing[0]} == ...` at the top of the body (for the induction)", s.pos)
        at = {v: e.subst(i, lo) for v, e in solved.items()}
        for v, e in at.items():  # base: on entry (i = lo)
            if not (e - path.env[v]).is_zero():
                raise Unsupported(f"the invariant for {v} does not hold on entry ({s.var} = lo): "
                                  f"{v} is {path.env[v]}, the invariant gives {e}", s.pos)
        body_env = dict(path.env)
        body_env.update(solved)
        body_env[s.var] = iv
        for q in self.scoped(s.body.stmts, Path(list(path.conds), body_env)):  # step: i -> i + 1
            for v, e in solved.items():
                d = q.env[v] - e.subst(i, iv + Poly.const(1))
                if not d.is_zero():
                    raise Unsupported(f"the body does not preserve the invariant for {v}: after an iteration "
                                      f"{v} is {q.env[v]}, the invariant at {s.var} + 1 gives "
                                      f"{e.subst(i, iv + Poly.const(1))}", s.pos)
        runs, skips = path.fork(), path.fork()
        runs.conds.append(("<", lo, hi))
        skips.conds.append((">=", lo, hi))
        for v, e in solved.items():
            runs.env[v] = e.subst(i, hi)
        return [runs, skips]

    def single(self, results, n):
        if len(results) != 1:
            raise Unsupported("an invariant can't branch", n.pos)
        return results


def _solve(d, unknowns, pos):
    """d == 0 solved for one unknown u that appears only as c * u (c not a multiple of 3): (name, Poly) or
    (None, None)."""
    for sym, name in unknowns.items():
        lin = d.t.get((sym,), 0)
        if lin == 0 or lin % 3 == 0:
            continue
        if any(sym in m for m in d.t if m != (sym,)):
            continue
        rest = d - Poly({(sym,): lin})
        if any(u in rest.vars() for u in unknowns):
            continue
        return name, (-rest).scale(inverse(lin))
    return None, None


def _assigned(stmts):
    out = set()
    for s in stmts:
        for n in P_walk(s):
            if isinstance(n, P.Assign):
                out.add(n.name)
    return out


def _has_exit(s):
    return any(isinstance(n, (P.Return, P.Break, P.Continue)) for n in P_walk(s))


def P_walk(n):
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


def _what(n):
    if isinstance(n, P.Binary):
        return f"operator {n.op}"
    if isinstance(n, P.Call) and isinstance(n.func, P.Name):
        return f"a call of {n.func.name}()"
    return {P.Literal: "this literal", P.While: "`while`", P.For: "this `for` (over a collection)",
            P.Index: "indexing"}.get(type(n), type(n).__name__.lower())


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


class Theorem:
    def __init__(self, pos, name, params, requires, ensures):
        self.pos, self.name, self.params, self.requires, self.ensures = pos, name, params, requires, ensures


def at_theorem(p):
    return p.at_word("theorem", 0) and p.toks[p.i + 1].kind == "name" and p.peek_op(2, "(")


def parse_theorem(p):
    pos = p.advance().pos
    name = p.expect("name").value
    p.expect("op", "(")
    params = p.comma_list(")", lambda: p.expect("name").value)
    p.expect("op", "{")
    p.skip_newlines()
    requires, ensures = [], []
    while not p.at_op("}"):
        if p.at_word("requires", 0):
            p.advance()
            requires.append(p.expression())
        elif p.at_word("ensures", 0):
            p.advance()
            e = p.expression()
            if not (isinstance(e, P.Binary) and e.op == "=="):
                raise TernError(f"theorem {name}: ensures takes an equation (a == b)", e.pos)
            ensures.append(e)
        else:
            raise TernError(f"theorem {name}: expected requires or ensures, got {p.tok.value!r}", p.tok.pos)
        p.end_statement()
    p.advance()
    if not ensures:
        raise TernError(f"theorem {name}: state what it proves (ensures a == b)", pos)
    if p.depth:
        raise TernError("theorems are only allowed at the top level of a file", pos)
    p.theorems = getattr(p, "theorems", []) + [Theorem(pos, name, params, requires, ensures)]
    return []


def check_theorems(theorems, stmts):
    funcs = {s.name: s for s in stmts if isinstance(s, P.Func)}
    for th in theorems:
        check(th, funcs)


PROBES = [0, 1, -1, 2, -2, 3, -3, 4, 5, -5, 7, 10, -10, 13, 27, -27, 100, 1000, 3**20, -3**20, INT_MAX, -INT_MAX]


def check(th, funcs):
    """Prove th or raise TernError (false: with a counterexample; else why it could not be proved)."""
    try:
        sym = Executor(funcs)
        env = {v: Poly.var(v) for v in th.params}
        base = Path([], env)
        req_paths = [base]
        for r in th.requires:
            nxt = []
            for p in req_paths:
                nxt += [q for q, truth in sym.cond(r, p) if truth]
            req_paths = [p for p in nxt if feasible(p.conds)]
        for e in th.ensures:
            for p0 in req_paths:
                for p1, a in sym.expr(e.left, p0):
                    for p2, b in sym.expr(e.right, p1):
                        if not feasible(p2.conds):
                            continue
                        d = a - b
                        if not zero_on(d, p2.conds):
                            cx = counterexample(th, funcs)
                            if cx is not None:
                                raise TernError(f"theorem {th.name} is false: {cx}", th.pos)
                            conds = " & ".join(f"{a} {op} {b}" for op, a, b in p2.conds) or "every input"
                            raise TernError(f"theorem {th.name}: could not prove it: where {conds}, "
                                            f"{_src(e.left)} - ({_src(e.right)}) is {d}, not 0 "
                                            f"(and no counterexample found)", e.pos)
    except Unsupported as u:
        cx = counterexample(th, funcs)
        if cx is not None:
            raise TernError(f"theorem {th.name} is false: {cx}", th.pos)
        raise TernError(f"theorem {th.name}: can't prove it: {u.msg}", u.pos)


def counterexample(th, funcs):
    """A text naming inputs (that satisfy requires) where an ensures fails, by running the functions concretely
    at the probes; or None."""
    n = len(th.params)
    probes = PROBES if n <= 1 else PROBES[:12] if n == 2 else PROBES[:6]
    for vals in itertools.product(probes, repeat=n):
        env = {v: Poly.const(x) for v, x in zip(th.params, vals)}
        try:
            run = Executor(funcs, concrete=True)
            if not all(truth for r in th.requires for _, truth in run.cond(r, Path([], env))):
                continue
            for e in th.ensures:
                (_, a), = run.expr(e.left, Path([], env))
                (_, b), = run.expr(e.right, Path([], env))
                if a.constant() != b.constant():
                    at = ", ".join(f"{v} = {x}" for v, x in zip(th.params, vals))
                    return f"at {at}: {_src(e.left)} is {a.constant()}, {_src(e.right)} is {b.constant()}"
        except (Unsupported, TernError, ValueError):
            continue
    return None


def _src(n):
    """Short source text of an expression (for messages)."""
    if isinstance(n, P.Literal):
        return str(n.value)
    if isinstance(n, P.Name):
        return n.name
    if isinstance(n, P.Unary):
        return f"-{_src(n.operand)}"
    if isinstance(n, P.Binary):
        return f"{_src(n.left)} {n.op} {_src(n.right)}"
    if isinstance(n, P.Call) and isinstance(n.func, P.Name):
        return f"{n.func.name}({', '.join(_src(a) for a in n.args)})"
    return "..."
