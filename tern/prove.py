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
    """False only when the conditions (op, a, b) certainly can't all hold: an empty interval for a variable, two
    variables in contradicting order, a false comparison of constants, or linear facts with no integer solution."""
    if intervals(conds) is None or equalities(conds) is None:
        return False
    if any(op == "!=" and entails(conds, "==", a, b) for op, a, b in conds):  # a != b where the facts force a == b
        return False
    return not infeasible(lin_constraints(conds))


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
                return None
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
        while lo[v] <= hi[v] and lo[v] in ne.get(v, ()):  # x >= 0 with x != 0: x >= 1
            lo[v] += 1
        while lo[v] <= hi[v] and hi[v] in ne.get(v, ()):
            hi[v] -= 1
        if lo[v] > hi[v]:
            return None
    return {v: (lo[v], hi[v]) for v in lo}


# ------------------------------------------------------------------ linear arithmetic (Fourier-Motzkin)
#
# Facts are linear constraints over the *integer values* of the variables: (coefs, const) means
# sum(coef * var) + const <= 0. Every variable holds a 40-trit value, so -INT_MAX <= v <= INT_MAX is an axiom.
# A condition compares wrapped values; it says the same about the integers its sides denote only when neither side
# wrapped. A side that is a variable, minus a variable or a constant never wraps; any other linear side is used
# only after the exact facts prove it stays within -INT_MAX..INT_MAX. Infeasibility is decided over the rationals
# (sound for integers), with strict inequalities tightened (a < b is a - b + 1 <= 0) and each derived constraint
# divided by the gcd of its coefficients with the constant rounded up (sound for integers).

SMALL = 10**12
FM_LIMIT = 3000


def linear(p):
    """p as (coefs, const) when it has degree <= 1 and small coefficients (its integer meaning), else None."""
    coefs, const = {}, 0
    for m, c in p.t.items():
        if abs(c) > SMALL:
            return None
        if not m:
            const = c
        elif len(m) == 1:
            coefs[m[0]] = c
        else:
            return None
    return coefs, const


def _exact(p):
    """A side that never wraps: a constant, a variable or minus a variable."""
    if p.constant() is not None:
        return True
    if len(p.t) == 1:
        (m, c), = p.t.items()
        return len(m) == 1 and c in (1, -1)
    return False


def _diff(la, lb, k=0, sign=1):
    """sign * (la - lb) + k as a constraint (coefs, const)."""
    coefs = dict()
    for v, c in la[0].items():
        coefs[v] = coefs.get(v, 0) + sign * c
    for v, c in lb[0].items():
        coefs[v] = coefs.get(v, 0) - sign * c
    return {v: c for v, c in coefs.items() if c}, sign * (la[1] - lb[1]) + k


def _ineq(op, la, lb):
    """Constraints saying la op lb (integers)."""
    if op == "<":
        return [_diff(la, lb, 1)]
    if op == "<=":
        return [_diff(la, lb)]
    if op == ">":
        return [_diff(la, lb, 1, -1)]
    if op == ">=":
        return [_diff(la, lb, 0, -1)]
    if op == "==":
        return [_diff(la, lb), _diff(la, lb, 0, -1)]
    return []


def lin_constraints(conds):
    vs = set()
    for _, a, b in conds:
        vs |= a.vars() | b.vars()
    base = []
    box = intervals(conds) or {}
    for v in sorted(vs):
        lo, hi = box.get(v, (-INT_MAX, INT_MAX))
        base += [({v: 1}, -hi), ({v: -1}, lo)]
    later = []
    for op, a, b in conds:
        la, lb = linear(a), linear(b)
        if la is None or lb is None:
            continue
        if _exact(a) and _exact(b):
            base += _ineq(op, la, lb)
        else:
            later.append((op, a, b, la, lb))
    for op, a, b, la, lb in later:
        if (_exact(a) or in_range(base, la)) and (_exact(b) or in_range(base, lb)):
            base += _ineq(op, la, lb)
    return base


def in_range(cons, la):
    """Do the constraints keep the integer la within -INT_MAX..INT_MAX?"""
    top = ({}, INT_MAX)
    return infeasible(cons + [_diff(top, la, 1)]) and infeasible(cons + [_diff(la, ({}, -INT_MAX), 1)])


def _gcd_norm(coefs, k):
    from math import gcd
    g = 0
    for c in coefs.values():
        g = gcd(g, abs(c))
    if g > 1:
        coefs = {v: c // g for v, c in coefs.items()}
        k = -((-k) // g)  # ceil(k / g): sum(c/g * v) + k/g <= 0 and the sum is an integer
    return coefs, k


def infeasible(cons):
    """True when the linear constraints certainly have no integer solution (Fourier-Motzkin; False when unsure)."""
    cur = {}
    for coefs, k in cons:
        coefs = {v: c for v, c in coefs.items() if c}
        if not coefs:
            if k > 0:
                return True
            continue
        coefs, k = _gcd_norm(coefs, k)
        key = tuple(sorted(coefs.items()))
        cur[key] = max(cur[key], k) if key in cur else k  # sum + k <= 0: the larger k is the tighter
    while cur:
        vs = {v for key in cur for v, _ in key}
        best = None
        for v in vs:
            pos = sum(1 for key in cur if dict(key).get(v, 0) > 0)
            neg = sum(1 for key in cur if dict(key).get(v, 0) < 0)
            cost = pos * neg - pos - neg
            if best is None or cost < best[0]:
                best = (cost, v)
        v = best[1]
        pos, neg, nxt = [], [], {}
        for key, k in cur.items():
            c = dict(key).get(v, 0)
            if c > 0:
                pos.append((dict(key), k))
            elif c < 0:
                neg.append((dict(key), k))
            else:
                nxt[key] = k
        for cp, kp in pos:
            for cn, kn in neg:
                a, b = cp[v], -cn[v]
                coefs = {}
                for u, c in cp.items():
                    if u != v:
                        coefs[u] = coefs.get(u, 0) + b * c
                for u, c in cn.items():
                    if u != v:
                        coefs[u] = coefs.get(u, 0) + a * c
                coefs = {u: c for u, c in coefs.items() if c}
                k = b * kp + a * kn
                if not coefs:
                    if k > 0:
                        return True
                    continue
                coefs, k = _gcd_norm(coefs, k)
                key = tuple(sorted(coefs.items()))
                nxt[key] = max(nxt[key], k) if key in nxt else k
                if len(nxt) > FM_LIMIT:
                    return False
        cur = nxt
    return False


def entails(conds, op, a, b):
    """Do the conditions guarantee the wrapped comparison a op b?"""
    ca, cb = a.constant(), b.constant()
    if ca is not None and cb is not None:
        return _cmp(op, ca, cb)
    if op == "==" and (a - b).is_zero():
        return True
    la, lb = linear(a), linear(b)
    if la is None or lb is None or op == "!=":
        return False
    cons = lin_constraints(conds)
    for p, l in ((a, la), (b, lb)):
        if not _exact(p) and not in_range(cons, l):
            return False
    if op == "==":
        return entails(conds, "<=", a, b) and entails(conds, ">=", a, b)
    return infeasible(cons + _ineq(FLIP[op], la, lb))


def math_zero(conds, d):
    """Do the conditions make the linear d 0 as an integer (then also its wrapped value)?"""
    ld = linear(d)
    if ld is None:
        return False
    cons = lin_constraints(conds)
    zero = ({}, 0)
    return infeasible(cons + _ineq("<", ld, zero)) and infeasible(cons + _ineq(">", ld, zero))


def pinned(conds, names):
    """{v: k} for the variables among names that the conditions fix to one value k: an interval of one point, or an
    end of v's interval that the linear facts show is also its other end (v <= 0 with -v <= 0)."""
    box = intervals(conds) or {}
    pins, cons = {}, None
    for v in sorted(names):
        if v not in box:
            continue
        lo, hi = box[v]
        if lo == hi:
            pins[v] = lo
            continue
        if cons is None:
            cons = lin_constraints(conds)
        for k in (lo, hi):
            if abs(k) < INT_MAX and infeasible(cons + [({v: 1}, 1 - k)]) and infeasible(cons + [({v: -1}, k + 1)]):
                pins[v] = k
                break
    return pins


def zero_on(d, conds, limit=100000):
    """Is d zero at every point the conditions allow? True only when shown: d is 0 as a polynomial; or after
    substituting variables the conditions make equal (or fix to a constant); or the linear facts force d to 0; or
    every variable of d is confined to a finite interval (at most `limit` points in all) and d is 0 at each point."""
    if d.is_zero():
        return True
    for v, u in (equalities(conds) or {}).items():
        d = d.subst(v, Poly.var(u))
    for v, k in pinned(conds, d.vars()).items():
        d = d.subst(v, Poly.const(k))
    if d.is_zero() or math_zero(conds, d):
        return True
    if d.vars() and conds:  # variables equal by the linear facts (u <= v and u >= v derived, not stated)
        cons = lin_constraints(conds)
        others = sorted({x for _, a, b in conds for x in a.vars() | b.vars()})
        for u in sorted(d.vars()):
            for v in others:
                if v != u and infeasible(cons + [({u: 1, v: -1}, 1)]) and infeasible(cons + [({u: -1, v: 1}, 1)]):
                    d = d.subst(u, Poly.var(v))
                    break
        if d.is_zero() or math_zero(conds, d):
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


class ListV:
    """A list of known length (its items: Polys or ListVs). ident tells copies of one list (aliases) apart from
    other lists: a list may be changed (push, a[i] = v) only through its one variable."""
    __slots__ = ("items", "ident")
    count = 0

    def __init__(self, items, ident=None):
        self.items = tuple(items)
        if ident is None:
            ListV.count += 1
            ident = ListV.count
        self.ident = ident


class Path:
    """One execution path: conditions, variables (name -> Poly or ListV), and the returned value once it returned."""
    __slots__ = ("conds", "env", "ret")

    def __init__(self, conds, env, ret=None):
        self.conds, self.env, self.ret = conds, env, ret

    def fork(self):
        return Path(list(self.conds), dict(self.env), self.ret)


def _int(v, n):
    if not isinstance(v, Poly):
        raise Unsupported("a list where an int is needed", n.pos)
    return v


class Executor:
    """Runs functions on Polys (and lists of known length). concrete: every value is a constant (decide every
    branch, iterate loops, follow recursion). ih: the theorem being proved, whose own statement stands for
    recursive calls of its subject function (induction on its `decreases` measure)."""

    def __init__(self, funcs, concrete=False, ih=None):
        self.funcs = funcs
        self.concrete = concrete
        self.ih = ih
        self.hook = None  # (function name, args, value): a call the induction hypothesis stands for
        self.depth = []
        self.fresh = 0
        self.steps = 0

    def tick(self, pos):
        self.steps += 1
        if self.steps > 200000:
            raise Unsupported("too many steps (a long loop in a concrete run)", pos)

    def ints(self, n, path):
        return [(p, _int(v, n)) for p, v in self.expr(n, path)]

    # -- expressions: a list of (path, value)
    def expr(self, n, path):
        if isinstance(n, P.Literal) and isinstance(n.value, int) and not isinstance(n.value, bool):
            return [(path, Poly.const(n.value))]
        if isinstance(n, P.Name):
            if n.name in path.env:
                return [(path, path.env[n.name])]
            if n.name == "INT_MAX":
                return [(path, Poly.const(INT_MAX))]
            raise Unsupported(f"'{n.name}' is not a variable of the function", n.pos)
        if isinstance(n, P.Unary) and n.op == "-":
            return [(p, -v) for p, v in self.ints(n.operand, path)]
        if isinstance(n, P.Binary) and n.op in ("+", "-", "*"):
            out = []
            for p1, a in self.ints(n.left, path):
                for p2, b in self.ints(n.right, p1):
                    out.append((p2, a + b if n.op == "+" else a - b if n.op == "-" else a * b))
            return out
        if isinstance(n, P.Binary) and n.op == "<<" and isinstance(n.right, P.Literal) \
                and isinstance(n.right.value, int) and n.right.value >= 0:
            return [(p, a.scale(3 ** n.right.value)) for p, a in self.ints(n.left, path)]
        if isinstance(n, P.ListLit):
            out = [(path, [])]
            for item in n.items:
                out = [(p2, vals + [v]) for p, vals in out for p2, v in self.expr(item, p)]
            return [(p, ListV(vals)) for p, vals in out]
        if isinstance(n, P.Index):
            out = []
            for p1, lst in self.expr(n.obj, path):
                if not isinstance(lst, ListV):
                    raise Unsupported("indexing something other than a list", n.pos)
                for p2, i in self.ints(n.index, p1):
                    k = i.constant()
                    if k is None:
                        raise Unsupported("an index that is not a constant (the prover's lists have known items "
                                          "at known positions)", n.pos)
                    if not 0 <= k < len(lst.items):
                        raise Unsupported(f"index {k} out of range for length {len(lst.items)}", n.pos)
                    out.append((p2, lst.items[k]))
            return out
        if isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name == "len" and len(n.args) == 1 \
                and "len" not in self.funcs and "len" not in path.env:
            out = []
            for p, v in self.expr(n.args[0], path):
                if not isinstance(v, ListV):
                    raise Unsupported("len() of something other than a list", n.pos)
                out.append((p, Poly.const(len(v.items))))
            return out
        if isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name in self.funcs \
                and n.func.name not in path.env:
            return self.call(self.funcs[n.func.name], n, path)
        raise Unsupported(f"{_what(n)} is outside the prover (int + - * << -, lists of known length, calls of "
                          f"this file's functions)", n.pos)

    def call(self, f, n, path):
        if len(n.args) != len(f.params):
            raise Unsupported(f"{f.name}() takes {len(f.params)} arguments", n.pos)
        arg_paths = [(path, [])]
        for a in n.args:
            arg_paths = [(p2, vals + [v]) for p, vals in arg_paths for p2, v in self.expr(a, p)]
        if self.hook is not None and self.hook[0] == f.name:
            out = []
            for p, vals in arg_paths:
                if all(isinstance(v, Poly) and isinstance(h, Poly) and (v - h).is_zero()
                       for v, h in zip(vals, self.hook[1])):
                    out.append((p, self.hook[2]))
                else:
                    raise Unsupported(f"the theorem's statement calls {f.name}() with other arguments", n.pos)
            return out
        if f.name in self.depth:
            if self.concrete:
                if len(self.depth) > 60:
                    raise Unsupported("recursion too deep in a concrete run", n.pos)
            elif self.ih is not None and f.name == self.ih.subject:
                return [(p, self.apply_ih(f, vals, p, n)) for p, vals in arg_paths]
            else:
                raise Unsupported(f"{f.name}() is recursive: state a theorem about it with `decreases` "
                                  "(it is then proved by induction)", n.pos)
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

    # -- induction on a recursive function: the theorem itself, for a smaller measure
    def apply_ih(self, f, vals, path, n):
        th = self.ih
        if th.decreases is None:
            raise Unsupported(f"{f.name}() is recursive: add `decreases EXPR` to theorem {th.name} (a measure of "
                              "its variables that is >= 0 and smaller at every recursive call)", n.pos)
        if not all(isinstance(v, Poly) for v in vals):
            raise Unsupported("a recursive call with a list argument", n.pos)
        env = dict(zip(th.params, vals))
        for r in th.requires:
            for op, a, b in self.atoms(r, env):
                if not entails(path.conds, op, a, b):
                    raise Unsupported(f"the recursive call {f.name}({', '.join(str(v) for v in vals)}) may not "
                                      f"satisfy the theorem's requires {_src(r)}", n.pos)
        (_, m), = self.ints(th.decreases, Path([], env))
        zero = Poly.const(0)
        if not entails(path.conds, ">=", m, zero) or not entails(path.conds, "<", m, th.measure):
            raise Unsupported(f"can't show the measure {_src(th.decreases)} is >= 0 and smaller at the recursive "
                              f"call {f.name}({', '.join(str(v) for v in vals)}) (it is {m}, at the top {th.measure})",
                              n.pos)
        self.fresh += 1
        r = f"{f.name}(...)#{self.fresh}"
        old, self.hook = self.hook, (f.name, vals, Poly.var(r))
        try:
            for e in th.ensures:
                ls, rs = self.ints(e.left, Path([], env)), self.ints(e.right, Path([], env))
                if len(ls) != 1 or len(rs) != 1:
                    continue
                d = ls[0][1] - rs[0][1]
                _, value = _solve(d, {r: r}, n.pos)
                if value is not None:
                    return value
        finally:
            self.hook = old
        raise Unsupported(f"theorem {th.name} must determine {f.name}(...) for the induction: an ensures of the form "
                          f"c * {f.name}({', '.join(th.params)}) == ... (c not a multiple of 3)", n.pos)

    def atoms(self, n, env):
        """A condition of comparisons joined by & as [(op, a, b)] (one path)."""
        if isinstance(n, P.Binary) and n.op == "&":
            return self.atoms(n.left, env) + self.atoms(n.right, env)
        if isinstance(n, P.Binary) and n.op in FLIP:
            ls, rs = self.ints(n.left, Path([], env)), self.ints(n.right, Path([], env))
            if len(ls) == 1 and len(rs) == 1:
                return [(n.op, ls[0][1], rs[0][1])]
        raise Unsupported("a condition the prover can't use (comparisons joined by &)", n.pos)

    # -- conditions: a list of (path, truth) with the condition recorded on symbolic paths
    def cond(self, n, path):
        if isinstance(n, P.Binary) and n.op in FLIP:
            out = []
            for p1, a in self.ints(n.left, path):
                for p2, b in self.ints(n.right, p1):
                    ca, cb = a.constant(), b.constant()
                    if ca is not None and cb is not None:
                        out.append((p2, _cmp(n.op, ca, cb)))
                        continue
                    if self.concrete:
                        raise Unsupported("a condition that is not a constant in a concrete run", n.pos)
                    t, f = p2.fork(), p2.fork()
                    t.conds.append((n.op, a, b))
                    f.conds.append((FLIP[n.op], a, b))
                    out += [(q, truth) for q, truth in ((t, True), (f, False)) if feasible(q.conds)]
            return out
        if isinstance(n, P.Binary) and n.op in ("&", "|"):
            out = []
            for p1, x in self.cond(n.left, path):
                for p2, y in self.cond(n.right, p1):  # & and | evaluate both sides (no short circuit)
                    out.append((p2, (x and y) if n.op == "&" else (x or y)))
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
            paths = nxt if self.concrete else [p for p in nxt if feasible(p.conds)]
        return paths

    def owned(self, name, path, n):
        """The list variable `name` may be changed: no other variable holds the same list."""
        v = path.env.get(name)
        if not isinstance(v, ListV):
            raise Unsupported(f"'{name}' is not a list of the function", n.pos)

        def holds(x):
            return isinstance(x, ListV) and (x.ident == v.ident or any(holds(i) for i in x.items))
        if any(k != name and holds(x) for k, x in path.env.items()) or any(holds(i) for i in v.items):
            raise Unsupported(f"'{name}' is shared with another variable or list (aliasing)", n.pos)
        return v

    def stmt(self, s, path):
        self.tick(s.pos)
        if isinstance(s, P.Let) and s.ann is None or isinstance(s, P.Assign):
            if isinstance(s, P.Assign) and s.name not in path.env:
                raise Unsupported(f"assigns '{s.name}', which is not a local variable", s.pos)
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
        if isinstance(s, P.SetIndex) and isinstance(s.obj, P.Name):
            lst = self.owned(s.obj.name, path, s)
            out = []
            for p1, i in self.ints(s.index, path):
                k = i.constant()
                if k is None or not 0 <= k < len(lst.items):
                    raise Unsupported("a list element assignment at an unknown or out-of-range index", s.pos)
                for p2, v in self.expr(s.value, p1):
                    p2 = p2.fork()
                    items = list(lst.items)
                    items[k] = v
                    p2.env[s.obj.name] = ListV(items, lst.ident)
                    out.append(p2)
            return out
        if isinstance(s, P.Call) and isinstance(s.func, P.Name) and s.func.name == "push" and len(s.args) == 2 \
                and isinstance(s.args[0], P.Name) and "push" not in self.funcs:
            lst = self.owned(s.args[0].name, path, s)
            out = []
            for p, v in self.expr(s.args[1], path):
                p = p.fork()
                p.env[s.args[0].name] = ListV(list(lst.items) + [v], lst.ident)
                out.append(p)
            return out
        if isinstance(s, P.For):
            return self.for_loop(s, path)
        if isinstance(s, P.While):
            return self.while_loop(s, path)
        if invariant_of(s) is not None or decreases_of(s) is not None:
            return [path]  # used by the loop rule (and checked at run time)
        raise Unsupported(f"{_what(s)} is outside the prover", s.pos)

    def scoped(self, stmts, path):
        """A nested block: its lets end at the block's end (assignments to outer variables stay)."""
        outer = set(path.env)
        out = []
        for p in self.block(stmts, [path]):
            p.env = {k: v for k, v in p.env.items() if k in outer}
            out.append(p)
        return out

    def invariants(self, s):
        return [invariant_of(x) for x in s.body.stmts if invariant_of(x) is not None]

    def measure(self, s):
        ds = [decreases_of(x) for x in s.body.stmts if decreases_of(x) is not None]
        return ds[0] if ds else None

    # -- loops
    def for_loop(self, s, path):
        if s.hi is None:  # for x in list: unrolled
            out = []
            for p, lst in self.expr(s.lo, path):
                if not isinstance(lst, ListV):
                    raise Unsupported("a for loop over something other than a list or a range", s.pos)
                paths = [p]
                for item in lst.items:
                    paths = self.iteration(s, paths, item)
                out += paths
            return out
        out = []
        for p1, lo in self.ints(s.lo, path):
            for p2, hi in self.ints(s.hi, p1):
                clo, chi = lo.constant(), hi.constant()
                if clo is not None and chi is not None and (self.concrete or not self.invariants(s)) \
                        and chi - clo <= 10000:
                    paths = [p2]
                    for i in range(clo, chi):
                        paths = self.iteration(s, paths, Poly.const(i))
                    out += paths
                elif self.concrete:
                    raise Unsupported("a loop with unknown bounds in a concrete run", s.pos)
                else:
                    out += self.induct(s, p2, lo, hi)
        return out

    def iteration(self, s, paths, value):
        """One unrolled iteration with the loop variable = value (invariants checked in concrete runs)."""
        nxt = []
        for p in paths:
            if p.ret is not None:
                nxt.append(p)
                continue
            q = p.fork()
            q.env[s.var] = value
            if self.concrete:
                for inv in self.invariants(s):
                    for _, truth in self.cond(inv, q):
                        if not truth:
                            raise Unsupported(f"the invariant fails at {s.var} = {value}", inv.pos)
            for r in self.scoped(s.body.stmts, q):
                r.env.pop(s.var, None)
                nxt.append(r)
        return nxt

    def while_loop(self, s, path):
        if not self.concrete:
            return self.induct(s, path, None, None)
        paths, out = [path], []
        while paths:
            nxt = []
            for p in paths:
                if p.ret is not None:
                    out.append(p)
                    continue
                for q, truth in self.cond(s.cond, p):
                    if not truth:
                        out.append(q)
                    else:
                        self.tick(s.pos)
                        nxt += self.scoped(s.body.stmts, q)
            paths = nxt
        return out

    def holds(self, inv, env, conds, what):
        """Check the invariant inv in state env under conds, or raise Unsupported naming `what`."""
        for op, a, b in self.atoms(inv, env):
            ok = zero_on(a - b, conds) if op == "==" else entails(conds, op, a, b)
            if not ok:
                raise Unsupported(f"the invariant {_src(inv)} {what}: {_src(inv.left)} is {a}, "
                                  f"{_src(inv.right)} is {b}" if isinstance(inv, P.Binary) and inv.op in FLIP
                                  else f"the invariant {_src(inv)} {what}", inv.pos)

    def induct(self, s, path, lo, hi):
        """`for v in lo..hi` (lo, hi given) or `while cond`, by induction on the invariants at the top of the body.

        The loop's state at the top of an iteration is described by fresh variables for what the body assigns;
        each invariant equation c * v == E (c not a multiple of 3) that can be solved for one of them defines it in
        terms of the others (and of the loop variable); every invariant is a fact there. Proved: the invariants hold
        on entry, and after the body they hold again for the next iteration (with a `while` loop's `decreases`
        measure >= 0 at the top and smaller after the body). After the loop: the same description at the end
        (v = hi for `for`; the condition false for `while`)."""
        body = s.body.stmts
        for x in body:
            if _has_exit(x):
                raise Unsupported("a loop proved by induction can't return / break / continue", x.pos)
            for n in P_walk(x):
                if (isinstance(n, P.SetIndex) and isinstance(n.obj, P.Name) and n.obj.name in path.env) or \
                        (isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name == "push"):
                    raise Unsupported("a loop proved by induction can't change lists", n.pos)
        assigned = sorted(_assigned(body) & set(path.env))
        if any(isinstance(path.env[v], ListV) for v in assigned):
            raise Unsupported("a loop proved by induction can't assign lists", s.pos)
        for_loop = lo is not None
        if not for_loop and self.measure(s) is None:
            raise Unsupported("a while loop needs `decreases EXPR` in its body (a measure that is >= 0 and smaller "
                              "after every iteration) to be proved", s.pos)
        self.fresh += 1
        k = self.fresh
        head = dict(path.env)
        syms = {v: f"{v}#{k}" for v in assigned}
        for v in assigned:
            head[v] = Poly.var(syms[v])
        iv = None
        if for_loop:
            iv = Poly.var(f"{s.var}#{k}")
            head[s.var] = iv
        invs = self.invariants(s)
        free = set(syms.values())  # head variables not (yet) defined by an equation
        pinned = set()  # used to define another: stays free
        for inv in invs:
            if not (isinstance(inv, P.Binary) and inv.op == "=="):
                continue
            (_, a), = self.single(self.ints(inv.left, Path([], head)), inv)
            (_, b), = self.single(self.ints(inv.right, Path([], head)), inv)
            d = a - b
            cands = {x: x for x in sorted(free - pinned)}
            sym, e = _solve_free(d, cands, free)
            if sym is None:
                continue  # stays a fact
            pinned |= e.vars() & free
            free.discard(sym)
            for v, x in syms.items():
                if x == sym:
                    head[v] = e
            head = {v: (val.subst(sym, e) if isinstance(val, Poly) else val) for v, val in head.items()}
        # facts at the top of an iteration
        facts = list(path.conds)
        if for_loop:
            facts += [("<=", lo, iv), ("<", iv, hi)]
        for inv in invs:
            facts += self.atoms(inv, head)
        # base: the invariants hold on entry
        entry = dict(path.env)
        base_conds = list(path.conds)
        if for_loop:
            entry[s.var] = lo
            base_conds.append(("<", lo, hi))
        for inv in invs:
            self.holds(inv, entry, base_conds, "does not hold on entry")
        # step
        m = self.measure(s)
        top = Path(facts, dict(head))
        tops = [top] if for_loop else [q for q, truth in self.cond(s.cond, top) if truth]
        for t in tops:
            mh = None
            if m is not None:
                (_, mh), = self.single(self.ints(m, Path([], t.env)), m)
                if not entails(t.conds, ">=", mh, Poly.const(0)):
                    raise Unsupported(f"can't show the measure {_src(m)} is >= 0 at the top of an iteration "
                                      f"(it is {mh}; bound its variables with invariants, e.g. `invariant i >= 0`, "
                                      "or it may wrap)", m.pos)
            for q in self.scoped(body, t):
                nxt = dict(q.env)
                if for_loop:
                    nxt[s.var] = iv + Poly.const(1)
                for inv in invs:
                    self.holds(inv, nxt, q.conds, "is not preserved by the body")
                if mh is not None:
                    (_, mp), = self.single(self.ints(m, Path([], q.env)), m)
                    if not entails(q.conds, "<", mp, mh):
                        raise Unsupported(f"can't show the measure {_src(m)} gets smaller (from {mh} to {mp})", m.pos)
        # after the loop
        out = []
        if for_loop:
            end = {v: (val.subst(iv.as_var(), hi) if isinstance(val, Poly) else val) for v, val in head.items()}
            end.pop(s.var, None)
            runs = Path(list(path.conds) + [("<", lo, hi)], end)
            at_end = dict(end)
            at_end[s.var] = hi
            for inv in invs:
                runs.conds += self.atoms(inv, at_end)
            out.append(runs)
            skips = path.fork()
            skips.conds.append((">=", lo, hi))
            out.append(skips)
        else:
            exit_path = Path(list(path.conds), dict(head))
            for inv in invs:
                exit_path.conds += self.atoms(inv, head)
            out += [q for q, truth in self.cond(s.cond, exit_path) if not truth]
        return [p for p in out if feasible(p.conds)]

    def single(self, results, n):
        if len(results) != 1:
            raise Unsupported("an invariant can't branch", n.pos)
        return results


def _solve_free(d, cands, free):
    """d == 0 solved for one candidate head variable that appears only as c * x (c not a multiple of 3), in terms
    of the other head variables that stay free: (symbol, Poly) or (None, None)."""
    for x in cands:
        lin = d.t.get((x,), 0)
        if lin == 0 or lin % 3 == 0:
            continue
        if any(x in m for m in d.t if m != (x,)):
            continue
        rest = d - Poly({(x,): lin})
        return x, (-rest).scale(inverse(lin))
    return None, None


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
        self.subject = None  # the function whose recursive calls the theorem stands for (induction)
        self.measure = None  # decreases at the theorem's own variables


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


def check_theorems(theorems, stmts):
    funcs = {s.name: s for s in stmts if isinstance(s, P.Func)}
    for th in theorems:
        check(th, funcs)


PROBES = [0, 1, -1, 2, -2, 3, -3, 4, 5, -5, 7, 10, -10, 13, 27, -27, 100, 1000, 3**20, -3**20, INT_MAX, -INT_MAX]


def check(th, funcs):
    """Prove th or raise TernError (false: with a counterexample; else why it could not be proved)."""
    try:
        for e in th.ensures:  # the subject: a function called with exactly the theorem's variables
            for n in P_walk(e):
                if isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name in funcs \
                        and [a.name if isinstance(a, P.Name) else None for a in n.args] == th.params:
                    th.subject = th.subject or n.func.name
        sym = Executor(funcs, ih=th)
        env = {v: Poly.var(v) for v in th.params}
        if th.decreases is not None:
            (_, th.measure), = sym.ints(th.decreases, Path([], env))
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
                            seen = []
                            for op, x, y in p2.conds:
                                if f"{x} {op} {y}" not in seen:
                                    seen.append(f"{x} {op} {y}")
                            conds = " & ".join(seen) or "every input"
                            loose = sorted({_show_var(v) for v in d.vars() if "#" in v and "(" not in v})
                            why = (f" ({', '.join(loose)}: computed by a loop whose invariants don't determine it: "
                                   f"add `invariant c * {loose[0]} == ...` to the loop)") if loose else ""
                            raise TernError(f"theorem {th.name}: could not prove it: where {conds}, "
                                            f"{_src(e.left)} - ({_src(e.right)}) is {d}, not 0 "
                                            f"(and no counterexample found){why}", e.pos)
    except Unsupported as u:
        cx = counterexample(th, funcs)
        if cx is not None:
            raise TernError(f"theorem {th.name} is false: {cx}", th.pos)
        raise TernError(f"theorem {th.name}: can't prove it: {u.msg}", u.pos)


def counterexample(th, funcs):
    """A text naming inputs (that satisfy requires) where an ensures fails, by running the functions concretely
    at the probes; or None."""
    n = len(th.params)
    ends = [INT_MAX, -INT_MAX]  # where sums and differences wrap
    probes = PROBES if n <= 1 else PROBES[:12] + ends if n == 2 else PROBES[:6] + ends
    for vals in itertools.product(probes, repeat=n):
        env = {v: Poly.const(x) for v, x in zip(th.params, vals)}
        try:
            run = Executor(funcs, concrete=True)
            if not all(truth for r in th.requires for _, truth in run.cond(r, Path([], env))):
                continue
            for e in th.ensures:
                (_, a), = run.ints(e.left, Path([], env))
                (_, b), = run.ints(e.right, Path([], env))
                if a.constant() != b.constant():
                    at = ", ".join(f"{v} = {x}" for v, x in zip(th.params, vals))
                    return f"at {at}: {_src(e.left)} is {a.constant()}, {_src(e.right)} is {b.constant()}"
        except (Unsupported, TernError, ValueError, RecursionError):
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
