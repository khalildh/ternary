"""Superposition in tern: `sup fn` and `sup f(...)` (docs/ic.md, LANGUAGE.md §35), lowered at parse time.

    sup fn collatz(n) {                       # a superposable function: int parameters, an int result
        if n == 1 { return 0 }
        if n % 2 == 0 { return 1 + collatz(n / 2) }
        return 1 + collatz(3 * n + 1)
    }
    collatz(27)                               # an ordinary call: a sup fn is also an ordinary function
    sup collatz(&{6, 7, 27})                  # [8, 16, 111]: one reduction of the Interaction Calculus net
    sup gpu collatz(&{1..100})                # on the GPU reducer (tern/std/ic_gpu.tern)
    sup find is_hit(&{0..3}, &{0..3})         # a search: the argument values where the result is not 0

    sup fn pick(a, b) { return &{a + b, a - b, a * b} }    # a superposition inside a function
    sup pick(&{1, 2}, 10)                     # [11, -9, 10, 12, -8, 20]

**Lowering.** Like `learn` and `equations` blocks, everything is rewritten at parse time into ordinary tern, so the
interpreter, compiler.py and ternc run the same code:
- a `sup fn` stays an ordinary function (unless its body, or a sup fn it calls, holds a superposition `&{...}`, which
  only means something superposed: then `f(x)` stops with an error that says so, and only `sup f(...)` calls it), and is also translated into Interaction
  Calculus definitions (tern/ic_ref.py's syntax): parameters and lets become lambdas, every variable used more than
  once is duplicated, `if` / `else` and `&&` / `||` become switches whose branches are lifted into definitions of
  their own, referenced lazily (`$f__1`), so the branch not taken is never expanded (recursion terminates, and a
  division in it never runs), and calls to sup fns become lazy references;
- a `sup [gpu] f(args)` expression becomes a call of the std module sup (`_sup_rt.call`) with the file's
  definitions as a string, the function's name, and each argument's values as a list (`&{a, b}`, `&{lo..hi}` or
  one value). The result is a list[int]: every combination of the arguments' values, the last argument fastest,
  and within one combination the branches of the function's own superpositions, left to right.

**The subset.** Integer parameters and an integer result; `let`, assignment, `if` / `else` (any nesting; every
path returns), `return`; int literals, `true` / `false` (1 / 0), + - * / % (tern's), comparisons, && || & |, unary
-, calls of the file's sup fns (recursion included), `&{e, ...}` and `&{lo..hi}`. No loops (write recursion), no
lists or strings. A superposition's label is fixed per occurrence: every recursive call of a function takes the
same branch of its `&{...}` (one choice, many uses), and different occurrences choose independently.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import ic_ref
from . import parser as P
from .runtime import TernError

BODY_LABEL = 4_000_000  # labels of the superpositions in sup fn bodies: BODY_LABEL + 100 * occurrence + 2 * level (+ 1: 3-way)


@dataclass
class SupLit(P.Node):
    """`&{e, ...}` (items) or `&{lo..hi}` (span): only inside a sup fn body or a sup call's arguments."""
    items: list
    span: tuple | None = None


@dataclass
class SupFn:
    pos: tuple
    name: str
    params: list
    body: P.Block
    func: P.Func
    calls: dict  # name -> the position of its first call
    has_sup: bool


# ------------------------------------------------------------------ parsing


def at_sup_fn(p) -> bool:
    return p.at_word("sup", 0) and p.toks[p.i + 1].kind == "keyword" and p.toks[p.i + 1].value == "fn"


def at_sup_call(p) -> bool:
    if not p.at_word("sup", 0):
        return False
    k = 1
    if p.at_word("gpu", k):
        k += 1
    if p.at_word("net", k) and p.toks[min(p.i + k + 1, len(p.toks) - 1)].kind == "name":
        k += 1
    if p.at_word("find", k) and p.toks[min(p.i + k + 1, len(p.toks) - 1)].kind == "name":
        k += 1
    t = p.toks[min(p.i + k, len(p.toks) - 1)]
    return t.kind == "name" and p.peek_op(k + 1, "(")


def at_sup_lit(p) -> bool:
    return p.at_op("&") and p.peek_op(1, "{")


def parse_sup_lit(p) -> SupLit:
    pos = p.advance().pos  # &
    p.advance()  # {
    first = p.expression()
    if p.at_op(".."):
        p.advance()
        hi = p.expression()
        p.expect("op", "}")
        return SupLit(pos, [], (first, hi))
    items = [first]
    while p.at_op(","):
        p.advance()
        if p.at_op("}"):
            break
        items.append(p.expression())
    p.expect("op", "}")
    if len(items) < 2:
        raise TernError("a superposition &{...} needs two or more values (or a range &{lo..hi})", pos)
    return SupLit(pos, items)


def parse_fn(p):
    """`sup fn name(params) { body }` at the top level: the ordinary function (dropped later if it superposes)."""
    pos = p.advance().pos  # sup
    if p.depth:
        raise TernError("'sup fn' is only allowed at the top level of a file", pos)
    old = getattr(p, "in_sup", False)
    p.in_sup = True
    try:
        func = p.func()
    finally:
        p.in_sup = old
    if func.tparams:
        raise TernError(f"sup fn {func.name}: no type parameters", pos)
    fns = p.__dict__.setdefault("sup_fns", {})
    if func.name in fns:
        raise TernError(f"sup fn {func.name} is defined twice", pos)
    calls, has_sup = {}, [False]
    _scan(func.body, calls, has_sup)
    fns[func.name] = SupFn(pos, func.name, func.params, func.body, func, calls, has_sup[0])
    return func


def _scan(node, calls, has_sup):
    if isinstance(node, SupLit):
        has_sup[0] = True
    if isinstance(node, P.Call) and isinstance(node.func, P.Name):
        calls.setdefault(node.func.name, node.pos)
    if isinstance(node, list):
        for x in node:
            _scan(x, calls, has_sup)
    elif isinstance(node, P.Node):
        for v in node.__dict__.values():
            if isinstance(v, (P.Node, list)):
                _scan(v, calls, has_sup)


def parse_call(p):
    """`sup [gpu] f(args)`: a call of the std sup module, filled in by finish()."""
    pos = p.advance().pos  # sup
    gpu = find = net = False
    if p.at_word("gpu", 0):
        p.advance()
        gpu = True
    if p.at_word("net", 0) and p.toks[p.i + 1].kind == "name":
        p.advance()
        net = True
    if p.at_word("find", 0) and p.toks[p.i + 1].kind == "name":
        p.advance()
        find = True
    name = p.expect("name").value
    p.expect("op", "(")
    args = []
    while not p.at_op(")"):
        if at_sup_lit(p):
            lit = parse_sup_lit(p)
            if lit.span:
                args.append(P.Call(lit.pos, P.Field(lit.pos, P.Name(lit.pos, "_sup_rt"), "span"), list(lit.span)))
            else:
                args.append(P.ListLit(lit.pos, lit.items))
        else:
            e = p.expression()
            args.append(P.ListLit(e.pos, [e]))
        if not p.at_op(")"):
            p.expect("op", ",")
    p.advance()
    rt = P.Name(pos, "_sup_rt")
    node = P.Call(pos, P.Field(pos, rt, "find" if find else "call"), [
        P.Call(pos, P.Name(pos, "_sup_prog"), []),
        P.Literal(pos, name),
        P.ListLit(pos, args),
        P.LogicLit(pos, 1 if gpu else -1),
    ])
    # (finish() turns it into a lanes call when f qualifies and neither gpu nor net is asked for)
    p.__dict__.setdefault("sup_calls", []).append((pos, name, len(args), node, gpu or net, find))
    return node


# ------------------------------------------------------------------ the post-pass (Parser.program)


def finish(p, stmts):
    """Check the calls, drop the ordinary twins of superposing functions, add `_sup_prog` (the file's definitions)
    and the std module's import."""
    fns = getattr(p, "sup_fns", {})
    calls = getattr(p, "sup_calls", [])
    if not fns and not calls:
        return stmts
    for pos, name, nargs, _node, _forced, _find in calls:
        if name not in fns:
            raise TernError(f"sup {name}(...): {name} is not a sup fn of this file", pos)
        if nargs != len(fns[name].params):
            k = len(fns[name].params)
            raise TernError(f"sup {name}: {k} argument{'' if k == 1 else 's'} expected, got {nargs}", pos)
    enums = _enums(stmts)
    for f in fns.values():
        bound = _bound_names(f.func)
        for c, cpos in f.calls.items():
            if c not in fns and c not in bound:
                raise TernError(f"sup fn {f.name}: {c}(...) is not a sup fn (a sup fn calls only sup fns and the "
                                f"functions it holds)", cpos)
    # a function superposes if its body has &{...} or it calls one that does: it has no ordinary twin
    sup = {n for n, f in fns.items() if f.has_sup}
    changed = True
    while changed:
        changed = False
        for n, f in fns.items():
            if n not in sup and set(f.calls) & sup:
                sup.add(n)
                changed = True
    for f in fns.values():  # functions known to the boundary: what each parameter and the result are
        f.kinds = [_kind(a, enums) for a in (f.func.anns or [None] * len(f.params))]
        f.ret = _kind(f.func.ret_ann, enums)
    for n in sup:  # an ordinary call of a superposing function is an error that says so
        f = fns[n].func
        msg = f"{n}() superposes (&{{...}} in its body or a callee's): call it as sup {n}(...)"
        f.body = P.Block(f.pos, [P.Return(f.pos, P.Call(f.pos, P.Name(f.pos, "panic"), [P.Literal(f.pos, msg)]))])
    slots, users = _tables(fns)
    text = lower_program(fns, enums, skip=users)
    prog = P.Func((1, 1), "_sup_prog", [], P.Block((1, 1), [P.Return((1, 1), P.Literal((1, 1), text))]))
    imp = P.Import((1, 1), ["sup"], "_sup_rt", None)
    # lanes: the first-order functions as compiled tern over lane values
    lanes = lanes_eligible(fns, sup, enums)
    for pos, name, nargs, node, forced, find in calls:
        if name in users:
            t = ", ".join(sorted(users[name]))
            if forced:
                raise TernError(f"sup {name}: it reads a table ({t}[...]), which runs only as lanes, not as a net "
                                f"(no gpu or net)", pos)
            if name not in lanes:
                raise TernError(f"sup {name}: it reads a table ({t}[...]), so it must run as lanes: no recursion, no "
                                f"&{{...}}, no enums or function values, divisions only by nonzero literals", pos)
    lane_fns = []
    if lanes:
        src = lanes_source(fns, lanes, slots)
        lane_fns = P.Parser(src).program().stmts
        for pos, name, nargs, node, forced, find in calls:
            if name in lanes and not forced:
                node.func = P.Field(pos, P.Name(pos, "_sup_rt"), "lanes_find" if find else "lanes_call")
                node.args = [P.Name(pos, f"_lanes_{name}"), node.args[2]]
                if name in users:  # the tables it reads, by slot ([] for the others: maybe not defined here)
                    node.func.name += "_t"
                    tabs = [P.Name(pos, t) if t in users[name] else P.ListLit(pos, []) for t in slots]
                    node.args.append(P.ListLit(pos, tabs))
    # calls with enum or function arguments, or an enum result: the arguments tagged, the result untagged
    conv = _boundary(fns, calls, enums)
    return [imp, prog] + conv + lane_fns + stmts


# ------------------------------------------------------------------ lowering to the Interaction Calculus


class _Lower:
    def __init__(self, fns, enums=None):
        self.fns = fns
        self.enums = enums or {}  # constructor -> (type, index, count)
        self.defs: list[tuple[str, tuple]] = []
        self.k = 0
        self.lit = 0

    def fresh(self, base):
        """A unique Interaction Calculus name (v<k>_<tern name>)."""
        self.k += 1
        return f"v{self.k}_{base}"

    def function(self, f: SupFn):
        env = {}
        params = []
        for x in f.params:
            v = self.fresh(x)
            env[x] = v
            params.append(v)
        body = self.stmts(f, f.body.stmts, 0, env)
        if not params:
            params = [self.fresh("u")]  # a reference expands only when applied: every function takes an argument
        t = body
        for v in reversed(params):
            t = ("lam", v, t)
        self.defs.append((f.name, t))

    def stmts(self, f, ss, i, env):
        if i >= len(ss):
            raise TernError(f"sup fn {f.name}: every path must end in return", f.pos)
        s = ss[i]
        if isinstance(s, (P.Let, P.Assign)):
            if isinstance(s, P.Let) and s.ann is not None:
                raise TernError(f"sup fn {f.name}: no type annotations", s.pos)
            e = self.expr(f, s.value, env)
            v = self.fresh(s.name)
            rest = self.stmts(f, ss, i + 1, {**env, s.name: v})
            return ("app", ("lam", v, rest), e)
        if isinstance(s, P.Return):
            if s.value is None:
                raise TernError(f"sup fn {f.name}: return a value", s.pos)
            return self.expr(f, s.value, env)
        if isinstance(s, P.If):
            then = s.then.stmts + ss[i + 1:]
            if s.orelse is None:
                other = ss[i + 1:]
            elif isinstance(s.orelse, P.Block):
                other = s.orelse.stmts + ss[i + 1:]
            else:
                other = [s.orelse] + ss[i + 1:]  # else if
            c = self.expr(f, s.cond, env)
            return self.switch(f, c, self.stmts(f, then, 0, env), self.stmts(f, other, 0, env))
        if isinstance(s, P.Block):
            return self.stmts(f, s.stmts + ss[i + 1:], 0, env)
        if isinstance(s, P.Func):  # a nested fn: a closure over the variables so far (it can't call itself)
            if s.tparams:
                raise TernError(f"sup fn {f.name}: no type parameters on {s.name}", s.pos)
            ps = [self.fresh(x) for x in s.params] or [self.fresh("u")]
            inner = {**env, **dict(zip(s.params, ps))}
            inner.pop(s.name, None)
            lam = self.stmts(f, s.body.stmts, 0, inner)
            for v in reversed(ps):
                lam = ("lam", v, lam)
            v = self.fresh(s.name)
            rest = self.stmts(f, ss, i + 1, {**env, s.name: v})
            return ("app", ("lam", v, rest), lam)
        raise TernError(f"sup fn {f.name}: only let, assignment, if / else, nested fn and return are allowed here "
                        f"(loops: write recursion)", s.pos)

    def switch(self, f, c, a, b):
        """(? c a b) with the branches lifted into lazily referenced definitions of their free variables."""
        fv = []
        for t in (a, b):
            for v in _free(t):
                if v not in fv:
                    fv.append(v)
        names = []
        for t in (a, b):
            n = f"{f.name}__{len(self.defs) + 1}"
            body = t
            for v in reversed(fv + [self.fresh("u")]):
                body = ("lam", v, body)
            self.defs.append((n, body))
            names.append(n)
        r = ("swi", c, ("lref", names[0]), ("lref", names[1]))
        for v in fv:
            r = ("app", r, ("var", v))
        return ("app", r, ("num", 0))

    def expr(self, f, e, env):
        if isinstance(e, P.Literal) and isinstance(e.value, int) and not isinstance(e.value, bool):
            return ("num", e.value)
        if isinstance(e, P.LogicLit) and e.value != 0:
            return ("num", 1 if e.value > 0 else 0)
        if isinstance(e, P.Name):
            if e.name in env:
                return ("var", env[e.name])
            if e.name in self.fns:  # a sup fn as a value
                return ("lref", e.name)
            if e.name in self.enums:  # a constructor: λc0 .. λc(n-1) c_k
                _, k, n = self.enums[e.name]
                vs = [self.fresh(f"c{j}") for j in range(n)]
                t = ("var", vs[k])
                for v in reversed(vs):
                    t = ("lam", v, t)
                return t
            raise TernError(f"sup fn {f.name}: unknown name {e.name} (only parameters, lets, nested fns, sup fns and "
                            f"the constructors of enums)", e.pos)
        if isinstance(e, P.Unary) and e.op == "-":
            return ("op", 1, ("num", 0), self.expr(f, e.operand, env))
        if isinstance(e, P.Binary):
            a = self.expr(f, e.left, env)
            b = self.expr(f, e.right, env)
            if e.op in ("&&", "&"):
                return self.switch(f, a, b, ("num", 0))
            if e.op in ("||", "|"):
                return self.switch(f, a, ("num", 1), b)
            if e.op in ic_ref.OPS:
                return ("op", ic_ref.OPS.index(e.op), a, b)
        if isinstance(e, P.Call) and not (isinstance(e.func, P.Name) and e.func.name in self.fns and
                                          e.func.name not in env):
            # a call of a function value (a parameter, a nested fn, a call's result): an application
            r = self.expr(f, e.func, env)
            for a in e.args or [P.Literal(e.pos, 0)]:
                r = ("app", r, self.expr(f, a, env))
            return r
        if isinstance(e, P.Match):
            return self.match(f, e, env)
        if isinstance(e, P.Call) and isinstance(e.func, P.Name) and e.func.name in self.fns:
            g = self.fns[e.func.name]
            if len(e.args) != len(g.params):
                raise TernError(f"sup fn {f.name}: {g.name} takes {len(g.params)} arguments", e.pos)
            r = ("lref", g.name)
            for a in e.args or [P.Literal(e.pos, 0)]:
                r = ("app", r, self.expr(f, a, env))
            return r
        if isinstance(e, SupLit):
            if e.span:
                raise TernError(f"sup fn {f.name}: a range &{{lo..hi}} is only for a sup call's arguments", e.pos)
            self.lit += 1
            return _tree([self.expr(f, x, env) for x in e.items], BODY_LABEL + 100 * self.lit, 0)
        raise TernError(f"sup fn {f.name}: not in the superposable subset (ints, + - * / %, comparisons, && ||, "
                        f"calls of sup fns, &{{...}})", e.pos)


    def match(self, f, e, env):
        """match on an enum: the Scott value applied to its arms (each lifted and referenced lazily); when every arm is a
        constructor, a rearrangement of the continuations instead (λd.. (s d_img0 d_img1 ..): functions on enums then
        compose symbolically)."""
        ctors = [a.pattern.name for a in e.arms if isinstance(a.pattern, P.PCtor)]
        for a in e.arms:
            if a.guard is not None:
                raise TernError(f"sup fn {f.name}: no guards in a match", a.body.pos)
            if isinstance(a.pattern, P.PCtor) and a.pattern.args:
                raise TernError(f"sup fn {f.name}: only constructors without fields (enums) in a match", a.body.pos)
            if not (isinstance(a.pattern, P.PCtor) or a.pattern == ("wild",)):
                raise TernError(f"sup fn {f.name}: match an enum by its constructors (and _)", a.body.pos)
        if not ctors:
            raise TernError(f"sup fn {f.name}: a match needs a constructor pattern", e.pos)
        for c in ctors:
            if c not in self.enums:
                raise TernError(f"sup fn {f.name}: {c} is not a constructor of an enum (a type of constructors "
                                f"without fields)", e.pos)
        tname = self.enums[ctors[0]][0]
        order = sorted(((k, c) for c, (t, k, n) in self.enums.items() if t == tname))
        body = {}
        wild = None
        for a in e.arms:
            if a.pattern == ("wild",):
                wild = a.body if wild is None else wild
            elif self.enums[a.pattern.name][0] != tname:
                raise TernError(f"sup fn {f.name}: {a.pattern.name} is not a constructor of {tname}", a.body.pos)
            else:
                body.setdefault(a.pattern.name, a.body)
        arms = []
        for _, c in order:
            b = body.get(c, wild)
            if b is None:
                raise TernError(f"sup fn {f.name}: non-exhaustive match: missing {c}", e.pos)
            if isinstance(b, P.Block):
                if len(b.stmts) != 1 or isinstance(b.stmts[0], (P.Let, P.Return, P.If, P.Func)):
                    raise TernError(f"sup fn {f.name}: a match arm is one expression", b.pos)
                b = b.stmts[0]
            arms.append(b)
        subj = self.expr(f, e.subject, env)
        # every arm a constructor of one enum: rearrange the continuations
        if all(isinstance(b, P.Name) and b.name in self.enums and b.name not in env for b in arms):
            rt = {self.enums[b.name][0] for b in arms}
            if len(rt) == 1:
                rtype = rt.pop()
                m = self.enums[arms[0].name][2]
                ds = [self.fresh(f"d{j}") for j in range(m)]
                t = subj
                for b in arms:
                    t = ("app", t, ("var", ds[self.enums[b.name][1]]))
                for v in reversed(ds):
                    t = ("lam", v, t)
                return t
        # else: lazily referenced arms of their free variables, as a switch's
        terms = [self.expr(f, b, env) for b in arms]
        fv = []
        for t in terms:
            for v in _free(t):
                if v not in fv:
                    fv.append(v)
        r = subj
        for t in terms:
            n = f"{f.name}__{len(self.defs) + 1}"
            body_t = t
            for v in reversed(fv + [self.fresh("u")]):
                body_t = ("lam", v, body_t)
            self.defs.append((n, body_t))
            r = ("app", r, ("lref", n))
        for v in fv:
            r = ("app", r, ("var", v))
        return ("app", r, ("num", 0))


def _tree(xs, base, level):
    """A superposition of xs, left to right: 2- or 3-way nodes, one label per (level, arity)."""
    if len(xs) == 1:
        return xs[0]
    if len(xs) == 2:
        return ("sup", base + 2 * level, [xs[0], xs[1]])
    n = len(xs)
    s1 = (n + 2) // 3
    s2 = (n - s1 + 1) // 2
    parts = [xs[:s1], xs[s1:s1 + s2], xs[s1 + s2:]]
    return ("sup", base + 2 * level + 1, [_tree(x, base, level + 1) for x in parts])


def _free(t, bound=()):
    tag = t[0]
    if tag == "var":
        return [] if t[1] in bound else [t[1]]
    if tag == "lam":
        return _free(t[2], bound + (t[1],))
    if tag == "dup":
        return _free(t[3], bound) + _free(t[4], bound + tuple(t[2]))
    if tag == "sup":
        return [v for b in t[2] for v in _free(b, bound)]
    if tag in ("app",):
        return _free(t[1], bound) + _free(t[2], bound)
    if tag == "op":
        return _free(t[2], bound) + _free(t[3], bound)
    if tag == "swi":
        return _free(t[1], bound) + _free(t[2], bound) + _free(t[3], bound)
    return []


def _affine(t):
    """Duplicate every variable used more than once: its uses renamed, a chain of unlabeled dups at its binder."""
    tag = t[0]
    if tag == "lam":
        body = _affine(t[2])
        return ("lam", t[1], _dups(t[1], body))
    if tag == "app":
        return ("app", _affine(t[1]), _affine(t[2]))
    if tag == "op":
        return ("op", t[1], _affine(t[2]), _affine(t[3]))
    if tag == "swi":
        return ("swi", _affine(t[1]), _affine(t[2]), _affine(t[3]))
    if tag == "sup":
        return ("sup", t[1], [_affine(b) for b in t[2]])
    return t


def _dups(x, body):
    n = sum(1 for v in _free(body) if v == x)
    if n <= 1:
        return body
    names = [f"{x}d{i}" for i in range(n)]
    it = iter(names)

    def rename(t):
        tag = t[0]
        if tag == "var":
            return ("var", next(it)) if t[1] == x else t
        if tag == "lam":
            return t if t[1] == x else ("lam", t[1], rename(t[2]))
        if tag == "app":
            return ("app", rename(t[1]), rename(t[2]))
        if tag == "op":
            return ("op", t[1], rename(t[2]), rename(t[3]))
        if tag == "swi":
            return ("swi", rename(t[1]), rename(t[2]), rename(t[3]))
        if tag == "sup":
            return ("sup", t[1], [rename(b) for b in t[2]])
        if tag == "dup":
            return ("dup", t[1], t[2], rename(t[3]), rename(t[4]))
        return t

    body = rename(body)
    # x -> names[0], r1; r1 -> names[1], r2; ...; the last rest is names[-1]
    rests = [f"{x}r{i}" for i in range(n - 2)]
    src = x
    chain = []
    for i in range(n - 1):
        right = names[n - 1] if i == n - 2 else rests[i]
        chain.append((names[i], right, src))
        src = right
    for left, right, val in reversed(chain):
        body = ("dup", None, [left, right], ("var", val), body)
    return body


def lower_program(fns, enums=None, skip=()) -> str:
    """The Interaction Calculus definitions of the file's sup fns (tern/ic_ref.py syntax), but those in skip (the
    ones that read tables: lanes only)."""
    low = _Lower(fns, enums)
    for f in fns.values():
        if f.name not in skip:
            low.function(f)
    out = []
    for name, t in low.defs:
        out.append(f"@{name} = {_show(_affine(t))}")
    return "\n".join(out) + "\n"


def _show(t):
    if t[0] == "dup" and t[1] is None:
        return f"!{{{' '.join(t[2])}}} = {_show(t[3])}; {_show(t[4])}"
    if t[0] == "lam":
        return f"λ{t[1]} {_show(t[2])}"
    if t[0] == "app":
        return f"({_show(t[1])} {_show(t[2])})"
    if t[0] == "op":
        return f"({ic_ref.OPS[t[1]]} {_show(t[2])} {_show(t[3])})"
    if t[0] == "swi":
        return f"(? {_show(t[1])} {_show(t[2])} {_show(t[3])})"
    if t[0] == "sup":
        return f"&{t[1]}{{" + " ".join(_show(b) for b in t[2]) + "}"
    if t[0] == "num":
        return str(t[1])
    return ic_ref.show(t)


# ------------------------------------------------------------------ lanes: first-order sup fns as compiled tern


def _divisions_ok(node) -> bool:
    """Every / and % divides by a nonzero int literal (lanes compute both arms of an if, so a guarded division by a
    variable could divide by 0 in a lane the guard rules out)."""
    if isinstance(node, P.Binary) and node.op in ("/", "%"):
        r = node.right
        lit = r.value if isinstance(r, P.Literal) and isinstance(r.value, int) else None
        if isinstance(r, P.Unary) and r.op == "-" and isinstance(r.operand, P.Literal):
            lit = r.operand.value
        if not lit:
            return False
    if isinstance(node, list):
        return all(_divisions_ok(x) for x in node)
    if isinstance(node, P.Node):
        return all(_divisions_ok(v) for v in node.__dict__.values() if isinstance(v, (P.Node, list)))
    return True


def _first_order(f, fns, enums) -> bool:
    """No nested fns, matches, function values, constructors or non-int parameters: what lanes can run."""
    if any(k != 0 for k in getattr(f, "kinds", [])) or getattr(f, "ret", 0) != 0:
        return False

    def ok(node):
        if isinstance(node, (P.Func, P.Match)):
            return False
        if isinstance(node, P.Call):
            if not (isinstance(node.func, P.Name) and node.func.name in fns):
                return False
            return all(ok(a) for a in node.args)
        if isinstance(node, P.Name) and (node.name in fns or node.name in enums):
            return False
        if isinstance(node, list):
            return all(ok(x) for x in node)
        if isinstance(node, P.Node):
            return all(ok(v) for v in node.__dict__.values() if isinstance(v, (P.Node, list)))
        return True

    return ok(f.body.stmts)


def lanes_eligible(fns, superposing, enums=None) -> set:
    """The sup fns that run as lanes: first-order, no &{...} (in them or a callee), no recursion, divisions by
    literals only."""
    enums = enums or {}
    ok = {}

    def check(n, path):
        if n in ok:
            return ok[n]
        if n in path:  # recursion (direct or mutual)
            return False
        f = fns[n]
        good = n not in superposing and _divisions_ok(f.body) and _first_order(f, fns, enums)
        for c in f.calls:
            if c in fns:
                good = check(c, path | {n}) and good
        ok[n] = good
        return good

    for n in fns:
        check(n, frozenset())
    return {n for n, v in ok.items() if v}


class _LanesGen:
    def __init__(self, fns, slots=()):
        self.fns = fns
        self.slots = list(slots)
        self.out: list[str] = []
        self.k = 0

    def expr(self, f, e) -> str:
        rt = "_sup_rt"
        if isinstance(e, P.Literal) and isinstance(e.value, int) and not isinstance(e.value, bool):
            return f"{rt}.lv_const({e.value})"
        if isinstance(e, P.LogicLit) and e.value != 0:
            return f"{rt}.lv_const({1 if e.value > 0 else 0})"
        if isinstance(e, P.Name):
            return e.name
        if isinstance(e, P.Unary) and e.op == "-":
            return f"{rt}.lv_op(1, {rt}.lv_const(0), {self.expr(f, e.operand)})"
        if isinstance(e, P.Binary):
            a, b = self.expr(f, e.left), self.expr(f, e.right)
            if e.op in ("&&", "&"):
                return f"{rt}.lv_op(11, {a}, {b})"
            if e.op in ("||", "|"):
                return f"{rt}.lv_op(12, {a}, {b})"
            return f"{rt}.lv_op({ic_ref.OPS.index(e.op)}, {a}, {b})"
        if isinstance(e, P.Index) and isinstance(e.obj, P.Name) and e.obj.name in self.slots:
            return f"{rt}.lv_gather({self.slots.index(e.obj.name)}, {self.expr(f, e.index)})"
        if isinstance(e, P.Call):
            args = [self.expr(f, a) for a in e.args] or [f"{rt}.lv_const(0)"]
            return f"_lanes_{e.func.name}([{', '.join(args)}])"
        raise TernError(f"sup fn {f.name}: not in the superposable subset", e.pos)

    def stmts(self, f, ss, env, ind) -> list[str]:
        sp = "    " * ind
        out = []
        i = 0
        while i < len(ss):
            s = ss[i]
            if isinstance(s, (P.Let, P.Assign)):
                out.append(f"{sp}let {s.name} = {self.expr(f, s.value)}")
                env = env + [s.name] if s.name not in env else env
            elif isinstance(s, P.Return):
                out.append(f"{sp}return {self.expr(f, s.value)}")
                return out
            elif isinstance(s, P.Block):
                ss = ss[:i] + s.stmts + ss[i + 1:]
                continue
            elif isinstance(s, P.If):
                then = s.then.stmts + ss[i + 1:]
                if s.orelse is None:
                    other = ss[i + 1:]
                elif isinstance(s.orelse, P.Block):
                    other = s.orelse.stmts + ss[i + 1:]
                else:
                    other = [s.orelse] + ss[i + 1:]
                names = [self.arm(f, then, env), self.arm(f, other, env)]
                vs = ", ".join(["_sup_rt.lv_const(0)"] + env)
                out.append(f"{sp}return _sup_rt.lv_switch({self.expr(f, s.cond)}, {names[0]}, {names[1]}, [{vs}])")
                return out
            i += 1
        raise TernError(f"sup fn {f.name}: every path must end in return", f.pos)

    def arm(self, f, ss, env) -> str:
        self.k += 1
        name = f"_lanes_{f.name}__{self.k}"
        lines = [f"fn {name}(_vs) {{"] + [f"    let {v} = _vs[{i + 1}]" for i, v in enumerate(env)]
        lines += self.stmts(f, ss, env, 1) + ["}"]
        self.out.append("\n".join(lines))
        return name

    def function(self, f):
        lines = [f"fn _lanes_{f.name}(_vs) {{"] + [f"    let {v} = _vs[{i}]" for i, v in enumerate(f.params)]
        lines += self.stmts(f, f.body.stmts, list(f.params), 1) + ["}"]
        self.out.append("\n".join(lines))


def lanes_source(fns, lanes, slots=()) -> str:
    """tern source of the lanes versions _lanes_<f>(vs: list[Lv]) -> Lv of the functions in lanes."""
    g = _LanesGen(fns, slots)
    for n in fns:
        if n in lanes:
            g.function(fns[n])
    return "\n\n".join(g.out) + "\n"


# ------------------------------------------------------------------ tables


def _tables(fns):
    """The tables the sup fns read: `T[i]` with T a name the function doesn't bind (a top-level list[int]). Returns
    the slots (every table name, sorted) and, per function that reads one (itself or through a callee), the tables
    it reaches."""
    direct = {}
    for f in fns.values():
        bound = _bound_names(f.func)
        found = set()

        def walk(node):
            if isinstance(node, P.Index):
                if not (isinstance(node.obj, P.Name) and node.obj.name not in bound and node.obj.name not in fns):
                    raise TernError(f"sup fn {f.name}: an index x[i] reads a table: a top-level list[int] by its name "
                                    f"(not a parameter, let or expression)", node.pos)
                found.add(node.obj.name)
            if isinstance(node, list):
                for x in node:
                    walk(x)
            elif isinstance(node, P.Node):
                for v in node.__dict__.values():
                    if isinstance(v, (P.Node, list)):
                        walk(v)

        walk(f.body)
        direct[f.name] = found
    reach = {n: set(t) for n, t in direct.items()}
    changed = True
    while changed:
        changed = False
        for n, f in fns.items():
            for c in f.calls:
                if c in reach and not reach[c] <= reach[n]:
                    reach[n] |= reach[c]
                    changed = True
    slots = sorted(set().union(*direct.values())) if direct else []
    return slots, {n: t for n, t in reach.items() if t}


# ------------------------------------------------------------------ enums, functions and the call boundary


def _enums(stmts) -> dict:
    """The file's enums (sum types whose constructors have no fields): constructor -> (type, index, count)."""
    out = {}
    for st in stmts:
        if isinstance(st, P.TypeDecl) and st.variants and not st.params and all(not ts for _, ts in st.variants):
            for k, (c, _) in enumerate(st.variants):
                out[c] = (st.name, k, len(st.variants))
    return out


def _bound_names(func) -> set:
    """Every name a sup fn binds: its parameters, lets and assignments, nested fns and their parameters."""
    out = set(func.params)

    def walk(node):
        if isinstance(node, (P.Let, P.Assign)):
            out.add(node.name)
        if isinstance(node, P.Func):
            out.add(node.name)
            out.update(node.params)
        if isinstance(node, list):
            for x in node:
                walk(x)
        elif isinstance(node, P.Node):
            for v in node.__dict__.values():
                if isinstance(v, (P.Node, list)):
                    walk(v)

    walk(func.body)
    return out


def _kind(ann, enums):
    """A parameter's or result's kind at a sup call: 0 an int, -1 a function, ("enum", type) an enum."""
    if ann is None:
        return 0
    if isinstance(ann, P.TyFn):
        return -1
    if isinstance(ann, P.TyName):
        if ann.name == "int":
            return 0
        names = {t for t, _, _ in enums.values()}
        if ann.name in names:
            return ("enum", ann.name)
    raise TernError("a sup fn's parameters and result are ints, enums (types of constructors without fields) or "
                    "functions", getattr(ann, "pos", (1, 1)))


def _boundary(fns, calls, enums) -> list:
    """Calls whose function takes enums or functions, or returns an enum: each enum argument tagged (its constructor's
    index), each function argument a sup fn's index in the file's list, the call made with sup.hcall / hfind and their
    kinds; an enum result untagged. Returns the generated tag / untag functions."""
    refs = list(fns)
    used = set()
    for pos, name, nargs, node, forced, find in calls:
        f = fns[name]
        if all(k == 0 for k in f.kinds) and f.ret == 0:
            continue
        if f.ret == -1:
            raise TernError(f"sup {name}: a superposed call returns ints or an enum, not functions", pos)
        if find and f.ret != 0:
            raise TernError(f"sup find {name}: find keeps the results that aren't 0, so it needs an int result: write a "
                            f"predicate (sup fn hit(..) {{ return {name}(..) == C }})", pos)
        args = node.args[2].items
        kinds = []
        for k, (a, kind) in enumerate(zip(args, f.kinds)):
            if kind == 0:
                kinds.append(P.Literal(pos, 0))
                continue
            if not isinstance(a, P.ListLit):
                raise TernError(f"sup {name}: argument {k + 1} takes values, not a range", pos)
            items = []
            for e in a.items:
                if kind == -1:
                    if not (isinstance(e, P.Name) and e.name in fns):
                        raise TernError(f"sup {name}: argument {k + 1} is a function: a sup fn's name (or &{{...}} of "
                                        f"them)", e.pos)
                    items.append(P.Literal(e.pos, refs.index(e.name)))
                else:
                    used.add(kind[1])
                    items.append(P.Call(e.pos, P.Name(e.pos, f"_sup_tag_{kind[1]}"), [e]))
            a.items = items
            kinds.append(P.Literal(pos, -1 if kind == -1 else _enum_count(enums, kind[1])))
        ret = 0 if f.ret == 0 else _enum_count(enums, f.ret[1])
        call = P.Call(pos, P.Field(pos, P.Name(pos, "_sup_rt"), "hfind" if find else "hcall"), [
            node.args[0], node.args[1], node.args[2], node.args[3], P.ListLit(pos, kinds),
            P.ListLit(pos, [P.Literal(pos, r) for r in refs]), P.Literal(pos, ret)])
        if ret and not find:
            used.add(f.ret[1])
            node.func = P.Name(pos, f"_sup_untag_{f.ret[1]}")
            node.args = [call]
        else:
            node.func, node.args = call.func, call.args
    src = []
    for t in sorted(used):
        cs = sorted(((k, c) for c, (tt, k, _) in enums.items() if tt == t))
        arms = ", ".join(f"{c} => {k}" for k, c in cs)
        src.append(f"fn _sup_tag_{t}(v) {{ return match v {{ {arms} }} }}")
        src.append(f"fn _sup_untag_{t}(xs) {{\n    let cs = [{', '.join(c for _, c in cs)}]\n    let out = []\n"
                   f"    for x in xs {{ push(out, cs[x]) }}\n    return out\n}}")
    return P.Parser("\n".join(src) + "\n").program().stmts if src else []


def _enum_count(enums, t) -> int:
    return sum(1 for tt, _, _ in enums.values() if tt == t)
