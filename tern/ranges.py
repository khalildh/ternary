"""Interval (range) analysis of int values inside one compiled function instance.

CodeGen asks it which `+ - *` (and `<< c`) nodes provably never leave the 40-trit range, so it can
emit a plain add / sub / mul without the overflow / range check and the wrapping slow path. The
analysis is an abstract interpretation of the function body over intervals [lo, hi] (Python ints,
exact): what it proves for a node is the range of the *mathematical* result, given the ranges of
its operands at that point; if that range lies within [-INT_MAX, INT_MAX], the result never wraps
and the check is dead.

What is tracked, and why it is sound:

- Only the function's own non-captured locals (parameters, `let`, `for` variables, pattern
  bindings), each `let` a distinct binding (shadowing is resolved by scopes). A name used in any
  nested function / closure (it may be boxed and changed elsewhere), any top-level variable that
  functions can see (a global), and a name assigned inside a `parallel` body are never tracked:
  their value is always "any int" (TOP). Calls cannot change tracked locals.
- Every value starts as TOP (the full range) unless the analysis computed it: int literals, the
  arithmetic of known ranges, and a few builtins with a known result range (`len` and the std
  length primitives: 0..2^56, more elements than any address space holds; a string byte 0..255;
  `prim.hash` 0..2^62-1; `prim.bit_and` with a non-negative side: 0..that side's max; `abs`,
  `min`, `max`; int `/ % >> & |` bound by their operands). A builtin is recognised only when its
  name is not bound by the program (locals, globals, functions, externs).
- Flow: statements in order; `if` / `match` branches are analysed separately and joined;
  conditions without side effects refine their branches (`i < n` gives i <= max(n) - 1 in the
  true branch, i >= min(n) in the false one; `&`, `|` and logic negation are followed); loops
  (`while`, `for`) iterate to a fixpoint, widening a bound that still moves after two rounds to
  the end of the range; `break` / `continue` states flow to the loop exit / head, `return` ends a
  path. A `for i in lo..hi` variable is in [min(lo), max(hi) - 1].
- A node's proven range is the join over every time the analysis visited it (a loop body is
  visited once per round, the last round with the fixpoint state), so it covers every execution.
  A node never visited (unreachable) is not proven and keeps its check.

So e.g. `while i < n { ...; i = i + 1 }` (any n) proves i + 1 <= INT_MAX; `for i in 0..len(l)`
proves i + 1 and 2 * i; `prim.bit_and(s + 1, mask)` with s a masked value proves s + 1.
"""

from . import parser as P
from .runtime import INT_MAX

TOP = (-INT_MAX, INT_MAX)
LEN_MAX = 1 << 56  # an upper bound for any length (list, string, vector, map)
ARITH = ("+", "-", "*", "/", "%", "<<", ">>", "&", "|")
COMPARE = ("<", "<=", ">", ">=", "==", "!=")
SWAP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}
NEGATE = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}


def clamp(r):
    """The value range of a result whose exact range is r (a wrapped result can be anything)."""
    return r if -INT_MAX <= r[0] and r[1] <= INT_MAX else TOP


def join(a, b):
    return (min(a[0], b[0]), max(a[1], b[1]))


def maxabs(r):
    return max(abs(r[0]), abs(r[1]))


def trit_bound(m):
    """The largest value with as many balanced trits as m needs: (3^k - 1) / 2 >= m."""
    b = 0
    while b < m:
        b = 3 * b + 1
    return b


def join_states(states):
    states = [s for s in states if s is not None]
    if not states:
        return None
    out = dict(states[0])
    for s in states[1:]:
        for k in list(out):
            if k in s:
                out[k] = join(out[k], s[k])
            else:
                del out[k]  # bound on one path only: out of scope after the join
    return out


class Loop:
    def __init__(self):
        self.breaks, self.continues = [], []


class RangeAnalysis:
    """analyze(params, stmts) -> the set of ids of int `+ - * <<` nodes proven not to wrap."""

    def __init__(self, gen, untracked):
        self.gen = gen
        self.untracked = untracked  # names never tracked (globals, captured by closures, ...)
        self.scopes = []
        self.keys = 0
        self.exact = {}  # id(node) -> join of the exact result ranges seen
        self.trips = {}  # id(For over ints) -> the most iterations it can run
        self.loops = []

    # -- results
    def analyze(self, params, stmts):
        self.scopes = [{}]
        st = {}
        for p in params:
            self.bind(p, st, TOP)
        self.stmts(stmts, st)
        return {i for i, r in self.exact.items() if -INT_MAX <= r[0] and r[1] <= INT_MAX}

    def is_int(self, node):
        try:
            return self.gen.type(node) == "int"
        except Exception:
            return False

    # -- bindings
    def bind(self, name, st, r):
        if name in self.untracked:
            self.scopes[-1][name] = None
            return
        self.keys += 1
        self.scopes[-1][name] = self.keys
        if st is not None:
            st[self.keys] = r

    def lookup(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name], True
        return None, False

    def builtin(self, name):
        """Does a call to name reach the builtin of that name?"""
        _, bound = self.lookup(name)
        ck = self.gen.ck
        return (not bound and name not in ck.funcs and name not in ck.externs and name not in ck.ctor_info
                and self.gen.resolve(name) is None)

    # -- statements: each takes and returns a state (None: unreachable)
    def stmts(self, stmts, st):
        for s in stmts:
            if s is None:
                break
            st = self.stmt(s, st)
        return st

    def block(self, node, st):
        """A block's statements in a new scope; returns (value range, state)."""
        self.scopes.append({})
        r = TOP
        for s in node.stmts:
            if st is None:
                break
            if self.gen.is_expr(s):
                r, st = self.expr(s, st)
            else:
                r, st = TOP, self.stmt(s, st)
        self.scopes.pop()
        return r, st

    def stmt(self, s, st):
        if st is None:
            return None
        match s:
            case P.Let(name=name, value=value):
                r, st = self.expr(value, st)
                if st is not None:
                    self.bind(name, st, r if self.is_int(value) else TOP)
                return st
            case P.Assign(name=name, value=value):
                r, st = self.expr(value, st)
                key, _ = self.lookup(name)
                if st is not None and key is not None:
                    st[key] = r if self.is_int(value) else TOP
                return st
            case P.LetPat(pattern=pattern, value=value):
                _, st = self.expr(value, st)
                for n in P_vars(pattern):
                    self.bind(n, st, TOP)
                return st
            case P.Func(name=name):
                self.bind(name, st, TOP)
                return st
            case P.TypeDecl():
                return st
            case P.Return(value=value):
                if value is not None:
                    _, st = self.expr(value, st)
                return None
            case P.Break():
                self.loops[-1].breaks.append(st)
                return None
            case P.Continue():
                self.loops[-1].continues.append(st)
                return None
            case P.If(cond=cond, then=then, orelse=orelse):
                t, f = self.cond(cond, st)
                _, t = self.block(then, t)
                if orelse is not None:
                    f = self.stmt(orelse, f) if isinstance(orelse, P.If) else self.block(orelse, f)[1]
                return join_states([t, f])
            case P.While(cond=cond, body=body):
                return self.loop(st, lambda head: self.cond(cond, head), body, None)
            case P.For(var=var, lo=lo, hi=hi, body=body):
                rlo, st = self.expr(lo, st)
                if hi is not None:
                    rhi, st = self.expr(hi, st)
                    rv = (rlo[0], rhi[1] - 1) if self.is_int(lo) and self.is_int(hi) else TOP
                    if st is not None:
                        self.trips[id(s)] = max(self.trips.get(id(s), 0), rhi[1] - rlo[0])
                    if rv[0] > rv[1]:
                        return st  # the body never runs
                elif st is not None:
                    rv = (0, 255) if self.gen.type(lo) == "str" else TOP
                if st is None:
                    return None
                return self.loop(st, lambda head: (dict(head), dict(head)), body, (var, rv))
            case P.ParFor(lo=lo, hi=hi, body=body):
                _, st = self.expr(lo, st)
                _, st = self.expr(hi, st)
                return self.invalidate(body, st)
            case P.Block():
                return self.block(s, st)[1]
            case P.SetIndex(obj=obj, index=index, value=value):
                for n in (obj, index, value):
                    _, st = self.expr(n, st)
                return st
            case _:
                return self.expr(s, st)[1]

    def invalidate(self, body, st):
        """Names assigned in a body the analysis does not follow are unknown afterwards."""
        if st is None:
            return None
        for n in P_walk(body):
            if isinstance(n, P.Assign):
                key, _ = self.lookup(n.name)
                if key is not None:
                    st[key] = TOP
        return st

    def loop(self, entry, test, body, var):
        """Fixpoint of a loop: test(head) -> (state entering the body, state leaving the loop)."""
        keys = set(entry)
        head = dict(entry)
        for round_ in range(64):
            ctx = Loop()
            self.loops.append(ctx)
            into, out = test(head)
            if var is not None and into is not None:
                self.scopes.append({})
                self.bind(var[0], into, var[1])
                _, end = self.block(body, into)
                self.scopes.pop()
            else:
                _, end = self.block(body, into)
            self.loops.pop()
            back = join_states([entry, end, *ctx.continues])
            new = {k: v for k, v in back.items() if k in keys}
            if round_ >= 2:
                # Widen: from here a bound only grows. One still moving outwards goes to the end of the range;
                # one moving inwards keeps the head's value (sound: the head is the wider range). The fixpoint
                # test is on the widened state: the raw state of x = (x + c) / 2 keeps halving its distance to
                # the head and never equals it, so testing it first ran every such loop into the round cap.
                new = {k: (head[k][0] if v[0] >= head[k][0] else -INT_MAX, head[k][1] if v[1] <= head[k][1] else INT_MAX)
                       if k in head else v for k, v in new.items()}
            if new == head:
                return join_states([out, *ctx.breaks])
            head = new
        raise AssertionError("range analysis did not converge")

    # -- conditions: (state if true, state if false)
    def cond(self, node, st):
        if st is None:
            return None, None
        _, after = self.expr(node, dict(st))
        if after is None:
            return None, None
        if any(isinstance(n, P.Assign) for n in P_walk(node)):
            return after, dict(after)  # side effects in the condition: no refinement
        return self.refine(node, after, True), self.refine(node, dict(after), False)

    def refine(self, node, st, truth):
        """st narrowed by `node is truth` (node has no side effects); None if impossible."""
        if st is None:
            return None
        match node:
            case P.LogicLit(value=v):
                return st if (v == 1) == truth else None
            case P.Unary(op="-", operand=operand) if not self.is_int(node):
                return self.refine(operand, st, not truth)
            case P.Binary(op="&" | "|" | "&&" | "||" as op, left=left, right=right) if not self.is_int(node):
                if (op in ("&", "&&")) == truth:  # both sides hold
                    return self.refine(right, self.refine(left, st, truth), truth)
                return join_states([self.refine(left, dict(st), truth), self.refine(right, dict(st), truth)])
            case P.Binary(op=op, left=left, right=right) if op in COMPARE and self.is_int(left):
                if not truth:
                    op = NEGATE[op]
                st = self.narrow(left, op, right, st)
                return self.narrow(right, SWAP[op], left, st)
        return st

    def narrow(self, name, op, other, st):
        """st with the tracked variable `name` (if it is one) narrowed by `name op other`."""
        if st is None or not isinstance(name, P.Name):
            return st
        key, _ = self.lookup(name.name)
        if key is None or key not in st:
            return st
        r, _ = self.value(other, st)
        lo, hi = st[key]
        if op == "<":
            hi = min(hi, r[1] - 1)
        elif op == "<=":
            hi = min(hi, r[1])
        elif op == ">":
            lo = max(lo, r[0] + 1)
        elif op == ">=":
            lo = max(lo, r[0])
        elif op == "==":
            lo, hi = max(lo, r[0]), min(hi, r[1])
        if lo > hi:
            return None
        st = dict(st)
        st[key] = (lo, hi)
        return st

    def value(self, node, st):
        """Range of a side-effect-free node in st, without recording anything."""
        saved = self.exact
        self.exact = {}
        try:
            return self.expr(node, dict(st))
        finally:
            self.exact = saved

    # -- expressions: (range, state after)
    def expr(self, node, st):
        if st is None:
            return TOP, None
        r, st = self._expr(node, st)
        if not self.is_int(node):
            r = TOP
        return r, st

    def exprs(self, nodes, st):
        rs = []
        for n in nodes:
            r, st = self.expr(n, st)
            rs.append(r)
        return rs, st

    def _expr(self, node, st):
        match node:
            case P.Literal(value=v) if isinstance(v, int) and not isinstance(v, bool):
                return (v, v), st
            case P.Name(name=name):
                key, _ = self.lookup(name)
                return st.get(key, TOP) if key is not None else TOP, st
            case P.Unary(op="-", operand=operand):
                r, st = self.expr(operand, st)
                return (-r[1], -r[0]), st
            case P.Binary(op="&&" | "||", left=left, right=right):  # right runs on some paths only
                _, st = self.expr(left, st)
                _, after = self.expr(right, None if st is None else dict(st))
                return TOP, join_states([st, after])
            case P.Binary(op=op, left=left, right=right):
                (a, b), st = self.exprs([left, right], st)
                if not self.is_int(node) or op not in ARITH:
                    return TOP, st
                e = self.arith(op, a, b, right)
                if op in ("+", "-", "*", "<<"):
                    old = self.exact.get(id(node))
                    self.exact[id(node)] = e if old is None else join(old, e)
                return clamp(e), st
            case P.Call(func=func, args=args):
                if not isinstance(func, P.Name):
                    _, st = self.expr(func, st)
                rs, st = self.exprs(args, st)
                if isinstance(func, P.Name) and st is not None:
                    return self.call(func.name, rs, args), st
                return TOP, st
            case P.Index(obj=obj, index=index):
                _, st = self.exprs([obj, index], st)
                return ((0, 255) if st is not None and self.gen.type(obj) == "str" else TOP), st
            case P.Match():
                return self.match(node, st)
            case P.Block():
                return self.block(node, st)
            case P.ParReduce(lo=lo, hi=hi, body=body):
                _, st = self.exprs([lo, hi], st)
                return TOP, self.invalidate(body, st)
            case P.Spawn(call=call):
                _, st = self.exprs([call.func, *call.args], st)
                return TOP, st
            case P.Slice(obj=obj, lo=lo, hi=hi):
                return TOP, self.exprs([obj, lo, hi], st)[1]
            case P.Field(obj=obj) | P.TupleIndex(obj=obj) | P.Try(value=obj):
                return TOP, self.expr(obj, st)[1]
            case P.ListLit(items=items) | P.TupleLit(items=items):
                return TOP, self.exprs(items, st)[1]
            case P.RecordLit(values=values, base=base):
                return TOP, self.exprs(values + ([base] if base is not None else []), st)[1]
        for n in getattr(node, "__dict__", {}).values():  # anything else: evaluate its subexpressions, value unknown
            for c in n if isinstance(n, list) else [n]:
                if isinstance(c, P.Node) and not isinstance(c, P.Func):
                    _, st = self.expr(c, st)
        return TOP, st

    def arith(self, op, a, b, right):
        """Exact range of a op b (before any wrap)."""
        if op == "+":
            return a[0] + b[0], a[1] + b[1]
        if op == "-":
            return a[0] - b[1], a[1] - b[0]
        if op == "*":
            ps = [x * y for x in a for y in b]
            return min(ps), max(ps)
        c = b[0] if b[0] == b[1] else None
        if op == "<<":
            if c is None or c < 0:
                return TOP if c is None else (-INT_MAX - 1, INT_MAX + 1)
            return (0, 0) if c >= 40 else self.arith("*", a, (3**c, 3**c), None)
        if op in ("/", ">>"):
            if op == ">>":
                if c is None or c < 0:
                    return TOP
                c = 3**c
            if c is not None and c != 0:  # rounded to nearest: between the floor and the ceiling
                m = abs(c)
                lo, hi = -(-a[0] // m) - 1, a[1] // m + 1
                lo, hi = max(lo, -maxabs(a)), min(hi, maxabs(a))
                return (lo, hi) if c > 0 else (-hi, -lo)
            m = maxabs(a)  # |a / b| <= |a| (b == 0 is an error)
            return -m, m
        if op == "%":
            m = maxabs(b) // 2  # |r| <= |b| / 2
            return -m, m
        m = trit_bound(max(maxabs(a), maxabs(b)))  # & | are tritwise min / max
        return -m, m

    def call(self, name, rs, args):
        if name.startswith("prim."):
            p = name[5:]
            if p in ("len", "str_len"):
                return 0, LEN_MAX
            if p == "byte":
                return 0, 255
            if p == "hash":
                return 0, (1 << 62) - 1
            if p == "bit_and":
                nonneg = [r for r in rs if r[0] >= 0]
                return (0, min(r[1] for r in nonneg)) if nonneg else TOP
            return TOP
        if not self.builtin(name):
            return TOP
        if name == "len":
            return 0, LEN_MAX
        if name in ("abs", "min", "max") and all(self.is_int(a) for a in args):
            if name == "abs":
                return (0, maxabs(rs[0])) if rs[0][0] < 0 else rs[0]
            if name == "min":
                return min(rs[0][0], rs[1][0]), min(rs[0][1], rs[1][1])
            return max(rs[0][0], rs[1][0]), max(rs[0][1], rs[1][1])
        return TOP

    def match(self, node, st):
        r0, st = self.expr(node.subject, st)
        if st is None:
            return TOP, None
        results, states = None, []
        for arm in node.arms:
            self.scopes.append({})
            s = dict(st)
            pat = arm.pattern
            if isinstance(pat, P.Node):
                for n in P_vars(pat):
                    self.bind(n, s, TOP)
            if arm.guard is not None:
                s, _ = self.cond(arm.guard, s)
            r, s = self.expr(arm.body, s)
            self.scopes.pop()
            if s is not None:
                results = r if results is None else join(results, r)
                states.append(s)
        return (results or TOP), join_states(states)


def P_walk(node, into_funcs=True):
    if not isinstance(node, P.Node):  # e.g. a unit / literal pattern given as a tuple
        return
    yield node
    if isinstance(node, P.GpuFunc) or (isinstance(node, P.Func) and not into_funcs):  # typed GPU code (tern/gpuk.py)
        return
    for v in vars(node).values():
        for c in v if isinstance(v, list) else [v]:
            if isinstance(c, P.Arm):
                if c.guard is not None:
                    yield from P_walk(c.guard, into_funcs)
                yield from P_walk(c.body, into_funcs)
            elif isinstance(c, P.Node):
                yield from P_walk(c, into_funcs)


def P_vars(pat):
    """Names a pattern binds."""
    return [n.name for n in P_walk(pat) if isinstance(n, P.PVar)]


def untracked_names(stmts, top_level_globals=()):
    """Names a function's analysis must not track: those mentioned in a nested function (they may
    be captured, boxed and changed there), assigned in a parallel body, and the main program's
    globals (visible to every function)."""
    out = set(top_level_globals)
    for s in stmts:
        for n in P_walk(s):
            if isinstance(n, P.Func):
                for m in P_walk(n.body):
                    if isinstance(m, (P.Name, P.Assign, P.Let)):
                        out.add(m.name)
                    elif isinstance(m, P.Func):
                        out.add(m.name)
                out.update(n.params)
    return out


# -- list indexes proven in range (no bounds check)

# builtins a loop body may call: they never change a list's length and never run program code
INBOUNDS_CALLS = ("len", "print", "str", "float", "int", "abs", "min", "max", "sqrt")
# the node classes a loop body may contain (anything else, e.g. a closure, a task spawn or a parallel loop,
# keeps every check)
INBOUNDS_NODES = (P.Literal, P.TritLit, P.LogicLit, P.Name, P.Unary, P.Binary, P.Call, P.ListLit, P.Index,
                  P.Slice, P.Field, P.Match, P.Block, P.Let, P.Assign, P.Return, P.If, P.While, P.RecordLit,
                  P.TupleLit, P.TupleIndex, P.Try, P.LetPat, P.For, P.Break, P.Continue, P.SetIndex, P.PVar,
                  P.PCtor, P.PTuple, P.PRecord, P.TyName, P.TyTuple, P.TyFn)


def bound_names(node):
    """Every name a subtree binds or assigns (let, assignment, pattern, loop variable, function)."""
    out = set()
    for n in P_walk(node):
        if isinstance(n, (P.Let, P.Assign, P.Func)):
            out.add(n.name)
        elif isinstance(n, (P.For, P.ParFor, P.ParReduce)):
            out.add(n.var)
        elif isinstance(n, P.PVar):
            out.add(n.name)
        if isinstance(n, P.Func):
            out.update(n.params)
        if isinstance(n, P.Match):
            for arm in n.arms:
                if isinstance(arm.pattern, P.Node):
                    out.update(P_vars(arm.pattern))
    return out


def inbounds_indexes(stmts, builtin):
    """The ids of the `xs[i]` reads and `xs[i] = v` writes of a function body that are in range on
    every execution, so need no bounds check (the code generator still checks that xs is a list or
    ints). A syntactic proof for the common loop `for i in lo..len(xs) { ... xs[i] ... }`:

    - lo is an int literal >= 0 and the bound is a call of the builtin `len` on a name xs: lo <= i <
      len(xs) at loop start (the bound is evaluated once, before the first iteration);
    - the body never binds or assigns xs or i (so both names keep meaning the loop's list and index),
      and contains only plain statements and expressions, calling only builtins that cannot change a
      list's length or run program code (INBOUNDS_CALLS): no push / pop / insert / remove / clear, no
      call of a function or closure, no task, so nothing can shrink the list, through xs or any alias;
    - builtin(name): a call of name reaches the builtin; the name must also not be bound anywhere in
      the function.

    The caller skips this in programs that use tasks (another task could shrink a shared list)."""
    nodes = [n for s in stmts for n in P_walk(s, into_funcs=False)]
    bound = set()
    for s in stmts:
        bound |= bound_names(s)

    def is_builtin(name):
        return name not in bound and builtin(name)

    out = set()
    for loop in nodes:
        if not isinstance(loop, P.For) or loop.hi is None:
            continue
        lo, hi, i = loop.lo, loop.hi, loop.var
        if not (isinstance(lo, P.Literal) and type(lo.value) is int and lo.value >= 0):
            continue
        if not (isinstance(hi, P.Call) and isinstance(hi.func, P.Name) and hi.func.name == "len"
                and len(hi.args) == 1 and isinstance(hi.args[0], P.Name) and is_builtin("len")):
            continue
        xs = hi.args[0].name
        if xs == i or i == "_":
            continue
        body = list(P_walk(loop.body))
        if not all(isinstance(n, INBOUNDS_NODES) for n in body):
            continue
        if any(isinstance(n, P.Call) and not (isinstance(n.func, P.Name) and n.func.name in INBOUNDS_CALLS
                                              and is_builtin(n.func.name)) for n in body):
            continue
        if {xs, i} & bound_names(loop.body):
            continue
        for n in body:
            if (isinstance(n, (P.Index, P.SetIndex)) and isinstance(n.obj, P.Name) and n.obj.name == xs
                    and isinstance(n.index, P.Name) and n.index.name == i):
                out.add(id(n))
    return out
