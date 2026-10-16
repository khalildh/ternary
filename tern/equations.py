"""Tensor equations: `equations { ... }` (Domingos, "Tensor Logic"; docs/LANGUAGE.md §33).

A block of tensor equations is a tensor logic program. Each equation

    Aunt[x, z] = step(Sister[x, y] Parent[y, z])

names its result's indices on the left; the right side is a sum of products (juxtaposition or `*`) of tensor
references, scalars and function applications. An index that does not appear on the left is aggregated
(summed by `=`; `max=` / `min=` / `avg=` take the max / min / mean instead) at the lowest node of the right side
that contains all of its occurrences: a product contracts it (a join and a projection), a function application
sees it already gone (projection, then the nonlinearity). Equations with the same left-hand tensor are combined
with the same aggregation (`=`: summed). Tensors are dense; an element nobody computes is 0.

The block is lowered here, at parse time, to ordinary statements over the tensor builtins (`@`, `transpose`,
`reshape`, `tsum` / `tmax` / `tmin` / `tmean`, `widen`, `shift`, `unfold`, `step`, `relu`, `texp`, ...), so the
interpreter and the compiler run the same code and give the same bits. The tensors on the left become ordinary
variables of the enclosing block. Evaluation is forward chaining: the equations are grouped by their left-hand
tensor, the groups ordered by their dependencies (strongly connected components, dependencies first), and a
recursive group (a cycle) is iterated to a fixpoint: a first round in which a tensor of the cycle that has no
value yet reads as empty (the terms that use it contribute nothing), then rounds until no tensor of the cycle
changes (`==`).

Lowering. Every intermediate value is a tensor whose axes are a known ordered list of index names (a value
with no indices is a [1]-shaped tensor, read out as a scalar at the end, or a plain tern scalar). Contractions
are batched matrix products: both operands are permuted to (batch, free, contracted) / (batch, contracted,
free), reshaped to rank 3 and multiplied with `@` (integer products are exact int64; floats keep their dtype).
Sums broadcast both sides to the union of their indices. Integer operands of sums, divisions and max / min
products are first widened to int64 (`widen`), so mixed narrow dtypes combine exactly.
"""

from dataclasses import dataclass, field

from . import parser as P
from .runtime import TernError

AGGS = {"=": "sum", "+=": "sum", "max=": "max", "min=": "min", "avg=": "avg"}
REDUCE = {"sum": "tsum", "max": "tmax", "min": "tmin", "avg": "tmean"}
FNS = {"exp": "texp", "log": "tlog", "sqrt": "tsqrt", "tanh": "ttanh", "sig": "sigmoid", "sigmoid": "sigmoid",
       "step": "step", "relu": "relu"}  # equation function names -> the tensor builtins they apply
NORM_EPS = 0.00001


# ------------------------------------------------------------------ the right-hand side


@dataclass
class Ref:
    """A tensor reference T[i, ...]: idx items ("var", v) | ("add", v, sign, other) | ("const", ast); `other` is
    ("name", n) (an index or a tern variable, resolved later) or ("expr", ast). After resolve: ("var", v),
    ("shift", v, ast) (T[v + c]), ("pair", v, w) (T[v + w]) or ("const", ast)."""
    pos: tuple
    name: str
    idx: list


@dataclass
class Scalar:
    """A tern expression with no indices (a literal, a variable, a call)."""
    pos: tuple
    ast: object


@dataclass
class Sum:
    pos: tuple
    terms: list  # [(sign, node)]


@dataclass
class Prod:
    pos: tuple
    factors: list


@dataclass
class Div:
    pos: tuple
    num: object
    den: object


@dataclass
class Neg:
    pos: tuple
    arg: object


@dataclass
class Fn:
    pos: tuple
    name: str
    args: list


@dataclass
class Equation:
    pos: tuple
    name: str
    lhs: list  # [(var, kind, extra)]: kind "plain" | "dot" | "pool" (extra: the divisor ast) | "shift" (extra: ast)
    agg: str
    rhs: object
    vars: set = field(default_factory=set)


def indices(n):
    """The index names a right-hand node uses."""
    if isinstance(n, Ref):
        out = set()
        for it in n.idx:
            if it[0] in ("var", "shift"):
                out.add(it[1])
            elif it[0] == "pair":
                out |= {it[1], it[2]}
        return out
    if isinstance(n, Scalar):
        return set()
    return set().union(*(indices(c) for c in children(n))) if children(n) else set()


def children(n):
    if isinstance(n, Sum):
        return [t for _, t in n.terms]
    if isinstance(n, Prod):
        return list(n.factors)
    if isinstance(n, Div):
        return [n.num, n.den]
    if isinstance(n, Neg):
        return [n.arg]
    if isinstance(n, Fn):
        return list(n.args)
    return []


def names_read(n):
    """The tensor / variable names a right-hand node reads (for dependencies)."""
    if isinstance(n, Ref):
        return {n.name}
    if isinstance(n, Scalar):
        return {x.name for x in walk_ast(n.ast) if isinstance(x, P.Name)}
    return set().union(*(names_read(c) for c in children(n))) if children(n) else set()


def walk_ast(x):
    if isinstance(x, P.Node):
        yield x
        for v in vars(x).values():
            yield from walk_ast(v)
    elif isinstance(x, list):
        for v in x:
            yield from walk_ast(v)


def to_tern(n):
    """An index-free right-hand node as a plain tern expression (a Fn keeps its own name: a tern call)."""
    if isinstance(n, Scalar):
        return n.ast
    if isinstance(n, Neg):
        return P.Unary(n.pos, "-", to_tern(n.arg))
    if isinstance(n, Div):
        return P.Binary(n.pos, "/", to_tern(n.num), to_tern(n.den))
    if isinstance(n, Prod):
        e = to_tern(n.factors[0])
        for f in n.factors[1:]:
            e = P.Binary(n.pos, "*", e, to_tern(f))
        return e
    if isinstance(n, Sum):
        sign, t = n.terms[0]
        e = to_tern(t) if sign > 0 else P.Unary(n.pos, "-", to_tern(t))
        for sign, t in n.terms[1:]:
            e = P.Binary(n.pos, "+" if sign > 0 else "-", e, to_tern(t))
        return e
    if isinstance(n, Fn):
        return P.Call(n.pos, P.Name(n.pos, n.name), [to_tern(a) for a in n.args])
    raise TernError("internal: tensor reference in a scalar expression", n.pos)


# ------------------------------------------------------------------ parsing (methods of tern.parser.Parser)


def parse_block(p):
    """`equations { equation* }` -> the statements it lowers to."""
    pos = p.advance().pos  # equations
    p.expect("op", "{")
    p.skip_newlines()
    eqs = []
    while not p.at_op("}"):
        if p.at("eof"):
            raise TernError("unclosed '{' of equations", pos)
        eqs.append(parse_equation(p))
        p.end_statement()
    p.advance()
    if not eqs:
        raise TernError("an equations block holds at least one equation", pos)
    p.eq_count = getattr(p, "eq_count", 0) + 1
    return Lowering(eqs, f"_tl{p.eq_count}").program(pos)


def _index_name(p):
    if p.tok.kind in ("name", "iname"):
        return p.advance().value
    raise TernError(f"expected an index name, got {p.tok.value!r}", p.tok.pos)


def _const(p):
    """An index constant: an int literal or a parenthesized tern expression."""
    t = p.tok
    if t.kind == "int":
        p.advance()
        return P.Literal(t.pos, t.value)
    if p.at_op("("):
        p.advance()
        e = p.expression()
        p.expect("op", ")")
        return e
    if t.kind == "name":  # a tern variable as a divisor / offset (an index name is resolved later)
        p.advance()
        return P.Name(t.pos, t.value)
    raise TernError(f"expected an index, an int or (expression), got {t.value!r}", t.pos)


def parse_equation(p):
    t = p.tok
    if t.kind != "name":
        raise TernError(f"expected a tensor equation (Name[i, ...] = ...), got {t.value!r}", t.pos)
    name = p.advance().value
    lhs = []
    if p.at_op("["):
        p.advance()
        while True:
            v = _index_name(p)
            if p.at_op("."):
                p.advance()
                lhs.append((v, "dot", None))
            elif p.at_op("/"):
                p.advance()
                lhs.append((v, "pool", _const(p)))
            elif p.at_op("+", "-"):
                sign = 1 if p.advance().value == "+" else -1
                c = _const(p)
                lhs.append((v, "shift", c if sign > 0 else P.Unary(c.pos, "-", c)))
            else:
                lhs.append((v, "plain", None))
            if p.at_op("]"):
                p.advance()
                break
            p.expect("op", ",")
    if p.at_op("="):
        p.advance()
        agg = "="
    elif p.at_op("+") and p.peek_op(1, "="):
        p.i += 2
        agg = "+="
    elif p.tok.kind == "name" and p.tok.value in ("max", "min", "avg") and p.peek_op(1, "="):
        agg = p.advance().value + "="
        p.advance()
    else:
        raise TernError(f"expected '=', '+=', 'max=', 'min=' or 'avg=' in a tensor equation, got {p.tok.value!r}",
                        p.tok.pos)
    p.skip_inline_newlines()
    rhs = _sum(p)
    eq = Equation(t.pos, name, lhs, AGGS[agg], rhs)
    resolve(eq)
    return eq


def _sum(p):
    pos = p.tok.pos
    terms = []
    sign = 1
    if p.at_op("-"):
        p.advance()
        sign = -1
    terms.append((sign, _product(p)))
    while p.at_op("+", "-") and not p.peek_op(1, "="):
        sign = 1 if p.advance().value == "+" else -1
        terms.append((sign, _product(p)))
    if len(terms) == 1 and terms[0][0] > 0:
        return terms[0][1]
    return Sum(pos, terms)


def _starts_factor(p):
    t = p.tok
    return t.kind in ("name", "int", "float", "str", "trit") or (t.kind == "op" and t.value == "(")


def _product(p):
    pos = p.tok.pos
    node = _factor(p)
    factors = [node]
    while True:
        if p.at_op("*"):
            p.advance()
            factors.append(_factor(p))
        elif p.at_op("/"):
            p.advance()
            den = _factor(p)
            num = factors[0] if len(factors) == 1 else Prod(pos, factors)
            factors = [Div(pos, num, den)]
        elif _starts_factor(p) and not (p.tok.kind == "name" and p.tok.value in ("max", "min", "avg")
                                        and p.peek_op(1, "=")):
            factors.append(_factor(p))  # juxtaposition: a product
        else:
            break
    return factors[0] if len(factors) == 1 else Prod(pos, factors)


def _factor(p):
    t = p.tok
    if p.at_op("-"):
        p.advance()
        return Neg(t.pos, _factor(p))
    if t.kind in ("int", "float", "str"):
        p.advance()
        return Scalar(t.pos, P.Literal(t.pos, t.value))
    if t.kind == "trit":
        p.advance()
        return Scalar(t.pos, P.TritLit(t.pos, t.value))
    if p.at_op("("):
        p.advance()
        e = _sum(p)
        p.expect("op", ")")
        return e
    if t.kind == "iname":
        raise TernError(f"index name {t.value!r} outside the brackets of a tensor", t.pos)
    if t.kind != "name":
        raise TernError(f"unexpected {t.value if t.value is not None else t.kind!r} in a tensor equation", t.pos)
    name = p.advance().value
    if p.at_op("["):
        p.advance()
        idx = []
        while True:
            idx.append(_ref_index(p))
            if p.at_op("]"):
                p.advance()
                break
            p.expect("op", ",")
        return Ref(t.pos, name, idx)
    if p.at_op("("):
        p.advance()
        args = []
        while not p.at_op(")"):
            args.append(_sum(p))
            if not p.at_op(")"):
                p.expect("op", ",")
        p.advance()
        fn = Fn(t.pos, name, args)
        return Scalar(t.pos, to_tern(fn)) if not indices_or_refs(fn) else fn
    return Scalar(t.pos, P.Name(t.pos, name))


def indices_or_refs(n):
    if isinstance(n, Ref):
        return True
    return any(indices_or_refs(c) for c in children(n))


def _ref_index(p):
    t = p.tok
    if t.kind in ("name", "iname"):
        v = p.advance().value
        if p.at_op("+", "-"):
            sign = 1 if p.advance().value == "+" else -1
            o = p.tok
            if o.kind in ("name", "iname"):
                p.advance()
                return ("add", v, sign, ("name", o.value, o.pos))
            return ("add", v, sign, ("expr", _const(p)))
        return ("var", v)
    return ("const", _const(p))


def _walk(n, f):
    f(n)
    for c in children(n):
        _walk(c, f)


def resolve(eq):
    """Index names vs tern variables in T[v + w]; checks of the equation's indices."""
    lvars = [v for v, _, _ in eq.lhs]
    if len(set(lvars)) != len(lvars):
        raise TernError(f"index repeated on the left of the equation for {eq.name}", eq.pos)
    plain = set(lvars)

    def collect(n):
        if isinstance(n, Ref):
            for it in n.idx:
                if it[0] in ("var", "add"):
                    plain.add(it[1])
    _walk(eq.rhs, collect)

    def fix(n):
        if not isinstance(n, Ref):
            return
        new = []
        for it in n.idx:
            if it[0] == "add":
                _, v, sign, other = it
                if other[0] == "name" and other[1] in plain:
                    if sign < 0:
                        raise TernError(f"{v} - {other[1]}: an index may be offset by another index only as "
                                        f"{v} + {other[1]}", n.pos)
                    new.append(("pair", v, other[1]))
                    continue
                c = P.Name(other[2], other[1]) if other[0] == "name" else other[1]
                if other[0] == "name" and "'" in other[1]:
                    raise TernError(f"index {other[1]} is not used anywhere else", n.pos)
                new.append(("shift", v, c if sign > 0 else P.Unary(c.pos, "-", c)))
            else:
                new.append(it)
        n.idx = new
        used = [it[1] for it in new if it[0] in ("var", "shift")] + [x for it in new if it[0] == "pair"
                                                                    for x in it[1:]]
        if len(set(used)) != len(used):
            raise TernError(f"{n.name}: an index appears twice in one tensor reference (diagonals are not "
                            f"supported)", n.pos)
    _walk(eq.rhs, fix)
    # an index offset on the left (X[i, t + 1] = ... X[j, t]) is the same index offset the other way on the right
    for v, kind, extra in eq.lhs:
        if kind != "shift":
            continue

        def move(n, v=v, c=extra):
            if not isinstance(n, Ref):
                return
            out = []
            for it in n.idx:
                if it[0] == "var" and it[1] == v:
                    out.append(("shift", v, P.Unary(c.pos, "-", c)))
                elif it[0] == "shift" and it[1] == v:
                    out.append(("shift", v, P.Binary(c.pos, "-", it[2], c)))
                elif it[0] == "pair" and v in it[1:]:
                    raise TernError(f"{v} is offset on the left and paired with another index on the right", n.pos)
                else:
                    out.append(it)
            n.idx = out
        _walk(eq.rhs, move)
    eq.lhs = [(v, "plain" if kind == "shift" else kind, None if kind == "shift" else extra)
              for v, kind, extra in eq.lhs]
    eq.vars = indices(eq.rhs)
    for v in lvars:
        if v not in eq.vars and not _has_concat(eq.rhs):
            raise TernError(f"index {v} on the left of the equation for {eq.name} does not appear on the right", eq.pos)
    if sum(1 for _, k, _ in eq.lhs if k == "dot") > 1:
        raise TernError("at most one index on the left may be marked with '.' (the normalized index)", eq.pos)


def _has_concat(n):
    return (isinstance(n, Fn) and n.name == "concat") or any(_has_concat(c) for c in children(n))


# ------------------------------------------------------------------ lowering to statements


@dataclass
class Val:
    """A lowered value: a tern expression (`ast`, usually a temporary's Name) and the index names of its axes
    (order); order == [] with scalar=False is a [1]-shaped tensor."""
    ast: object
    order: list
    scalar: bool = False


def lit(pos, v):
    return P.Literal(pos, v)


def call(pos, f, *args):
    return P.Call(pos, P.Name(pos, f), list(args))


def mul_all(pos, items):
    if not items:
        return lit(pos, 1)
    e = items[0]
    for x in items[1:]:
        e = P.Binary(pos, "*", e, x)
    return e


class Lowering:
    def __init__(self, eqs, prefix):
        self.eqs = eqs
        self.prefix = prefix
        self.k = 0
        self.out = None  # the statement list being written

    # -- small builders
    def tmp(self, pos, value):
        self.k += 1
        name = f"{self.prefix}_{self.k}"
        self.out.append(P.Let(pos, name, value))
        return P.Name(pos, name)

    def size(self, pos, v, i):
        """The length of axis i of value v."""
        return P.Index(pos, call(pos, "shape", v.ast), lit(pos, i))

    def rank(self, v):
        return max(1, len(v.order))

    def permute(self, pos, v, order):
        """v with its axes in `order` (a permutation of v.order)."""
        if order == v.order or len(order) <= 1:
            return Val(v.ast, list(order))
        perm = [v.order.index(x) for x in order]
        return Val(self.tmp(pos, call(pos, "transpose", v.ast, P.ListLit(pos, [lit(pos, i) for i in perm]))),
                   list(order))

    def reshape(self, pos, v, dims):
        return self.tmp(pos, call(pos, "reshape", v.ast, P.ListLit(pos, dims)))

    def widen(self, pos, v):
        if v.scalar:
            return v
        return Val(self.tmp(pos, call(pos, "widen", v.ast)), v.order)

    def reduce(self, pos, v, drop, agg):
        """v aggregated over the axes `drop` (agg: sum / max / min / avg)."""
        drop = [x for x in v.order if x in drop]
        if not drop:
            return v
        keep = [x for x in v.order if x not in drop]
        w = self.permute(pos, v, keep + drop)
        dims = [self.size(pos, w, i) for i in range(len(keep))] or [lit(pos, 1)]
        dims.append(mul_all(pos, [self.size(pos, w, len(keep) + i) for i in range(len(drop))]))
        flat = Val(self.reshape(pos, w, dims), keep)
        return Val(self.tmp(pos, call(pos, REDUCE[agg], flat.ast)), keep)

    def align(self, pos, v, union):
        """v broadcastable against the union of indices: axes in union order, size 1 where v lacks one."""
        if v.scalar:
            return v
        if not union:
            return v
        mine = [x for x in union if x in v.order]
        w = self.permute(pos, v, mine)
        if len(mine) == len(union):
            return Val(w.ast, list(union))
        dims = [self.size(pos, w, mine.index(x)) if x in mine else lit(pos, 1) for x in union]
        return Val(self.reshape(pos, w, dims), list(union))

    # -- nodes
    def lower(self, n, keep, avail, eq):
        """Lower node n keeping the indices `keep` (the rest of its own are aggregated within it); None if it
        reads a tensor without a value yet (avail: the block's tensors that have one)."""
        pos = n.pos
        if isinstance(n, Scalar):
            if names_read(n) & self.block_names - avail:
                return None
            return Val(n.ast, [], True)
        if isinstance(n, Ref):
            return self.ref(n, keep, avail, eq)
        kids = children(n)
        own = [indices(c) for c in kids]

        def kid_keep(i):
            others = set().union(*(own[j] for j in range(len(kids)) if j != i)) if len(kids) > 1 else set()
            return keep | (own[i] & others)
        if isinstance(n, Neg):
            v = self.lower(n.arg, keep, avail, eq)
            if v is None:
                return None
            return Val(self.tmp(pos, P.Unary(pos, "-", v.ast)) if not v.scalar else P.Unary(pos, "-", v.ast),
                       v.order, v.scalar)
        if isinstance(n, Sum):
            vals = []
            for i, (sign, t) in enumerate(n.terms):
                v = self.lower(t, kid_keep(i), avail, eq)
                if v is not None:
                    vals.append((sign, self.widen(pos, v)))
            if not vals:
                return None
            union = self.union([v for _, v in vals])
            acc = None
            for sign, v in sorted(vals, key=lambda sv: sv[1].scalar):  # tensors first: a scalar joins a tensor
                a = self.align(pos, v, union)
                if acc is None:
                    acc = a.ast if sign > 0 else P.Unary(pos, "-", a.ast)
                else:
                    acc = P.Binary(pos, "+" if sign > 0 else "-", acc, a.ast)
            scalar = all(v.scalar for _, v in vals)
            res = Val(self.tmp(pos, acc), union, scalar)
            return self.reduce(pos, res, set(union) - keep, eq.agg) if not scalar else res
        if isinstance(n, Div):
            a = self.lower(n.num, kid_keep(0), avail, eq)
            b = self.lower(n.den, kid_keep(1), avail, eq)
            if a is None or b is None:
                return None
            a, b = self.widen(pos, a), self.widen(pos, b)
            union = self.union([a, b])
            res = Val(self.tmp(pos, P.Binary(pos, "/", self.align(pos, a, union).ast, self.align(pos, b, union).ast)),
                      union, a.scalar and b.scalar)
            return self.reduce(pos, res, set(union) - keep, eq.agg) if not res.scalar else res
        if isinstance(n, Prod):
            return self.product(n, keep, avail, eq, kid_keep)
        if isinstance(n, Fn):
            return self.function(n, keep, avail, eq, kid_keep)
        raise TernError("internal: unknown equation node", pos)

    def union(self, vals):
        out = []
        for v in vals:
            for x in v.order:
                if x not in out:
                    out.append(x)
        return out

    def ref(self, n, keep, avail, eq):
        pos = n.pos
        if n.name in self.block_names and n.name not in avail:
            return None
        v = Val(P.Name(pos, n.name), [])
        axes = []  # index name per remaining axis (None: a constant, selected below)
        for it in n.idx:
            axes.append(None if it[0] == "const" else it[1])
        # constants: select those axes (front to back, each moved to the front then indexed)
        consts = [(i, it[1]) for i, it in enumerate(n.idx) if it[0] == "const"]
        cur = list(range(len(n.idx)))  # original axis numbers still present, in order
        ast = v.ast
        for i, c in consts:
            r = len(cur)
            j = cur.index(i)
            perm = [j] + [k for k in range(r) if k != j]
            t = ast if j == 0 else self.tmp(pos, call(pos, "transpose", ast, P.ListLit(pos, [lit(pos, q) for q in perm])))
            ast = self.tmp(pos, P.Index(pos, t, c))
            cur = [cur[k] for k in perm][1:]
        if not cur:
            return Val(ast, [], True)  # every index a constant: an element
        order = [axes[i] for i in cur]
        items = [n.idx[i] for i in cur]
        # index functions: T[v + c] shifts, T[v + w] unfolds (w a new axis after v's)
        for k, it in enumerate(items):
            if it[0] == "shift":
                ast = self.tmp(pos, call(pos, "shift", ast, lit(pos, order.index(it[1])), it[2]))
        pairs = [it for it in items if it[0] == "pair"]
        for it in pairs:
            _, a, b = it
            ax = order.index(a)
            ast = self.tmp(pos, call(pos, "unfold", ast, lit(pos, ax), self.domain(eq, b, pos, avail)))
            order = order[:ax + 1] + [b] + order[ax + 1:]
        val = Val(ast, order)
        drop = set(order) - keep
        return self.reduce(pos, val, drop, eq.agg)

    def domain(self, eq, v, pos, avail):
        """The length of index v: from a plain occurrence of v in a tensor reference of the equation."""
        found = []

        def look(n):
            if isinstance(n, Ref) and not (n.name in self.block_names and n.name not in avail):
                for i, it in enumerate(n.idx):
                    if it[0] == "var" and it[1] == v and not found:
                        found.append((n.name, i))
        _walk(eq.rhs, look)
        if not found:
            raise TernError(f"index {v} has no length: use it alone (T[..., {v}, ...]) in some tensor of the "
                            f"equation", pos)
        name, i = found[0]
        # the axis number after the constant axes before it are selected away is not needed: shape of the tensor
        return P.Index(pos, call(pos, "shape", P.Name(pos, name)), lit(pos, i))

    def product(self, n, keep, avail, eq, kid_keep):
        pos = n.pos
        tens, scal = [], []
        for i, f in enumerate(n.factors):
            # max / min / avg: the join first, then one projection (they do not distribute over products as sums
            # do: max_k (A[j] B[k]) is not A[j] max_k B[k] for negative A[j])
            v = self.lower(f, kid_keep(i) if eq.agg == "sum" else keep | indices(f), avail, eq)
            if v is None:
                return None
            (scal if v.scalar else tens).append(v)
        if not tens:
            return Val(self.tmp(pos, mul_all(pos, [v.ast for v in scal])), [], True)
        own_rest = [set(v.order) for v in tens]
        acc = tens[0]
        for j in range(1, len(tens)):
            later = set().union(*own_rest[j + 1:]) if j + 1 < len(tens) else set()
            need = keep | later if eq.agg == "sum" else set().union(*own_rest)
            acc = self.combine(pos, acc, tens[j], need, eq.agg)
        if scal:
            acc = self.widen(pos, acc)
            acc = Val(self.tmp(pos, P.Binary(pos, "*", acc.ast, mul_all(pos, [v.ast for v in scal]))), acc.order)
        return self.reduce(pos, acc, set(acc.order) - keep, eq.agg)

    def combine(self, pos, L, R, need, agg):
        """The product of L and R over their shared indices, aggregating the shared ones not in need."""
        shared = [x for x in L.order if x in R.order]
        batch = [x for x in shared if x in need]
        contr = [x for x in shared if x not in need]
        if agg in ("max", "min", "avg"):  # an elementwise product over the union, then the max / min / mean
            union = self.union([L, R])
            a = self.align(pos, self.widen(pos, L), union)
            b = self.align(pos, self.widen(pos, R), union)
            res = Val(self.tmp(pos, P.Binary(pos, "*", a.ast, b.ast)), union)
            return self.reduce(pos, res, set(contr), agg)
        fl = [x for x in L.order if x not in shared]
        fr = [x for x in R.order if x not in shared]
        a = self.permute(pos, L, batch + fl + contr)
        b = self.permute(pos, R, batch + contr + fr)

        def prod_size(v, names):
            return mul_all(pos, [self.size(pos, v, v.order.index(x)) for x in names])
        a3 = self.reshape(pos, a, [prod_size(a, batch), prod_size(a, fl), prod_size(a, contr)])
        b3 = self.reshape(pos, b, [prod_size(b, batch), prod_size(b, contr), prod_size(b, fr)])
        m = self.tmp(pos, P.Binary(pos, "@", a3, b3))
        order = batch + fl + fr
        dims = ([self.size(pos, a, a.order.index(x)) for x in batch + fl] +
                [self.size(pos, b, b.order.index(x)) for x in fr]) or [lit(pos, 1)]
        return Val(self.reshape(pos, Val(m, []), dims), order)

    def norm_index(self, eq, v, pos):
        dots = [x for x, k, _ in eq.lhs if k == "dot"]
        ix = dots[0] if dots else (eq.lhs[-1][0] if eq.lhs else None)
        if ix is None or ix not in v.order:
            raise TernError("softmax / norm normalize over the index marked with '.' on the left (else the last "
                            "index on the left), which must be an index of their argument", pos)
        return ix

    def last_axis_stat(self, pos, v, f):
        """f (tmax / tsum / tmean) over v's last axis, shaped to broadcast back against v."""
        r = self.tmp(pos, call(pos, f, v.ast))
        if len(v.order) <= 1:
            return r  # rank 1: a scalar
        dims = [self.size(pos, v, i) for i in range(len(v.order) - 1)] + [lit(pos, 1)]
        return self.tmp(pos, call(pos, "reshape", r, P.ListLit(pos, dims)))

    def function(self, n, keep, avail, eq, kid_keep):
        pos = n.pos
        if any(indices_or_refs(a) for a in n.args[1:]):
            raise TernError(f"{n.name}(): only the first argument may hold tensor references", pos)
        extra = [to_tern(a) for a in n.args[1:]]
        if n.name == "concat":
            return self.concat(n, keep, avail, eq)
        v = self.lower(n.args[0], kid_keep(0), avail, eq)
        if v is None:
            return None
        if v.scalar:
            return Val(self.tmp(pos, call(pos, n.name, v.ast, *extra)), [], True)
        if n.name in ("softmax", "norm"):
            ix = self.norm_index(eq, v, pos)
            order = v.order
            w = self.permute(pos, v, [x for x in order if x != ix] + [ix])
            if n.name == "softmax":
                d = Val(self.tmp(pos, P.Binary(pos, "-", w.ast, self.last_axis_stat(pos, w, "tmax"))), w.order)
                e = Val(self.tmp(pos, call(pos, "texp", d.ast)), w.order)
                out = Val(self.tmp(pos, P.Binary(pos, "/", e.ast, self.last_axis_stat(pos, e, "tsum"))), w.order)
            else:
                d = Val(self.tmp(pos, P.Binary(pos, "-", w.ast, self.last_axis_stat(pos, w, "tmean"))), w.order)
                sq = Val(self.tmp(pos, P.Binary(pos, "*", d.ast, d.ast)), w.order)
                var = self.last_axis_stat(pos, sq, "tmean")
                root = "sqrt" if len(w.order) <= 1 else "tsqrt"  # rank 1: var is a scalar
                den = self.tmp(pos, call(pos, root, P.Binary(pos, "+", var, lit(pos, NORM_EPS))))
                out = Val(self.tmp(pos, P.Binary(pos, "/", d.ast, den)), w.order)
            return self.permute(pos, out, order)
        f = FNS.get(n.name, n.name)
        return Val(self.tmp(pos, call(pos, f, v.ast, *extra)), v.order)

    def concat(self, n, keep, avail, eq):
        """concat(e): the indices of e that the left side does not have are flattened (in order of appearance)
        into the one index of the left side that the right side does not use."""
        pos = n.pos
        if len(n.args) != 1:
            raise TernError("concat() takes one argument in a tensor equation", pos)
        arg = n.args[0]
        mine = indices(arg)
        new = [x for x, _, _ in eq.lhs if x not in eq.vars]
        if len(new) != 1:
            raise TernError("concat(e) flattens the indices of e that are not on the left into the one index on the "
                            "left that the right side does not use", pos)
        merged = [x for x in self.first_order(arg) if x in mine and x not in keep]
        v = self.lower(arg, keep | set(merged), avail, eq)
        if v is None:
            return None
        rest = [x for x in v.order if x not in merged]
        w = self.permute(pos, v, rest + merged)
        dims = [self.size(pos, w, i) for i in range(len(rest))]
        dims.append(mul_all(pos, [self.size(pos, w, len(rest) + i) for i in range(len(merged))]))
        return Val(self.reshape(pos, w, dims), rest + new)

    def first_order(self, n):
        out = []

        def f(x):
            if isinstance(x, Ref):
                for it in x.idx:
                    for name in ([it[1]] if it[0] in ("var", "shift") else list(it[1:]) if it[0] == "pair" else []):
                        if name not in out:
                            out.append(name)
        _walk(n, f)
        return out

    # -- equations, groups, the program
    def equation(self, eq, avail):
        """Statements computing eq into self.out; its value (in left-hand order), or None if absent."""
        pos = eq.pos
        lvars = [v for v, _, _ in eq.lhs]
        if self.has_value(eq.rhs, avail):
            self.length_checks(eq, avail)
        v = self.lower(eq.rhs, set(lvars), avail, eq)
        if v is None:
            return None
        if v.scalar:
            if lvars:
                raise TernError(f"the right side of the equation for {eq.name} has no indices", pos)
            return v
        missing = [x for x in lvars if x not in v.order]
        if missing:
            raise TernError(f"index {missing[0]} on the left of the equation for {eq.name} does not appear on the "
                            f"right", pos)
        v = self.permute(pos, v, lvars)
        tags = set()
        for x, kind, c in eq.lhs:  # pooling: X[x / S] aggregates S consecutive elements
            if kind != "pool":
                continue
            i = v.order.index(x)
            n_ = self.size(pos, v, i)
            self.out.append(P.If(pos, P.Binary(pos, "!=", P.Binary(pos, "%", n_, c), lit(pos, 0)), P.Block(pos, [
                call(pos, "panic", P.Binary(pos, "+", lit(pos, f"tensor equation for {eq.name}: the length of {x} "
                                                               f"is not a multiple of the pooling size "),
                                             call(pos, "str", c)))]), None))
            dims = [self.size(pos, v, k) for k in range(i)] + [P.Binary(pos, "/", n_, c), c] + \
                   [self.size(pos, v, k) for k in range(i + 1, len(v.order))]
            tag = f"{x}'pool"
            tags.add(tag)
            v = Val(self.reshape(pos, v, dims), v.order[:i + 1] + [tag] + v.order[i + 1:])
        return self.reduce(pos, v, tags, eq.agg)  # all pooled axes at once (avg= rounds once)

    def has_value(self, n, avail):
        """Whether n's tensors all have values (else the equation contributes nothing this round)."""
        return self.lower_probe(n, avail)

    def lower_probe(self, n, avail):
        if isinstance(n, Ref):
            return not (n.name in self.block_names and n.name not in avail)
        if isinstance(n, Scalar):
            return not (names_read(n) & (self.block_names - avail))
        ks = children(n)
        if isinstance(n, Sum):
            return any(self.lower_probe(k, avail) for k in ks)
        return all(self.lower_probe(k, avail) for k in ks)

    def length_checks(self, eq, avail):
        """Every index has one length: a run-time check of each pair of tensor axes it names."""
        pos = eq.pos
        seen = {}

        def look(n):
            if not isinstance(n, Ref) or (n.name in self.block_names and n.name not in avail):
                return
            for i, it in enumerate(n.idx):
                if it[0] in ("var", "shift", "pair"):
                    seen.setdefault(it[1], []).append((n.name, i))
        _walk(eq.rhs, look)
        for x, srcs in seen.items():
            (n0, a0) = srcs[0]
            for n1, a1 in srcs[1:]:
                if (n1, a1) == (n0, a0):
                    continue
                l0 = P.Index(pos, call(pos, "shape", P.Name(pos, n0)), lit(pos, a0))
                l1 = P.Index(pos, call(pos, "shape", P.Name(pos, n1)), lit(pos, a1))
                msg = P.Binary(pos, "+", P.Binary(pos, "+", P.Binary(pos, "+", P.Binary(
                    pos, "+", lit(pos, f"tensor equation for {eq.name}: index {x} has length "), call(pos, "str", l0)),
                    lit(pos, f" in {n0} (axis {a0}) and ")), call(pos, "str", l1)), lit(pos, f" in {n1} (axis {a1})"))
                self.out.append(P.If(pos, P.Binary(pos, "!=", l0, l1), P.Block(pos, [call(pos, "panic", msg)]), None))

    def group_value(self, name, eqs, avail):
        vals = []
        for eq in eqs:
            v = self.equation(eq, avail)
            if v is not None:
                vals.append(v)
        if not vals:
            return None
        pos = eqs[0].pos
        agg = eqs[0].agg
        if len(eqs) > 1:
            if agg == "avg":
                raise TernError(f"avg= takes one equation per tensor ({name} has {len(eqs)})", eqs[1].pos)
            vals = [self.widen(pos, v) for v in vals]
            acc = vals[0].ast
            for v in vals[1:]:
                acc = P.Binary(pos, "+", acc, v.ast) if agg == "sum" else call(pos, agg, acc, v.ast)
            res = Val(self.tmp(pos, acc), vals[0].order, vals[0].scalar)
        else:
            res = vals[0]
        if not res.scalar and not res.order:
            return P.Index(pos, res.ast, lit(pos, 0))  # no indices: the element
        return res.ast

    def program(self, pos):
        groups, order = {}, []
        for eq in self.eqs:
            if eq.name not in groups:
                groups[eq.name] = []
                order.append(eq.name)
            elif groups[eq.name][0].agg != eq.agg:
                raise TernError(f"the equations for {eq.name} use different aggregations", eq.pos)
            groups[eq.name].append(eq)
        self.block_names = set(order)
        deps = {g: {x for eq in groups[g] for x in names_read(eq.rhs)} & self.block_names for g in order}
        stmts = []
        avail = set()
        for comp in sccs(order, deps):
            cyclic = len(comp) > 1 or comp[0] in deps[comp[0]]
            if not cyclic:
                g = comp[0]
                self.out = stmts
                value = self.group_value(g, groups[g], avail)
                if value is None:
                    raise TernError(f"internal: {g} has no value", groups[g][0].pos)
                stmts.append(P.Let(groups[g][0].pos, g, value))
                avail.add(g)
                continue
            # a cycle: first rounds in which tensors without a value read as empty, then rounds to the fixpoint
            todo = list(comp)
            while todo:
                progress = False
                for g in list(todo):
                    self.out = stmts
                    value = self.group_value(g, groups[g], avail)
                    if value is not None:
                        stmts.append(P.Let(groups[g][0].pos, g, value))
                        avail.add(g)
                        todo.remove(g)
                        progress = True
                if not progress:
                    g = todo[0]
                    raise TernError(f"{g} has no starting value: every equation for it reads a tensor of its cycle "
                                    f"({', '.join(sorted(comp))}) that has none (give it a base case, e.g. "
                                    f"{g}[...] = <tensors computed before>)", groups[g][0].pos)
            body = []
            olds = []
            for g in comp:
                self.k += 1
                old = f"{self.prefix}_old{self.k}"
                body.append(P.Let(pos, old, P.Name(pos, g)))
                olds.append((g, old))
            for g in comp:
                self.out = body
                value = self.group_value(g, groups[g], avail)
                body.append(P.Assign(groups[g][0].pos, g, value))
            cond = None
            for g, old in olds:
                c = P.Binary(pos, "==", P.Name(pos, g), P.Name(pos, old))
                cond = c if cond is None else P.Binary(pos, "&", cond, c)
            body.append(P.If(pos, cond, P.Block(pos, [P.Break(pos)]), None))
            stmts.append(P.While(pos, P.LogicLit(pos, 1), P.Block(pos, body)))
        return stmts


def sccs(order, deps):
    """Strongly connected components of the dependency graph (Tarjan), dependencies first."""
    index, low, on, stack, out = {}, {}, set(), [], []
    counter = [0]

    def visit(v):
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on.add(v)
        for w in [x for x in order if x in deps[v]]:
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = []
            while True:
                w = stack.pop()
                on.discard(w)
                comp.append(w)
                if w == v:
                    break
            out.append(sorted(comp, key=order.index))
    for v in order:
        if v not in index:
            visit(v)
    return out
