"""Tensor logic: `equations { ... }` (Domingos, "Tensor Logic: The Language of AI"; docs/LANGUAGE.md §33).

A block is a tensor logic program: tensor equations, Datalog / Prolog-style facts and rules over objects, queries,
sparse relations and gradients.

    equations {
        Parent(Alice, Bob)                                # a fact (objects are Capitalized names)
        Anc(x, y) :- Parent(x, y)                          # rules (a rule is an einsum + step)
        Anc(x, z) :- Anc(x, y), Parent(y, z)
        Aunt[x, z] = step(Sister[x, y] Parent[y, z])       # a tensor equation
        Anc(Alice, x)?                                     # a query: prints {Bob, ...}
        grad Loss wrt W                                    # dW: the gradient of Loss
    }

**Projection** (Einstein summation). An index that is not on the left is aggregated (`=`: summed, `max=` / `min=`
/ `avg=`: max / min / mean) at the innermost product that contains all of its occurrences (a join and a
projection: a contraction); else at the innermost function application that contains them (before the function
is applied: `exp(-(X[i, j] - X[i', j])^2)` sums j after squaring); else over the whole right side.
Elementwise nodes (`+ - / ^`, unary minus) never aggregate. Equations with the same left-hand tensor are combined
by the same aggregation.

**Lowering.** The block is rewritten here, at parse time, into ordinary statements over the tensor builtins, so
the interpreter and the compiler run the same operations and give the same bits. Each intermediate value is a
tensor whose axes are a known ordered list of index names (no indices: a [1]-shaped tensor, read out as a scalar
at the end, or a plain tern scalar). Contractions are batched `@` products (operands permuted to (batch, free,
contracted) and reshaped to rank 3). Integer operands of elementwise arithmetic are widened to int64 first.
Every emitted operation is also recorded on a tape (kind, output, inputs), from which `grad` writes the
reverse-mode derivative as more statements (backpropagation through the program's structure).

**Evaluation.** Forward chaining: the equations are grouped by left-hand tensor, the groups ordered by
dependency (strongly connected components, dependencies first), and a cyclic group is iterated to its fixpoint
(a first round in which a tensor of the cycle without a value reads as empty, then rounds until nothing changes).
`equations backward { ... }` is backward chaining: only what the queries and gradients need is computed, and
constant arguments are pushed into the rules that define a relation (a query Anc(Alice, x)? computes the row of
Alice, by a fixpoint over vectors when the recursion keeps that argument in place).
"""

import copy
from dataclasses import dataclass, field, fields, is_dataclass

from . import parser as P
from .runtime import TernError

AGGS = {"=": "sum", "+=": "sum", "max=": "max", "min=": "min", "avg=": "avg"}
REDUCE = {"sum": "tsum", "max": "tmax", "min": "tmin", "avg": "tmean"}
FNS = {"exp": "texp", "log": "tlog", "sqrt": "tsqrt", "tanh": "ttanh", "sig": "sigmoid", "sigmoid": "sigmoid",
       "step": "step", "relu": "relu", "abs": "abs", "sin": "tsin", "cos": "tcos"}  # equation function names -> the tensor builtins they apply
NORM_EPS = 0.00001
ROOT = "root"  # the projection point of an index aggregated over the whole right side


# ------------------------------------------------------------------ the right-hand side


@dataclass(eq=False)
class Ref:
    """A tensor reference T[i, ...] or relation R(i, ...): idx items ("var", v) | ("add", v, sign, other) |
    ("const", ast) | ("sym", name, pos); after resolve: ("var", v), ("shift", v, ast) (T[v + c]), ("pair", v, w)
    (T[v + w]) or ("const", ast)."""
    pos: tuple
    name: str
    idx: list
    paren: bool = False


@dataclass(eq=False)
class Scalar:
    """A tern expression with no indices (a literal, a variable, a call)."""
    pos: tuple
    ast: object


@dataclass(eq=False)
class ScalarRef:
    """A tensor of the block with no indices, read by name (C after C = W[i] X[i]): its [1]-shaped tensor, so
    gradients flow through it."""
    pos: tuple
    name: str


@dataclass(eq=False)
class IndexVal:
    """An index used as a value: the int64 tensor 0, 1, .., n - 1 along it."""
    pos: tuple
    var: str


@dataclass(eq=False)
class Sum:
    pos: tuple
    terms: list  # [(sign, node)]


@dataclass(eq=False)
class Prod:
    pos: tuple
    factors: list


@dataclass(eq=False)
class Div:
    pos: tuple
    num: object
    den: object


@dataclass(eq=False)
class Neg:
    pos: tuple
    arg: object


@dataclass(eq=False)
class Pow:
    pos: tuple
    base: object
    k: int


@dataclass(eq=False)
class Fn:
    pos: tuple
    name: str
    args: list


@dataclass(eq=False)
class Equation:
    pos: tuple
    name: str
    lhs: list  # [(var, kind, extra)]: kind "plain" | "dot" | "pool" (extra: the divisor ast) | "shift" (extra: ast)
    agg: str
    rhs: object
    vars: set = field(default_factory=set)
    sizes: dict = field(default_factory=dict)  # declared index lengths (PE[p: Pn, d])
    consts: list = field(default_factory=list)  # constants on the left: [(position in the full left side, ast)]


# block statements besides equations
@dataclass
class Fact:
    pos: tuple
    name: str
    args: list  # index items: ("sym", ...) / ("const", ast)


@dataclass
class Rule:
    pos: tuple
    name: str
    args: list  # head index items
    body: list  # [(negated, Ref)]


@dataclass
class Query:
    pos: tuple
    ref: object  # a Ref (relation R(..)? or tensor T[..]?) or a name (T?)
    text: str


@dataclass
class Grad:
    pos: tuple
    loss: str
    wrt: list


@dataclass
class Sparse:
    pos: tuple
    name: str
    sizes: list  # tern expressions: the length of each argument's domain
    value: object = None  # the tuples, when given in the declaration
    weights: object = None  # one value per tuple (else each tuple weighs 1)


def children(n):
    if isinstance(n, Sum):
        return [t for _, t in n.terms]
    if isinstance(n, Prod):
        return list(n.factors)
    if isinstance(n, Div):
        return [n.num, n.den]
    if isinstance(n, (Neg,)):
        return [n.arg]
    if isinstance(n, Pow):
        return [n.base]
    if isinstance(n, Fn):
        return list(n.args)
    return []


def ref_vars(n):
    out = []
    for it in n.idx:
        for v in ([it[1]] if it[0] in ("var", "shift") else list(it[1:]) if it[0] == "pair" else []):
            out.append(v)
    return out


def indices(n):
    """The index names a right-hand node uses."""
    if isinstance(n, Ref):
        return set(ref_vars(n))
    if isinstance(n, IndexVal):
        return {n.var}
    if isinstance(n, Scalar):
        return set()
    return set().union(*(indices(c) for c in children(n))) if children(n) else set()


def names_read(n):
    """The tensor / variable names a right-hand node reads (for dependencies)."""
    if isinstance(n, ScalarRef):
        return {n.name}
    if isinstance(n, Ref):
        out = {n.name}
        for it in n.idx:
            if it[0] in ("const", "shift"):
                out |= {x.name for x in walk_ast(it[-1]) if isinstance(x, P.Name)}
        return out
    if isinstance(n, Scalar):
        return {x.name for x in walk_ast(n.ast) if isinstance(x, P.Name)}
    if isinstance(n, IndexVal):
        return set()
    return set().union(*(names_read(c) for c in children(n))) if children(n) else set()


def walk_ast(x):
    if isinstance(x, P.Node):
        yield x
        for v in vars(x).values():
            yield from walk_ast(v)
    elif isinstance(x, list):
        for v in x:
            yield from walk_ast(v)


def has_tensor(n, scalar_refs=True):
    """Whether a node reads a tensor or an index (else it is a plain tern expression); scalar_refs: whether a
    block tensor without indices counts."""
    if isinstance(n, (Ref, IndexVal)) or (scalar_refs and isinstance(n, ScalarRef)):
        return True
    return any(has_tensor(c, scalar_refs) for c in children(n))


def to_tern(n):
    """An index-free right-hand node as a plain tern expression (a Fn keeps its own name: a tern call)."""
    if isinstance(n, Scalar):
        return n.ast
    if isinstance(n, ScalarRef):
        return P.Name(n.pos, n.name)
    if isinstance(n, Neg):
        return P.Unary(n.pos, "-", to_tern(n.arg))
    if isinstance(n, Div):
        return P.Binary(n.pos, "/", to_tern(n.num), to_tern(n.den))
    if isinstance(n, Pow):
        e = b = to_tern(n.base)
        for _ in range(n.k - 1):
            e = P.Binary(n.pos, "*", e, b)
        return e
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


def _walk(n, f):
    f(n)
    for c in children(n):
        _walk(c, f)


def _map(n, f):
    """A copy of the tree with f applied bottom-up (f returns a replacement node)."""
    if isinstance(n, Sum):
        n = Sum(n.pos, [(s, _map(t, f)) for s, t in n.terms])
    elif isinstance(n, Prod):
        n = Prod(n.pos, [_map(x, f) for x in n.factors])
    elif isinstance(n, Div):
        n = Div(n.pos, _map(n.num, f), _map(n.den, f))
    elif isinstance(n, Neg):
        n = Neg(n.pos, _map(n.arg, f))
    elif isinstance(n, Pow):
        n = Pow(n.pos, _map(n.base, f), n.k)
    elif isinstance(n, Fn):
        n = Fn(n.pos, n.name, [_map(a, f) for a in n.args])
    elif isinstance(n, Ref):
        n = Ref(n.pos, n.name, list(n.idx), n.paren)
    return f(n)


def is_symbol(name):
    return name[:1].isupper()


# ------------------------------------------------------------------ parsing (on a tern.parser.Parser)


def parse_block(p):
    """`equations [backward] { statement* }` -> the statements it lowers to."""
    pos = p.advance().pos  # equations
    mode = "forward"
    if p.at_word("backward", 0):
        p.advance()
        mode = "backward"
    p.expect("op", "{")
    p.skip_newlines()
    items = []
    while not p.at_op("}"):
        if p.at("eof"):
            raise TernError("unclosed '{' of equations", pos)
        items.append(parse_statement(p))
        p.end_statement()
    p.advance()
    if not items:
        raise TernError("an equations block holds at least one equation", pos)
    p.eq_count = getattr(p, "eq_count", 0) + 1
    return [_unshare(s) for s in Program(items, f"_tl{p.eq_count}", mode, pos).lower()]


def _unshare(x):
    """A copy of a lowered statement in which no node appears twice: the lowering reuses nodes (a temporary's Name in
    each expression that reads it, the user's subtrees in several statements), and the module resolver renames in
    place (tern/modules.py), so a shared node of a module's top-level block would be renamed twice."""
    if is_dataclass(x) and not isinstance(x, type):  # (nodes, and match arms)
        y = copy.copy(x)
        for f in fields(x):
            setattr(y, f.name, _unshare(getattr(x, f.name)))
        return y
    if isinstance(x, list):
        return [_unshare(v) for v in x]
    if isinstance(x, tuple):
        return tuple(_unshare(v) for v in x)
    return x


def _index_name(p):
    if p.tok.kind in ("name", "iname"):
        return p.advance().value
    raise TernError(f"expected an index name, got {p.tok.value!r}", p.tok.pos)


def _const(p):
    """An index constant: an int literal, a parenthesized tern expression, or a tern variable (divisors and
    offsets)."""
    t = p.tok
    if t.kind == "int":
        p.advance()
        return P.Literal(t.pos, t.value)
    if p.at_op("("):
        p.advance()
        e = p.expression()
        p.expect("op", ")")
        return e
    if t.kind == "name":
        p.advance()
        return P.Name(t.pos, t.value)
    raise TernError(f"expected an index, an int or (expression), got {t.value!r}", t.pos)


def _at_end(p):
    return p.at("newline") or p.at("eof") or p.at_op("}", ";")


def parse_statement(p):
    t = p.tok
    if p.at_word("objects", 0) and p.toks[p.i + 1].kind == "name":
        p.advance()
        names = [p.expect("name").value]
        while p.at_op(","):
            p.advance()
            names.append(p.expect("name").value)
        return ("objects", t.pos, names)
    if p.at_word("sparse", 0) and p.toks[p.i + 1].kind == "name" and p.toks[p.i + 2].kind == "op" \
            and p.toks[p.i + 2].value == "(":
        p.advance()
        name = p.advance().value
        p.advance()
        sizes = [p.expression()]
        while p.at_op(","):
            p.advance()
            sizes.append(p.expression())
        p.expect("op", ")")
        value = weights = None
        if p.at_op("="):  # sparse R(N, M) = tuples: binds R to a tern expression (an integer tensor, one tuple per row)
            p.advance()
            value = p.expression()
            if p.at_op(","):  # ..., weights: one value per tuple (a rank-1 tensor): a weighted sparse tensor
                p.advance()
                weights = p.expression()
        return Sparse(t.pos, name, sizes, value, weights)
    if p.at_word("grad", 0) and p.toks[p.i + 1].kind == "name" and p.toks[p.i + 2].kind == "name" \
            and p.toks[p.i + 2].value == "wrt":
        p.advance()
        loss = p.advance().value
        p.advance()
        wrt = [p.expect("name").value]
        while p.at_op(","):
            p.advance()
            wrt.append(p.expect("name").value)
        return Grad(t.pos, loss, wrt)
    if t.kind != "name":
        raise TernError(f"expected a tensor equation (Name[i, ...] = ...), a fact, a rule or a query, got "
                        f"{t.value!r}", t.pos)
    start = p.i
    name = p.advance().value
    lhs, args, form, sizes, lconsts = [], None, "bare", {}, []
    if p.at_op("["):
        form = "bracket"
        p.advance()
        while True:
            t2 = p.tok
            if t2.kind == "int" or p.at_op("(") or (t2.kind == "name" and is_symbol(t2.value)):
                # a constant on the left: X[i, 0] = ... writes that position (an int, (expression), an object)
                if t2.kind == "name":
                    p.advance()
                    lconsts.append((len(lhs) + len(lconsts), ("sym", t2.value, t2.pos)))
                else:
                    lconsts.append((len(lhs) + len(lconsts), _const(p)))
                if p.at_op("]"):
                    p.advance()
                    break
                p.expect("op", ",")
                continue
            v = _index_name(p)
            if p.at_op(":"):  # a declared length: PE[p: Pn, d] = ...
                p.advance()
                sizes[v] = _const(p)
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
    elif p.at_op("("):
        form = "paren"
        p.advance()
        args = _ref_args(p)
    if p.at_op("?"):
        p.advance()
        text = " ".join(str(tok.value) for tok in p.toks[start:p.i])
        if form == "bare":
            return Query(t.pos, name, text)
        if form == "bracket":  # a query on a tensor with an index pattern: re-read the brackets as a reference
            lconsts.clear()
            save = p.i
            p.i = start + 1
            p.advance()
            idx = _ref_args(p, close="]")
            p.i = save
            return Query(t.pos, Ref(t.pos, name, idx), text)
        return Query(t.pos, Ref(t.pos, name, args, True), text)
    if p.at_op(":") and p.peek_op(1, "-"):
        if form != "paren":
            raise TernError("a rule's head is a relation: Name(x, ...) :- ...", t.pos)
        p.i += 2
        p.skip_inline_newlines()
        body = [_atom(p)]
        while p.at_op(","):
            p.advance()
            p.skip_inline_newlines()
            body.append(_atom(p))
        return Rule(t.pos, name, args, body)
    if form == "paren" and _at_end(p):
        return Fact(t.pos, name, args)
    if form == "paren":
        for it in args:
            if it[0] != "var":
                raise TernError("a relation on the left of an equation takes index names: R(x, y) = ...", t.pos)
        lhs = [(it[1], "plain", None) for it in args]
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
    return Equation(t.pos, name, lhs, AGGS[agg], _sum(p), sizes=sizes, consts=lconsts)


def _ref_args(p, close=")"):
    """The index items of a reference, after its opening bracket, up to and including `close`."""
    idx = []
    while True:
        idx.append(_ref_index(p))
        if p.at_op(close):
            p.advance()
            return idx
        p.expect("op", ",")


def _atom(p):
    neg = False
    if p.at_word("not", 0):
        p.advance()
        neg = True
    t = p.tok
    if t.kind != "name" or not p.peek_op(1, "("):
        raise TernError(f"expected a relation R(x, ...) in the body of a rule, got {t.value!r}", t.pos)
    p.advance()
    p.advance()
    return neg, Ref(t.pos, t.value, _ref_args(p), True)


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
    factors = [_factor(p)]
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
    node = _primary(p)
    while p.at_op("^"):
        op = p.advance()
        k = p.tok
        if k.kind != "int" or k.value < 1:
            raise TernError("the exponent of ^ in a tensor equation is an int literal >= 1", k.pos)
        p.advance()
        node = Pow(op.pos, node, k.value)
    return node


def _primary(p):
    t = p.tok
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
        return Ref(t.pos, name, _ref_args(p, "]"))
    if p.at_op("("):
        p.advance()
        if is_symbol(name):  # a relation R(x, y): Capitalized, like the objects
            return Ref(t.pos, name, _ref_args(p), True)
        args = []
        while not p.at_op(")"):
            args.append(_sum(p))
            if not p.at_op(")"):
                p.expect("op", ",")
        p.advance()
        return Fn(t.pos, name, args)
    return Scalar(t.pos, P.Name(t.pos, name))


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
        if t.kind == "name" and is_symbol(v):
            return ("sym", v, t.pos)
        return ("var", v)
    return ("const", _const(p))


# ------------------------------------------------------------------ resolving an equation


def resolve(eq, symbols, scalars=frozenset()):
    """Symbols to constants, index names vs tern variables, indices as values, index-free subtrees to tern
    expressions, left-hand shifts moved to the right; checks of the equation's indices."""
    eq.consts = [(k, P.Literal(c[2], symbols[c[1]]) if isinstance(c, tuple) else c) for k, c in eq.consts]
    lvars = [v for v, _, _ in eq.lhs]
    for v in set(lvars):  # a repeated index on the left: a diagonal (B[i, i] = A[i])
        if lvars.count(v) > 1 and any(x == v and k not in ("plain", "shift") for x, k, _ in eq.lhs):
            raise TernError(f"{v} is repeated on the left of the equation for {eq.name}: a diagonal index can't be "
                            f"pooled or normalized", eq.pos)
        if lvars.count(v) > 1 and any(x == v and k == "shift" for x, k, _ in eq.lhs):
            raise TernError(f"{v} is repeated on the left of the equation for {eq.name}: a diagonal index can't be "
                            f"offset", eq.pos)
    plain = set(lvars)

    def collect(n):
        if isinstance(n, Ref):
            for it in n.idx:
                if it[0] in ("var", "add"):
                    plain.add(it[1])
    _walk(eq.rhs, collect)

    def fix(n):
        if isinstance(n, Scalar) and isinstance(n.ast, P.Name) and n.ast.name in plain:
            return IndexVal(n.pos, n.ast.name)
        if isinstance(n, Scalar) and isinstance(n.ast, P.Name) and n.ast.name in scalars:
            return ScalarRef(n.pos, n.ast.name)
        if isinstance(n, Fn) and not any(has_tensor(a) for a in n.args):
            return Scalar(n.pos, to_tern(n))
        if not isinstance(n, Ref):
            return n
        new = []
        for it in n.idx:
            if it[0] == "sym":
                if it[1] not in symbols:
                    raise TernError(f"internal: unknown object {it[1]}", it[2])
                new.append(("const", P.Literal(it[2], symbols[it[1]])))
            elif it[0] == "add":
                _, v, sign, other = it
                if other[0] == "name" and other[1] in plain:
                    if sign < 0:
                        raise TernError(f"{v} - {other[1]}: an index may be offset by another index only as "
                                        f"{v} + {other[1]}", n.pos)
                    new.append(("pair", v, other[1]))
                    continue
                if other[0] == "name" and "'" in other[1]:
                    raise TernError(f"index {other[1]} is not used anywhere else", n.pos)
                c = P.Name(other[2], other[1]) if other[0] == "name" else other[1]
                new.append(("shift", v, c if sign > 0 else P.Unary(c.pos, "-", c)))
            else:
                new.append(it)
        n.idx = new
        # a repeated index is a diagonal (A[i, i]); not with offsets or windows on it
        special = [it[1] for it in new if it[0] == "shift"] + [x for it in new if it[0] == "pair" for x in it[1:]]
        plain_used = [it[1] for it in new if it[0] == "var"]
        if len(set(special)) != len(special) or set(special) & set(plain_used):
            raise TernError(f"{n.name}: an index with an offset or a window appears twice in one tensor reference",
                            n.pos)
        return n
    eq.rhs = _map(eq.rhs, fix)
    # an index offset on the left (X[i, t + 1] = ... X[j, t]) is the same index offset the other way on the right
    for v, kind, extra in eq.lhs:
        if kind != "shift":
            continue

        def move(n, v=v, c=extra):
            if isinstance(n, IndexVal) and n.var == v:
                raise TernError(f"{v} is offset on the left and used as a value on the right", n.pos)
            if not isinstance(n, Ref):
                return n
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
            return n
        eq.rhs = _map(eq.rhs, move)
    eq.lhs = [(v, "plain" if kind == "shift" else kind, None if kind == "shift" else extra)
              for v, kind, extra in eq.lhs]
    eq.vars = indices(eq.rhs)
    for v in lvars:
        if v not in eq.vars and not _has_concat(eq.rhs) and v not in eq.sizes:
            raise TernError(f"index {v} on the left of the equation for {eq.name} does not appear on the right", eq.pos)
    if sum(1 for _, k, _ in eq.lhs if k == "dot") > 1:
        raise TernError("at most one index on the left may be marked with '.' (the normalized index)", eq.pos)
    return eq


def _has_concat(n):
    return (isinstance(n, Fn) and n.name == "concat") or any(_has_concat(c) for c in children(n))


# ------------------------------------------------------------------ tern AST builders


def lit(pos, v):
    return P.Literal(pos, v)


def call(pos, f, *args):
    return P.Call(pos, P.Name(pos, f), list(args))


def name(pos, n):
    return P.Name(pos, n)


def mul_all(pos, items):
    if not items:
        return lit(pos, 1)
    e = items[0]
    for x in items[1:]:
        e = P.Binary(pos, "*", e, x)
    return e


def plist(pos, items):
    return P.ListLit(pos, list(items))


def index_chain(pos, obj, idxs):
    e = obj
    for i in idxs:
        e = P.Index(pos, e, i)
    return e


def concat_str(pos, parts):
    e = parts[0]
    for x in parts[1:]:
        e = P.Binary(pos, "+", e, x)
    return e


# ------------------------------------------------------------------ the program: facts, rules, queries


class Program:
    def __init__(self, items, prefix, mode, pos):
        self.items, self.prefix, self.mode, self.pos = items, prefix, mode, pos

    def hidden(self, what):
        self.k = getattr(self, "k", 0) + 1
        return f"{self.prefix}_{what}{self.k}"

    def lower(self):
        pos = self.pos
        objects = [n for it in self.items if isinstance(it, tuple) and it[0] == "objects" for n in it[2]]
        symbols = {}
        for n in objects:
            symbols.setdefault(n, len(symbols))
        facts, rules, eqs, queries, grads, sparse, negdeps, sparse_w = {}, {}, [], [], [], {}, [], {}

        def note_syms(idx):
            for it in idx:
                if it[0] == "sym":
                    symbols.setdefault(it[1], len(symbols))

        def note_tree(n):
            if isinstance(n, Ref):
                note_syms(n.idx)
        for it in self.items:
            if isinstance(it, Fact):
                note_syms(it.args)
            elif isinstance(it, Rule):
                note_syms(it.args)
                for _, a in it.body:
                    note_syms(a.idx)
            elif isinstance(it, Query) and isinstance(it.ref, Ref):
                note_syms(it.ref.idx)
            elif isinstance(it, Equation):
                note_syms([c for _, c in it.consts if isinstance(c, tuple)])
                _walk(it.rhs, note_tree)
        size = len(symbols)
        for it in self.items:
            if isinstance(it, Fact):
                for a in it.args:
                    if a[0] == "var":
                        raise TernError(f"a fact holds objects (Capitalized names) or ints, not the index {a[1]}: "
                                        f"write a rule with :- for a general statement", it.pos)
                    if a[0] == "const" and isinstance(a[1], P.Literal) and type(a[1].value) is int:
                        size = max(size, a[1].value + 1)
        pre = [P.Let(pos, n, lit(pos, i)) for n, i in symbols.items()]
        arity = {}

        def check_arity(nm, k, where):
            if arity.setdefault(nm, k) != k:
                raise TernError(f"{nm} has {arity[nm]} arguments elsewhere, {k} here", where)
        for it in self.items:
            if isinstance(it, Fact):
                check_arity(it.name, len(it.args), it.pos)
                facts.setdefault(it.name, []).append(it)
            elif isinstance(it, Rule):
                check_arity(it.name, len(it.args), it.pos)
                for _, a in it.body:
                    check_arity(a.name, len(a.idx), a.pos)
                rules.setdefault(it.name, []).append(it)
            elif isinstance(it, Equation):
                eqs.append(it)
            elif isinstance(it, Query):
                queries.append(it)
            elif isinstance(it, Grad):
                grads.append(it)
            elif isinstance(it, Sparse):
                sparse[it.name] = it.sizes
                if it.value is not None:
                    pre.append(P.Let(it.pos, it.name, it.value))
                if it.weights is not None:  # a variable is used as it is (gradients reach it), else a new let
                    if isinstance(it.weights, P.Name):
                        wname = it.weights.name
                    else:
                        wname = self.hidden(f"w_{it.name}_")
                        pre.append(P.Let(it.pos, wname, it.weights))
                    sparse_w[it.name] = wname
        if (facts or rules) and size == 0:
            size = 1

        def sym_const(it):
            return P.Literal(it[2], symbols[it[1]]) if it[0] == "sym" else it[1]
        # facts: a 0 / 1 trit tensor over the objects; with rules for the same relation it is one more equation
        for nm, fs in facts.items():
            k = arity[nm]
            tname = nm if nm not in rules else self.hidden(f"facts_{nm}_")
            pre.append(P.Let(pos, tname, call(pos, "zeros", lit(pos, "trit"), plist(pos, [lit(pos, size)] * k))))
            for f in fs:
                idxs = [sym_const(a) for a in f.args]
                pre.append(P.SetIndex(f.pos, index_chain(f.pos, name(f.pos, tname), idxs[:-1]), idxs[-1],
                                      P.TritLit(f.pos, 1)))
            if nm in rules:
                eqs.append(Equation(pos, nm, [(f"a'{i}", "plain", None) for i in range(k)], "max",
                                    Ref(pos, tname, [("var", f"a'{i}") for i in range(k)])))
        # rules: each is a hidden tensor step(body), combined into the head relation with max (or)
        for nm, rs in rules.items():
            k = arity[nm]
            for r in rs:
                head_vars, extra = [], []
                for i, a in enumerate(r.args):
                    if a[0] == "var":
                        head_vars.append(a[1])
                    elif a[0] in ("sym", "const"):  # a constant in the head: an index and a one-hot factor
                        v = f"h'{i}"
                        one = self.hidden("one")
                        c = sym_const(a)
                        pre.append(P.Let(pos, one, call(pos, "zeros", lit(pos, "trit"), plist(pos, [lit(pos, size)]))))
                        pre.append(P.SetIndex(pos, name(pos, one), c, P.TritLit(pos, 1)))
                        head_vars.append(v)
                        extra.append(Ref(r.pos, one, [("var", v)]))
                    else:
                        raise TernError(f"{nm}: a rule's head takes index names and objects", r.pos)
                pos_vars = set()
                for neg, a in r.body:
                    if not neg:
                        pos_vars |= {it[1] for it in a.idx if it[0] == "var"}
                factors = list(extra)
                for neg, a in r.body:
                    if neg:
                        unsafe = [it[1] for it in a.idx if it[0] == "var" and it[1] not in pos_vars | set(head_vars)
                                  or (it[0] == "var" and it[1] not in pos_vars)]
                        if unsafe:
                            raise TernError(f"{unsafe[0]} in a negated atom must appear in a positive atom of the rule",
                                            a.pos)
                        factors.append(Sum(a.pos, [(1, Scalar(a.pos, lit(a.pos, 1))),
                                                   (-1, Fn(a.pos, "step", [a]))]))
                    else:
                        factors.append(a)
                body = factors[0] if len(factors) == 1 else Prod(r.pos, factors)
                rt = self.hidden(f"{nm}_r")
                for neg, a in r.body:
                    if neg:
                        negdeps.append((rt, a.name, nm, a.pos))
                eqs.append(Equation(r.pos, rt, [(v, "plain", None) for v in head_vars], "sum",
                                    Fn(r.pos, "step", [body])))
                eqs.append(Equation(r.pos, nm, [(f"a'{i}", "plain", None) for i in range(k)], "max",
                                    Ref(r.pos, rt, [("var", f"a'{i}") for i in range(k)])))
        # queries become hidden equations (their answers are printed after the block's work)
        qplans = []
        for q in queries:
            if isinstance(q.ref, str):
                qplans.append((q, "value", q.ref, None))
                continue
            vs = list(dict.fromkeys(it[1] for it in q.ref.idx if it[0] == "var"))
            if not vs:
                qplans.append((q, "ground", q.ref, None))
                continue
            qt = self.hidden("q")
            eqs.append(Equation(q.pos, qt, [(v, "plain", None) for v in vs], "sum",
                                Ref(q.pos, q.ref.name, list(q.ref.idx), q.ref.paren)))
            qplans.append((q, "relation" if q.ref.paren else "tensor", qt, vs))
        scalars = {e.name for e in eqs if not e.lhs and not e.consts}  # block tensors without indices
        for e in eqs:
            resolve(e, symbols, scalars)
        names = [n for n, _ in sorted(symbols.items(), key=lambda kv: kv[1])]
        low = Lowering(eqs, self.prefix, sparse)
        low.need_hist = bool(grads)
        low.negdeps = negdeps
        low.sparse_w = sparse_w
        if self.mode == "backward":
            roots = set()
            for q, kind, ref, _ in qplans:
                roots |= {ref} if kind != "ground" else {ref.name}
            roots |= {g.loss for g in grads}
            low.backward(roots, {g.loss for g in grads} | {w for g in grads for w in g.wrt})
        stmts = pre + low.program(pos)
        low.out = stmts
        for g in grads:
            low.gradient(g)
        for q, kind, ref, vs in qplans:
            low.out = stmts
            self.answer(low, q, kind, ref, vs, names, stmts)
        return stmts

    def answer(self, low, q, kind, ref, vs, names, out):
        pos = q.pos
        if kind == "value":
            out.append(call(pos, "print", name(pos, ref)))
            return
        if kind == "ground":
            idxs = []
            for it in ref.idx:
                if it[0] == "sym":
                    idxs.append(lit(it[2], names.index(it[1])))
                elif it[0] == "const":
                    idxs.append(it[1])
                else:
                    raise TernError("a query's arguments are index names and objects", pos)
            m = low.tmp(pos, call(pos, "step", name(pos, ref.name)))
            out.append(call(pos, "print", P.Binary(pos, "==", index_chain(pos, m, idxs), P.TritLit(pos, 1))))
            return
        if kind == "tensor":
            out.append(call(pos, "print", name(pos, ref)))
            return
        # a relation query with variables: the tuples of objects for which it holds, as a set
        m = low.tmp(pos, call(pos, "step", name(pos, ref)))
        nm = low.tmp(pos, plist(pos, [lit(pos, s) for s in names]) if names else
                     call(pos, "split", lit(pos, ""), lit(pos, ",")))
        acc, cnt = low.fresh("s"), low.fresh("n")
        out.append(P.Let(pos, acc, lit(pos, "")))
        out.append(P.Let(pos, cnt, lit(pos, 0)))
        loopv = [low.fresh("v") for _ in vs]
        labels = []
        body = []
        for v in loopv:
            lbl = low.fresh("w")
            body.append(P.Let(pos, lbl, call(pos, "str", name(pos, v))))
            body.append(P.If(pos, P.Binary(pos, "<", name(pos, v), call(pos, "len", nm)), P.Block(pos, [
                P.Assign(pos, lbl, P.Index(pos, nm, name(pos, v)))]), None))
            labels.append(name(pos, lbl))
        item = labels[0] if len(labels) == 1 else concat_str(
            pos, [lit(pos, "(")] + [x for i, lb in enumerate(labels) for x in ([lit(pos, ", ")] if i else []) + [lb]]
            + [lit(pos, ")")])
        body.append(P.If(pos, P.Binary(pos, ">", name(pos, cnt), lit(pos, 0)), P.Block(pos, [
            P.Assign(pos, acc, P.Binary(pos, "+", name(pos, acc), lit(pos, ", ")))]), None))
        body.append(P.Assign(pos, acc, P.Binary(pos, "+", name(pos, acc), item)))
        body.append(P.Assign(pos, cnt, P.Binary(pos, "+", name(pos, cnt), lit(pos, 1))))
        inner = [P.If(pos, P.Binary(pos, "==", index_chain(pos, m, [name(pos, v) for v in loopv]), P.TritLit(pos, 1)),
                      P.Block(pos, body), None)]
        for d in reversed(range(len(loopv))):
            inner = [P.For(pos, loopv[d], lit(pos, 0), P.Index(pos, call(pos, "shape", m), lit(pos, d)),
                           P.Block(pos, inner))]
        out.extend(inner)
        out.append(call(pos, "print", concat_str(pos, [lit(pos, "{"), name(pos, acc), lit(pos, "}")])))


# ------------------------------------------------------------------ lowering to statements


@dataclass
class Val:
    """A lowered value: a tern expression (`ast`, usually a temporary's Name) and the index names of its axes
    (order); order == [] with scalar=False is a [1]-shaped tensor. rank: the tensor's rank (0 for a scalar)."""
    ast: object
    order: list
    scalar: bool = False
    rank: int = 0


class Lowering:
    def __init__(self, eqs, prefix, sparse=None):
        self.eqs = eqs
        self.prefix = prefix
        self.sparse = sparse or {}
        self.k = 0
        self.out = None  # the statement list being written
        self.tape = None  # the operations recorded for gradients (None: not recording)
        self.ranks = {}  # temporary / tensor name -> rank
        self.recursive = set()  # tensors computed by a fixpoint (no gradients through them)
        self.group_val = {}  # tensor of the block -> ("alias" | "elem", the temporary holding its value)
        self.demand = None  # backward chaining: the groups to compute

    # -- small builders
    def nm(self, x):
        """The name holding tensor x now (a recomputed fixpoint iteration renames the cycle's tensors)."""
        return getattr(self, "rename", {}).get(x, x)

    def fresh(self, what=""):
        self.k += 1
        return f"{self.prefix}_{what}{self.k}"

    def tmp(self, pos, value):
        n = self.fresh()
        self.out.append(P.Let(pos, n, value))
        return name(pos, n)

    def emit(self, pos, value, order, rank, kind=None, ins=(), **params):
        """A new temporary holding value (a tensor with axes `order`, of rank `rank`), recorded on the tape."""
        t = self.tmp(pos, value)
        self.ranks[t.name] = rank
        if self.tape is not None and kind is not None:
            self.tape.append((kind, t.name, [i.name if isinstance(i, P.Name) else None for i in ins], params, pos))
        return Val(t, list(order), False, rank)

    def size(self, pos, v, i):
        """The length of axis i of value v."""
        return P.Index(pos, call(pos, "shape", v.ast), lit(pos, i))

    def permute(self, pos, v, order):
        """v with its axes in `order` (a permutation of v.order)."""
        if order == v.order or len(order) <= 1:
            return Val(v.ast, list(order), v.scalar, v.rank)
        perm = [v.order.index(x) for x in order]
        return self.emit(pos, call(pos, "transpose", v.ast, plist(pos, [lit(pos, i) for i in perm])), order,
                         v.rank, "transpose", [v.ast], perm=perm)

    def reshape(self, pos, v, dims, order):
        return self.emit(pos, call(pos, "reshape", v.ast, plist(pos, dims)), order, len(dims), "reshape", [v.ast],
                         src_rank=v.rank)

    def widen(self, pos, v):
        if v.scalar:
            return v
        return self.emit(pos, call(pos, "widen", v.ast), v.order, v.rank, "widen", [v.ast])

    def binop(self, pos, op, a, b, order):
        """a op b elementwise (+ - * / max min): tensors (broadcast) or scalars."""
        rank = max(a.rank, b.rank)
        expr = call(pos, op, a.ast, b.ast) if op in ("max", "min") else P.Binary(pos, op, a.ast, b.ast)
        if a.scalar and b.scalar:
            return Val(self.tmp(pos, expr), [], True, 0)
        return self.emit(pos, expr, order, rank, "bin", [a.ast if not a.scalar else None,
                                                          b.ast if not b.scalar else None],
                         op=op, a=a.ast, b=b.ast)

    def reduce(self, pos, v, drop, agg, stop=False):
        """v aggregated over the axes `drop` (agg: sum / max / min / avg)."""
        drop = [x for x in v.order if x in drop]
        if not drop:
            return v
        keep = [x for x in v.order if x not in drop]
        w = self.permute(pos, v, keep + drop)
        dims = [self.size(pos, w, i) for i in range(len(keep))] or [lit(pos, 1)]
        dims.append(mul_all(pos, [self.size(pos, w, len(keep) + i) for i in range(len(drop))]))
        flat = self.reshape(pos, w, dims, keep + ["'flat"])
        return self.emit(pos, call(pos, REDUCE[agg], flat.ast), keep, max(1, len(keep)), "reduce", [flat.ast],
                         agg=agg, stop=stop)

    def align(self, pos, v, union):
        """v broadcastable against the union of indices: axes in union order, size 1 where v lacks one."""
        if v.scalar or not union:
            return v
        mine = [x for x in union if x in v.order]
        w = self.permute(pos, v, mine)
        if len(mine) == len(union) and w.rank == len(union):
            return Val(w.ast, list(union), False, w.rank)
        dims = [self.size(pos, w, mine.index(x)) if x in mine else lit(pos, 1) for x in union]
        return self.reshape(pos, w, dims, union)

    def union(self, vals):
        out = []
        for v in vals:
            for x in v.order:
                if x not in out:
                    out.append(x)
        return out

    # -- projection points
    def plan(self, eq):
        """For each index of eq's right side that is not on the left, the node where it is aggregated."""
        parent = {}

        def link(n):
            for c in children(n):
                parent[id(c)] = n
        _walk(eq.rhs, link)
        occ = {}

        def note(n):
            for v in (ref_vars(n) if isinstance(n, Ref) else [n.var] if isinstance(n, IndexVal) else []):
                occ.setdefault(v, []).append(n)
        _walk(eq.rhs, note)

        def path(n):
            out = [n]
            while id(out[-1]) in parent:
                out.append(parent[id(out[-1])])
            return out[::-1]
        lvars = {v for v, _, _ in eq.lhs}
        where = {}
        for v, nodes in occ.items():
            if v in lvars:
                continue
            paths = [path(n) for n in nodes]
            lca = None
            for level in zip(*paths):
                if all(x is level[0] for x in level):
                    lca = level[0]
                else:
                    break
            node = lca
            while node is not None and not isinstance(node, (Prod, Fn)):
                node = parent.get(id(node))
            where[v] = node if node is not None else ROOT
        self.parent, self.where, self.lvars = parent, where, lvars

    def within(self, node, n):
        """Whether node (a projection point) lies in the subtree of n."""
        if node is ROOT:
            return False
        while node is not None:
            if node is n:
                return True
            node = self.parent.get(id(node))
        return False

    def here(self, n):
        """The indices aggregated at node n."""
        return {v for v, w in self.where.items() if w is n}

    def keeps(self, n):
        """The indices that survive node n (used above it)."""
        return {v for v in indices(n) if v in self.lvars or not self.within(self.where[v], n)}

    # -- nodes
    def lower(self, n, avail, eq):
        """Lower node n (its indices aggregated at or below it are gone from the result); None if it reads a
        tensor without a value yet (avail: the block's tensors that have one)."""
        pos = n.pos
        if isinstance(n, Scalar):
            if names_read(n) & (self.block_names - avail):
                return None
            return Val(n.ast, [], True, 0)
        if isinstance(n, IndexVal):
            return self.emit(pos, call(pos, "trange", self.domain(eq, n.var, pos, avail)), [n.var], 1, "const")
        if isinstance(n, ScalarRef):
            if n.name in self.block_names and n.name not in avail:
                return None
            gv = self.group_val.get(n.name)
            if gv is None or gv[0] != "elem":  # (a plain scalar: no tensor behind it)
                return Val(P.Name(pos, n.name), [], True, 0)
            h = self.nm(self.hidden_t(n.name))
            self.ranks.setdefault(h, 1)
            return Val(name(pos, h), [], False, 1)
        if isinstance(n, Ref):
            if n.name in self.sparse:
                return self.product(n, [n], avail, eq)
            return self.ref(n, avail, eq)
        if isinstance(n, Neg):
            v = self.lower(n.arg, avail, eq)
            if v is None:
                return None
            if v.scalar:
                return Val(P.Unary(pos, "-", v.ast), [], True, 0)
            return self.emit(pos, P.Unary(pos, "-", v.ast), v.order, v.rank, "neg", [v.ast])
        if isinstance(n, Pow):
            v = self.lower(n.base, avail, eq)
            if v is None:
                return None
            v = self.widen(pos, v)
            acc = v
            for _ in range(n.k - 1):
                acc = self.binop(pos, "*", acc, v, v.order)
            return acc
        if isinstance(n, Sum):
            vals = []
            for sign, t in n.terms:
                v = self.lower(t, avail, eq)
                if v is not None:
                    vals.append((sign, self.widen(pos, v)))
            if not vals:
                return None
            union = self.union([v for _, v in vals])
            vals.sort(key=lambda sv: sv[1].scalar)  # tensors first: a scalar joins a tensor
            sign, first = vals[0]
            acc = self.align(pos, first, union)
            if sign < 0:
                acc = Val(P.Unary(pos, "-", acc.ast), [], True, 0) if acc.scalar else \
                    self.emit(pos, P.Unary(pos, "-", acc.ast), acc.order, acc.rank, "neg", [acc.ast])
            for sign, v in vals[1:]:
                acc = self.binop(pos, "+" if sign > 0 else "-", acc, self.align(pos, v, union), union)
            return acc
        if isinstance(n, Div):
            a = self.lower(n.num, avail, eq)
            b = self.lower(n.den, avail, eq)
            if a is None or b is None:
                return None
            a, b = self.widen(pos, a), self.widen(pos, b)
            union = self.union([a, b])
            return self.binop(pos, "/", self.align(pos, a, union), self.align(pos, b, union), union)
        if isinstance(n, Prod):
            return self.product(n, n.factors, avail, eq)
        if isinstance(n, Fn):
            return self.function(n, avail, eq)
        raise TernError("internal: unknown equation node", pos)

    def ref(self, n, avail, eq):
        pos = n.pos
        if n.name in self.block_names and n.name not in avail:
            return None
        rank = len(n.idx)
        nm = self.nm(n.name)
        self.ranks.setdefault(nm, rank)
        v = Val(name(pos, nm), [], False, rank)
        axes = [None if it[0] == "const" else it[1] for it in n.idx]
        consts = [(i, it[1]) for i, it in enumerate(n.idx) if it[0] == "const"]
        cur = list(range(len(n.idx)))  # original axis numbers still present, in order
        for i, c in consts:  # each constant axis moved to the front, then indexed
            r = len(cur)
            j = cur.index(i)
            if j:
                perm = [j] + [k for k in range(r) if k != j]
                v = self.emit(pos, call(pos, "transpose", v.ast, plist(pos, [lit(pos, q) for q in perm])), [], r,
                              "transpose", [v.ast], perm=perm)
                cur = [cur[k] for k in perm]
            cur = cur[1:]
            if not cur:  # every index a constant: the element as a [1]-shaped slice (gradients flow through it)
                hi = P.Binary(pos, "+", c, lit(pos, 1))
                return self.emit(pos, P.Slice(pos, v.ast, c, hi), [], 1, "slice1", [v.ast], k=c)
            v = self.emit(pos, P.Index(pos, v.ast, c), [], r - 1, "select", [v.ast], k=c, src_rank=r)
        order = [axes[i] for i in cur]
        items = [n.idx[i] for i in cur]
        v = Val(v.ast, order, False, len(order))
        if n.name in getattr(self, "cycle", ()) and not consts:
            # a tensor of the cycle being iterated may still be shorter than its indices' lengths elsewhere (a first
            # round's base case): elements not computed yet are 0, so it is padded with zeros to those lengths
            dims, grow = [], False
            for i, it in enumerate(items):
                own = self.size(pos, v, i)
                other = self.domain(eq, it[1], pos, avail, exclude=n.name, required=False)
                if other is None:
                    dims.append(own)
                else:
                    dims.append(call(pos, "max", own, other))
                    grow = True
            if grow:
                v = self.emit(pos, call(pos, "tpad", v.ast, plist(pos, dims)), v.order, v.rank, "pad", [v.ast])
        while len(set(v.order)) != len(v.order):  # a repeated index: the diagonal of its two axes
            x = next(x for x in v.order if v.order.count(x) > 1)
            a = v.order.index(x)
            b = v.order.index(x, a + 1)
            v = self.emit(pos, call(pos, "tdiag", v.ast, lit(pos, a), lit(pos, b)), v.order[:b] + v.order[b + 1:],
                          v.rank - 1, "diag", [v.ast], a=a, b=b)
            items = items[:b] + items[b + 1:]
        for it in items:  # index functions: T[v + c] shifts, T[v + w] unfolds (w a new axis after v's)
            if it[0] == "shift":
                ax = v.order.index(it[1])
                v = self.emit(pos, call(pos, "shift", v.ast, lit(pos, ax), it[2]), v.order, v.rank, "shift", [v.ast],
                              axis=ax, k=it[2])
        for it in items:
            if it[0] == "pair":
                _, a, b = it
                ax = v.order.index(a)
                order = v.order[:ax + 1] + [b] + v.order[ax + 1:]
                v = self.emit(pos, call(pos, "unfold", v.ast, lit(pos, ax), self.domain(eq, b, pos, avail)), order,
                              v.rank + 1, "unfold", [v.ast], axis=ax)
        return v

    def domain(self, eq, v, pos, avail, exclude=None, required=True):
        """The length of index v: declared on the left (T[v: n]), else from a plain occurrence of v in a tensor
        reference of the equation (a sparse relation: its declared size); exclude: a tensor not to take it from."""
        if v in eq.sizes:
            return eq.sizes[v]
        found = []

        def look(n):
            if isinstance(n, Ref) and n.name != exclude and not (n.name in self.block_names and n.name not in avail):
                for i, it in enumerate(n.idx):  # (a shifted index or a window's base keeps the axis's length)
                    if it[0] in ("var", "shift", "pair") and it[1] == v and not found:
                        if n.name in self.sparse:
                            found.append(self.sparse[n.name][i])
                        else:
                            found.append(P.Index(pos, call(pos, "shape", name(pos, self.nm(n.name))), lit(pos, i)))
        _walk(eq.rhs, look)
        if not found:
            if not required:
                return None
            raise TernError(f"index {v} has no length: use it alone (T[..., {v}, ...]) in some tensor of the "
                            f"equation", pos)
        return found[0]

    def product(self, n, factors, avail, eq):
        pos = n.pos
        here = self.here(n)
        out_keep = self.keeps(n)
        sparse = [f for f in factors if isinstance(f, Ref) and f.name in self.sparse]
        if sparse:
            return self.sparse_product(n, factors, sparse, avail, eq)
        tens, scal = [], []
        own = [indices(f) for f in factors]
        for i, f in enumerate(factors):
            v = self.lower(f, avail, eq)
            if v is None:
                return None
            if not v.scalar and eq.agg == "sum":  # sums distribute: an index private to a factor is summed in it
                others = set().union(*(own[j] for j in range(len(factors)) if j != i)) if len(factors) > 1 else set()
                v = self.reduce(pos, v, (here & set(v.order)) - others, "sum")
            (scal if v.scalar else tens).append(v)
        if not tens:
            return Val(self.tmp(pos, mul_all(pos, [v.ast for v in scal])), [], True, 0)
        acc = tens[0]
        for j in range(1, len(tens)):
            later = set().union(*(set(t.order) for t in tens[j + 1:])) if j + 1 < len(tens) else set()
            need = out_keep | later if eq.agg == "sum" else set().union(*(set(t.order) for t in tens))
            acc = self.combine(pos, acc, tens[j], need, eq.agg)
        if scal:
            acc = self.widen(pos, acc)
            acc = self.binop(pos, "*", acc, Val(mul_all(pos, [v.ast for v in scal]), [], True, 0), acc.order)
        return self.reduce(pos, acc, set(acc.order) - out_keep, eq.agg)

    def combine(self, pos, L, R, need, agg):
        """The product of L and R over their shared indices, aggregating the shared ones not in need."""
        shared = [x for x in L.order if x in R.order]
        batch = [x for x in shared if x in need]
        contr = [x for x in shared if x not in need]
        if agg != "sum":  # an elementwise product over the union, then the max / min / mean
            union = self.union([L, R])
            a = self.align(pos, self.widen(pos, L), union)
            b = self.align(pos, self.widen(pos, R), union)
            return self.reduce(pos, self.binop(pos, "*", a, b, union), set(contr), agg)
        fl = [x for x in L.order if x not in shared]
        fr = [x for x in R.order if x not in shared]
        a = self.permute(pos, L, batch + fl + contr)
        b = self.permute(pos, R, batch + contr + fr)

        def prod_size(v, names):
            return mul_all(pos, [self.size(pos, v, v.order.index(x)) for x in names])
        a3 = self.reshape(pos, a, [prod_size(a, batch), prod_size(a, fl), prod_size(a, contr)], ["'b", "'m", "'k"])
        b3 = self.reshape(pos, b, [prod_size(b, batch), prod_size(b, contr), prod_size(b, fr)], ["'b", "'k", "'n"])
        m = self.emit(pos, P.Binary(pos, "@", a3.ast, b3.ast), ["'b", "'m", "'n"], 3, "matmul", [a3.ast, b3.ast])
        order = batch + fl + fr
        dims = ([self.size(pos, a, a.order.index(x)) for x in batch + fl] +
                [self.size(pos, b, b.order.index(x)) for x in fr]) or [lit(pos, 1)]
        return self.reshape(pos, m, dims, order)

    def sparse_relation(self, R):
        """A sparse relation's tuples as columns along a tuple index: {tix, vars, cols, same, size, w}."""
        pos = R.pos
        for it in R.idx:
            if it[0] != "var":
                raise TernError(f"{R.name}: a sparse relation takes index names", R.pos)
        rv = [it[1] for it in R.idx]
        sizes = self.sparse[R.name]
        if len(sizes) != len(rv):
            raise TernError(f"{R.name} is declared with {len(sizes)} arguments, used with {len(rv)}", R.pos)
        tix = f"t'{R.name}"
        rt = call(pos, "transpose", name(pos, R.name))
        cols, same, size = {}, [], {}
        for j, v in enumerate(rv):
            col = Val(self.tmp(pos, P.Index(pos, rt, lit(pos, j))), [tix], False, 1)
            if v in cols:  # a repeated index R(x, x): the tuples whose two columns are equal (a mask, applied later)
                same.append((cols[v], col))
            else:
                cols[v] = col
                size[v] = sizes[j]
        w = None
        wname = getattr(self, "sparse_w", {}).get(R.name)
        if wname is not None:
            self.ranks.setdefault(wname, 1)
            w = Val(name(pos, wname), [tix], False, 1)
        return {"tix": tix, "vars": list(cols), "cols": cols, "same": same, "size": size, "w": w}

    def linear(self, pos, rel, vs, size_of):
        """The row-major linear index of the columns vs of a relation (an int64 tensor along its tuples)."""
        e = rel["cols"][vs[0]].ast
        for v in vs[1:]:
            e = P.Binary(pos, "+", P.Binary(pos, "*", e, size_of(v)), rel["cols"][v].ast)
        return self.emit(pos, e, [rel["tix"]], 1, "const")

    def sparse_join(self, pos, A, B):
        """The join of two sparse relations on their shared indices (sjoin of the keys): a relation of tuple pairs,
        columns gathered from both, weights multiplied."""
        shared = [v for v in A["vars"] if v in B["vars"]]
        tix = A["tix"] + "*" + B["tix"]
        if shared:
            ka = self.linear(pos, A, shared, lambda v: A["size"][v])
            kb = self.linear(pos, B, shared, lambda v: A["size"][v])
        else:  # no shared index: every pair
            ka = Val(self.tmp(pos, call(pos, "zeros_like", A["cols"][A["vars"][0]].ast)), [A["tix"]], False, 1)
            kb = Val(self.tmp(pos, call(pos, "zeros_like", B["cols"][B["vars"][0]].ast)), [B["tix"]], False, 1)
        pairs = self.tmp(pos, call(pos, "transpose", call(pos, "sjoin", ka.ast, kb.ast)))
        ia = self.tmp(pos, P.Index(pos, pairs, lit(pos, 0)))
        ib = self.tmp(pos, P.Index(pos, pairs, lit(pos, 1)))

        def gather(col, at):
            return Val(self.tmp(pos, call(pos, "take", col.ast, at)), [tix], False, 1)
        cols = {v: gather(A["cols"][v], ia) for v in A["vars"]}
        cols.update({v: gather(B["cols"][v], ib) for v in B["vars"] if v not in cols})
        same = [(gather(c1, ia), gather(c2, ia)) for c1, c2 in A["same"]] + \
               [(gather(c1, ib), gather(c2, ib)) for c1, c2 in B["same"]]
        ws = []
        for rel, at in ((A, ia), (B, ib)):
            if rel["w"] is not None:
                ws.append(self.emit(pos, call(pos, "take", rel["w"].ast, at), [tix], 1, "take", [rel["w"].ast, at]))
        w = ws[0] if ws else None
        if len(ws) == 2:
            w = self.binop(pos, "*", ws[0], ws[1], [tix])
        return {"tix": tix, "vars": list(cols), "cols": cols, "same": same, "size": {**B["size"], **A["size"]},
                "w": w}

    def sparse_product(self, n, factors, sparse, avail, eq):
        """A product with sparse relations (tensors of tuples, one per row; several are first joined on their
        shared indices): the other factors are gathered along the tuples (take), multiplied per tuple, and
        scattered back (scatter_add) to the relations' indices that are kept."""
        pos = n.pos
        if eq.agg != "sum":
            raise TernError("products with a sparse relation aggregate with = (sum)", pos)
        rel = self.sparse_relation(sparse[0])
        for R in sparse[1:]:
            rel = self.sparse_join(pos, rel, self.sparse_relation(R))
        rv, cols, sizes, tix = rel["vars"], rel["cols"], rel["size"], rel["tix"]
        out_keep = self.keeps(n)
        here = self.here(n)
        tens, scal = [], []
        for f in factors:
            if any(f is R for R in sparse):
                continue
            v = self.lower(f, avail, eq)
            if v is None:
                return None
            if v.scalar:
                scal.append(v)
                continue
            mine = [x for x in v.order if x in rv]
            if mine:
                rest = [x for x in v.order if x not in rv]
                w = self.permute(pos, v, mine + rest)
                dims = [mul_all(pos, [self.size(pos, w, i) for i in range(len(mine))])] + \
                       [self.size(pos, w, len(mine) + i) for i in range(len(rest))]
                flat = self.reshape(pos, w, dims, ["'g"] + rest)
                lin = self.linear(pos, rel, mine, lambda x: self.size(pos, w, w.order.index(x)))
                v = self.emit(pos, call(pos, "take", flat.ast, lin.ast), [tix] + rest, 1 + len(rest), "take",
                              [flat.ast, lin.ast])
            tens.append(v)
        if rel["w"] is not None:  # a weighted relation: each tuple's value is one more factor along the tuples
            tens.insert(0, rel["w"])
        elif not any(tix in t.order for t in tens):  # no dense factor uses the relation's indices: one per tuple
            ones = self.emit(pos, call(pos, "ones_like", cols[rv[0]].ast), [tix], 1, "const")
            tens.insert(0, ones)
        acc = tens[0]
        for j in range(1, len(tens)):
            later = set().union(*(set(t.order) for t in tens[j + 1:])) if j + 1 < len(tens) else set()
            acc = self.combine(pos, acc, tens[j], out_keep | later | {tix}, "sum")
        if scal:
            acc = self.widen(pos, acc)
            acc = self.binop(pos, "*", acc, Val(mul_all(pos, [v.ast for v in scal]), [], True, 0), acc.order)
        for c1, c2 in rel["same"]:
            m = self.align(pos, Val(self.tmp(pos, call(pos, "eq", c1.ast, c2.ast)), [tix], False, 1), acc.order)
            acc = self.emit(pos, call(pos, "where", m.ast, acc.ast, call(pos, "zeros_like", acc.ast)), acc.order,
                            acc.rank, "mask", [acc.ast], m=m.ast)
        acc = self.reduce(pos, acc, (set(acc.order) - out_keep - {tix}) & here, "sum")
        ko = [v for v in rv if v in out_keep]
        if not ko:
            return self.reduce(pos, acc, {tix}, "sum")
        acc = self.widen(pos, acc)
        rest = [x for x in acc.order if x != tix]
        acc = self.permute(pos, acc, [tix] + rest)
        lin = self.linear(pos, rel, ko, lambda x: sizes[x])
        nflat = mul_all(pos, [sizes[v] for v in ko])
        dims = [nflat] + [self.size(pos, acc, 1 + i) for i in range(len(rest))]
        zero = self.emit(pos, call(pos, "tzeros", acc.ast, plist(pos, dims)), ["'s"] + rest, len(dims), "const")
        sc = self.emit(pos, call(pos, "scatter_add", zero.ast, lin.ast, acc.ast), ["'s"] + rest, len(dims), "scatter",
                       [zero.ast, lin.ast, acc.ast])
        out_dims = [sizes[v] for v in ko] + [self.size(pos, sc, 1 + i) for i in range(len(rest))]
        return self.reshape(pos, sc, out_dims, ko + rest)

    def norm_index(self, eq, v, pos):
        dots = [x for x, k, _ in eq.lhs if k == "dot"]
        ix = dots[0] if dots else (eq.lhs[-1][0] if eq.lhs else None)
        if ix is None or ix not in v.order:
            raise TernError("softmax / norm normalize over the index marked with '.' on the left (else the last "
                            "index on the left), which must be an index of their argument", pos)
        return ix

    def last_axis_stat(self, pos, v, f, stop=False):
        """f (tmax / tsum / tmean) over v's last axis, shaped to broadcast back against v."""
        n = len(v.order)
        lead = [self.size(pos, v, i) for i in range(n - 1)] or [lit(pos, 1)]
        flat = self.reshape(pos, v, lead + [self.size(pos, v, n - 1)], v.order[:-1] + ["'r"])
        agg = {"tmax": "max", "tsum": "sum", "tmean": "avg"}[f]
        r = self.emit(pos, call(pos, f, flat.ast), v.order[:-1], len(lead), "reduce", [flat.ast], agg=agg, stop=stop)
        return self.reshape(pos, r, [self.size(pos, v, i) for i in range(n - 1)] + [lit(pos, 1)], v.order)

    def function(self, n, avail, eq):
        pos = n.pos
        if any(has_tensor(a, False) for a in n.args[1:]):
            raise TernError(f"{n.name}(): only the first argument may hold tensor references", pos)
        extra = [to_tern(a) for a in n.args[1:]]
        if n.name == "concat":
            return self.concat(n, avail, eq)
        v = self.lower(n.args[0], avail, eq)
        if v is None:
            return None
        if v.scalar:
            return Val(self.tmp(pos, call(pos, n.name, v.ast, *extra)), [], True, 0)
        v = self.reduce(pos, v, self.here(n) & set(v.order), eq.agg)
        if n.name in ("softmax", "norm"):
            ix = self.norm_index(eq, v, pos)
            order = v.order
            w = self.permute(pos, v, [x for x in order if x != ix] + [ix])
            if n.name == "softmax":
                d = self.binop(pos, "-", w, self.last_axis_stat(pos, w, "tmax", stop=True), w.order)
                e = self.emit(pos, call(pos, "texp", d.ast), w.order, w.rank, "call", [d.ast], f="texp", extra=[])
                out = self.binop(pos, "/", e, self.last_axis_stat(pos, e, "tsum"), w.order)
            else:
                d = self.binop(pos, "-", w, self.last_axis_stat(pos, w, "tmean"), w.order)
                sq = self.binop(pos, "*", d, d, w.order)
                var = self.last_axis_stat(pos, sq, "tmean")
                ve = self.binop(pos, "+", var, Val(lit(pos, NORM_EPS), [], True, 0), var.order)
                den = self.emit(pos, call(pos, "tsqrt", ve.ast), var.order, var.rank, "call", [ve.ast], f="tsqrt",
                                extra=[])
                out = self.binop(pos, "/", d, den, w.order)
            return self.permute(pos, out, order)
        f = FNS.get(n.name, n.name)
        return self.emit(pos, call(pos, f, v.ast, *extra), v.order, v.rank, "call", [v.ast], f=f, extra=extra)

    def concat(self, n, avail, eq):
        """concat(e): the indices of e that the left side does not have are flattened (in order of appearance)
        into the one index of the left side that the right side does not use."""
        pos = n.pos
        if len(n.args) != 1:
            raise TernError("concat() takes one argument in a tensor equation", pos)
        arg = n.args[0]
        new = [x for x, _, _ in eq.lhs if x not in eq.vars]
        if len(new) != 1:
            raise TernError("concat(e) flattens the indices of e that are not on the left into the one index on the "
                            "left that the right side does not use", pos)
        mine = self.here(n)
        merged = [x for x in self.first_order(arg) if x in mine]
        v = self.lower(arg, avail, eq)
        if v is None:
            return None
        rest = [x for x in v.order if x not in merged]
        w = self.permute(pos, v, rest + merged)
        dims = [self.size(pos, w, i) for i in range(len(rest))]
        dims.append(mul_all(pos, [self.size(pos, w, len(rest) + i) for i in range(len(merged))]))
        return self.reshape(pos, w, dims, rest + new)

    def first_order(self, n):
        out = []

        def f(x):
            for v in (ref_vars(x) if isinstance(x, Ref) else [x.var] if isinstance(x, IndexVal) else []):
                if v not in out:
                    out.append(v)
        _walk(n, f)
        return out

    # -- equations, groups, the program
    def has_value(self, n, avail):
        """Whether n's tensors have values (else the equation contributes nothing this round)."""
        if isinstance(n, Ref):
            return not (n.name in self.block_names and n.name not in avail)
        if isinstance(n, Scalar):
            return not (names_read(n) & (self.block_names - avail))
        if isinstance(n, IndexVal):
            return True
        if isinstance(n, ScalarRef):
            return not (n.name in self.block_names and n.name not in avail)
        ks = children(n)
        if isinstance(n, Sum):
            return any(self.has_value(k, avail) for k in ks)
        return all(self.has_value(k, avail) for k in ks)

    def length_checks(self, eq, avail):
        """Every index has one length: a run-time check of each pair of tensor axes it names."""
        pos = eq.pos
        seen = {}

        def look(n):
            if not isinstance(n, Ref) or (n.name in self.block_names and n.name not in avail) or n.name in self.sparse \
                    or n.name in getattr(self, "cycle", ()):  # (a cycle's tensor is padded to the others' lengths)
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
                l0 = P.Index(pos, call(pos, "shape", name(pos, self.nm(n0))), lit(pos, a0))
                l1 = P.Index(pos, call(pos, "shape", name(pos, self.nm(n1))), lit(pos, a1))
                msg = concat_str(pos, [lit(pos, f"tensor equation for {self.public(eq.name)}: index {x} has length "),
                                       call(pos, "str", l0), lit(pos, f" in {self.public(n0)} (axis {a0}) and "),
                                       call(pos, "str", l1), lit(pos, f" in {self.public(n1)} (axis {a1})")])
                self.out.append(P.If(pos, P.Binary(pos, "!=", l0, l1), P.Block(pos, [call(pos, "panic", msg)]), None))

    def public(self, n):
        return n if not n.startswith(self.prefix) else "a rule"

    def equation(self, eq, avail):
        """Statements computing eq into self.out; its value (in left-hand order), or None if absent."""
        pos = eq.pos
        lvars = [v for v, _, _ in eq.lhs]
        if self.has_value(eq.rhs, avail):
            self.length_checks(eq, avail)
        self.plan(eq)
        v = self.lower(eq.rhs, avail, eq)
        if v is None:
            return None
        if v.scalar:
            if lvars or eq.consts:
                raise TernError(f"the right side of the equation for {eq.name} has no indices", pos)
            return v
        v = self.reduce(pos, v, set(v.order) - set(lvars), eq.agg)
        missing = [x for x in lvars if x not in v.order]
        if missing:
            raise TernError(f"index {missing[0]} on the left of the equation for {eq.name} does not appear on the "
                            f"right", pos)
        uniq = list(dict.fromkeys(lvars))
        v = self.permute(pos, v, uniq)
        if len(uniq) != len(lvars):  # B[i, i] = ...: each repeat of an index is a new axis, the values on a diagonal
            for q, x in enumerate(lvars):
                if x in lvars[:q]:
                    a = v.order.index(x)
                    v = self.emit(pos, call(pos, "tdiag_embed", v.ast, lit(pos, a), lit(pos, q)),
                                  v.order[:q] + [x] + v.order[q:], v.rank + 1, "embed", [v.ast], a=a, b=q)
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
            v = self.reshape(pos, v, dims, v.order[:i + 1] + [tag] + v.order[i + 1:])
        v = self.reduce(pos, v, tags, eq.agg)  # all pooled axes at once (avg= rounds once)
        for k, c in eq.consts:  # X[.., c, ..] = ...: a new axis of length c + 1 with the value at position c
            if not v.order and not eq.lhs and k == eq.consts[0][0] and v.rank == 1:
                start = v  # (no indices on the left: the [1]-shaped value is the first constant axis already)
            else:
                dims = [self.size(pos, v, i) for i in range(len(v.order))]
                start = self.reshape(pos, v, dims[:k] + [lit(pos, 1)] + dims[k:], v.order[:k] + [f"c'{k}"] + v.order[k:])
            dims = [self.size(pos, start, i) for i in range(start.rank)]
            dims[k] = P.Binary(pos, "+", c, lit(pos, 1))
            order = start.order if start.order else [f"c'{k}"]
            padded = self.emit(pos, call(pos, "tpad", start.ast, plist(pos, dims)), order, start.rank, "pad", [start.ast])
            v = self.emit(pos, call(pos, "shift", padded.ast, lit(pos, k), P.Unary(pos, "-", c)), order, start.rank,
                          "shift", [padded.ast], axis=k, k=P.Unary(pos, "-", c))
        return v

    def group_value(self, gname, eqs, avail):
        """Statements computing a tensor of the block; the expression that holds its value (None: absent)."""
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
                raise TernError(f"avg= takes one equation per tensor ({gname} has {len(eqs)})", eqs[1].pos)
            vals = [self.widen(pos, v) for v in vals]
            if any(e.consts for e in eqs) and len(vals) > 1:  # lengths differ: zeros past each one's end
                r = vals[0].rank
                dims = []
                for i in range(r):
                    d = self.size(pos, vals[0], i)
                    for v in vals[1:]:
                        d = call(pos, "max", d, self.size(pos, v, i))
                    dims.append(self.tmp(pos, d))
                vals = [self.emit(pos, call(pos, "tpad", v.ast, plist(pos, dims)), v.order, v.rank, "pad", [v.ast])
                        for v in vals]
            acc = vals[0]
            for v in vals[1:]:
                acc = self.binop(pos, "+" if agg == "sum" else agg, acc, v, acc.order)
            res = acc
        else:
            res = vals[0]
        if res.scalar:
            self.group_val[gname] = None
            return res.ast
        if not res.order:
            self.group_val[gname] = ("elem", res.ast.name)
            return P.Index(pos, res.ast, lit(pos, 0))  # no indices: the element
        self.group_val[gname] = ("alias", res.ast.name)
        self.ranks[gname] = res.rank
        return res.ast

    def hidden_t(self, g):
        """The [1]-shaped tensor holding a block tensor without indices (the scalar g is its element)."""
        return f"{self.prefix}_{g.replace(chr(39), '')}_t"

    def bind(self, out, g, value, gpos, assign=False):
        """Statements binding a group's value to g (assign: an existing variable); a value without indices also
        keeps its [1]-shaped tensor (hidden_t), which later equations and gradients read."""
        node = P.Assign if assign else P.Let
        gv = self.group_val.get(g)
        if gv is not None and gv[0] == "elem":
            h = self.hidden_t(g)
            out.append(node(gpos, h, name(gpos, gv[1])))
            out.append(node(gpos, g, P.Index(gpos, name(gpos, h), lit(gpos, 0))))
            self.ranks[h] = 1
            return h
        out.append(node(gpos, g, value))
        return g

    def tensor_of(self, g):
        """The name of the tensor holding group g (its [1]-shaped tensor when it has no indices)."""
        gv = self.group_val.get(g)
        return self.hidden_t(g) if gv is not None and gv[0] == "elem" else g

    def program(self, pos):
        groups, order = {}, []
        for eq in self.eqs:
            if eq.name not in groups:
                groups[eq.name] = []
                order.append(eq.name)
            elif groups[eq.name][0].agg != eq.agg:
                raise TernError(f"the equations for {eq.name} use different aggregations", eq.pos)
            groups[eq.name].append(eq)
        self.groups = groups
        self.block_names = set(order)
        deps = {g: {x for eq in groups[g] for x in names_read(eq.rhs)} & self.block_names for g in order}
        if self.demand is not None:
            need, todo = set(), [g for g in order if g in self.demand]
            while todo:
                g = todo.pop()
                if g not in need:
                    need.add(g)
                    todo.extend(deps[g])
            order = [g for g in order if g in need]
        stmts = []
        self.tape = []
        avail = set()
        for comp in sccs(order, deps):
            cyclic = len(comp) > 1 or comp[0] in deps[comp[0]]
            if not cyclic:
                g = comp[0]
                self.out = stmts
                value = self.group_value(g, groups[g], avail)
                if value is None:
                    raise TernError(f"internal: {g} has no value", groups[g][0].pos)
                t = self.bind(stmts, g, value, groups[g][0].pos)
                avail.add(g)
                gv = self.group_val.get(g)
                if gv is not None:
                    self.tape.append(("alias", t, [gv[1]], {}, groups[g][0].pos))
                continue
            # a cycle: first rounds in which tensors without a value read as empty, then rounds to the fixpoint
            for rt, neg, head, npos in getattr(self, "negdeps", []):
                if rt in comp and neg in comp:
                    raise TernError(f"not {neg}(...) in a rule for {head} that {neg} depends on: negation inside a "
                                    f"recursive cycle has no fixpoint semantics (stratify the rules)", npos)
            self.recursive |= set(comp)
            self.cycle = set(comp)
            todo = list(comp)
            while todo:
                progress = False
                for g in list(todo):
                    self.out = stmts
                    value = self.group_value(g, groups[g], avail)
                    if value is not None:
                        t = self.bind(stmts, g, value, groups[g][0].pos)
                        avail.add(g)
                        todo.remove(g)
                        progress = True
                        gv = self.group_val.get(g)
                        if gv is not None:  # (the first rounds are straight-line code: on the tape)
                            self.tape.append(("alias", t, [gv[1]], {}, groups[g][0].pos))
                if not progress:
                    g = todo[0]
                    raise TernError(f"{self.public(g)} has no starting value: every equation for it reads a tensor of "
                                    f"its cycle ({', '.join(sorted(self.public(c) for c in comp))}) that has none "
                                    f"(give it a base case, e.g. {g}[...] = <tensors computed before>)",
                                    groups[g][0].pos)
            saved, self.tape = self.tape, None
            body = []
            olds = []
            hist = {}
            for g in comp:
                old = self.fresh("old")
                body.append(P.Let(pos, old, name(pos, g)))
                olds.append((g, old))
                if getattr(self, "need_hist", False) and self.group_val.get(g) is not None:
                    # gradients: the inputs (tensors) of every iteration, for the backward pass
                    hist[g] = self.fresh("hist")
                    stmts.append(P.Let(pos, hist[g], plist(pos, [])))
                    body.append(call(pos, "push", name(pos, hist[g]), name(pos, self.tensor_of(g))))
            for g in comp:
                self.out = body
                value = self.group_value(g, groups[g], avail)
                self.bind(body, g, value, groups[g][0].pos, assign=True)
            cond = None
            for g, old in olds:
                c = P.Binary(pos, "==", name(pos, g), name(pos, old))
                cond = c if cond is None else P.Binary(pos, "&", cond, c)
            body.append(P.If(pos, cond, P.Block(pos, [P.Break(pos)]), None))
            stmts.append(P.While(pos, P.LogicLit(pos, 1), P.Block(pos, body)))
            self.tape = saved
            self.cycle = set()
            if hist:
                self.tape.append(("fixpoint", None, [], {"comp": [g for g in comp if g in hist], "hist": hist,
                                                         "avail": set(avail)}, pos))
        return stmts

    # -- backward chaining: demand and constants pushed into rules
    def backward(self, roots, keep):
        """Compute only what the roots need; references with constant arguments to a tensor of the block get a
        specialized copy of its equations (the constants substituted), recursively."""
        groups = {}
        for eq in self.eqs:
            groups.setdefault(eq.name, []).append(eq)
        made = {}
        work = list(self.eqs)
        new_eqs = list(self.eqs)

        def spec_name(gname, consts):
            key = (gname, tuple(sorted((i, ast_key(c)) for i, c in consts.items())))
            if key in made:
                return made[key]
            eqs = groups.get(gname)
            if not eqs or gname in keep:
                return None
            for eq in eqs:
                lv = [x for x, _, _ in eq.lhs]
                if len(set(lv)) != len(lv) or eq.consts:
                    return None
                for i in consts:
                    if eq.lhs[i][1] not in ("plain", "dot"):
                        return None
            base = gname[len(self.prefix) + 1:] if gname.startswith(self.prefix + "_") else gname
            nm = f"{self.prefix}_{base}_at{len(made) + 1}"
            made[key] = nm
            for eq in eqs:
                sub = {eq.lhs[i][0]: c for i, c in consts.items()}
                if any(self.blocks_subst(eq.rhs, v) for v in sub):
                    del made[key]
                    return None
            for eq in eqs:
                sub = {eq.lhs[i][0]: c for i, c in consts.items()}
                lhs = [x for i, x in enumerate(eq.lhs) if i not in consts]
                rhs = _map(eq.rhs, lambda n, sub=sub: self.substitute(n, sub))
                e = Equation(eq.pos, nm, lhs, eq.agg, rhs, indices(rhs))
                new_eqs.append(e)
                work.append(e)
            return nm

        def rewrite(n):
            if not isinstance(n, Ref) or n.name not in groups:
                return n
            consts = {i: it[1] for i, it in enumerate(n.idx) if it[0] == "const" and is_literal(it[1])}
            if not consts:
                return n
            nm = spec_name(n.name, consts)
            if nm is None:
                return n
            return Ref(n.pos, nm, [it for i, it in enumerate(n.idx) if i not in consts], n.paren)
        while work:
            eq = work.pop()
            eq.rhs = _map(eq.rhs, rewrite)
        self.eqs = new_eqs
        self.demand = set(roots)

    def blocks_subst(self, n, v):
        """Whether substituting a constant for index v is not possible in n (v offset or paired)."""
        bad = []

        def f(x):
            if isinstance(x, Ref):
                for it in x.idx:
                    if (it[0] == "shift" and it[1] == v) or (it[0] == "pair" and v in it[1:]):
                        bad.append(x)
        _walk(n, f)
        return bool(bad)

    def substitute(self, n, sub):
        if isinstance(n, IndexVal) and n.var in sub:
            return Scalar(n.pos, sub[n.var])
        if isinstance(n, Ref):
            n.idx = [("const", sub[it[1]]) if it[0] == "var" and it[1] in sub else it for it in n.idx]
        return n

    # -- gradients
    def gradient(self, g):
        """grad Loss wrt A, ...: dA, ... by reverse-mode differentiation of the recorded operations."""
        pos = g.pos
        if g.loss not in self.group_val:
            raise TernError(f"grad: {g.loss} is not a tensor computed by this block", pos)
        gv = self.group_val[g.loss]
        if gv is None:
            raise TernError(f"grad: {g.loss} is a constant (it reads no tensors)", pos)
        adj = {}

        def add(nm, contrib):
            if nm is None:
                return
            if nm in adj:
                adj[nm] = self.tmp(pos, P.Binary(pos, "+", name(pos, adj[nm]), contrib)).name
            else:
                adj[nm] = self.tmp(pos, contrib).name
        lt = self.tensor_of(g.loss)
        add(lt, call(pos, "ones_like", name(pos, lt)))
        self.final_adj = {}
        self.sweep(self.tape, adj, add, pos)
        for w in g.wrt:
            wt = self.tensor_of(w) if w in self.group_val else w
            a = self.final_adj.get(wt, adj.get(wt))  # (a recursive tensor: the adjoint of its final value)
            value = name(pos, a) if a else call(pos, "zeros_like", call(pos, "widen", name(pos, wt)))
            if wt != w:  # a block tensor without indices: its gradient is a scalar too
                value = P.Index(pos, value, lit(pos, 0))
            self.out.append(P.Let(pos, "d" + w, value))

    def sweep(self, tape, adj, add, pos):
        """The reverse pass over tape: each operation adds its output's adjoint into its inputs' adjoints."""
        for op, out, ins, prm, opos in reversed(tape):
            if op == "fixpoint":
                self.fixpoint_adjoint(prm, opos, adj, add)
                continue
            if out not in adj or op == "elem":
                continue
            if op == "alias":  # a block tensor's adjoint reaches the temporary that holds its value
                add(ins[0], name(pos, adj[out]))
                continue
            self.adjoint(op, out, ins, prm, opos, name(pos, adj[out]), add)

    def fixpoint_adjoint(self, prm, pos, adj, add):
        """Backpropagation through a fixpoint's iterations, last to first: each iteration is recomputed from its
        recorded inputs (hist) and differentiated; the adjoints of the cycle's tensors flow to the inputs of the
        iteration before, those of tensors read from outside the cycle are summed over the iterations. What
        remains is the adjoint of the first round's values."""
        comp, hist, avail = prm["comp"], prm["hist"], prm["avail"]
        outer = self.out
        tn = {g: self.tensor_of(g) for g in comp}
        if not any(tn[g] in adj for g in comp):
            return
        dcur = {}
        for g in comp:
            self.final_adj.setdefault(tn[g], adj.get(tn[g]))
            d = self.fresh("dfix")
            src = name(pos, adj[tn[g]]) if tn[g] in adj else \
                call(pos, "zeros_like", call(pos, "widen", name(pos, tn[g])))
            outer.append(P.Let(pos, d, src))
            dcur[g] = d
        k = self.fresh("k")
        body = []
        self.out = body
        ins = {}
        for g in comp:
            ins[g] = self.fresh("in")
            body.append(P.Let(pos, ins[g], P.Index(pos, name(pos, hist[g]), name(pos, k))))
        saved_tape, saved_val, saved_rename = self.tape, dict(self.group_val), dict(getattr(self, "rename", {}))
        self.tape = []
        saved_cycle, self.cycle = getattr(self, "cycle", set()), set(comp)
        self.rename = {tn[g]: ins[g] for g in comp}
        final = {}
        for g in comp:  # the iteration again, in the forward loop's order (Gauss-Seidel: later tensors read new values)
            self.group_value(g, self.groups[g], avail)
            gv = self.group_val.get(g)
            if gv is None:
                raise TernError(f"internal: the recursive {self.public(g)} has no tensor", pos)
            nm = self.fresh("new")
            body.append(P.Let(pos, nm, name(pos, gv[1])))  # (the value's tensor: [1]-shaped without indices)
            self.tape.append(("alias", nm, [gv[1]], {}, pos))
            self.ranks[nm] = self.ranks.get(gv[1], 1)
            self.rename[tn[g]] = nm
            final[g] = nm
        sub = self.tape
        self.tape, self.group_val, self.rename, self.cycle = saved_tape, saved_val, saved_rename, saved_cycle
        sadj = {}

        def sadd(nm, contrib):
            if nm is None:
                return
            if nm in sadj:
                sadj[nm] = self.tmp(pos, P.Binary(pos, "+", name(pos, sadj[nm]), contrib)).name
            else:
                sadj[nm] = self.tmp(pos, contrib).name
        for g in comp:
            sadd(final[g], name(pos, dcur[g]))
        self.sweep(sub, sadj, sadd, pos)
        internal = {op[1] for op in sub} | set(final.values()) | set(ins.values())
        outside = [x for x in sadj if x not in internal]
        for g in comp:
            nxt = name(pos, sadj[ins[g]]) if ins[g] in sadj else \
                call(pos, "zeros_like", call(pos, "widen", name(pos, ins[g])))
            body.append(P.Assign(pos, dcur[g], nxt))
        accs = {}
        for x in outside:
            accs[x] = self.fresh("acc")
            body.append(P.Assign(pos, accs[x], P.Binary(pos, "+", name(pos, accs[x]), name(pos, sadj[x]))))
        body.append(P.Assign(pos, k, P.Binary(pos, "-", name(pos, k), lit(pos, 1))))
        self.out = outer
        for x, a in accs.items():
            outer.append(P.Let(pos, a, call(pos, "zeros_like", call(pos, "widen", name(pos, x)))))
        outer.append(P.Let(pos, k, P.Binary(pos, "-", call(pos, "len", name(pos, hist[comp[0]])), lit(pos, 1))))
        outer.append(P.While(pos, P.Binary(pos, ">=", name(pos, k), lit(pos, 0)), P.Block(pos, body)))
        for g in comp:  # now the adjoints of the first round's values (the inputs of the first iteration)
            adj[tn[g]] = dcur[g]
        for x, a in accs.items():
            add(x, name(pos, a))

    def adjoint(self, op, out, ins, prm, pos, dy, add):
        """Add the contributions of op's output adjoint dy to its inputs' adjoints."""
        def shape_list(nm, r):
            return plist(pos, [P.Index(pos, call(pos, "shape", name(pos, nm)), lit(pos, i)) for i in range(r)])
        y = name(pos, out)
        if op == "transpose":
            inv = [0] * len(prm["perm"])
            for i, p_ in enumerate(prm["perm"]):
                inv[p_] = i
            add(ins[0], call(pos, "transpose", dy, plist(pos, [lit(pos, i) for i in inv])))
        elif op == "reshape":
            add(ins[0], call(pos, "reshape", dy, shape_list(ins[0], prm["src_rank"])))
        elif op == "widen":
            add(ins[0], dy)
        elif op == "neg":
            add(ins[0], P.Unary(pos, "-", dy))
        elif op == "reduce":
            if prm.get("stop"):
                return
            x = name(pos, ins[0])
            r = self.ranks[ins[0]]
            dyr = call(pos, "reshape", dy, plist(pos, [P.Index(pos, call(pos, "shape", dy), lit(pos, i))
                                                       for i in range(r - 1)] + [lit(pos, 1)]))
            agg = prm["agg"]
            if agg == "sum":
                add(ins[0], call(pos, "bcast", dyr, x))
            elif agg == "avg":
                cnt = call(pos, "tsum", call(pos, "ones_like", x))
                q = call(pos, "reshape", P.Binary(pos, "/", dy, cnt),
                         plist(pos, [P.Index(pos, call(pos, "shape", dy), lit(pos, i)) for i in range(r - 1)]
                               + [lit(pos, 1)]))
                add(ins[0], call(pos, "bcast", q, x))
            else:
                yr = call(pos, "reshape", y, plist(pos, [P.Index(pos, call(pos, "shape", y), lit(pos, i))
                                                         for i in range(r - 1)] + [lit(pos, 1)]))
                b = self.tmp(pos, call(pos, "bcast", dyr, x))
                add(ins[0], call(pos, "where", call(pos, "eq", x, call(pos, "bcast", yr, x)), b,
                                 call(pos, "zeros_like", b)))
        elif op == "bin":
            o = prm["op"]
            a, b = prm["a"], prm["b"]
            if o in ("+", "-"):
                if ins[0]:
                    add(ins[0], call(pos, "sum_like", dy, a))
                if ins[1]:
                    add(ins[1], call(pos, "sum_like", dy if o == "+" else P.Unary(pos, "-", dy), b))
            elif o == "*":
                if ins[0]:
                    add(ins[0], call(pos, "sum_like", P.Binary(pos, "*", dy, b), a))
                if ins[1]:
                    add(ins[1], call(pos, "sum_like", P.Binary(pos, "*", dy, a), b))
            elif o == "/":
                if ins[0]:
                    add(ins[0], call(pos, "sum_like", P.Binary(pos, "/", dy, b), a))
                if ins[1]:
                    add(ins[1], call(pos, "sum_like", P.Unary(pos, "-", P.Binary(
                        pos, "/", P.Binary(pos, "*", dy, a), P.Binary(pos, "*", b, b))), b))
            else:  # max / min of two tensors: the adjoint goes to the chosen one (ties: the first)
                first = call(pos, "ge" if o == "max" else "le", a, b)
                z = call(pos, "zeros_like", dy)
                add(ins[0], call(pos, "where", first, dy, z))
                add(ins[1], call(pos, "where", first, call(pos, "zeros_like", dy), dy))
        elif op == "matmul":
            a, b = name(pos, ins[0]), name(pos, ins[1])
            add(ins[0], P.Binary(pos, "@", dy, call(pos, "transpose", b, plist(pos, [lit(pos, 0), lit(pos, 2),
                                                                                      lit(pos, 1)]))))
            add(ins[1], P.Binary(pos, "@", call(pos, "transpose", a, plist(pos, [lit(pos, 0), lit(pos, 2),
                                                                                  lit(pos, 1)])), dy))
        elif op == "call":
            f = prm["f"]
            x = name(pos, ins[0])
            if f == "texp":
                add(ins[0], P.Binary(pos, "*", dy, y))
            elif f == "tlog":
                add(ins[0], P.Binary(pos, "/", dy, x))
            elif f == "tsqrt":
                add(ins[0], P.Binary(pos, "/", dy, P.Binary(pos, "+", y, y)))
            elif f == "ttanh":
                add(ins[0], P.Binary(pos, "*", dy, P.Binary(pos, "-", lit(pos, 1.0), P.Binary(pos, "*", y, y))))
            elif f == "sigmoid":
                add(ins[0], P.Binary(pos, "*", dy, P.Binary(pos, "*", y, P.Binary(pos, "-", lit(pos, 1.0), y))))
            elif f == "tsin":
                add(ins[0], P.Binary(pos, "*", dy, call(pos, "tcos", x)))
            elif f == "tcos":
                add(ins[0], P.Unary(pos, "-", P.Binary(pos, "*", dy, call(pos, "tsin", x))))
            elif f == "relu":
                add(ins[0], call(pos, "where", call(pos, "step", x), dy, call(pos, "zeros_like", dy)))
            elif f == "abs":
                add(ins[0], P.Binary(pos, "*", dy, call(pos, "sign", x)))
            elif f == "step":
                return
            else:
                raise TernError(f"grad: no derivative for {f}() (gradients flow through exp log sqrt tanh sig sin "
                                f"cos relu abs step softmax norm and the arithmetic)", pos)
        elif op == "shift":
            add(ins[0], call(pos, "shift", dy, lit(pos, prm["axis"]), P.Unary(pos, "-", prm["k"])))
        elif op == "unfold":
            add(ins[0], call(pos, "tfold", dy, lit(pos, prm["axis"])))
        elif op == "select":
            z = self.fresh("z")
            self.out.append(P.Let(pos, z, call(pos, "zeros_like", call(pos, "widen", name(pos, ins[0])))))
            self.out.append(P.SetIndex(pos, name(pos, z), prm["k"], dy))
            add(ins[0], name(pos, z))
        elif op == "pad":
            add(ins[0], call(pos, "tcrop", dy, shape_list(ins[0], self.ranks[ins[0]])))
        elif op == "diag":
            add(ins[0], call(pos, "tdiag_embed", dy, lit(pos, prm["a"]), lit(pos, prm["b"])))
        elif op == "embed":
            add(ins[0], call(pos, "tdiag", dy, lit(pos, prm["a"]), lit(pos, prm["b"])))
        elif op == "mask":
            add(ins[0], call(pos, "where", prm["m"], dy, call(pos, "zeros_like", dy)))
        elif op == "slice1":
            z = self.fresh("z")
            self.out.append(P.Let(pos, z, call(pos, "zeros_like", call(pos, "widen", name(pos, ins[0])))))
            self.out.append(P.SetIndex(pos, name(pos, z), prm["k"], P.Index(pos, dy, lit(pos, 0))))
            add(ins[0], name(pos, z))
        elif op == "take":
            t = name(pos, ins[0])
            add(ins[0], call(pos, "scatter_add", call(pos, "zeros_like", call(pos, "widen", t)), name(pos, ins[1]), dy))
        elif op == "scatter":
            add(ins[2], call(pos, "take", dy, name(pos, ins[1])))
        elif op == "const":
            return
        else:
            raise TernError(f"internal: no adjoint for {op}", pos)


def is_literal(a):
    return isinstance(a, P.Literal) and type(a.value) is int


def ast_key(a):
    return a.value if is_literal(a) else repr(a)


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
