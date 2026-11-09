"""Recursive-descent parser producing the AST below.

Precedence, loosest first:  |   &   comparisons (non-associative)   + -   * / %   << >>   unary - rot spawn
    then postfix call f(x), index a[i], field a.name
"""

from dataclasses import dataclass, field

from .lexer import tokenize
from .runtime import TernError


# ------------------------------------------------------------------ AST


@dataclass
class Node:
    pos: tuple = field(repr=False)


@dataclass
class Literal(Node):
    value: object


@dataclass
class TritLit(Node):
    value: int


@dataclass
class LogicLit(Node):
    value: int  # -1 false, 0 unknown, +1 true


LOGIC_WORDS = {"false": -1, "unknown": 0, "true": 1}


@dataclass
class Name(Node):
    name: str


@dataclass
class Unary(Node):
    op: str
    operand: Node


@dataclass
class Binary(Node):
    op: str
    left: Node
    right: Node


@dataclass
class Call(Node):
    func: Node
    args: list


@dataclass
class ListLit(Node):
    items: list


@dataclass
class Index(Node):
    obj: Node
    index: Node


@dataclass
class Slice(Node):
    """`obj[lo..hi]`: the half-open range lo <= i < hi as a new value of the same type."""
    obj: Node
    lo: Node
    hi: Node


@dataclass
class Field(Node):
    obj: Node
    name: str


@dataclass
class Arm:
    pattern: object  # ("trit", v) | ("logic", v) | ("int", v) | ("unit", None) | ("wild",), or a pattern node below
    body: Node
    guard: Node | None = None  # `pat if cond => body`


@dataclass
class Match(Node):
    subject: Node
    arms: list
    general: bool = False  # some arm has a guard or a pattern node (PVar / PCtor / PTuple / PRecord)


@dataclass
class Spawn(Node):
    call: "Call"  # spawn f(args): run f(args) as a new task; the value is its task handle


@dataclass
class Block(Node):
    stmts: list
    fused: bool = False  # `fused { ... }`: an expression whose elementwise tensor work runs as one pass


@dataclass
class Let(Node):
    name: str
    value: Node
    ann: Node | None = None  # `let x: T = ...`: a type annotation (TyName / TyTuple / TyFn)


@dataclass
class Assign(Node):
    name: str
    value: Node


@dataclass
class Func(Node):
    name: str
    params: list
    body: Block
    # optional annotations: fn name[a, b](x: T, y) -> R { ... }
    tparams: list = field(default_factory=list)  # declared type parameter names
    anns: list | None = None  # per parameter: a type annotation or None (None: no parameter is annotated)
    ret_ann: Node | None = None  # the declared return type

    @property
    def annotated(self):
        return self.anns is not None or self.ret_ann is not None


@dataclass
class ExternFn(Node):
    """A C function declaration: params are (name, FFI type name); ret is None for void."""
    name: str
    params: list
    ret: str | None


@dataclass
class Extern(Node):
    """extern ["lib"] fn ... | extern framework "Name" { fn ... }: see tern/ffi.py."""
    lib: str | None
    framework: bool
    fns: list


@dataclass
class Return(Node):
    value: Node | None


@dataclass
class If(Node):
    cond: Node
    then: Block
    orelse: Node | None


@dataclass
class While(Node):
    cond: Node
    body: Block


# ------------------------------------------------- user-defined data types (tern/datatypes.py)


@dataclass
class TyName(Node):
    """A type in an annotation: int, list[T], Option[a], or a type parameter a."""
    name: str
    args: list


@dataclass
class TyTuple(Node):
    items: list


@dataclass
class TyFn(Node):
    params: list
    ret: Node


@dataclass
class TypeDecl(Node):
    """`type Point = { x: int, y: int }` (fields) or `type Option[a] = Some(a) | None` (variants)."""
    name: str
    params: list  # type parameter names
    fields: list | None  # [(field name, type)]
    variants: list | None  # [(constructor name, [types])]


@dataclass
class RecordLit(Node):
    """`Point { x: 1, y: 2 }`, or a functional update `Point { x: 3, ..p }`."""
    type_name: str
    names: list
    values: list
    base: Node | None


@dataclass
class TupleLit(Node):
    items: list


@dataclass
class TupleIndex(Node):
    obj: Node
    index: int


@dataclass
class Try(Node):
    """`expr?`: the Ok / Some value of expr, or return its Err / None from the enclosing function."""
    value: Node


@dataclass
class LetPat(Node):
    """`let (a, b) = t`, `let Point { x, y } = p`: an irrefutable pattern."""
    pattern: Node
    value: Node
    ann: Node | None = None  # `let (a, b): (int, str) = t`


def show_ty(t):
    """A type annotation as written (for messages)."""
    match t:
        case TyTuple(items=items):
            return f"({', '.join(show_ty(i) for i in items)})"
        case TyFn(params=ps, ret=ret):
            return f"fn({', '.join(show_ty(p) for p in ps)}) -> {show_ty(ret)}"
        case TyName(name=name, args=args):
            return name + (f"[{', '.join(show_ty(a) for a in args)}]" if args else "")
    return "?"


@dataclass
@dataclass
class For(Node):
    """`for var in lo..hi { body }` (hi not None: the half-open int range, lo and hi evaluated once)
    or `for var in lo { body }` (hi None: lo is a list / ints / floats / tvec / str, evaluated once;
    the loop runs over the indices below its length at loop start). var is a fresh binding per
    iteration ("_" binds nothing usable)."""
    var: str
    lo: Node
    hi: Node | None
    body: Block


@dataclass
class Break(Node):
    """`break`: leave the innermost enclosing while / for (see check_jumps for where it may appear)."""


@dataclass
class Continue(Node):
    """`continue`: go to the next iteration of the innermost enclosing while / for."""


@dataclass
class SetIndex(Node):
    """Element assignment `obj[index] = value` (lists, ints and float vectors; tvec variables)."""
    obj: Node
    index: Node
    value: Node


@dataclass
class PVar(Node):
    name: str


@dataclass
class PCtor(Node):
    name: str
    args: list


@dataclass
class PTuple(Node):
    items: list


@dataclass
class PRecord(Node):
    type_name: str
    names: list
    pats: list
    rest: bool  # `..`: fields not named are ignored


@dataclass
class ParFor(Node):
    """`parallel for var in lo..hi { body }` (target "cpu") or `gpu parallel for ...` ("gpu").
    Means the sequential loop over lo <= var < hi; see tern/parallel.py for what the body may do."""
    var: str
    lo: Node
    hi: Node
    body: Block
    target: str


REDUCTIONS = ("sum", "min", "max", "all", "any")


@dataclass
class ParReduce(Node):
    """`parallel sum i in lo..hi { body }` (and min / max / all / any; `gpu parallel ...` on the GPU):
    an expression. The body's value (its last statement, an expression) is computed for every i and
    the values are combined; see tern/parallel.py for the rules and the exact semantics."""
    op: str
    var: str
    lo: Node
    hi: Node
    body: Block
    target: str


@dataclass
class GpuFunc(Node):
    """`gpu kernel name(p: T, ...) group N { body }` (kernel) or `gpu fn name(p: T, ...) -> R { body }`
    (a device function kernels call): typed GPU code with fixed-width integers, threadgroup memory,
    barriers, simdgroup operations and matrices; see tern/gpuk.py. Top level only."""
    name: str
    params: list  # names
    anns: list  # per parameter its type (TyName), required
    ret: Node | None  # gpu fn: the result type (None: no value)
    body: Block
    kernel: bool
    group: list  # kernel: the threadgroup size [x] / [x, y] / [x, y, z]


@dataclass
class Import(Node):
    """`import a.b [as x]` (names None: binds x, default the last component, to the module) or
    `from a.b import f, g as h` (names: [(member, local name, pos)]). Top level only; resolved
    statically by tern/modules.py, which removes these nodes before the program runs."""
    path: list
    alias: str | None
    names: list | None


# --------------------------------------------------------------- parser

COMPARISONS = {"<", "<=", ">", ">=", "==", "!=", "<=>"}
LEVELS = [{"||"}, {"&&"}, {"|"}, {"&"}, COMPARISONS, {"+", "-"}, {"*", "/", "%", "@"}, {"<<", ">>"}]


class Parser:
    def __init__(self, src, file=None):
        self.toks = tokenize(src, file)
        self.i = 0
        self.depth = 0  # block nesting; imports only at depth 0
        self.head = False  # parsing an if / while / for / match header: `fused {` there is a name and a block

    # -- helpers
    @property
    def tok(self):
        return self.toks[self.i]

    def at(self, kind, value=None):
        t = self.tok
        return t.kind == kind and (value is None or t.value == value)

    def at_op(self, *ops):
        return self.tok.kind == "op" and self.tok.value in ops

    def advance(self):
        t = self.tok
        self.i += 1
        return t

    def expect(self, kind, value=None):
        if kind == "name":
            self.no_index_name()
        if not self.at(kind, value):
            want = value or kind
            if kind == "name" and self.tok.kind == "trit" and self.tok.text:
                t = self.tok
                raise TernError(f"{t.text} is a reserved word, the trit '{'-0+'[t.value + 1]}' (Lt / Eq / Gt are "
                                f"'-' / '0' / '+'): it can't be used as a name", t.pos)
            got = self.tok.value if self.tok.value is not None else self.tok.kind
            raise TernError(f"expected {want!r}, got {got!r}", self.tok.pos)
        return self.advance()

    def peek_op(self, ahead, op):
        t = self.toks[min(self.i + ahead, len(self.toks) - 1)]
        return t.kind == "op" and t.value == op

    def skip_newlines(self):
        while self.at("newline") or self.at_op(";"):
            self.advance()

    def skip_inline_newlines(self):
        while self.at("newline"):
            self.advance()

    # -- statements
    def program(self):
        stmts = []
        self.skip_newlines()
        while not self.at("eof"):
            s = self.type_decl() if self.at_type_decl() else self.statement()
            stmts.extend(s) if isinstance(s, list) else stmts.append(s)
            self.end_statement()
        from . import learn, prove
        learn.check_writes(stmts)
        if getattr(self, "theorems", None):
            prove.check_theorems(self.theorems, stmts)
        learn.make_twins(self, stmts)  # the functions the learn blocks' claims run on sym values
        if getattr(self, "uses_learn", False):  # learn blocks run on the std modules adapt and sym
            stmts[:0] = [Import((1, 1), ["adapt"], "_lrn_adapt", None), Import((1, 1), ["sym"], "_lrn_sym", None)]
        if getattr(self, "uses_auto", False):  # auto parallel loops: std backend
            stmts[:0] = [Import((1, 1), ["backend"], "_lrn_backend", None)]
        from . import sup as _sup
        stmts = _sup.finish(self, stmts)  # sup fns and calls: the definitions as _sup_prog(), import sup
        return Block((1, 1), stmts)

    # -- user-defined types
    def at_type_decl(self):
        """`type` is contextual: `type Name ...` at the start of a statement."""
        return self.at("name", "type") and self.toks[self.i + 1].kind == "name"

    def at_dotdot(self):
        if self.at_op(".."):
            return True
        return self.at_op(".") and self.toks[self.i + 1].kind == "op" and self.toks[self.i + 1].value == "."

    def skip_dotdot(self):
        self.i += 1 if self.at_op("..") else 2

    def comma_list(self, close, item):
        """item() repeated, comma-separated (newlines allowed), up to and including close."""
        out = []
        self.skip_inline_newlines()
        while not self.at_op(close):
            out.append(item())
            self.skip_inline_newlines()
            if not self.at_op(close):
                self.expect("op", ",")
                self.skip_inline_newlines()
        self.advance()
        return out

    def type_decl(self):
        pos = self.advance().pos
        name = self.expect("name").value
        params = []
        if self.at_op("["):
            self.advance()
            params = self.comma_list("]", lambda: self.expect("name").value)
        self.expect("op", "=")
        self.skip_inline_newlines()
        if self.at_op("{"):
            self.advance()

            def field():
                fname = self.expect("name").value
                self.expect("op", ":")
                return fname, self.type_expr()
            return TypeDecl(pos, name, params, self.comma_list("}", field), None)
        variants = []
        if self.at_op("|"):
            self.advance()
        while True:
            self.skip_inline_newlines()
            ctor = self.expect("name").value
            args = []
            if self.at_op("("):
                self.advance()
                args = self.comma_list(")", self.type_expr)
            variants.append((ctor, args))
            j = self.i
            while self.toks[j].kind == "newline":
                j += 1
            if not (self.toks[j].kind == "op" and self.toks[j].value == "|"):
                break
            self.i = j + 1
        return TypeDecl(pos, name, params, None, variants)

    def type_expr(self):
        t = self.tok
        if self.at_op("("):
            self.advance()
            items = self.comma_list(")", self.type_expr)
            if not items:  # `()`: the unit type
                return TyName(t.pos, "unit", [])
            if len(items) != 1 and len(items) < 2:
                raise TernError("a tuple type needs at least two items", t.pos)
            return items[0] if len(items) == 1 else TyTuple(t.pos, items)
        if self.at("keyword", "fn"):
            self.advance()
            self.expect("op", "(")
            params = self.comma_list(")", self.type_expr)
            self.arrow()
            return TyFn(t.pos, params, self.type_expr())
        if self.at_op("_"):  # a placeholder: inferred
            self.advance()
            return TyName(t.pos, "_", [])
        if self.at("int"):  # a tensor's rank: tensor[int8, 2]
            return TyName(t.pos, str(self.advance().value), [])
        name = self.expect("name").value
        while self.at_op(".") and self.toks[self.i + 1].kind == "name":  # module.Type
            self.advance()
            name += "." + self.advance().value
        args = []
        if self.at_op("["):
            self.advance()
            args = self.comma_list("]", self.type_expr)
        return TyName(t.pos, name, args)

    def arrow(self):
        if self.at_op("->"):
            self.advance()
        else:
            self.expect("op", "-")
            self.expect("op", ">")

    def opt_ann(self):
        """`: T` (an optional type annotation), or None."""
        if not self.at_op(":"):
            return None
        self.advance()
        return self.type_expr()

    def at_record_lit(self):
        """`Name {` followed by `field:` or `..`: a record literal (an `if X {` block never starts so)."""
        t, n = self.tok, self.toks[self.i + 1]
        if t.kind != "name" or not t.value[:1].isupper() or n.kind != "op" or n.value != "{":
            return False
        j = self.i + 2
        while self.toks[j].kind == "newline":
            j += 1
        a, b = self.toks[j], self.toks[j + 1]
        return ((a.kind == "name" and b.kind == "op" and b.value == ":")
                or (a.kind == "op" and (a.value == ".." or (a.value == "." and b.kind == "op" and b.value == "."))))

    def record_lit(self):
        t = self.advance()
        self.expect("op", "{")
        names, values, base = [], [], None
        self.skip_inline_newlines()
        while not self.at_op("}"):
            if self.at_dotdot():
                self.skip_dotdot()
                base = self.expression()
                self.skip_inline_newlines()
                break
            names.append(self.expect("name").value)
            self.expect("op", ":")
            values.append(self.expression())
            self.skip_inline_newlines()
            if not self.at_op("}"):
                self.expect("op", ",")
                self.skip_inline_newlines()
        self.expect("op", "}")
        return RecordLit(t.pos, t.value, names, values, base)

    def end_statement(self):
        if self.at("eof") or self.at_op("}"):
            return
        if not (self.at("newline") or self.at_op(";")):
            raise TernError(f"expected end of statement, got {self.tok.value!r}", self.tok.pos)
        self.skip_newlines()

    def block(self):
        pos = self.expect("op", "{").pos
        stmts = []
        self.skip_newlines()
        self.depth += 1
        while not self.at_op("}"):
            if self.at("eof"):
                raise TernError("unclosed '{'", pos)
            s = self.statement()
            stmts.extend(s) if isinstance(s, list) else stmts.append(s)  # equations { ... }: several statements
            self.end_statement()
        self.depth -= 1
        from . import learn
        learn.check_writes(stmts)
        self.advance()
        return Block(pos, stmts)

    def statement(self):
        t = self.tok
        # `import` / `from` are contextual: keywords only when a name follows
        if t.kind == "name" and t.value in ("import", "from") and self.toks[self.i + 1].kind == "name":
            return self.import_statement()
        if self.at_type_decl():
            raise TernError("type declarations are only allowed at top level", t.pos)
        from . import autofor
        if autofor.at_auto_reduce(self):
            return autofor.parse_reduce(self)  # let s = auto gpu parallel sum ...: a list of statements
        if self.at("keyword", "let") and not (self.toks[self.i + 1].kind == "name"
                                              and self.toks[self.i + 2].kind == "op" and self.toks[self.i + 2].value in ("=", ":")):
            self.advance()
            if self.tok.kind == "trit" and self.tok.text:  # `let Lt = ...`: a reserved word, not a pattern
                self.expect("name")
            pat = self.pattern(general=True)
            ann = self.opt_ann()
            self.expect("op", "=")
            return LetPat(t.pos, pat, self.expression(), ann)
        if self.at("keyword", "let"):
            self.advance()
            name = self.expect("name").value
            ann = self.opt_ann()
            self.expect("op", "=")
            return Let(t.pos, name, self.expression(), ann)
        if self.at("keyword", "fn"):
            return self.func()
        from . import sup as _sup
        if _sup.at_sup_fn(self):
            return _sup.parse_fn(self)  # sup fn: an ordinary function, also lowered to the Interaction Calculus
        if self.at_word("gpu", 0) and (self.at_word("kernel", 1) or (self.toks[self.i + 1].kind == "keyword"
                                                                     and self.toks[self.i + 1].value == "fn")):
            return self.gpu_func()
        if self.at("keyword", "extern"):
            return self.extern()
        if self.at_word("equations", 0) and (self.peek_op(1, "{") or (self.at_word("backward", 1) and self.peek_op(2, "{"))):
            from . import equations
            return equations.parse_block(self)  # tensor equations: a list of statements
        from . import autofor, learn, prove
        if prove.at_theorem(self):
            return prove.parse_theorem(self)  # checked when the file is parsed (program)
        if prove.at_invariant(self):
            return prove.parse_invariant(self)
        if prove.at_decreases(self):
            return prove.parse_decreases(self)
        if learn.at_learn(self):
            return learn.parse_block(self)  # learn NAME { ... }: a list of statements
        if autofor.at_auto(self):
            return autofor.parse(self)  # auto [gpu] parallel for: a list of statements
        if self.at("keyword", "return"):
            self.advance()
            value = None if (self.at("newline") or self.at_op("}", ";") or self.at("eof")) else self.expression()
            if isinstance(value, Literal) and value.value is None:
                value = None  # `return ()` is `return`
            return Return(t.pos, value)
        if self.at("keyword", "if"):
            return self.if_statement()
        if self.at("keyword", "while"):
            self.advance()
            return While(t.pos, self.head_expression(), self.block())
        if t.kind == "name" and self.toks[self.i + 1].kind == "op" and self.toks[self.i + 1].value == "=":
            self.i += 2
            return Assign(t.pos, t.value, self.expression())
        if self.at_jump():
            self.advance()
            return (Break if t.value == "break" else Continue)(t.pos)
        if self.at_for():
            return self.for_statement()
        if self.at_word("parallel", 0) and self.at_word("for", 1):
            return self.par_for("cpu")
        if self.at_word("gpu", 0) and self.at_word("parallel", 1) and self.at_word("for", 2):
            self.advance()
            return self.par_for("gpu")
        expr = self.expression()
        if isinstance(expr, Slice) and self.at_op("="):
            raise TernError("cannot assign to a slice; assign elements one at a time (a[i] = v)", self.tok.pos)
        if isinstance(expr, Index) and self.at_op("="):
            self.advance()
            return SetIndex(expr.pos, expr.obj, expr.index, self.expression())
        return expr

    def at_jump(self):
        """`break` / `continue` alone as a statement (they are not reserved words otherwise)."""
        t, nxt = self.tok, self.toks[min(self.i + 1, len(self.toks) - 1)]
        return (t.kind == "name" and t.value in ("break", "continue")
                and (nxt.kind in ("newline", "eof") or (nxt.kind == "op" and nxt.value in (";", "}", ","))))

    def at_for(self):
        """`for NAME in`, `for _ in` or `for (pattern, ...) in` (else `for` is an ordinary name)."""
        if not self.at_word("for", 0):
            return False
        nxt = self.toks[self.i + 1]
        if nxt.kind == "name" or (nxt.kind == "op" and nxt.value == "_"):
            return self.at_word("in", 2)
        if not (nxt.kind == "op" and nxt.value == "("):
            return False
        j, depth = self.i + 1, 0  # a tuple pattern: `in` right after the matching ")"
        while self.toks[j].kind != "eof":
            if self.toks[j].kind == "op" and self.toks[j].value in ("(", ")"):
                depth += 1 if self.toks[j].value == "(" else -1
                if depth == 0:
                    return self.toks[j + 1].kind == "name" and self.toks[j + 1].value == "in"
            elif self.toks[j].kind == "newline":
                return False
            j += 1
        return False

    def for_statement(self):
        """`for x in lo..hi { }` or `for x in collection { }` (for / in stay ordinary names elsewhere).
        `for (a, b) in xs { body }` is `for %item in xs { let (a, b) = %item; body }`."""
        pos = self.advance().pos  # for
        pat = None
        if self.at_op("("):
            pat = self.pattern(general=True)
            var = f"%for_item{self.i}"
        else:
            var = self.advance().value  # a name, or _
        self.advance()  # in
        lo = self.head_expression()
        hi = None
        if self.at_op(".."):
            self.advance()
            hi = self.head_expression()
        if not self.at_op("{"):
            raise TernError(f"expected '{{' after the for header, got {self.tok.value!r}", self.tok.pos)
        body = self.block()
        if pat is not None:
            body.stmts.insert(0, LetPat(pat.pos, pat, Name(pat.pos, var)))
        return For(pos, var, lo, hi, body)

    def func(self):
        """fn name[a, b](x: T, y) -> R { body }: the type parameters and annotations are optional."""
        pos = self.advance().pos
        name = self.expect("name").value
        tparams = []
        if self.at_op("["):
            self.advance()
            tparams = self.comma_list("]", lambda: self.expect("name").value)
            if not tparams:
                raise TernError(f"fn {name}[]: list the type parameters, or leave out the brackets", pos)
        self.expect("op", "(")

        def param():
            return self.expect("name").value, self.opt_ann()
        ps = self.comma_list(")", param)
        params, anns = [p for p, _ in ps], [a for _, a in ps]
        ret = None
        if self.at_op("->") or (self.at_op("-") and self.toks[self.i + 1].kind == "op" and self.toks[self.i + 1].value == ">"):
            self.arrow()
            ret = self.type_expr()
        return Func(pos, name, params, self.block(), tparams, anns if any(a is not None for a in anns) else None, ret)

    def gpu_func(self):
        """`gpu kernel name(p: T, ...) group N { body }` / `gpu fn name(p: T, ...) -> R { body }`."""
        pos = self.advance().pos  # gpu
        kernel = self.advance().value == "kernel"
        what = "gpu kernel" if kernel else "gpu fn"
        if self.depth:
            raise TernError(f"'{what}' is only allowed at the top level of a file", pos)
        name = self.expect("name").value
        self.expect("op", "(")

        def param():
            p = self.expect("name")
            if not self.at_op(":"):
                raise TernError(f"{what} {name}(): parameter {p.value!r} needs a type (n: uint32, x: buf[int64])", p.pos)
            return p.value, self.opt_ann()
        ps = self.comma_list(")", param)
        ret, group = None, []
        if not kernel and (self.at_op("->") or (self.at_op("-") and self.toks[self.i + 1].kind == "op"
                                                 and self.toks[self.i + 1].value == ">")):
            self.arrow()
            ret = self.type_expr()
        if kernel:
            if self.at("newline") and self.toks[self.i + 1].kind == "name" and self.toks[self.i + 1].value == "group":
                self.advance()  # `group` may start the next line
            if not self.at_word("group", 0):
                raise TernError(f"gpu kernel {name}: expected `group N` (the threadgroup size) before the body",
                                self.tok.pos)
            self.advance()
            if self.at_op("["):
                self.advance()
                group = self.comma_list("]", lambda: self.expect("int").value)
            else:
                group = [self.expect("int").value]
        return GpuFunc(pos, name, [p for p, _ in ps], [a for _, a in ps], ret, self.block(), kernel, group)

    def at_word(self, word, ahead):
        """`parallel`, `gpu`, `for` and `in` are ordinary names except in this statement form."""
        t = self.toks[min(self.i + ahead, len(self.toks) - 1)]
        return t.kind == "name" and t.value == word

    def par_for(self, target):
        pos = self.advance().pos  # parallel
        self.advance()  # for
        var = self.expect("name").value
        if not self.at_word("in", 0):
            raise TernError(f"expected 'in', got {self.tok.value!r}", self.tok.pos)
        self.advance()
        lo = self.expression()
        self.expect("op", "..")
        hi = self.expression()
        return ParFor(pos, var, lo, hi, self.block(), target)

    def at_reduce(self):
        """`[gpu] parallel <op> name in`: a reduction expression (parallel / gpu / ops stay ordinary names)."""
        k = 1 if self.at_word("gpu", 0) else 0
        return (self.at_word("parallel", k) and any(self.at_word(op, k + 1) for op in REDUCTIONS)
                and self.toks[min(self.i + k + 2, len(self.toks) - 1)].kind == "name" and self.at_word("in", k + 3))

    def par_reduce(self):
        target = "gpu" if self.at_word("gpu", 0) else "cpu"
        if target == "gpu":
            self.advance()
        pos = self.advance().pos  # parallel
        op = self.advance().value
        var = self.expect("name").value
        self.advance()  # in
        lo = self.expression()
        self.expect("op", "..")
        hi = self.expression()
        return ParReduce(pos, op, var, lo, hi, self.block(), target)

    def extern(self):
        pos = self.advance().pos
        framework = self.at("name", "framework")
        if framework:
            self.advance()
        lib = self.expect("str").value if (framework or self.at("str")) else None
        if not self.at_op("{"):
            return Extern(pos, lib, framework, [self.extern_fn()])
        self.advance()
        fns = []
        self.skip_newlines()
        while not self.at_op("}"):
            if self.at("eof"):
                raise TernError("unclosed '{'", pos)
            fns.append(self.extern_fn())
            self.end_statement()
        self.advance()
        return Extern(pos, lib, framework, fns)

    def extern_fn(self):
        pos = self.expect("keyword", "fn").pos
        name = self.expect("name").value
        self.expect("op", "(")
        params = []
        while not self.at_op(")"):
            p = self.expect("name").value
            if not self.at_op(":"):
                raise TernError(f"extern {name}(): parameter {p!r} needs a type (p: int)", self.tok.pos)
            self.advance()
            params.append((p, self.ffi_type()))
            if not self.at_op(")"):
                self.expect("op", ",")
        self.advance()
        ret = None
        if self.at_op("->"):
            self.advance()
            ret = self.ffi_type()
        return ExternFn(pos, name, params, ret)

    def ffi_type(self):
        """An extern declaration's type: the annotation syntax, restricted (by tern/ffi.py) to the
        scalar FFI type names; kept as its written form."""
        return show_ty(self.type_expr())

    def import_statement(self):
        t = self.advance()
        if self.depth:
            raise TernError(f"'{t.value}' is only allowed at the top level of a file", t.pos)
        path = [self.expect("name").value]
        while self.at_op("."):
            self.advance()
            path.append(self.expect("name").value)
        if t.value == "import":
            alias = None
            if self.at("name", "as"):
                self.advance()
                alias = self.expect("name").value
            return Import(t.pos, path, alias, None)
        if not self.at("name", "import"):
            raise TernError(f"expected 'import', got {self.tok.value!r}", self.tok.pos)
        self.advance()
        paren = self.at_op("(")
        if paren:
            self.advance()
            self.skip_inline_newlines()
        names = []
        while True:
            n = self.expect("name")
            local = n.value
            if self.at("name", "as"):
                self.advance()
                local = self.expect("name").value
            names.append((n.value, local, n.pos))
            if paren:
                self.skip_inline_newlines()
            if not self.at_op(","):
                break
            self.advance()
            if paren:
                self.skip_inline_newlines()
                if self.at_op(")"):
                    break
        if paren:
            self.expect("op", ")")
        return Import(t.pos, path, None, names)

    def head_expression(self):
        """An expression followed by a `{` block (an if / while / for / match header)."""
        old, self.head = self.head, True
        try:
            return self.expression()
        finally:
            self.head = old

    def if_statement(self):
        pos = self.expect("keyword", "if").pos
        cond, then, orelse = self.head_expression(), self.block(), None
        if self.at("keyword", "else"):
            self.advance()
            orelse = self.if_statement() if self.at("keyword", "if") else self.block()
        return If(pos, cond, then, orelse)

    # -- expressions
    def expression(self, level=0):
        if level == len(LEVELS):
            return self.unary()
        left = self.expression(level + 1)
        while self.at_op(*LEVELS[level]):
            op = self.advance()
            right = self.expression(level + 1)
            if LEVELS[level] is COMPARISONS and self.at_op(*COMPARISONS):
                raise TernError("comparisons don't chain; combine them with & or |", self.tok.pos)
            left = Binary(op.pos, op.value, left, right)
            if LEVELS[level] is COMPARISONS:
                break
        return left

    def unary(self):
        if self.at_op("-") or self.at("keyword", "rot"):
            t = self.advance()
            return Unary(t.pos, t.value, self.unary())
        if self.at("keyword", "spawn"):
            t = self.advance()
            call = self.postfix()
            if not isinstance(call, Call):
                raise TernError("spawn needs a call: spawn f(args)", t.pos)
            return Spawn(t.pos, call)
        from . import sup as _sup
        if _sup.at_sup_call(self):
            return _sup.parse_call(self)  # sup [gpu] f(args): a call of the std module sup
        return self.postfix()

    def postfix(self):
        expr = self.primary()
        while self.at_op("(", "[", ".", "?"):
            t = self.advance()
            if t.value == "?":
                expr = Try(t.pos, expr)
            elif t.value == "(":
                expr = Call(t.pos, expr, self.items(")"))
            elif t.value == "[":
                index = self.expression()
                if self.at_op(".."):
                    self.advance()
                    expr = Slice(t.pos, expr, index, self.expression())
                else:
                    expr = Index(t.pos, expr, index)
                self.expect("op", "]")
            elif self.at("int"):
                expr = TupleIndex(t.pos, expr, self.advance().value)
            elif self.at("float"):
                raise TernError("write (t.0).1 for a nested tuple index", self.tok.pos)
            else:
                expr = Field(t.pos, expr, self.expect("name").value)
        return expr

    def items(self, close):
        """Comma-separated expressions up to and including the closing token."""
        out = []
        while not self.at_op(close):
            out.append(self.expression())
            if not self.at_op(close):
                self.expect("op", ",")
        self.advance()
        return out

    def no_index_name(self):
        if self.tok.kind == "iname":
            raise TernError(f"{self.tok.value} is an index name (a name with '), allowed only in the brackets of a "
                            f"tensor equation (equations {{ ... }})", self.tok.pos)

    def primary(self):
        t = self.tok
        self.no_index_name()
        if t.kind == "op" and t.value == "&" and self.peek_op(1, "{"):
            from . import sup as _sup
            if not getattr(self, "in_sup", False):
                raise TernError("a superposition &{...} is only allowed in a sup fn's body or a sup call's arguments "
                                "(sup f(&{1, 2}))", t.pos)
            return _sup.parse_sup_lit(self)
        if t.kind in ("int", "float", "str"):
            self.advance()
            return Literal(t.pos, t.value)
        if t.kind == "trit":
            self.advance()
            return TritLit(t.pos, t.value)
        if t.kind == "keyword" and t.value in LOGIC_WORDS:
            self.advance()
            return LogicLit(t.pos, LOGIC_WORDS[t.value])
        if t.kind == "name" and self.at_reduce():
            return self.par_reduce()
        if (t.kind == "name" and t.value == "fused" and not self.head and self.toks[self.i + 1].kind == "op"
                and self.toks[self.i + 1].value == "{"):
            return self.fused_block()
        if t.kind == "name" and self.at_record_lit():
            return self.record_lit()
        if t.kind == "name":
            self.advance()
            return Name(t.pos, t.value)
        if self.at_op("("):
            self.advance()
            old, self.head = self.head, False
            try:
                return self.paren(t)
            finally:
                self.head = old
        if self.at_op("["):
            self.advance()
            return ListLit(t.pos, self.items("]"))
        if self.at("keyword", "match"):
            return self.match()
        raise TernError(f"unexpected {t.value if t.value is not None else t.kind!r}", t.pos)

    def fused_block(self):
        """`fused { let ...; assign(dst, v); value }` (LANGUAGE.md §31): a block expression of `let`s, `assign`
        calls and a final value, whose elementwise tensor work the compiler runs as one pass."""
        self.advance()  # fused
        old, self.head = self.head, False
        try:
            b = self.block()
        finally:
            self.head = old
        for i, s in enumerate(b.stmts):
            if isinstance(s, Let) or (isinstance(s, Call) and isinstance(s.func, Name) and s.func.name == "assign"):
                continue
            if i == len(b.stmts) - 1 and not isinstance(s, (Assign, SetIndex, LetPat, If, While, For, Return, Break,
                                                             Continue, Func, ParFor, Import)):
                continue
            raise TernError("a fused block holds `let name = ...`, `assign(dst, value)` calls and a final value",
                            s.pos)
        b.fused = True
        return b

    def paren(self, t):
        """After `(`: unit, a parenthesized expression or a tuple."""
        if self.at_op(")"):  # `()`: the unit value
            self.advance()
            return Literal(t.pos, None)
        e = self.expression()
        if self.at_op(","):  # a tuple (a, b, ...), trailing comma allowed
            items = [e]
            while self.at_op(",") and not self.peek_op(1, ")"):
                self.advance()
                items.append(self.expression())
            if self.at_op(","):
                self.advance()
            if len(items) < 2:
                raise TernError("a tuple needs at least two items: write (a, b), or (a) for grouping", t.pos)
            self.expect("op", ")")
            return TupleLit(t.pos, items)
        self.expect("op", ")")
        return e

    def match(self):
        pos = self.advance().pos
        subject = self.head_expression()
        self.expect("op", "{")
        arms = []
        self.skip_inline_newlines()
        while not self.at_op("}"):
            pat = self.pattern(general=True)
            guard = None
            if self.at("keyword", "if"):
                self.advance()
                guard = self.expression()
            arms.append(Arm(pat, self._arm_body(), guard))
            if not self.at_op("}"):
                if self.at_op(","):
                    self.advance()
                elif not self.at("newline"):
                    raise TernError("expected ',' or newline between match arms", self.tok.pos)
                self.skip_inline_newlines()
        self.advance()
        if any(a.guard is not None or not isinstance(a.pattern, tuple) for a in arms):
            return Match(pos, subject, arms, True)  # checked with the type declarations (tern/datatypes.py)
        check_exhaustive(arms, pos)
        return Match(pos, subject, arms)

    def _arm_body(self):
        self.expect("op", "=>")
        if self.at_jump():  # `_ => break`: short for `_ => { break }`
            t = self.advance()
            return Block(t.pos, [(Break if t.value == "break" else Continue)(t.pos)])
        return self.block() if self.at_op("{") else self.expression()

    def pattern(self, general=False):
        t = self.tok
        self.no_index_name()
        if general and t.kind == "name":
            self.advance()
            if not t.value[:1].isupper():
                return PVar(t.pos, t.value)
            if self.at_op("{"):  # record pattern: `P { x, y: 0, .. }`
                self.advance()
                names, pats, rest = [], [], False
                self.skip_inline_newlines()
                while not self.at_op("}"):
                    if self.at_dotdot():
                        self.skip_dotdot()
                        rest = True
                        self.skip_inline_newlines()
                        break
                    f = self.expect("name")
                    names.append(f.value)
                    if self.at_op(":"):
                        self.advance()
                        pats.append(self.pattern(general=True))
                    else:
                        pats.append(PVar(f.pos, f.value))
                    self.skip_inline_newlines()
                    if not self.at_op("}"):
                        self.expect("op", ",")
                        self.skip_inline_newlines()
                self.expect("op", "}")
                return PRecord(t.pos, t.value, names, pats, rest)
            args = []
            if self.at_op("("):
                self.advance()
                args = self.comma_list(")", lambda: self.pattern(general=True))
            return PCtor(t.pos, t.value, args)
        if general and self.at_op("("):
            self.advance()
            items = self.comma_list(")", lambda: self.pattern(general=True))
            if not items:  # `()`: matches the unit value
                return ("unit", None)
            return items[0] if len(items) == 1 else PTuple(t.pos, items)
        if t.kind == "trit":
            self.advance()
            return ("trit", t.value)
        if t.kind == "keyword" and t.value in LOGIC_WORDS:
            self.advance()
            return ("logic", LOGIC_WORDS[t.value])
        if self.at_op("_"):
            self.advance()
            return ("wild",)
        neg = self.at_op("-")
        if neg:
            self.advance()
        if self.at("int"):
            v = self.advance().value
            return ("int", -v if neg else v)
        raise TernError("match pattern must be a trit, true / false / unknown, an integer, _, a name, "
                        "a constructor, a tuple or a record", t.pos)


def check_exhaustive(arms, pos):
    kinds = {a.pattern[0] for a in arms}
    if len(kinds - {"wild"}) > 1:
        raise TernError(f"match patterns mix {' and '.join(sorted(kinds - {'wild'}))}", pos)
    if "wild" in kinds:
        return
    if kinds == {"logic"}:
        missing = {-1, 0, 1} - {a.pattern[1] for a in arms}
        if missing:
            names = ", ".join({-1: "false", 0: "unknown", 1: "true"}[m] for m in sorted(missing))
            raise TernError(f"non-exhaustive match: missing {names}", pos)
        return
    if kinds == {"trit"}:
        missing = {-1, 0, 1} - {a.pattern[1] for a in arms}
        if missing:
            names = ", ".join(f"'{'-0+'[m + 1]}'" for m in sorted(missing))
            raise TernError(f"non-exhaustive match: missing {names}", pos)
        return
    if "int" in kinds:
        raise TernError("non-exhaustive match on integers: add a _ arm", pos)


def check_jumps(prog):
    """`break` / `continue` must be statements inside a while / for body of the same function: at
    any depth of if / block / statement-level match (a match that is an expression statement or the
    whole value of a let, an assignment or a return), but not inside another expression (the
    compiled code may be holding temporaries then), not directly in a parallel body, and never
    across a function boundary."""
    def fail(s, ctx):
        kw = "break" if isinstance(s, Break) else "continue"
        msg = {None: f"'{kw}' outside a loop",
               "fn": f"'{kw}' outside a loop (it cannot leave the function to reach a loop around the call)",
               "par": f"'{kw}' cannot be used in a parallel body (every iteration runs; use if to skip "
                      f"work, or a sequential for)",
               "expr": f"'{kw}' must be a statement of the loop body (also inside if, a block, or a match "
                       f"used as a statement or as the whole value of let / = / return), not inside an expression"}
        raise TernError(msg[ctx], s.pos)

    def stmts(b, ctx):
        for s in b.stmts:
            stmt(s, ctx)

    def stmt(s, ctx):
        match s:
            case Break() | Continue():
                if ctx != "loop":
                    fail(s, ctx)
            case While(cond=cond, body=body):
                expr(cond, ctx)
                stmts(body, "loop")
            case For(lo=lo, hi=hi, body=body):
                expr(lo, ctx)
                if hi is not None:
                    expr(hi, ctx)
                stmts(body, "loop")
            case ParFor(lo=lo, hi=hi, body=body):
                expr(lo, ctx)
                expr(hi, ctx)
                stmts(body, "par")
            case Func(body=body) | GpuFunc(body=body):
                stmts(body, "fn")
            case If(cond=cond, then=then, orelse=orelse):
                expr(cond, ctx)
                stmts(then, ctx)
                if orelse is not None:
                    stmt(orelse, ctx)
            case Block():
                stmts(s, ctx)
            case Let(value=value) | Assign(value=value) | Return(value=value):
                if value is not None:
                    top(value, ctx)
            case Extern() | Import():
                pass
            case _:
                top(s, ctx)

    def top(e, ctx):  # an expression at statement level
        if isinstance(e, Match):
            expr(e.subject, ctx)
            for arm in e.arms:
                stmts(arm.body, ctx) if isinstance(arm.body, Block) else top(arm.body, ctx)
        else:
            expr(e, ctx)

    def expr(e, ctx):  # inside an expression
        inner = "expr" if ctx == "loop" else ctx
        if isinstance(e, ParReduce):
            expr(e.lo, ctx)
            expr(e.hi, ctx)
            stmts(e.body, "par")
            return
        if isinstance(e, Block):
            stmts(e, inner)
            return
        if isinstance(e, (Break, Continue)):
            fail(e, inner)
        for v in vars(e).values():
            for c in v if isinstance(v, list) else [v]:
                if isinstance(c, Arm):
                    stmts(c.body, inner) if isinstance(c.body, Block) else expr(c.body, inner)
                elif isinstance(c, Node):
                    expr(c, inner)

    stmts(prog, None)
    return prog

def returns_value(func):
    """Does fn `func` contain `return expr` (outside nested functions)? Such a function must not
    reach the end of its body: that is a runtime error in both the interpreter and compiled code
    (the compiler would otherwise have no value of the return type to give back)."""
    def go(node):
        if isinstance(node, Return) and node.value is not None:
            return True
        for v in vars(node).values():
            for c in v if isinstance(v, list) else [v]:
                c = c.body if isinstance(c, Arm) else c
                if isinstance(c, Node) and not isinstance(c, Func) and go(c):
                    return True
        return False
    return any(go(s) for s in func.body.stmts if not isinstance(s, Func))


def fell_off_msg(name):
    return f"{name}() reached the end of its body without `return`, but returns a value on other paths"


def parse(src, file=None):
    return check_jumps(Parser(src, file).program())
