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
class Field(Node):
    obj: Node
    name: str


@dataclass
class Arm:
    pattern: object  # ("trit", v) | ("logic", v) | ("int", v) | ("wild",)
    body: Node


@dataclass
class Match(Node):
    subject: Node
    arms: list


@dataclass
class Spawn(Node):
    call: "Call"  # spawn f(args): run f(args) as a new task; the value is its task handle


@dataclass
class Block(Node):
    stmts: list


@dataclass
class Let(Node):
    name: str
    value: Node


@dataclass
class Assign(Node):
    name: str
    value: Node


@dataclass
class Func(Node):
    name: str
    params: list
    body: Block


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


@dataclass
class SetIndex(Node):
    """Element assignment `obj[index] = value` (lists, ints and float vectors)."""
    obj: Node
    index: Node
    value: Node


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
class Import(Node):
    """`import a.b [as x]` (names None: binds x, default the last component, to the module) or
    `from a.b import f, g as h` (names: [(member, local name, pos)]). Top level only; resolved
    statically by tern/modules.py, which removes these nodes before the program runs."""
    path: list
    alias: str | None
    names: list | None


# --------------------------------------------------------------- parser

COMPARISONS = {"<", "<=", ">", ">=", "==", "!=", "<=>"}
LEVELS = [{"|"}, {"&"}, COMPARISONS, {"+", "-"}, {"*", "/", "%"}, {"<<", ">>"}]


class Parser:
    def __init__(self, src, file=None):
        self.toks = tokenize(src, file)
        self.i = 0
        self.depth = 0  # block nesting; imports only at depth 0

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
        if not self.at(kind, value):
            want = value or kind
            got = self.tok.value if self.tok.value is not None else self.tok.kind
            raise TernError(f"expected {want!r}, got {got!r}", self.tok.pos)
        return self.advance()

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
            stmts.append(self.statement())
            self.end_statement()
        return Block((1, 1), stmts)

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
            stmts.append(self.statement())
            self.end_statement()
        self.depth -= 1
        self.advance()
        return Block(pos, stmts)

    def statement(self):
        t = self.tok
        # `import` / `from` are contextual: keywords only when a name follows
        if t.kind == "name" and t.value in ("import", "from") and self.toks[self.i + 1].kind == "name":
            return self.import_statement()
        if self.at("keyword", "let"):
            self.advance()
            name = self.expect("name").value
            self.expect("op", "=")
            return Let(t.pos, name, self.expression())
        if self.at("keyword", "fn"):
            self.advance()
            name = self.expect("name").value
            self.expect("op", "(")
            params = []
            while not self.at_op(")"):
                params.append(self.expect("name").value)
                if not self.at_op(")"):
                    self.expect("op", ",")
            self.advance()
            return Func(t.pos, name, params, self.block())
        if self.at("keyword", "extern"):
            return self.extern()
        if self.at("keyword", "return"):
            self.advance()
            value = None if (self.at("newline") or self.at_op("}", ";") or self.at("eof")) else self.expression()
            return Return(t.pos, value)
        if self.at("keyword", "if"):
            return self.if_statement()
        if self.at("keyword", "while"):
            self.advance()
            return While(t.pos, self.expression(), self.block())
        if t.kind == "name" and self.toks[self.i + 1].kind == "op" and self.toks[self.i + 1].value == "=":
            self.i += 2
            return Assign(t.pos, t.value, self.expression())
        if self.at_word("parallel", 0) and self.at_word("for", 1):
            return self.par_for("cpu")
        if self.at_word("gpu", 0) and self.at_word("parallel", 1) and self.at_word("for", 2):
            self.advance()
            return self.par_for("gpu")
        expr = self.expression()
        if isinstance(expr, Index) and self.at_op("="):
            self.advance()
            return SetIndex(expr.pos, expr.obj, expr.index, self.expression())
        return expr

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
            params.append((p, self.expect("name").value))
            if not self.at_op(")"):
                self.expect("op", ",")
        self.advance()
        ret = None
        if self.at_op("->"):
            self.advance()
            ret = self.expect("name").value
        return ExternFn(pos, name, params, ret)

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

    def if_statement(self):
        pos = self.expect("keyword", "if").pos
        cond, then, orelse = self.expression(), self.block(), None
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
        return self.postfix()

    def postfix(self):
        expr = self.primary()
        while self.at_op("(", "[", "."):
            t = self.advance()
            if t.value == "(":
                expr = Call(t.pos, expr, self.items(")"))
            elif t.value == "[":
                expr = Index(t.pos, expr, self.expression())
                self.expect("op", "]")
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

    def primary(self):
        t = self.tok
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
        if t.kind == "name":
            self.advance()
            return Name(t.pos, t.value)
        if self.at_op("("):
            self.advance()
            e = self.expression()
            self.expect("op", ")")
            return e
        if self.at_op("["):
            self.advance()
            return ListLit(t.pos, self.items("]"))
        if self.at("keyword", "match"):
            return self.match()
        raise TernError(f"unexpected {t.value if t.value is not None else t.kind!r}", t.pos)

    def match(self):
        pos = self.advance().pos
        subject = self.expression()
        self.expect("op", "{")
        arms = []
        self.skip_inline_newlines()
        while not self.at_op("}"):
            arms.append(Arm(self.pattern(), self._arm_body()))
            if not self.at_op("}"):
                if self.at_op(","):
                    self.advance()
                elif not self.at("newline"):
                    raise TernError("expected ',' or newline between match arms", self.tok.pos)
                self.skip_inline_newlines()
        self.advance()
        check_exhaustive(arms, pos)
        return Match(pos, subject, arms)

    def _arm_body(self):
        self.expect("op", "=>")
        return self.block() if self.at_op("{") else self.expression()

    def pattern(self):
        t = self.tok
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
        raise TernError("match pattern must be a trit, true / false / unknown, an integer or _", t.pos)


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


def parse(src, file=None):
    return Parser(src, file).program()
