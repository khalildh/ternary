"""PTX module text -> a small syntax tree (module variables, functions, statements).

Names are resolved later (tern/ptxsim/decode.py) through the lexical scopes recorded here: each
statement carries the scope it appears in, and each `{ }` block in a function body opens a scope."""

import re

__all__ = ["PtxError", "parse", "Module", "Func", "Param", "Var", "Insn", "Scope"]


class PtxError(Exception):
    """A PTX program the simulator rejects: bad syntax, an unsupported instruction, or behaviour the
    PTX ISA leaves undefined (out-of-bounds or unaligned accesses, collective misuse, ...)."""


_TOKEN = re.compile(r"""
    (?P<ws>[ \t\r\f\v]+) | (?P<nl>\n) | (?P<lc>//[^\n]*) | (?P<bc>/\*.*?\*/) |
    (?P<str>"(?:[^"\\\n]|\\.)*") |
    (?P<fhex>0[fF][0-9a-fA-F]{8}\b) | (?P<dhex>0[dD][0-9a-fA-F]{16}\b) |
    (?P<flt>(?:\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)) |
    (?P<hex>0[xX][0-9a-fA-F]+U?\b) | (?P<bin>0[bB][01]+U?\b) | (?P<int>\d+U?\b) |
    (?P<id>[.%$_A-Za-z][\w$]*(?:(?:\.|::)[\w$]+)*) |
    (?P<p>[{}\[\]();,:+\-|!@<>=*/~&^])
""", re.S | re.X)


class Tok:
    __slots__ = ("kind", "text", "line", "value")

    def __init__(self, kind, text, line, value=None):
        self.kind, self.text, self.line, self.value = kind, text, line, value

    def __repr__(self):
        return f"Tok({self.kind},{self.text!r},{self.line})"


def _tokenize(text):
    out, pos, line, n = [], 0, 1, len(text)
    while pos < n:
        m = _TOKEN.match(text, pos)
        if not m:
            raise PtxError(f"PTX line {line}: unexpected character {text[pos]!r}")
        k, s = m.lastgroup, m.group()
        pos = m.end()
        if k == "nl":
            line += 1
            continue
        if k in ("ws", "lc"):
            continue
        if k == "bc":
            line += s.count("\n")
            continue
        if k == "int":
            s2 = s.rstrip("U")
            v = int(s2, 8) if len(s2) > 1 and s2[0] == "0" else int(s2)
            out.append(Tok("int", s, line, v))
        elif k == "hex":
            out.append(Tok("int", s, line, int(s.rstrip("U"), 16)))
        elif k == "bin":
            out.append(Tok("int", s, line, int(s.rstrip("U")[2:], 2)))
        elif k == "fhex":
            out.append(Tok("f32bits", s, line, int(s[2:], 16)))
        elif k == "dhex":
            out.append(Tok("f64bits", s, line, int(s[2:], 16)))
        elif k == "flt":
            out.append(Tok("float", s, line, float(s)))
        else:
            out.append(Tok(k, s, line))
    out.append(Tok("eof", "", line))
    return out


class Scope:
    __slots__ = ("parent", "names")

    def __init__(self, parent):
        self.parent, self.names = parent, {}

    def lookup(self, name):
        s = self
        while s is not None:
            d = s.names.get(name)
            if d is not None:
                return d
            s = s.parent
        return None


class Var:
    """A variable of a state space (.global .const .shared .local .param) or a register (.reg)."""
    __slots__ = ("space", "type", "name", "align", "count", "vec", "init", "line", "owner", "is_reg", "uid")

    def __init__(self, space, type_, name, align, count, vec, init, line):
        self.space, self.type, self.name, self.align = space, type_, name, align
        self.count, self.vec, self.init, self.line = count, vec, init, line
        self.owner, self.is_reg, self.uid = None, space == "reg", None

    @property
    def elem_size(self):
        return 1 if self.type == "pred" else type_bits(self.type) // 8 * self.vec

    @property
    def size(self):
        return self.elem_size * self.count


Param = Var


class Insn:
    __slots__ = ("guard", "neg", "opcode", "op", "mods", "args", "scope", "line", "text", "func", "pc", "extra")

    def __init__(self, guard, neg, opcode, args, scope, line, text):
        self.guard, self.neg, self.opcode, self.args = guard, neg, opcode, args
        parts = opcode.split(".")
        self.op = parts[0]
        self.mods = [_norm_mod(m) for m in parts[1:]]
        self.scope, self.line, self.text = scope, line, text
        self.func, self.pc, self.extra = None, None, None

    def __repr__(self):
        return f"Insn({self.text!r} line {self.line})"


def _norm_mod(m):
    # .shared::cta -> shared, .param::entry -> param; cache-eviction hints keep their text
    if "::" in m and m.split("::")[0] in ("shared", "param", "global", "local", "const"):
        return m.split("::")[0]
    return m


class Label:
    __slots__ = ("name", "line")

    def __init__(self, name, line):
        self.name, self.line = name, line


class Func:
    def __init__(self, name, kind, line):
        self.name, self.kind, self.line = name, kind, line   # kind: 'entry' | 'func'
        self.params, self.rets = [], []
        self.body = None                                    # list of Insn / Label, None for a prototype
        self.scope = None                                   # the parameters' scope
        self.reqntid = self.maxntid = None
        self.linkage = None


class Module:
    def __init__(self):
        self.version = self.target = None
        self.address_size = 64
        self.vars = {}           # module-scope variables by name
        self.funcs = {}          # name -> Func (definition preferred over prototype)
        self.scope = Scope(None)


_SPACES = ("reg", "global", "const", "shared", "local", "param", "tex", "sreg")
TYPES = {}
for _k in ("b", "u", "s"):
    for _b in (8, 16, 32, 64):
        TYPES[f"{_k}{_b}"] = (_k, _b)
for _b in (16, 32, 64):
    TYPES[f"f{_b}"] = ("f", _b)
TYPES["b128"] = ("b", 128)
TYPES["pred"] = ("p", 1)


def type_bits(t):
    return TYPES[t][1]


class _Parser:
    def __init__(self, text):
        self.toks = _tokenize(text)
        self.i = 0
        self.text = text
        self.lines = text.split("\n")

    # -- token helpers
    def peek(self, k=0):
        return self.toks[self.i + k]

    def next(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def err(self, msg, tok=None):
        tok = tok or self.peek()
        src = self.lines[tok.line - 1].strip() if 0 < tok.line <= len(self.lines) else ""
        raise PtxError(f"PTX line {tok.line}: {msg} (at {tok.text!r} in `{src}`)")

    def expect(self, text):
        t = self.next()
        if t.text != text:
            self.i -= 1
            self.err(f"expected {text!r}")
        return t

    def accept(self, text):
        if self.peek().text == text:
            self.i += 1
            return True
        return False

    def skip_line(self, line):
        while self.peek().kind != "eof" and self.peek().line == line:
            self.i += 1

    def int_const(self):
        neg = self.accept("-")
        t = self.next()
        if t.kind != "int":
            self.i -= 1
            self.err("expected an integer")
        return -t.value if neg else t.value

    # -- module
    def module(self):
        m = Module()
        self.mod = m
        while self.peek().kind != "eof":
            t = self.peek()
            s = t.text
            if s == ".version":
                self.next()
                v = self.next()
                m.version = v.text
            elif s == ".target":
                self.next()
                tg = [self.next().text]
                while self.accept(","):
                    tg.append(self.next().text)
                m.target = tg
            elif s == ".address_size":
                self.next()
                m.address_size = self.int_const()
                if m.address_size != 64:
                    self.err(".address_size 32 is not supported (only 64)", t)
            elif s in (".file", ".loc", ".section"):
                self.next()
                if s == ".section":
                    self.skip_braces()
                else:
                    self.skip_line(t.line)
            elif s == ".pragma":
                self.next()
                self.next()
                self.expect(";")
            elif s in (".visible", ".extern", ".weak", ".common", ".entry", ".func"):
                link = None
                while self.peek().text in (".visible", ".extern", ".weak", ".common"):
                    link = self.next().text
                if self.peek().text in (".entry", ".func"):
                    self.function(m, link)
                else:
                    for v in self.var_decl(link):
                        m.scope.names[v.name] = v
                        m.vars[v.name] = v
            elif s in (".global", ".const", ".shared", ".local"):
                for v in self.var_decl(None):
                    if v.name in m.vars:
                        self.err(f"duplicate variable {v.name}", t)
                    m.scope.names[v.name] = v
                    m.vars[v.name] = v
            else:
                self.err("unexpected token at module scope")
        return m

    def skip_braces(self):
        while self.peek().text != "{":
            self.next()
        depth = 0
        while True:
            t = self.next()
            if t.text == "{":
                depth += 1
            elif t.text == "}":
                depth -= 1
                if depth == 0:
                    return
            elif t.kind == "eof":
                self.err("unterminated section")

    # -- declarations
    def var_decl(self, link, end=";"):
        """.space [.align N] [.v2|.v4] .type name[<N>|[N]...] [= init] {, name...} ;"""
        t0 = self.next()
        space = t0.text[1:]
        if space not in _SPACES:
            self.err("expected a state space", t0)
        align, vec, ty = None, 1, None
        while True:
            s = self.peek().text
            if s == ".align":
                self.next()
                align = self.int_const()
            elif s in (".v2", ".v4", ".v8"):
                self.next()
                vec = int(s[2:])
            elif s.startswith(".") and s[1:] in TYPES:
                self.next()
                ty = s[1:]
            elif s in (".ptr", ".global", ".shared", ".local", ".const", ".attribute"):
                self.next()   # .ptr attributes of kernel params: informative only
            else:
                break
        if ty is None:
            self.err("expected a type in a declaration")
        out = []
        while True:
            nt = self.next()
            if nt.kind != "id":
                self.i -= 1
                self.err("expected a name")
            count, names = 1, [nt.text]
            if self.accept("<"):
                k = self.int_const()
                self.expect(">")
                names = [f"{nt.text}{j}" for j in range(k)]
            dims = []
            while self.accept("["):
                if self.accept("]"):
                    dims.append(None)
                    continue
                dims.append(self.int_const())
                self.expect("]")
            for d in dims:
                count *= (d if d is not None else 0)
            init = None
            if self.accept("="):
                init = self.initializer()
                if dims and None in dims:
                    count = len(_flatten(init)) // vec if vec else len(_flatten(init))
            for nm in names:
                v = Var(space, ty, nm, align, count, vec, init, nt.line)
                v.owner = None
                out.append(v)
            if end is None or not self.accept(","):
                break
        if end:
            self.expect(end)
        return out

    def initializer(self):
        if self.accept("{"):
            items = []
            if not self.accept("}"):
                while True:
                    items.append(self.initializer())
                    if self.accept("}"):
                        break
                    self.expect(",")
            return items
        neg = self.accept("-")
        t = self.next()
        if t.kind == "int":
            return ("int", -t.value if neg else t.value)
        if t.kind in ("f32bits", "f64bits"):
            return (t.kind, t.value)
        if t.kind == "float":
            return ("float", -t.value if neg else t.value)
        if t.kind == "id":
            return ("name", t.text)
        self.i -= 1
        self.err("bad initializer")

    def param_list(self, f):
        out = []
        self.expect("(")
        if self.accept(")"):
            return out
        while True:
            t = self.peek()
            if t.text not in (".param", ".reg"):
                self.err("expected .param or .reg")
            out.extend(self.var_decl(None, end=None))
            if self.accept(")"):
                return out
            self.expect(",")

    def function(self, m, link):
        kt = self.next()
        kind = kt.text[1:]
        rets = []
        if kind == "func" and self.peek().text == "(":
            rets = self.param_list(None)
        nt = self.next()
        if nt.kind != "id":
            self.i -= 1
            self.err("expected a function name")
        f = Func(nt.text, kind, nt.line)
        f.linkage = link
        f.rets = rets
        if self.peek().text == "(":
            f.params = self.param_list(f)
        f.scope = Scope(m.scope)
        for p in f.rets + f.params:
            p.owner = f
            f.scope.names[p.name] = p
        while self.peek().text.startswith(".") and self.peek().text != ".":
            d = self.next().text
            if d in (".reqntid", ".maxntid"):
                dims = [self.int_const()]
                while self.accept(","):
                    dims.append(self.int_const())
                setattr(f, d[1:], tuple(dims) + (1,) * (3 - len(dims)))
            elif d in (".minnctapersm", ".maxnctapersm", ".maxnreg", ".explicitcluster"):
                if self.peek().kind == "int":
                    self.int_const()
            elif d in (".noreturn", ".abi_preserve", ".abi_preserve_control"):
                pass
            elif d == ".pragma":
                self.next()
                self.expect(";")
            else:
                self.i -= 1
                self.err("unknown function directive")
        if self.accept(";"):
            if f.name not in m.funcs:
                m.funcs[f.name] = f
            return
        self.expect("{")
        f.body = []
        self.body(f, f.scope)
        old = m.funcs.get(f.name)
        if old is not None and old.body is not None:
            self.err(f"function {f.name} defined twice", nt)
        m.funcs[f.name] = f
        m.scope.names.setdefault(f.name, f)

    def body(self, f, scope):
        """Statements up to the matching `}`."""
        while True:
            t = self.peek()
            s = t.text
            if s == "}":
                self.next()
                return
            if t.kind == "eof":
                self.err("unterminated function body")
            if s == "{":
                self.next()
                self.body(f, Scope(scope))
                continue
            if s in (".reg", ".local", ".shared", ".param", ".const", ".global"):
                for v in self.var_decl(None):
                    if v.name in scope.names:
                        self.err(f"duplicate declaration of {v.name}", t)
                    v.owner = f
                    scope.names[v.name] = v
                continue
            if s in (".pragma",):
                self.next()
                self.next()
                self.expect(";")
                continue
            if s in (".loc", ".file"):
                self.next()
                self.skip_line(t.line)
                continue
            if t.kind == "id" and self.peek(1).text == ":" and not s.startswith("."):
                self.next()
                self.next()
                f.body.append(Label(s, t.line))
                continue
            f.body.append(self.instruction(scope))

    # -- instructions
    def instruction(self, scope):
        t0 = self.peek()
        guard, neg = None, False
        if self.accept("@"):
            neg = self.accept("!")
            g = self.next()
            if g.kind != "id":
                self.err("expected a predicate after @", g)
            guard = g.text
        op = self.next()
        if op.kind != "id" or op.text.startswith("."):
            self.i -= 1
            self.err("expected an instruction")
        args = []
        if not self.accept(";"):
            while True:
                args.append(self.operand())
                if self.accept(";"):
                    break
                self.expect(",")
        line = t0.line
        src = self.lines[line - 1].strip() if 0 < line <= len(self.lines) else op.text
        if src.count(";") > 1 or "//" in src:
            src = (("@!" if neg else "@") + guard + " " if guard else "") + op.text + " " + \
                ", ".join(_fmt(a) for a in args)
        return Insn(guard, neg, op.text, args, scope, line, src.rstrip(";").strip())

    def operand(self):
        t = self.peek()
        s = t.text
        if s == "{":
            self.next()
            items = []
            while True:
                it = self.next()
                if it.kind != "id":
                    self.i -= 1
                    self.err("expected a register in a vector operand")
                items.append(it.text)
                if self.accept("}"):
                    return ("vec", items)
                self.expect(",")
        if s == "[":
            self.next()
            base, off = None, 0
            tt = self.peek()
            if tt.kind == "id":
                base = self.next().text
            elif tt.kind == "int":
                off = self.next().value
            else:
                self.err("bad address")
            while self.peek().text in ("+", "-"):
                sign = -1 if self.next().text == "-" else 1
                off += sign * self.int_const()
            self.expect("]")
            return ("addr", base, off)
        if s == "(":
            self.next()
            items = []
            if not self.accept(")"):
                while True:
                    items.append(self.operand())
                    if self.accept(")"):
                        break
                    self.expect(",")
            return ("list", items)
        if s == "!":
            self.next()
            it = self.next()
            return ("not", it.text)
        if s == "-":
            self.next()
            it = self.next()
            if it.kind == "int":
                return ("imm", "int", -it.value)
            if it.kind == "float":
                return ("imm", "float", -it.value)
            if it.kind in ("f32bits", "f64bits"):
                return ("imm", it.kind, it.value, True)
            self.i -= 1
            self.err("bad negative operand")
        if t.kind == "int":
            self.next()
            return ("imm", "int", t.value)
        if t.kind in ("f32bits", "f64bits", "float"):
            self.next()
            return ("imm", t.kind, t.value)
        if t.kind == "id":
            self.next()
            if self.accept("|"):
                b = self.next()
                return ("pair", s, b.text)
            if self.peek().text in ("+", "-") and self.peek(1).kind == "int":
                off = 0
                while self.peek().text in ("+", "-") and self.peek(1).kind == "int":
                    sign = -1 if self.next().text == "-" else 1
                    off += sign * self.next().value
                return ("name", s, off)
            return ("name", s, 0)
        self.err("bad operand")


def _fmt(a):
    k = a[0]
    if k == "name":
        return a[1] + (f"+{a[2]}" if a[2] else "")
    if k == "imm":
        return str(a[2]) if a[1] != "f32bits" else f"0f{a[2]:08X}"
    if k == "vec":
        return "{" + ", ".join(a[1]) + "}"
    if k == "addr":
        return "[" + (a[1] or "") + (f"+{a[2]}" if a[2] and a[1] else (str(a[2]) if not a[1] else "")) + "]"
    if k == "not":
        return "!" + a[1]
    if k == "pair":
        return a[1] + "|" + a[2]
    if k == "list":
        return "(" + ", ".join(_fmt(x) for x in a[1]) + ")"
    return str(a)


def _flatten(x):
    if isinstance(x, list):
        out = []
        for y in x:
            out.extend(_flatten(y))
        return out
    return [x]


def flatten_init(x):
    return _flatten(x)


def parse(text):
    return _Parser(text).module()
