"""Type-directed random generator of well-typed, terminating tern programs.

A program is built as a small tree (Stmt / Expr nodes that know their tern type), rendered to
source text by `render`. The tree is what the minimizer (tern/fuzz/minimize.py) shrinks:
statements can be deleted or unwrapped and every expression can be replaced by a simpler one
of the same type.

Guarantees, by construction:
- well-typed for the compiler's checker (each expression is generated for a requested type);
- termination: `while` loops only count a private counter up to a small constant, recursion
  only through a depth parameter that decreases to 0, and functions only call functions
  defined before them; a cost budget bounds the total work;
- runtime errors are rare (divisors are made nonzero with `(b | 1)`, indices are wrapped
  into range by `fz_idx`) unless the `errors` feature asks for them.

Every feature has a flag (FEATURES) so a failure can be bisected to a feature.
"""

import random

FEATURES = {
    "int": "int arithmetic incl. INT_MAX edges, wraparound, balanced / and %, shifts, & | rot",
    "logic": "trit and logic values, Kleene ops, comparisons, <=>",
    "float": "float arithmetic and conversions",
    "control": "if / else, bounded while loops, match on ints / trits / logic",
    "funcs": "top-level functions, calls",
    "recursion": "recursive functions with a bounded depth parameter",
    "closures": "nested functions capturing and mutating variables, function values",
    "generics": "generic helpers (id, twice, compose, pick) used at several types",
    "lists": "lists: literals, push, index, element assignment, len",
    "strings": "strings: concat, compare, str, format, len, bytes, tern()",
    "tvec": "trit vectors: tvec, tvec_of, & | - rot, count, all/any, int",
    "numbers": "tfloat / rational / decimal arithmetic and conversions",
    "types": "records, sum types, generic box, tuples, match with guards",
    "option": "Option / Result and their prelude helpers",
    "parallel": "parallel for / parallel sum, min, max, all, any",
    "tasks": "spawn / join, channels",
    "for": "for i in lo..hi, for x in list / str / tvec, for (k, v) in pairs, break, continue",
    "maps": "maps and sets: map_of, map_set, map_get(_or), map_has, map_remove, set_add, items",
    "try": "the ? operator on Result / Option inside functions returning them",
    "errors": "allow runtime errors (division by zero, bad index, unknown condition)",
}
DEFAULT_OFF = {"errors", "tasks"}
DEFAULT = [f for f in FEATURES if f not in DEFAULT_OFF]

# Known, already-reported mismatches the generator can steer around (--avoid), so a campaign
# keeps finding new bugs instead of rediscovering these. See tests/test_fuzz_findings.py.
KNOWN = {
    "int-big-float": "int(x) of a float >= 2^127: compiled saturates (clamp the argument)",
    "nan-compare": "the interpreter compares nan as equal to everything (nan == nan is true); compiled is IEEE (keep products finite)",
}

INT_MAX = (3**40 - 1) // 2

# ---- types: "int" "float" "trit" "logic" "str" "tfloat" "rational" "decimal" "FzP" "FzS",
# ("list", T), ("tvec", n), ("opt", T), ("res", T), ("box", T), ("tup", (A, B)), ("fn", (P...), R)

SCALARS = ("int", "float", "trit", "logic")
NUMS = ("tfloat", "rational", "decimal")
STRABLE = {"int", "float", "trit", "logic", "str", "tfloat", "rational", "decimal"}
ORDERED = {"int", "float", "trit", "str", "tfloat", "rational", "decimal"}


def is_printable(t):
    if isinstance(t, tuple):
        if t[0] in ("list", "fn", "map", "set"):
            return False
        if t[0] == "tvec":
            return True
        if t[0] == "tup":
            return all(is_printable(x) for x in t[1])
        return is_printable(t[1])
    return True


def has_eq(t):
    if isinstance(t, tuple):
        if t[0] in ("list", "fn", "map", "set"):
            return False
        if t[0] == "tvec":
            return True
        if t[0] == "tup":
            return all(has_eq(x) for x in t[1])
        return has_eq(t[1])
    return True


# ---- tree


class Expr:
    """parts: str and Expr pieces concatenated; ty: its tern type."""
    __slots__ = ("ty", "parts")

    def __init__(self, ty, *parts):
        self.ty = ty
        self.parts = list(parts)

    def render(self):
        return "".join(p if isinstance(p, str) else p.render() for p in self.parts)

    def kids(self):
        return [p for p in self.parts if isinstance(p, Expr)]


class Stmt:
    """kind: line | if | while | fn | block-ish; parts: header pieces; blocks: nested bodies.

    line:  parts rendered as one line
    if:    "if" parts "{" blocks[0] ["} else {" blocks[1]] "}"
    while: let <var> = 0 / while <var> < <bound> { blocks[0]; <var> = <var> + 1 }
    open:  parts + " {" / blocks[0] / "}"   (fn definitions, parallel for)
    fixed: never deleted by the minimizer (recursion guards, returns)
    """
    __slots__ = ("kind", "parts", "blocks", "fixed", "var", "bound")

    def __init__(self, kind, parts=(), blocks=(), fixed=False, var=None, bound=None):
        self.kind = kind
        self.parts = list(parts)
        self.blocks = [list(b) for b in blocks]
        self.fixed = fixed
        self.var = var
        self.bound = bound

    def exprs(self):
        return [p for p in self.parts if isinstance(p, Expr)]


def _line(parts):
    return "".join(p if isinstance(p, str) else p.render() for p in parts)


def render_block(stmts, ind, out):
    for s in stmts:
        pad = "    " * ind
        if s.kind == "line":
            out.append(pad + _line(s.parts))
        elif s.kind == "if":
            out.append(pad + "if " + _line(s.parts) + " {")
            render_block(s.blocks[0], ind + 1, out)
            if len(s.blocks) > 1:
                out.append(pad + "} else {")
                render_block(s.blocks[1], ind + 1, out)
            out.append(pad + "}")
        elif s.kind == "while":
            out.append(f"{pad}let {s.var} = 0")
            out.append(f"{pad}while {s.var} < {s.bound} {{")
            render_block(s.blocks[0], ind + 1, out)
            out.append(f"{pad}    {s.var} = {s.var} + 1")
            out.append(pad + "}")
        elif s.kind == "open":
            out.append(pad + _line(s.parts) + " {")
            render_block(s.blocks[0], ind + 1, out)
            out.append(pad + "}")
        else:
            raise ValueError(s.kind)


def render(prog):
    out = []
    render_block(prog, 0, out)
    return "\n".join(out) + "\n"


# ---- prelude

PRELUDE = {
    "fz_idx": "fn fz_idx(i, n) {\n    let r = i % n\n    if r < 0 { r = r + n }\n    return r\n}",
    "fz_sbyte": "fn fz_sbyte(s, i) {\n    if len(s) == 0 { return -1 }\n    return s[fz_idx(i, len(s))]\n}",
    "fz_id": "fn fz_id(x) { return x }",
    "fz_cap": "fn fz_cap(s) {\n    if len(s) > 60 { return substr(s, 0, 60) }\n    return s\n}",
    "fz_fmul": "fn fz_fmul(a, b) {\n    let p = a * b\n    if abs(p) < 1" + "0" * 100 + ".0 { return p }\n    return 1.0\n}",
    "fz_fint": "fn fz_fint(x) {\n    if x != x { return 0 }\n    return int(min(max(x, (0.0 - 1000000000000000.0)), 1000000000000000.0))\n}",
    "fz_twice": "fn fz_twice(f, x) { return f(f(x)) }",
    "fz_compose": "fn fz_compose(f, g) {\n    fn fz_h(x) { return f(g(x)) }\n    return fz_h\n}",
    "fz_pick": "fn fz_pick(c, a, b) {\n    if c { return a }\n    return b\n}",
    "fz_swap": "fn fz_swap(p) { return (p.1, p.0) }",
    "fz_types": "type FzP = { a: int, b: trit, c: str }\ntype FzS = SA(int) | SB(int, logic) | SC\ntype FzBox[t] = FzB(t)",
}
PRELUDE_DEPS = {"fz_sbyte": ["fz_idx"]}


# ---- generator


class Var:
    __slots__ = ("name", "ty", "assignable")

    def __init__(self, name, ty, assignable=True):
        self.name, self.ty, self.assignable = name, ty, assignable


class Func:
    __slots__ = ("name", "params", "ret", "cost", "pure")

    def __init__(self, name, params, ret, cost, pure):
        self.name, self.params, self.ret, self.cost, self.pure = name, tuple(params), ret, cost, pure


class Scope:
    def __init__(self, parent=None, barrier=False, root=False):
        self.parent = parent
        self.vars = []
        self.barrier = barrier  # a pure function body: outer variables are invisible
        self.root = root        # a parallel body: outer variables are read-only

    def writable(self):
        s, out = self, []
        while s is not None:
            out.extend(v for v in s.vars if v.assignable)
            if s.barrier or s.root:
                break
            s = s.parent
        return out

    def all(self):
        s, out = self, []
        while s is not None:
            out.extend(s.vars)
            if s.barrier:
                break
            s = s.parent
        return out


class Gen:
    def __init__(self, seed, features=None, size=40, budget=30000, avoid=()):
        self.avoid = set(avoid)
        if self.avoid - set(KNOWN):
            raise ValueError(f"unknown --avoid names: {sorted(self.avoid - set(KNOWN))}")
        self.rng = random.Random(seed)
        self.f = set(DEFAULT if features is None else features)
        unknown = self.f - set(FEATURES)
        if unknown:
            raise ValueError(f"unknown features: {sorted(unknown)}")
        self.size = size
        self.budget = budget
        self.n = 0
        self.funcs = []
        self.used_prelude = set()
        self.depth = 0
        self.mult = 1        # how many times the current statement runs per enclosing call
        self.pure = False    # generating code for a parallel body / pure function
        self.in_fn = None    # the function being generated (for recursion), or None
        self.ret_ty = None   # its return type (early returns), None in nested closures
        self.loop = None     # innermost loop kind for break / continue: "for", "while" or None
        self.types = sorted(self.value_types(), key=repr)

    # -- helpers
    def fresh(self, p):
        self.n += 1
        return f"{p}{self.n}"

    def has(self, *fs):
        return all(x in self.f for x in fs)

    def chance(self, p):
        return self.rng.random() < p

    def use(self, name):
        for d in PRELUDE_DEPS.get(name, []):
            self.used_prelude.add(d)
        self.used_prelude.add(name)
        return name

    def spend(self, c):
        self.budget -= c * self.mult
        return self.budget > 0

    def value_types(self):
        ts = {"int"}
        if self.has("logic"):
            ts |= {"trit", "logic"}
        if self.has("float"):
            ts.add("float")
        if self.has("strings"):
            ts.add("str")
        if self.has("numbers"):
            ts |= set(NUMS)
        if self.has("tvec"):
            ts.add(("tvec", 3))
        if self.has("lists"):
            ts.add(("list", "int"))
        if self.has("types"):
            ts |= {"FzP", "FzS", ("box", "int")}
        if self.has("option"):
            ts |= {("opt", "int"), ("res", "int")}
        if self.has("maps"):
            ts |= {("map", "int", "int"), ("set", "int")}
            if self.has("strings"):
                ts |= {("map", "str", "int"), ("set", "str")}
        return ts

    def pick_type(self, printable=False, scalar=False):
        if scalar or self.pure:
            ts = [t for t in self.types if t in SCALARS]
        else:
            ts = self.types
        if printable:
            ts = [t for t in ts if is_printable(t)]
        t = self.rng.choice(ts)
        if self.chance(0.08) and not (scalar or self.pure):
            # occasional compound types
            opts = []
            if self.has("lists"):
                opts += [("list", self.rng.choice(["int", "int", "str" if self.has("strings") else "int",
                                                   "float" if self.has("float") else "int"]))]
            if self.has("types"):
                opts += [("tup", ("int", "str" if self.has("strings") else "int")), ("box", "FzS")]
            if self.has("option"):
                opts += [("opt", "FzS" if self.has("types") else "int")]
            if self.has("tvec"):
                opts += [("tvec", 40)]
            opts = [o for o in opts if not printable or is_printable(o)]
            if opts:
                t = self.rng.choice(opts)
        return t

    def vars_of(self, scope, ty, assignable=False):
        return [v for v in scope.all() if v.ty == ty and (v.assignable or not assignable)]

    # ---- literals
    def int_lit(self):
        r = self.rng.random()
        if r < 0.25:
            v = self.rng.choice([0, 1, 2, 3, 4, 5, 7, 9, 13, 27, 40, 81, 100, 243, 1000, 4096])
        elif r < 0.45 and self.has("int"):
            e = self.rng.choice(["INT_MAX", "INT_MAX", "(INT_MAX - 1)", "(INT_MAX / 2)", "(INT_MAX / 3)"])
            return Expr("int", e if self.chance(0.6) else f"(0 - {e})")
        elif r < 0.55 and self.has("int"):
            v = self.rng.choice([3**k for k in range(1, 40)] + [(3**k - 1) // 2 for k in range(1, 40)])
        elif r < 0.62 and self.has("int"):
            ds = "".join(self.rng.choice("+-0") for _ in range(self.rng.randint(1, 12)))
            return Expr("int", "0t+" + ds)
        else:
            v = self.rng.randint(0, 10**self.rng.randint(1, 18))
        if self.chance(0.4):
            return Expr("int", f"(0 - {v})")
        return Expr("int", str(v))

    def float_lit(self):
        v = self.rng.choice(["0.0", "0.5", "1.0", "1.5", "2.25", "3.0", "0.1", "0.2", "0.3", "100.0", "1000.125",
                             "123456789.0", "0.001", "7.75", "1048576.0", "9007199254740993.0"])
        if self.chance(0.3):
            return Expr("float", f"(0.0 - {v})")
        return Expr("float", v)

    def str_lit(self):
        n = self.rng.randint(0, 5)
        s = "".join(self.rng.choice("abcxyz AZ09-_.") for _ in range(n))
        if self.chance(0.05):
            s += "\\t"
        return Expr("str", f'"{s}"')

    def simplest(self, ty):
        """The simplest expression of type ty (for the minimizer), or None."""
        simple = {"int": "0", "float": "0.0", "trit": "'0'", "logic": "true", "str": '""',
                  "tfloat": "tfloat(0)", "rational": "rational(0)", "decimal": "decimal(0)",
                  "FzP": 'FzP { a: 0, b: \'0\', c: "" }', "FzS": "SC"}
        if ty in simple:
            return Expr(ty, simple[ty])
        if isinstance(ty, tuple):
            k = ty[0]
            if k == "tvec":
                return Expr(ty, f"tvec_zeros({ty[1]})")
            if k in ("list", "opt", "res", "box"):
                inner = self.simplest(ty[1])
                if inner is None:
                    return None
                return Expr(ty, {"list": "[", "opt": "Some(", "res": "Ok(", "box": "FzB("}[k], inner,
                            "]" if k == "list" else ")")
            if k == "tup":
                a, b = (self.simplest(x) for x in ty[1])
                if a is None or b is None:
                    return None
                return Expr(ty, "(", a, ", ", b, ")")
        return None

    # ---- expressions
    def expr(self, scope, ty, d=0):
        """A random expression of type ty."""
        if d > 3 or (d > 1 and self.chance(0.4)):
            return self.leaf(scope, ty)
        prods = self.productions(scope, ty, d)
        if not prods:
            return self.leaf(scope, ty)
        weights = [w for w, _ in prods]
        _, fn = self.rng.choices(prods, weights)[0]
        e = fn()
        return e if e is not None else self.leaf(scope, ty)

    def leaf(self, scope, ty):
        vs = self.vars_of(scope, ty)
        if vs and self.chance(0.7):
            return Expr(ty, self.rng.choice(vs).name)
        return self.literal(scope, ty)

    def literal(self, scope, ty):
        rng = self.rng
        if ty == "int":
            return self.int_lit()
        if ty == "float":
            return self.float_lit()
        if ty == "trit":
            return Expr(ty, rng.choice(["'-'", "'0'", "'+'"]))
        if ty == "logic":
            return Expr(ty, rng.choice(["true", "false", "unknown"]))
        if ty == "str":
            return self.str_lit()
        if ty in NUMS:
            r = rng.random()
            if r < 0.4:
                return Expr(ty, f"{ty}(", self.int_lit(), ")")
            if ty == "rational" and r < 0.7:
                return Expr(ty, f"rational({rng.randint(-50, 50)}, {rng.choice([1, 2, 3, 6, 7, -9, 10])})")
            txt = rng.choice(["1.5", "-0.25", "0.1", "3", "1/3", "2e3", "-7.125", "0t+.-", "100"])
            if ty == "rational" and "t" in txt:
                txt = "5/9"
            if ty != "rational" and "/" in txt:
                txt = "0.3"
            if ty == "rational" and "e" in txt:
                txt = "2000"
            return Expr(ty, f'{ty}("{txt}")')
        if ty == "FzP":
            return Expr(ty, "FzP { a: ", self.leaf(scope, "int"), ", b: ", self.leaf(scope, "trit"), ", c: ",
                        self.leaf(scope, "str"), " }")
        if ty == "FzS":
            k = rng.randint(0, 2)
            if k == 0:
                return Expr(ty, "SA(", self.leaf(scope, "int"), ")")
            if k == 1:
                return Expr(ty, "SB(", self.leaf(scope, "int"), ", ", self.leaf(scope, "logic"), ")")
            return Expr(ty, "SC")
        if isinstance(ty, tuple):
            k = ty[0]
            if k == "tvec":
                if ty[1] == 40:
                    return Expr(ty, "tvec_of(", self.leaf(scope, "int"), ")")
                return Expr(ty, "tvec([" + ", ".join(rng.choice(["'-'", "'0'", "'+'"]) for _ in range(ty[1])) + "])")
            if k == "list":
                items = [self.leaf(scope, ty[1]) for _ in range(rng.randint(1, 4))]
                parts = ["["]
                for i, it in enumerate(items):
                    if i:
                        parts.append(", ")
                    parts.append(it)
                parts.append("]")
                return Expr(ty, *parts)
            if k in ("map", "set"):
                parts = ["map_of([" if k == "map" else "set_of(["]
                for i in range(rng.randint(1, 3)):
                    if i:
                        parts.append(", ")
                    if k == "map":
                        parts += ["(", self.key_expr(scope, ty[1]), ", ", self.leaf(scope, ty[2]), ")"]
                    else:
                        parts.append(self.key_expr(scope, ty[1]))
                parts.append("])")
                return Expr(ty, *parts)
            if k == "opt":
                return Expr(ty, "Some(", self.leaf(scope, ty[1]), ")")
            if k == "res":
                return Expr(ty, "Ok(", self.leaf(scope, ty[1]), ")")
            if k == "box":
                return Expr(ty, "FzB(", self.leaf(scope, ty[1]), ")")
            if k == "tup":
                return Expr(ty, "(", self.leaf(scope, ty[1][0]), ", ", self.leaf(scope, ty[1][1]), ")")
            if k == "fn":
                fs = [f for f in self.funcs if (f.params, f.ret) == (ty[1], ty[2]) and not f.name.startswith("rec")]
                if fs:
                    return Expr(ty, self.rng.choice(fs).name)
        raise ValueError(f"no literal for {ty}")

    def bin(self, ty, a, op, b):
        return Expr(ty, "(", a, f" {op} ", b, ")")

    def nonzero_int(self, scope, d):
        if self.has("errors") and self.chance(0.02):
            return self.expr(scope, "int", d + 1)
        if self.chance(0.4):
            return Expr("int", str(self.rng.choice([1, 2, 3, 4, 5, 7, 9, 10, 27, 1000, 4096, 3**20])))
        return Expr("int", "(", self.expr(scope, "int", d + 1), " | 1)")

    def index_into(self, scope, coll, d):
        """A valid index expression into coll (a list / tvec / str expression rendered once)."""
        if self.has("errors") and self.chance(0.02):
            return self.expr(scope, "int", d + 1)
        return Expr("int", self.use("fz_idx") + "(", self.expr(scope, "int", d + 1), ", len(", coll, "))")

    def call_options(self, scope, ty, d):
        out = []
        for f in self.funcs:
            if f.ret != ty or (self.pure and not f.pure):
                continue
            if self.budget - f.cost * self.mult < 0:
                continue
            out.append(f)
        return out

    def call(self, scope, f, d):
        self.spend(f.cost)
        parts = [f.name + "("]
        for i, p in enumerate(f.params):
            if i:
                parts.append(", ")
            if i == 0 and f.name.startswith("rec"):
                parts.append(Expr("int", str(self.rng.randint(0, 5))))
            else:
                parts.append(self.expr(scope, p, d + 1))
        parts.append(")")
        return Expr(f.ret, *parts)

    def productions(self, scope, ty, d):
        rng = self.rng
        P = []
        E = lambda t: self.expr(scope, t, d + 1)  # noqa: E731

        def add(w, fn, *need):
            if all(self.has(n) for n in need):
                P.append((w, fn))

        # generic productions available at every type
        add(1, lambda: self.match_expr(scope, ty, d), "control")
        fs = self.call_options(scope, ty, d)
        if fs and self.has("funcs"):
            P.append((3, lambda: self.call(scope, rng.choice(fs), d)))
        fvars = [v for v in scope.all() if isinstance(v.ty, tuple) and v.ty[0] == "fn" and v.ty[2] == ty]
        if fvars and not self.pure:
            def fcall():
                v = rng.choice(fvars)
                parts = [v.name + "("]
                for i, p in enumerate(v.ty[1]):
                    if i:
                        parts.append(", ")
                    parts.append(E(p))
                parts.append(")")
                return Expr(ty, *parts)
            P.append((2, fcall))
        if not self.pure and self.has("generics"):
            add(1, lambda: Expr(ty, self.use("fz_id") + "(", E(ty), ")"))
            add(1, lambda: Expr(ty, self.use("fz_pick") + "(", self.cond(scope, d + 1), ", ", E(ty), ", ", E(ty), ")"))
            endo = [f for f in self.funcs if f.params == (ty,) and f.ret == ty and f.cost * 4 * self.mult < self.budget
                    and not f.name.startswith("rec")]  # a recursive fn's argument is its depth
            if endo:
                def twice():
                    f = rng.choice(endo)
                    self.spend(f.cost * 2)
                    return Expr(ty, self.use("fz_twice") + "(" + f.name + ", ", E(ty), ")")

                def compose():
                    f, g = rng.choice(endo), rng.choice(endo)
                    self.spend(f.cost + g.cost)
                    return Expr(ty, self.use("fz_compose") + f"({f.name}, {g.name})(", E(ty), ")")
                P.append((2, twice))
                P.append((1, compose))
            if self.has("types") and isinstance(ty, str) and ty in ("int", "str"):
                other = "str" if ty == "int" else "int"
                if other in self.types:
                    add(1, lambda: Expr(ty, self.use("fz_swap") + "((", E(other), ", ", E(ty), ")).0"))
        if self.has("types") and not self.pure:
            add(1, lambda: Expr(ty, "(", E(ty), ", ", E("int"), ").0"))
            if ty in self.types or ty == "int":
                add(1, lambda: Expr(ty, "match FzB(", E(ty), ") { FzB(q) => q }"))
        if self.has("option") and not self.pure and has_eq(ty) is not None:
            add(1, lambda: Expr(ty, "unwrap_or(", self.opt_expr(scope, ty, d + 1), ", ", E(ty), ")"))
            add(1, lambda: Expr(ty, "result_or(", self.res_expr(scope, ty, d + 1), ", ", E(ty), ")"))

        if ty == "int":
            for op in ["+", "-", "*"]:
                add(3, lambda op=op: self.bin("int", E("int"), op, E("int")))
            add(2, lambda: self.bin("int", E("int"), "/", self.nonzero_int(scope, d)), "int")
            add(2, lambda: self.bin("int", E("int"), "%", self.nonzero_int(scope, d)), "int")
            add(1, lambda: Expr("int", "(", E("int"), f" {rng.choice(['<<', '>>'])} {rng.randint(0, 42)})"), "int")
            add(1, lambda: self.bin("int", E("int"), rng.choice(["&", "|"]), E("int")), "int")
            add(1, lambda: Expr("int", "(-", E("int"), ")"))
            add(1, lambda: Expr("int", "(rot ", E("int"), ")"), "int")
            add(1, lambda: Expr("int", "abs(", E("int"), ")"))
            add(1, lambda: Expr("int", f"{rng.choice(['min', 'max'])}(", E("int"), ", ", E("int"), ")"))
            add(1, lambda: Expr("int", "int(", E("trit"), ")"), "logic")
            if "int-big-float" in self.avoid:
                add(1, lambda: Expr("int", self.use("fz_fint") + "(", E("float"), ")"), "float")
            else:
                add(1, lambda: Expr("int", "int(", E("float"), ")"), "float")
            for nt in NUMS:
                if not self.pure:
                    add(1, lambda nt=nt: Expr("int", "int(", E(nt), ")"), "numbers")
            if not self.pure:
                add(1, lambda: Expr("int", "len(", E(("list", "int")), ")"), "lists")
                add(2, lambda: self.list_index(scope, "int", d), "lists")
                add(1, lambda: Expr("int", "len(", E("str"), ")"), "strings")
                add(1, lambda: Expr("int", self.use("fz_sbyte") + "(", E("str"), ", ", E("int"), ")"), "strings")
                add(1, lambda: Expr("int", "parse_int(str(", E("int"), "))"), "strings")
                add(1, lambda: Expr("int", "tvec_int(", E(("tvec", 3)), ")"), "tvec")
                add(1, lambda: Expr("int", "tvec_int(", E(("tvec", 40)), ")"), "tvec")
                add(1, lambda: Expr("int", "tvec_count(", E(("tvec", 3)), ", ", E("trit"), ")"), "tvec", "logic")
                add(1, lambda: Expr("int", "(", E("FzP"), ").a"), "types")
                add(1, lambda: Expr("int", "len(tvec_list(", E(("tvec", 3)), "))"), "tvec")
                add(1, lambda: self.parallel_reduce(scope, "int", d), "parallel")
            else:
                ls = [v for v in scope.all() if v.ty == ("list", "int")]
                if ls:
                    def pidx():
                        v = rng.choice(ls)
                        return Expr("int", f"{v.name}[{self.use('fz_idx')}(", E("int"), f", len({v.name}))]")
                    P.append((2, pidx))
        elif ty == "float":
            for op in ["+", "-", "*"]:
                if op == "*" and "nan-compare" in self.avoid:
                    add(3, lambda: Expr("float", self.use("fz_fmul") + "(", E("float"), ", ", E("float"), ")"))
                else:
                    add(3, lambda op=op: self.bin("float", E("float"), op, E("float")))
            add(2, lambda: self.bin("float", E("float"), "/", Expr("float", rng.choice(["2.0", "3.0", "0.5", "10.0", "7.0", "(0.0 - 4.0)"]))))
            add(1, lambda: Expr("float", "(", E("float"), " / (abs(", E("float"), ") + 1.0))"))
            add(1, lambda: Expr("float", "(-", E("float"), ")"))
            add(1, lambda: Expr("float", "abs(", E("float"), ")"))
            add(1, lambda: Expr("float", f"{rng.choice(['min', 'max'])}(", E("float"), ", ", E("float"), ")"))
            add(2, lambda: Expr("float", "float(", E("int"), ")"))
            for nt in NUMS:
                if not self.pure:
                    add(1, lambda nt=nt: Expr("float", "float(", E(nt), ")"), "numbers")
            if not self.pure:
                add(1, lambda: self.list_index(scope, "float", d), "lists")
        elif ty == "trit":
            add(2, lambda: Expr("trit", "sign(", E("int"), ")"))
            for ot in sorted(ORDERED & set(self.types), key=repr):
                if not self.pure or ot in SCALARS:
                    add(1, lambda ot=ot: Expr("trit", "(", E(ot), " <=> ", E(ot), ")"))
            add(1, lambda: Expr("trit", "trit(", E("logic"), ")"))
            add(1, lambda: Expr("trit", "(-", E("trit"), ")"))
            add(1, lambda: Expr("trit", "(rot ", E("trit"), ")"))
            add(1, lambda: self.bin("trit", E("trit"), rng.choice(["&", "|"]), E("trit")))
            if not self.pure:
                def tv_get():
                    tv = E(("tvec", 3))
                    if self.chance(0.5):
                        return Expr("trit", "tvec_get(", tv, f", {rng.randint(0, 2)})")
                    return Expr("trit", "(", tv, f")[{rng.randint(0, 2)}]")
                add(1, tv_get, "tvec")
                add(1, lambda: Expr("trit", "(", E("FzP"), ").b"), "types")
                add(1, lambda: self.list_index(scope, "trit", d), "lists")
        elif ty == "logic":
            for ot in sorted(set(self.types) | {"int"}, key=repr):
                if self.pure and ot not in SCALARS:
                    continue
                if ot in ORDERED:
                    add(2, lambda ot=ot: self.bin("logic", E(ot), rng.choice(["<", "<=", ">", ">=", "==", "!="]), E(ot)))
                elif has_eq(ot) and ot != "logic":
                    add(1, lambda ot=ot: self.bin("logic", E(ot), rng.choice(["==", "!="]), E(ot)))
            add(2, lambda: self.bin("logic", E("logic"), rng.choice(["&", "|"]), E("logic")))
            add(1, lambda: self.bin("logic", E("logic"), rng.choice(["==", "!="]), E("logic")))
            add(1, lambda: Expr("logic", "(-", E("logic"), ")"))
            add(1, lambda: Expr("logic", "logic(", E("trit"), ")"))
            if not self.pure:
                add(1, lambda: Expr("logic", rng.choice(["tvec_all(", "tvec_any("]), E(("tvec", 3)), ")"), "tvec")
                add(1, lambda: Expr("logic", rng.choice(["starts_with(", "ends_with(", "contains("]), E("str"), ", ",
                                    E("str"), ")"), "strings")
                add(1, lambda: Expr("logic", rng.choice(["is_some(", "is_none("]), self.opt_expr(scope, "int", d + 1), ")"), "option")
                add(1, lambda: Expr("logic", rng.choice(["is_ok(", "is_err("]), self.res_expr(scope, "int", d + 1), ")"), "option")
                add(1, lambda: self.parallel_reduce(scope, "logic", d), "parallel")
        elif ty == "str":
            add(3, lambda: self.bin("str", E("str"), "+", E("str")))
            pt = [t for t in self.types if t in STRABLE or (isinstance(t, tuple) and t[0] == "tvec")]
            add(2, lambda: Expr("str", "str(", E(rng.choice(pt)), ")"))
            add(1, lambda: Expr("str", "format(\"{} <{}>\", ", E(rng.choice(pt)), ", ", E(rng.choice(pt)), ")"))
            add(1, lambda: Expr("str", "tern(", E("int"), ")"))
            add(1, lambda: Expr("str", "trim(", E("str"), ")"))
            add(1, lambda: Expr("str", "replace(", E("str"), f", \"{rng.choice('abxz ')}\", ", E("str"), ")"))
            add(1, lambda: Expr("str", "(", E("FzP"), ").c"), "types")
            add(1, lambda: self.list_index(scope, "str", d), "lists")
        elif ty in NUMS:
            for op in ["+", "-", "*"]:
                add(3, lambda op=op: self.bin(ty, E(ty), op, E(ty)))
            add(1, lambda: self.num_div(scope, ty, d))
            add(1, lambda: Expr(ty, "(-", E(ty), ")"))
            add(1, lambda: Expr(ty, f"{ty}(", E("int"), ")"))
            add(1, lambda: Expr(ty, f"{ty}(", E(rng.choice([t for t in NUMS if t != ty])), ")"))
            if ty != "rational":
                add(1, lambda: Expr(ty, f"{ty}(", E("float"), ")"), "float")
        elif isinstance(ty, tuple) and ty[0] == "tvec":
            add(2, lambda: Expr(ty, "(-", E(ty), ")"))
            add(1, lambda: Expr(ty, "(rot ", E(ty), ")"))
            add(2, lambda: self.bin(ty, E(ty), rng.choice(["&", "|"]), E(ty)))
            if ty[1] == 40:
                add(2, lambda: Expr(ty, "tvec_of(", E("int"), ")"))
            else:
                add(1, lambda: Expr(ty, "tvec([", E("trit"), ", ", E("trit"), ", ", E("trit"), "])"))
        elif ty == "FzP":
            add(2, lambda: Expr(ty, "FzP { a: ", E("int"), ", b: ", E("trit"), ", c: ", E("str"), " }"))
            add(2, lambda: Expr(ty, "FzP { a: ", E("int"), ", ..", E(ty), " }"))
            add(1, lambda: Expr(ty, "FzP { c: ", E("str"), ", b: ", E("trit"), ", ..", E(ty), " }"))
        elif ty == "FzS":
            add(2, lambda: Expr(ty, "SA(", E("int"), ")"))
            add(2, lambda: Expr(ty, "SB(", E("int"), ", ", E("logic"), ")"))
        elif isinstance(ty, tuple) and ty[0] == "box":
            add(2, lambda: Expr(ty, "FzB(", E(ty[1]), ")"))
        elif isinstance(ty, tuple) and ty[0] == "opt":
            add(2, lambda: self.opt_expr(scope, ty[1], d))
        elif isinstance(ty, tuple) and ty[0] == "res":
            add(2, lambda: self.res_expr(scope, ty[1], d))
        elif isinstance(ty, tuple) and ty[0] == "tup":
            add(2, lambda: Expr(ty, "(", E(ty[1][0]), ", ", E(ty[1][1]), ")"))
            if ty[1][0] == ty[1][1]:
                pass
        elif isinstance(ty, tuple) and ty[0] == "list":
            add(1, lambda: self.literal(scope, ty))
        elif isinstance(ty, tuple) and ty[0] in ("map", "set"):
            add(1, lambda: self.literal(scope, ty))
        if self.has("maps") and not self.pure:
            for mt in self.types:
                if not (isinstance(mt, tuple) and mt[0] in ("map", "set")):
                    continue
                if ty == "int":
                    add(1, lambda mt=mt: Expr("int", "len(", E(mt), ")"))
                if ty == "logic":
                    fn = "map_has(" if mt[0] == "map" else "set_has("
                    add(1, lambda mt=mt, fn=fn: Expr("logic", fn, E(mt), ", ", self.key_expr(scope, mt[1]), ")"))
                    rm = "map_remove(" if mt[0] == "map" else "set_remove("
                    add(1, lambda mt=mt, rm=rm: Expr("logic", rm, E(mt), ", ", self.key_expr(scope, mt[1]), ")"))
                if mt[0] == "map" and ty == mt[2]:
                    add(2, lambda mt=mt: Expr(ty, "map_get_or(", E(mt), ", ", self.key_expr(scope, mt[1]), ", ", E(ty), ")"))
                if mt[0] == "map" and ty == ("opt", mt[2]):
                    add(2, lambda mt=mt: Expr(ty, "map_get(", E(mt), ", ", self.key_expr(scope, mt[1]), ")"))
        if self.has("try") and not self.pure and isinstance(self.ret_ty, tuple) and self.ret_ty[0] in ("opt", "res"):
            if self.ret_ty[0] == "res":
                add(2, lambda: Expr(ty, "(", self.res_expr(scope, ty, d + 1), ")?"))
            else:
                add(2, lambda: Expr(ty, "(", self.opt_expr(scope, ty, d + 1), ")?"))
        return P

    def num_div(self, scope, ty, d):
        """a / (b * b + 1): the same b twice, so the divisor is >= 1."""
        b = self.expr(scope, ty, d + 1)
        return Expr(ty, "(", self.expr(scope, ty, d + 1), " / ((", b, " * ", b, f") + {ty}(1)))")

    def list_index(self, scope, elem, d):
        ls = [v for v in scope.all() if v.ty == ("list", elem)]
        if not ls:
            if elem not in self.types and elem != "int":
                return None
            coll = self.literal(scope, ("list", elem))
            return Expr(elem, "(", coll, f")[{self.rng.randint(0, len(coll.kids()) - 1)}]")
        v = self.rng.choice(ls)
        return Expr(elem, f"{v.name}[", self.index_into(scope, v.name, d), "]")

    def opt_expr(self, scope, t, d):
        k = self.rng.randint(0, 3)
        if k == 0:
            return Expr(("opt", t), "Some(", self.expr(scope, t, d + 1), ")")
        if k == 1:
            return Expr(("opt", t), "match ", self.cond_any(scope, d + 1), " { true => Some(", self.expr(scope, t, d + 1),
                        "), _ => None }")
        if k == 2:
            return Expr(("opt", t), "ok(", self.res_expr(scope, t, d + 1), ")")
        return Expr(("opt", t), "map_option(", self.opt_expr(scope, t, d + 1), ", " + self.use("fz_id") + ")")

    def res_expr(self, scope, t, d):
        if self.chance(0.4):
            return Expr(("res", t), "Ok(", self.expr(scope, t, d + 1), ")")
        msg = self.str_lit() if self.has("strings") else Expr("str", '"e"')
        return Expr(("res", t), "match ", self.cond_any(scope, d + 1), " { true => Ok(", self.expr(scope, t, d + 1),
                    "), _ => Err(", msg, ") }")

    def cond_any(self, scope, d):
        return self.expr(scope, "logic", d)

    def cond(self, scope, d=0):
        """A logic condition for if / while: never unknown unless the errors feature is on."""
        if self.has("errors") and self.chance(0.015):
            return self.expr(scope, "logic", d)
        ts = [t for t in self.types if t in ORDERED and (not self.pure or t in SCALARS)] or ["int"]
        ot = self.rng.choice(ts)
        e = self.bin("logic", self.expr(scope, ot, d + 1), self.rng.choice(["<", "<=", ">", ">=", "==", "!="]),
                     self.expr(scope, ot, d + 1))
        if self.chance(0.2):
            e = self.bin("logic", e, self.rng.choice(["&", "|"]), self.cond(scope, d + 1))
        return e

    def match_expr(self, scope, ty, d):
        rng = self.rng
        E = lambda t, sc=scope: self.expr(sc, t, d + 1)  # noqa: E731
        kinds = ["int"]
        if self.has("logic"):
            kinds += ["trit", "logic"]
        if self.has("types") and not self.pure:
            kinds += ["FzS", "FzS", "FzP", "tup"]
        if self.has("option") and not self.pure:
            kinds += ["opt"]
        k = rng.choice(kinds)
        arms = []
        if k == "int":
            subj = E("int")
            lits = rng.sample([0, 1, -1, 2, 3, 13, -40, 81], rng.randint(1, 3))
            for v in lits:
                arms.append((str(v), E(ty)))
            arms.append(("_", E(ty)))
        elif k == "trit":
            subj = E("trit")
            vals = ["'-'", "'0'", "'+'"]
            if rng.random() < 0.3:
                arms = [(rng.choice(vals), E(ty)), ("_", E(ty))]
            else:
                arms = [(v, E(ty)) for v in vals]
        elif k == "logic":
            subj = E("logic")
            arms = [(v, E(ty)) for v in rng.sample(["true", "false", "unknown"], 3)]
        elif k == "FzS":
            subj = E("FzS")
            inner = Scope(scope)
            x = self.fresh("m")
            inner.vars.append(Var(x, "int", False))
            y = self.fresh("m")
            inner2 = Scope(scope)
            inner2.vars += [Var(x, "int", False), Var(y, "logic", False)]
            if rng.random() < 0.6:
                guard = self.cond(inner, d + 1)
                arms.append((Expr("logic", f"SA({x}) if ", guard), E(ty, inner)))
            arms.append((f"SA({x})", E(ty, inner)))
            if rng.random() < 0.5:
                arms.append((Expr("logic", f"SB({x}, {y}) if ", self.cond(inner2, d + 1)), E(ty, inner2)))
            arms.append((f"SB({x}, {y})", E(ty, inner2)))
            arms.append(("SC" if rng.random() < 0.7 else "_", E(ty)))
        elif k == "FzP":
            subj = E("FzP")
            inner = Scope(scope)
            x = self.fresh("m")
            inner.vars.append(Var(x, "int", False))
            arms.append((Expr("logic", f"FzP {{ a: {x}, .. }} if ", self.cond(inner, d + 1)), E(ty, inner)))
            arms.append(("FzP { b: '+', .. }", E(ty)))
            arms.append(("_", E(ty)))
        elif k == "tup":
            subj = Expr(("tup", ("int", "int")), "(", E("int"), ", ", E("int"), ")")
            inner = Scope(scope)
            x = self.fresh("m")
            inner.vars.append(Var(x, "int", False))
            arms.append((f"(0, {x})", E(ty, inner)))
            arms.append((Expr("logic", f"({x}, _) if ", self.cond(inner, d + 1)), E(ty, inner)))
            arms.append(("_", E(ty)))
        else:  # opt
            subj = self.opt_expr(scope, "int", d + 1)
            inner = Scope(scope)
            x = self.fresh("m")
            inner.vars.append(Var(x, "int", False))
            if rng.random() < 0.5:
                arms.append((Expr("logic", f"Some({x}) if ", self.cond(inner, d + 1)), E(ty, inner)))
            arms.append((f"Some({x})", E(ty, inner)))
            arms.append(("None", E(ty)))
        parts = ["match ", subj, " { "]
        for i, (pat, val) in enumerate(arms):
            if i:
                parts.append(", ")
            parts.append(pat)
            parts.append(" => ")
            if ty == "int" and self.chance(0.15):
                m = self.fresh("m")
                val = Expr(ty, f"{{ let {m} = ", E("int"), f"; ({m} + ", val, ") }")
            parts.append(val)
        parts.append(" }")
        return Expr(ty, *parts)

    def parallel_reduce(self, scope, ty, d):
        if self.pure or self.in_fn is not None:
            return None
        n = self.rng.randint(0, 6)
        lo = self.rng.randint(-2, 2)
        iv = self.fresh("p")
        inner = Scope(scope)
        inner.vars.append(Var(iv, "int", False))
        saved, self.pure = self.pure, True
        try:
            if ty == "int":
                op = self.rng.choice(["sum", "sum", "min", "max"])
                if op != "sum":
                    n = max(n, 1)
                et = self.rng.choice(["int", "int", "trit"]) if op == "sum" and self.has("logic") else "int"
                body = self.expr(inner, et, d + 1)
            else:
                op = self.rng.choice(["all", "any"])
                body = self.expr(inner, "logic", d + 1)
        finally:
            self.pure = saved
        self.spend(n * 3)
        return Expr(ty, f"(parallel {op} {iv} in {lo}..{lo + n} {{ ", body, " })")

    # ---- statements
    def block(self, scope, n, mult=1):
        saved = self.mult
        self.mult *= mult
        out = []
        for _ in range(n):
            if self.budget <= 0:
                break
            out.extend(self.stmt(scope))
        self.mult = saved
        return out

    def print_stmt(self, scope):
        items = []
        for _ in range(self.rng.randint(1, 4)):
            t = self.pick_type(printable=True)
            items.append(self.expr(scope, t))
        parts = ["print("]
        for i, it in enumerate(items):
            if i:
                parts.append(", ")
            parts.append(it)
        parts.append(")")
        return Stmt("line", parts)

    def stmt(self, scope):
        rng = self.rng
        self.spend(1)
        choices = [(5, "let"), (6, "print")]
        writable = [v for v in scope.writable() if not (isinstance(v.ty, tuple) and v.ty[0] == "fn")]
        if writable:
            choices.append((3, "assign"))
        if self.pure:
            choices = [(5, "let"), (3, "assign")] if writable else [(5, "let")]
        if self.has("control") and self.depth < 3 and self.budget > 200:
            choices += [(2, "if"), (2, "while")]
        if self.has("lists") and not self.pure:
            ls = [v for v in scope.all() if isinstance(v.ty, tuple) and v.ty[0] == "list"]
            if ls:
                choices += [(2, "setidx"), (2, "push")]
        if self.has("closures") and not self.pure and self.depth < 2:
            choices.append((1, "closure"))
        if self.has("parallel") and not self.pure and self.in_fn is None and self.depth == 0:
            choices.append((1, "pfor"))
        if self.has("tasks") and not self.pure and self.in_fn is None and self.depth == 0:
            choices.append((1, "task"))
        if self.has("funcs") and not self.pure:
            calls = [f for f in self.funcs if f.cost * self.mult < self.budget]
            if calls:
                choices.append((1, "callstmt"))
        if self.ret_ty is not None and self.depth > 0 and self.has("control"):
            choices.append((1, "ret"))
        if self.has("for") and self.depth < 3 and self.budget > 200:
            choices.append((2, "for"))
        if self.has("for") and self.loop is not None and self.depth > 0:
            choices.append((1, "break"))
            if self.loop == "for":  # a continue in our while would skip the counter increment
                choices.append((1, "continue"))
        if self.has("maps") and not self.pure:
            ms = [v for v in scope.all() if isinstance(v.ty, tuple) and v.ty[0] in ("map", "set")]
            if ms:
                choices += [(3, "mapset"), (1, "mapprint")]
        kind = rng.choices([c for _, c in choices], [w for w, _ in choices])[0]
        if kind == "print" and self.pure:
            kind = "let"
        if kind == "let":
            t = self.pick_type()
            name = self.fresh("v")
            e = self.expr(scope, t)
            scope.vars.append(Var(name, t))
            return [Stmt("line", [f"let {name} = ", e])]
        if kind == "print":
            return [self.print_stmt(scope)]
        if kind == "assign":
            v = rng.choice(writable)
            return [Stmt("line", [f"{v.name} = ", self.stored(self.expr(scope, v.ty))])]
        if kind == "if":
            self.depth += 1
            c = self.cond(scope)
            then = self.block(Scope(scope), rng.randint(1, 3))
            blocks = [then]
            if rng.random() < 0.5:
                blocks.append(self.block(Scope(scope), rng.randint(1, 3)))
            self.depth -= 1
            return [Stmt("if", [c], blocks)]
        if kind == "while":
            self.depth += 1
            k = rng.randint(0, 4)
            var = self.fresh("i")
            inner = Scope(scope)
            inner.vars.append(Var(var, "int", False))
            saved_loop, self.loop = self.loop, "while"
            body = self.block(inner, rng.randint(1, 3), mult=max(k, 1))
            self.loop = saved_loop
            self.depth -= 1
            return [Stmt("while", [], [body], var=var, bound=k)]
        if kind == "push":
            v = rng.choice([v for v in scope.all() if isinstance(v.ty, tuple) and v.ty[0] == "list"])
            # capped, so `for x in l` over a list that functions push to can't grow exponentially
            return [Stmt("if", [Expr("logic", f"len({v.name}) < 40")],
                         [[Stmt("line", [f"push({v.name}, ", self.expr(scope, v.ty[1]), ")"], fixed=True)]])]
        if kind == "setidx":
            v = rng.choice([v for v in scope.all() if isinstance(v.ty, tuple) and v.ty[0] == "list"])
            return [Stmt("line", [f"{v.name}[", self.index_into(scope, v.name, 0), "] = ", self.stored(self.expr(scope, v.ty[1]))])]
        if kind == "closure":
            return self.closure(scope)
        if kind == "pfor":
            return self.pfor(scope)
        if kind == "task":
            return self.task(scope)
        if kind == "for":
            return [self.for_stmt(scope)]
        if kind in ("break", "continue"):
            return [Stmt("if", [self.cond(scope)], [[Stmt("line", [kind])]])]
        if kind == "mapset":
            v = rng.choice([v for v in scope.all() if isinstance(v.ty, tuple) and v.ty[0] in ("map", "set")])
            if v.ty[0] == "map":
                k = self.key_expr(scope, v.ty[1])
                return [Stmt("line", [f"map_set({v.name}, ", k, ", ", self.expr(scope, v.ty[2]), ")"])]
            return [Stmt("line", [f"set_add({v.name}, ", self.key_expr(scope, v.ty[1]), ")"])]
        if kind == "mapprint":
            v = rng.choice([v for v in scope.all() if isinstance(v.ty, tuple) and v.ty[0] in ("map", "set")])
            a, b = self.fresh("q"), self.fresh("q")
            if v.ty[0] == "map":
                return [Stmt("open", [f"for ({a}, {b}) in map_items({v.name})"], [[Stmt("line", [f"print({a}, {b})"])]])]
            return [Stmt("open", [f"for {a} in set_items({v.name})"], [[Stmt("line", [f"print({a})"])]])]
        if kind == "ret":
            c = self.cond(scope)
            return [Stmt("if", [c], [[Stmt("line", ["return ", self.expr(scope, self.ret_ty)], fixed=True)]])]
        if kind == "callstmt":
            f = rng.choice([f for f in self.funcs if f.cost * self.mult < self.budget])
            e = self.call(scope, f, 0)
            if is_printable(f.ret):
                return [Stmt("line", ["print(", e, ")"])]
            return [Stmt("line", [e])]
        raise AssertionError(kind)

    def stored(self, e):
        """A value assigned to an existing variable / element: strings are capped at 60 bytes,
        or `s = s + s` in loops grows exponentially."""
        if e.ty == "str":
            return Expr("str", self.use("fz_cap") + "(", e, ")")
        return e

    def key_expr(self, scope, kt):
        """A key: mostly small, so keys repeat and lookups hit."""
        if kt == "int" and self.chance(0.6):
            return Expr("int", str(self.rng.randint(-3, 3)))
        if kt == "str" and self.chance(0.6):
            return Expr("str", f'"{self.rng.choice(["a", "b", "", "ab"])}"')
        return self.expr(scope, kt, 2)

    def for_stmt(self, scope):
        rng = self.rng
        var = self.fresh("i")
        inner = Scope(scope)
        r = rng.random()
        lists = [v for v in scope.all() if isinstance(v.ty, tuple) and v.ty[0] == "list"]
        if r < 0.45 or self.pure:
            lo = rng.randint(-2, 2)
            hi = lo + rng.randint(0, 4)
            head = [f"for {var} in ", self.leaf_small(lo), "..", self.leaf_small(hi)]
            inner.vars.append(Var(var, "int", False))
            n = hi - lo
        elif r < 0.7 and lists:
            v = rng.choice(lists)
            head = [f"for {var} in {v.name}"]
            inner.vars.append(Var(var, v.ty[1], False))
            n = 16  # pushes are capped at length 40
        elif r < 0.8 and self.has("strings"):
            head = [f"for {var} in ", self.str_lit()]  # strings may have doubled in loops
            inner.vars.append(Var(var, "int", False))
            n = 8
        elif r < 0.9 and self.has("tvec"):
            head = [f"for {var} in ", self.expr(scope, ("tvec", 3), 2)]
            inner.vars.append(Var(var, "trit", False))
            n = 3
        else:
            a, b = self.fresh("i"), self.fresh("i")
            bt = "logic" if self.has("logic") else "int"
            items = []
            for _ in range(rng.randint(1, 3)):
                items += [", " if items else "", "(", self.expr(scope, "int", 2), ", ", self.expr(scope, bt, 2), ")"]
            head = [f"for ({a}, {b}) in ", Expr(("list", ("tup", ("int", bt))), "[", *items, "]")]
            inner.vars += [Var(a, "int", False), Var(b, bt, False)]
            n = 3
        self.depth += 1
        saved_loop, self.loop = self.loop, "for"
        body = self.block(inner, rng.randint(1, 3), mult=max(n, 1))
        self.loop = saved_loop
        self.depth -= 1
        return Stmt("open", head, [body])

    def leaf_small(self, v):
        return Expr("int", str(v) if v >= 0 else f"(0 - {-v})")

    def closure(self, scope):
        """A nested function capturing and mutating a variable; the counter-maker pattern."""
        saved, self.ret_ty = self.ret_ty, None
        saved_loop, self.loop = self.loop, None
        try:
            return self._closure(scope)
        finally:
            self.ret_ty = saved
            self.loop = saved_loop

    def _closure(self, scope):
        rng = self.rng
        out = []
        if rng.random() < 0.5:
            # nested fn in the current scope that mutates a visible int / str variable
            cands = [v for v in scope.all() if v.assignable and v.ty in ("int", "str")]
            if not cands:
                name = self.fresh("v")
                out.append(Stmt("line", [f"let {name} = ", self.expr(scope, "int")]))
                scope.vars.append(Var(name, "int"))
                cands = [scope.vars[-1]]
            v = rng.choice(cands)
            fname = self.fresh("cl")
            arg = self.fresh("a")
            inner = Scope(scope)
            inner.vars.append(Var(arg, v.ty))
            self.depth += 1
            body = [Stmt("line", [f"{v.name} = ", self.stored(self.bin(v.ty, Expr(v.ty, v.name), "+", Expr(v.ty, arg)))])]
            body += self.block(inner, rng.randint(0, 2))
            body.append(Stmt("line", ["return ", Expr(v.ty, v.name)], fixed=True))
            self.depth -= 1
            out.append(Stmt("open", [f"fn {fname}({arg})"], [body]))
            scope.vars.append(Var(fname, ("fn", (v.ty,), v.ty), False))
            for _ in range(rng.randint(1, 3)):
                out.append(Stmt("line", ["print(", Expr(v.ty, f"{fname}(", self.expr(scope, v.ty), ")"), ", ",
                                         Expr(v.ty, v.name), ")"]))
            return out
        # maker: returns a closure over a fresh local
        mk, step, cnt, arg = self.fresh("mk"), self.fresh("st"), self.fresh("c"), self.fresh("a")
        t = rng.choice([t for t in ("int", "str", "float") if t in self.types])
        mscope = Scope(scope)
        init = self.expr(mscope, t)
        mscope.vars.append(Var(cnt, t))
        sscope = Scope(mscope)
        sscope.vars.append(Var(arg, t))
        self.depth += 2
        sbody = [Stmt("line", [f"{cnt} = ", self.stored(self.bin(t, Expr(t, cnt), "+", Expr(t, arg)))])]
        sbody += self.block(sscope, rng.randint(0, 1))
        sbody.append(Stmt("line", ["return ", Expr(t, cnt)], fixed=True))
        self.depth -= 2
        mbody = [Stmt("line", [f"let {cnt} = ", init], fixed=True),
                 Stmt("open", [f"fn {step}({arg})"], [sbody], fixed=True),
                 Stmt("line", [f"return {step}"], fixed=True)]
        out.append(Stmt("open", [f"fn {mk}()"], [mbody]))
        inst = self.fresh("k")
        out.append(Stmt("line", [f"let {inst} = {mk}()"]))
        scope.vars.append(Var(inst, ("fn", (t,), t), False))
        for _ in range(rng.randint(1, 3)):
            out.append(Stmt("line", ["print(", Expr(t, f"{inst}(", self.expr(scope, t), ")"), ")"]))
        return out

    def pfor(self, scope):
        rng = self.rng
        n = rng.randint(1, 8)
        arr = self.fresh("pa")
        iv = self.fresh("p")
        mk = rng.choice(["ints_zeros", "list"])
        if mk == "ints_zeros":
            init = Expr(("ints",), f"ints_zeros({n})")
        else:
            init = Expr(("list", "int"), "[" + ", ".join(str(rng.randint(-9, 9)) for _ in range(n)) + "]")
        out = [Stmt("line", [f"let {arr} = ", init])]
        inner = Scope(scope, root=True)
        inner.vars.append(Var(iv, "int", False))
        saved, self.pure = self.pure, True
        saved_loop, self.loop = self.loop, None
        self.depth += 1
        body = self.block(inner, rng.randint(0, 2), mult=n)
        self.loop = saved_loop
        body.append(Stmt("line", [f"{arr}[{iv}] = ", self.expr(inner, "int")], fixed=True))
        self.depth -= 1
        self.pure = saved
        out.append(Stmt("open", [f"parallel for {iv} in 0..{n}"], [body]))
        j = self.fresh("i")
        out.append(Stmt("while", [], [[Stmt("line", [f"print({j}, {arr}[{j}])"])]], var=j, bound=n))
        if mk == "list":
            scope.vars.append(Var(arr, ("list", "int")))
        return out

    def task(self, scope):
        rng = self.rng
        ch, prod, tk, c, k = self.fresh("ch"), self.fresh("prod"), self.fresh("t"), self.fresh("c"), self.fresh("k")
        n = rng.randint(1, 4)
        j = self.fresh("i")
        body = [Stmt("while", [], [[Stmt("line", [f"send({c}, {k} * 10 + {j})"])]], var=j, bound=n, fixed=True),
                Stmt("line", [f"return {k} + 1"], fixed=True)]
        out = [Stmt("open", [f"fn {prod}({c}, {k})"], [body], fixed=False),
               Stmt("line", [f"let {ch} = chan()"]),
               Stmt("line", [f"let {tk} = spawn {prod}({ch}, ", self.expr(scope, "int"), ")"])]
        for _ in range(n):
            out.append(Stmt("line", [f"print(recv({ch}))"]))
        out.append(Stmt("line", [f"print(join({tk}))"]))
        return out

    # ---- functions
    def function(self, scope, pure=False, rec=False):
        rng = self.rng
        name = self.fresh("rec" if rec else ("pf" if pure else "f"))
        saved = (self.pure, self.in_fn, self.mult, self.budget, self.depth)
        self.pure = pure
        nparams = rng.randint(0, 3)
        params = []
        fscope = Scope(scope, barrier=pure)
        if rec:
            params.append(("n", "int"))
        for _ in range(nparams):
            params.append((self.fresh("x"), self.pick_type(scalar=pure)))
        for pn, pt in params:
            fscope.vars.append(Var(pn, pt, pn != "n"))
        ret = self.pick_type(scalar=pure)
        saved_ret, self.ret_ty = self.ret_ty, ret
        saved_loop, self.loop = self.loop, None
        self.in_fn = name
        self.mult = 1
        self.depth = 0
        start = self.budget = min(self.budget, 3000)
        body = []
        if rec:
            body.append(Stmt("if", [Expr("logic", "n <= 0")], [[Stmt("line", ["return ", self.expr(fscope, ret)], fixed=True)]],
                             fixed=True))
        body += self.block(fscope, rng.randint(1, 4))
        if rec:
            # the self call: depth n - 1, linear recursion (or two calls with a smaller depth)
            args = ["n - 1"] + [self.expr(fscope, pt).render() for _, pt in params[1:]]
            selfcall = Expr(ret, f"{name}(" + ", ".join(args) + ")")
            vname = self.fresh("r")
            body.append(Stmt("line", [f"let {vname} = ", selfcall], fixed=True))
            fscope.vars.append(Var(vname, ret))
            body += self.block(fscope, rng.randint(0, 2))
        body.append(Stmt("line", ["return ", self.expr(fscope, ret)], fixed=True))
        cost = max(1, start - self.budget)
        if rec:
            cost *= 6
        self.pure, self.in_fn, self.mult, self.budget, self.depth = saved
        self.ret_ty = saved_ret
        self.loop = saved_loop
        self.budget -= cost
        f = Func(name, [pt for _, pt in params], ret, cost, pure)
        self.funcs.append(f)
        return Stmt("open", [f"fn {name}(" + ", ".join(pn for pn, _ in params) + ")"], [body])

    # ---- program
    def program(self):
        prog = []
        scope = Scope()
        top = self.size
        for _ in range(top):
            if self.budget <= 0:
                break
            r = self.rng.random()
            if self.has("funcs") and r < 0.15:
                prog.append(self.function(scope))
            elif self.has("funcs", "recursion") and r < 0.2:
                prog.append(self.function(scope, rec=True))
            elif self.has("funcs", "parallel") and r < 0.23:
                prog.append(self.function(scope, pure=True))
            else:
                prog.extend(self.stmt(scope))
        return prog

    def prelude(self):
        names = [n for n in PRELUDE if n in self.used_prelude]
        if self.has("types"):
            names = ["fz_types"] + [n for n in names if n != "fz_types"]
        out = []
        for n in names:
            out.append(Stmt("line", [PRELUDE[n]]))
        return out


def generate(seed, features=None, size=40, avoid=()):
    """(program tree, rendered source) for one seed."""
    g = Gen(seed, features, size, avoid=avoid)
    body = g.program()
    tree = g.prelude() + body
    return tree, render(tree), g
