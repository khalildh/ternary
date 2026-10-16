"""The compiler's use of the rewrite rule database (docs/adapt.md, LANGUAGE.md §34).

    TERN_RULES=default uv run python -m tern.compiler prog.tern --run       # the shipped database
    TERN_RULES=my.rules TERN_RULES_REPORT=1 uv run python -m tern.compiler prog.tern
    TERN_RULES=default TERN_RULES_MEASURE=1 ...                             # keep only rewrites measured faster

Between type checking and code generation, every int arithmetic expression of the program (`+ - *`, `<<` by a
literal, unary `-`, over int variables, literals and other int subexpressions) is rewritten with the rules of a
database written by `sym.save_rules` (tern/std/sym.tern) whenever that lowers its cost in the compiled code.

The pass is written in tern: tern/std/rulepass.tern (on sym) loads and re-proves the rules, searches the rewrites,
proves each one and decides on measured ones. This module keeps what needs the Python compiler: finding the int
expressions (the checker's types and the instances of generic functions), handing each one over in sym's printed
form (in-process, tern/inproc.py), building the native benchmarks, and splicing the results back into the AST.

**Nothing is trusted.** Every rule is proved again when the database is loaded (its two sides have the same normal
form over Z/3^40), and every rewritten expression is proved equal to the original before it
replaces it; a rule or rewrite that fails is dropped (and reported). Since tern's int `+ - * <<` are exactly the
ring operations of Z/3^40, equal normal forms mean equal results for every input, wrap-around included.

**Effects are kept.** A pattern variable may only stand for a *pure* subexpression: int literals, variables and
arithmetic of them. Any other subexpression (a call, an index that can fail) is an opaque leaf that the rules
can't duplicate, drop or move; so every effect happens exactly as often, and in the same order, as before.
Only expressions that are `int` in every instance the code generator emits are touched: a generic function is
one AST shared by its instances (int, float, tensor, ...), so a dry run of code generation lists the instances
first, and a node counts as int only if its type grounds to int in each of them.

**Cost model of the compiled code** (tern/compiler.py, int_binary): a checked `*` is a multiply, a high multiply,
a compare and a branch, besides the range check every result gets; `+ -` an add and the range check; `<<` by k is
a multiply by 3^k. So `*` and `<<` cost 3, `+ - unary-` 1, leaves 0, and the database's balanced-ternary rule
x * 3 => x << 1 (which `sym.optimize` prefers) changes nothing here: the knowledge is shared, the cost is the
target's.

**Measured, not trusted** (`TERN_RULES_MEASURE=1`): the cost model only proposes. Each proposed rewrite is timed
against the original by a generated benchmark (bench_source: both expressions evaluated n times on the same
varying inputs, alternating, best of 5), built and run natively; it is kept only when it takes at most 97% of the
original's time (and the benchmark's sums agree). Timings are cached per machine (TERN_RULES_CACHE, default
~/.cache/tern/rules-measure.json). Where native code can't be built, nothing measured is applied.
"""

import os
import sys
from pathlib import Path

from . import parser as P
from .inproc import tern_fn
from .runtime import TRUE, TernError, truth

DEFAULT = Path(__file__).resolve().parent / "std" / "default.rules"


# ------------------------------------------------------------------ the database (tern/std/rulepass.tern)


class Rule:
    def __init__(self, name):
        self.name = name


class Rules(list):
    """The admitted rules (Rule objects, in database order), with the tern database they come from (db)."""

    def __init__(self, names, db):
        super().__init__(Rule(n) for n in names)
        self.db = db


def load(path):
    """(rules, rejected): rules proved again (same normal form, rhs binds nothing new; rulepass.load_text);
    rejected: reasons."""
    db, names, rejected = tern_fn("rulepass", "load_text")(Path(path).read_text())
    return Rules(names, db), list(rejected)


def database():
    """The rules TERN_RULES names (`default`: tern/std/default.rules), or None when it is unset."""
    spec = os.environ.get("TERN_RULES")
    if not spec:
        return None
    path = DEFAULT if spec == "default" else Path(spec)
    try:
        return load(path)
    except OSError as e:
        raise TernError(f"TERN_RULES: can't read {path}: {e.strerror}", (1, 1))


# ------------------------------------------------------------------ region expressions <-> sym's printed form
#
# A region here is nested tuples: ("C", c), ("name", variable), ("atom", k) (an opaque leaf: reg.atoms[k]),
# ("Neg", e), ("Shl", e, k), ("Add" | "Sub" | "Mul", a, b). rulepass sees it as a sym.Expr: the program variables
# are V(0) .. V(n - 1) in order of appearance and the opaque leaves V(n) and up.


def sym_text(e, index):
    k = e[0]
    if k in ("name", "atom"):
        return f"V({index[e]})"
    if k == "C":
        return f"C({e[1]})"
    if k == "Neg":
        return f"Neg({sym_text(e[1], index)})"
    if k == "Shl":
        return f"Shl({sym_text(e[1], index)}, {e[2]})"
    return f"{k}({sym_text(e[1], index)}, {sym_text(e[2], index)})"


def parse_expr(s):
    """sym's printed form (as rulepass writes it): V(i) C(c) Add(a, b) Sub Mul Neg(a) Shl(a, k) -> nested tuples."""
    toks, i = [], 0
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
        elif c in "(),":
            toks.append(c)
            i += 1
        else:
            j = i
            while j < len(s) and (s[j].isalnum() or s[j] == "-"):
                j += 1
            toks.append(s[i:j])
            i = j
    pos = [0]

    def take():
        pos[0] += 1
        return toks[pos[0] - 1]

    def expr():
        head = take()
        take()  # (
        if head in ("V", "C"):
            out = (head, int(take()))
        elif head == "Neg":
            out = ("Neg", expr())
        elif head == "Shl":
            a = expr()
            take()  # ,
            out = ("Shl", a, int(take()))
        else:
            a = expr()
            take()  # ,
            out = (head, a, expr())
        take()  # )
        return out
    return expr()


def encode(e):
    """(text, leaves, number of program variables) of a region: its sym form, and the leaf each V(i) stands for."""
    found = leaves(e, [])
    order = [x for x in found if x[0] == "name"] + [x for x in found if x[0] == "atom"]
    return sym_text(e, {leaf: i for i, leaf in enumerate(order)}), order, sum(x[0] == "name" for x in order)


def decode(text, order):
    """A region from sym's printed form, V(i) -> order[i]."""
    def back(e):
        k = e[0]
        if k == "V":
            return order[e[1]]
        if k == "C":
            return e
        if k == "Neg":
            return ("Neg", back(e[1]))
        if k == "Shl":
            return ("Shl", back(e[1]), e[2])
        return (k, back(e[1]), back(e[2]))
    return back(parse_expr(text))


def _names(order):
    return [leaf[1] if leaf[0] == "name" else "" for leaf in order]


def show(e):
    """Fully parenthesized text of a region (rulepass.show): program variables by name, opaque leaves as (...)."""
    text, order, n = encode(e)
    return tern_fn("rulepass", "show_text")(text, _names(order), n)


# ------------------------------------------------------------------ AST <-> rule expressions


class Region:
    """A maximal int arithmetic expression of the program as a rule expression, with its opaque leaves."""

    def __init__(self):
        self.atoms = []  # index -> AST node (opaque: a call, an index, ...)
        self.names = {}  # variable name -> its variable index ("V" leaves are program variables here)
        self.pos = None


def to_expr(n, is_int, reg):
    """The rule expression of AST node n (inside an int region)."""
    if isinstance(n, P.Literal) and isinstance(n.value, int) and not isinstance(n.value, bool):
        return ("C", n.value)
    if isinstance(n, P.Unary) and n.op == "-" and is_int(n):
        return ("Neg", to_expr(n.operand, is_int, reg))
    if isinstance(n, P.Binary) and n.op in ("+", "-", "*") and is_int(n):
        return ({"+": "Add", "-": "Sub", "*": "Mul"}[n.op], to_expr(n.left, is_int, reg), to_expr(n.right, is_int, reg))
    if isinstance(n, P.Binary) and n.op == "<<" and is_int(n) and isinstance(n.right, P.Literal) \
            and isinstance(n.right.value, int) and 0 <= n.right.value < 40:
        return ("Shl", to_expr(n.left, is_int, reg), n.right.value)
    if isinstance(n, P.Name) and is_int(n):
        if n.name not in reg.names:
            reg.names[n.name] = len(reg.names)
        return ("name", n.name)
    reg.atoms.append(n)
    return ("atom", len(reg.atoms) - 1)


def to_ast(e, reg, pos, types, INT):
    k = e[0]
    if k == "atom":
        return reg.atoms[e[1]]
    if k == "name":
        n = P.Name(pos, e[1])
    elif k == "C":
        n = P.Literal(pos, e[1])
    elif k == "Neg":
        n = P.Unary(pos, "-", to_ast(e[1], reg, pos, types, INT))
    elif k == "Shl":
        n = P.Binary(pos, "<<", to_ast(e[1], reg, pos, types, INT), P.Literal(pos, e[2]))
        types[id(n.right)] = INT
    else:
        n = P.Binary(pos, {"Add": "+", "Sub": "-", "Mul": "*"}[k], to_ast(e[1], reg, pos, types, INT),
                     to_ast(e[2], reg, pos, types, INT))
    types[id(n)] = INT
    return n


# ------------------------------------------------------------------ measuring a rewrite


def native_available():
    import platform
    import shutil
    return platform.machine() == "arm64" and platform.system() == "Darwin" and shutil.which("clang") is not None


def expr_src(e, names):
    """tern source of a rule expression; program variables and opaque leaves are renamed by `names`."""
    k = e[0]
    if k in ("name", "atom"):
        return names[e]
    if k == "C":
        return f"({e[1]})"
    if k == "Neg":
        return f"(-{expr_src(e[1], names)})"
    if k == "Shl":
        return f"({expr_src(e[1], names)} << {e[2]})"
    op = {"Add": "+", "Sub": "-", "Mul": "*"}[k]
    return f"({expr_src(e[1], names)} {op} {expr_src(e[2], names)})"


def leaves(e, out):
    if e[0] in ("name", "atom"):
        if e not in out:
            out.append(e)
    elif e[0] in ("Add", "Sub", "Mul"):
        leaves(e[1], out)
        leaves(e[2], out)
    elif e[0] in ("Neg", "Shl"):
        leaves(e[1], out)
    return out


PRIMES = [7, 13, 19, 31, 37, 43, 61, 67, 73, 79, 97, 103]


def bench_source(old, new, rounds=5):
    """A tern program timing old and new on the same varying inputs (each leaf is a different linear function of
    the loop counter and a seed read at run time, so nothing folds), alternating `rounds` times: prints the best
    ns of each and whether their sums agree. Arguments: seed n."""
    names = {leaf: f"v{i}" for i, leaf in enumerate(leaves(new, leaves(old, [])))}
    lets = [f"        let v{i} = k * {PRIMES[i % len(PRIMES)]} + seed * {i + 1}" for i in range(len(names))]
    body = []
    for which, e in (("0", old), ("1", new)):
        body += [f"    let acc{which} = 0", f"    let s{which} = clock_ns()", "    for k in 0..n {", *lets,
                 f"        acc{which} = acc{which} + {expr_src(e, names)}", "    }",
                 f"    best{which} = min(best{which}, clock_ns() - s{which})"]
    return "\n".join(["let argv = args()", "let seed = parse_int(argv[0])", "let n = parse_int(argv[1])",
                      "let best0 = INT_MAX", "let best1 = INT_MAX", "let same = true",
                      f"for round in 0..{rounds} {{", *body, "    if acc0 != acc1 { same = false }", "}",
                      "print(best0, best1, same)", ""])


CACHE = Path(os.environ.get("TERN_RULES_CACHE", Path.home() / ".cache" / "tern" / "rules-measure.json"))
_building = [False]


def measure(old, new, n=2000000):
    """(ns of old, ns of new) for n evaluations, measured natively (cached per machine), or None when this machine
    can't build native code."""
    import json
    import platform
    import subprocess
    import tempfile
    src = bench_source(old, new)
    key = f"{platform.machine()}|{platform.node()}|{n}|{src}"
    try:
        cache = json.loads(CACHE.read_text())
    except (OSError, ValueError):
        cache = {}
    if key in cache:
        return tuple(cache[key])
    if not native_available():
        return None
    from . import compiler
    _building[0] = True  # the benchmark itself is built without the pass
    try:
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "bench"
            compiler.build(src, exe)
            r = subprocess.run([str(exe), "12345", str(n)], capture_output=True, text=True, timeout=300)
    finally:
        _building[0] = False
    t0, t1, same = r.stdout.split()
    if same != "true":
        raise TernError(f"rules: a rewrite changed results in its benchmark ({show(old)} => {show(new)})", (1, 1))
    cache[key] = [int(t0), int(t1)]
    try:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache))
    except OSError:
        pass
    return int(t0), int(t1)


measure_fn = measure  # (tests replace it)


# ------------------------------------------------------------------ the pass


def instance_substs(prog, checker):
    """{id(Func): [type substitution of each instance the code generator emits]}: a dry run of code generation
    (a generic function is one AST shared by its instances; its types are type variables until an instance
    grounds them)."""
    gen = _compiler(checker).CodeGen(checker)
    gen.program(prog)
    funcs = {}
    for s in walk_funcs(prog):
        funcs[id(s)] = s
    out = {}
    for (fid, values) in gen.instances:
        fnode = funcs.get(fid)
        if fnode is None:
            continue
        outer, p = [], checker.parent.get(id(fnode))
        while p is not None:
            outer = gen.qvars(p) + outer
            p = checker.parent.get(id(p))
        qs = outer + gen.qvars(fnode)
        out.setdefault(fid, []).append(dict(zip(qs, values)))
    return out


def _compiler(checker):
    """The module the checker comes from (tern.compiler, or __main__ under `python -m tern.compiler`)."""
    return sys.modules[type(checker).__module__]


def walk_funcs(prog):
    from .prove import P_walk  # (the parser hooks keep it)
    return [n for n in P_walk(prog) if isinstance(n, P.Func)]


def apply(prog, checker, rules, report=None, substs=None, measured=False):
    """Rewrite the int arithmetic of prog (checked by checker) with rules; returns the number of expressions
    rewritten. report: a list that receives one line per rewrite. substs: instance_substs(prog, checker) (a node
    of a function counts as int only if it is int in every instance of the function)."""
    C = _compiler(checker)
    INT, TVar, comps, find, remake = C.INT, C.TVar, C.comps, C.find, C.remake
    substs = substs if substs is not None else {}
    stack = []  # enclosing Func nodes

    def ground(t, sub):
        t = find(t)
        if isinstance(t, TVar):
            return sub.get(t, INT)
        if isinstance(t, tuple):
            return remake(t, [ground(c, sub) for c in comps(t)])
        return t

    def is_int(n):
        t = checker.types.get(id(n))
        if t is None:
            return False
        if not stack:
            return ground(t, {}) == INT
        insts = substs.get(id(stack[-1]))
        if not insts:
            return find(t) == INT
        return all(ground(t, sub) == INT for sub in insts)

    def arith(n):
        return is_int(n) and ((isinstance(n, P.Binary) and n.op in ("+", "-", "*", "<<")) or
                              (isinstance(n, P.Unary) and n.op == "-"))

    count = [0]

    def visit(obj):
        from dataclasses import fields, is_dataclass
        if isinstance(obj, P.Node) and arith(obj):
            return region(obj)
        if isinstance(obj, P.Func):
            stack.append(obj)
            try:
                for f in fields(obj):
                    setattr(obj, f.name, visit(getattr(obj, f.name)))
            finally:
                stack.pop()
            return obj
        if is_dataclass(obj) and not isinstance(obj, type):
            for f in fields(obj):
                setattr(obj, f.name, visit(getattr(obj, f.name)))
            return obj
        if isinstance(obj, list):
            return [visit(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(visit(x) for x in obj)
        return obj

    def region(n):
        reg = Region()
        e = to_expr(n, is_int, reg)
        reg.atoms = [visit(a) for a in reg.atoms]  # regions inside opaque leaves (call arguments, ...)
        text, order, nvars = encode(e)
        status, new, applied = tern_fn("rulepass", "rewrite")(rules.db, text, nvars)  # proved end to end there
        if status == "":
            return n
        if status != "ok":
            if report is not None:
                report.append(f"{n.pos[0]}:{n.pos[1]}: rewrite not proved, kept the original")
            return n
        cur = decode(new, order)
        timing = []
        if measured:  # the cost model proposes; a native benchmark decides (rulepass.decide)
            timing = list(measure_fn(e, cur) or [])
        keep, line = tern_fn("rulepass", "decide")(text, new, applied, _names(order), nvars,
                                                       truth(measured), timing)
        if report is not None:
            report.append(f"{n.pos[0]}:{n.pos[1]}: {line}")
        if keep is not TRUE:
            return n
        count[0] += 1
        return to_ast(cur, reg, n.pos, checker.types, INT)

    prog.stmts = visit(prog.stmts)
    return count[0]


def run_pass(prog, checker):
    """The pass as compile_source runs it: TERN_RULES selects the database (unset: no pass)."""
    if _building[0]:
        return
    db = database()
    if db is None:
        return
    rules, rejected = db
    report = [] if os.environ.get("TERN_RULES_REPORT") else None
    measured = os.environ.get("TERN_RULES_MEASURE", "") not in ("", "0")
    n = apply(prog, checker, rules, report, instance_substs(prog, checker), measured)
    if report is not None:
        for r in rejected:
            print(f"rules: rejected: {r}", file=sys.stderr)
        for line in report:
            print(f"rules: {line}", file=sys.stderr)
        print(f"rules: {n} expression(s) rewritten with {len(rules)} proved rule(s)", file=sys.stderr)
