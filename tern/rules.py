"""The compiler's use of the rewrite rule database (docs/adapt.md, LANGUAGE.md §34).

    TERN_RULES=default uv run python -m tern.compiler prog.tern --run       # the shipped database
    TERN_RULES=my.rules TERN_RULES_REPORT=1 uv run python -m tern.compiler prog.tern
    TERN_RULES=default TERN_RULES_MEASURE=1 ...                             # keep only rewrites measured faster

Between type checking and code generation, every int arithmetic expression of the program (`+ - *`, `<<` by a
literal, unary `-`, over int variables, literals and other int subexpressions) is rewritten with the rules of a
database written by `sym.save_rules` (tern/std/sym.tern) whenever that lowers its cost in the compiled code.

**Nothing is trusted.** Every rule is proved again when the database is loaded (its two sides have the same normal
form over Z/3^40, tern/prove.py), and every rewritten expression is proved equal to the original before it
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
from .prove import Poly
from .runtime import TernError, wrap

DEFAULT = Path(__file__).resolve().parent / "std" / "default.rules"


# ------------------------------------------------------------------ expressions (the printed form of sym.Expr)


def parse_expr(s):
    """sym's printed form: V(i) C(c) Add(a, b) Sub Mul Neg(a) Shl(a, k) -> nested tuples."""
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
            if j == i:
                raise ValueError(f"unexpected {c!r} in {s}")
            toks.append(s[i:j])
            i = j
    pos = [0]

    def take(want=None):
        t = toks[pos[0]] if pos[0] < len(toks) else None
        if want is not None and t != want:
            raise ValueError(f"expected {want!r} in {s}")
        pos[0] += 1
        return t

    def expr():
        head = take()
        take("(")
        if head in ("V", "C"):
            out = (head, int(take()))
        elif head == "Neg":
            out = ("Neg", expr())
        elif head == "Shl":
            a = expr()
            take(",")
            out = ("Shl", a, int(take()))
        elif head in ("Add", "Sub", "Mul"):
            a = expr()
            take(",")
            out = (head, a, expr())
        else:
            raise ValueError(f"unknown expression {head} in {s}")
        take(")")
        return out
    e = expr()
    if pos[0] != len(toks):
        raise ValueError(f"unexpected text in {s}")
    return e


def poly(e, atom=None):
    """Normal form of a rule expression; V(i) -> variable "v<i>", ("atom", k) -> variable "a<k>"."""
    k = e[0]
    if k == "V":
        return Poly.var(f"v{e[1]}")
    if k == "atom":
        return Poly.var(f"a{e[1]}")
    if k == "C":
        return Poly.const(e[1])
    if k == "Neg":
        return -poly(e[1])
    if k == "Shl":
        return poly(e[1]).scale(3 ** e[2])
    a, b = poly(e[1]), poly(e[2])
    return a + b if k == "Add" else a - b if k == "Sub" else a * b


def pvars(e, out=None):
    out = set() if out is None else out
    if e[0] == "V":
        out.add(e[1])
    elif e[0] in ("Add", "Sub", "Mul"):
        pvars(e[1], out)
        pvars(e[2], out)
    elif e[0] in ("Neg", "Shl"):
        pvars(e[1], out)
    return out


def count_var(e, i):
    if e[0] == "V":
        return int(e[1] == i)
    if e[0] in ("Add", "Sub", "Mul"):
        return count_var(e[1], i) + count_var(e[2], i)
    if e[0] in ("Neg", "Shl"):
        return count_var(e[1], i)
    return 0


def cost(e):
    """Compiled cost: * and << 3, + - unary- 1, leaves 0."""
    k = e[0]
    if k in ("V", "C", "atom", "name"):
        return 0
    if k == "Neg":
        return 1 + cost(e[1])
    if k == "Shl":
        return 3 + cost(e[1])
    return (3 if k == "Mul" else 1) + cost(e[1]) + cost(e[2])


# ------------------------------------------------------------------ the database


class Rule:
    def __init__(self, name, lhs, rhs):
        self.name, self.lhs, self.rhs = name, lhs, rhs


def load(path):
    """(rules, rejected): rules proved again (same normal form, rhs binds nothing new); rejected: reasons."""
    rules, rejected = [], []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split("|")
        if len(parts) != 3:
            rejected.append(f"bad rule line: {line}")
            continue
        try:
            lhs, rhs = parse_expr(parts[1]), parse_expr(parts[2])
        except (ValueError, IndexError) as e:
            rejected.append(f"rule {parts[0]}: {e}")
            continue
        if not pvars(rhs) <= pvars(lhs):
            rejected.append(f"rule {parts[0]}: the right side uses a variable the left side does not bind")
        elif not (poly(lhs) - poly(rhs)).is_zero():
            rejected.append(f"rule {parts[0]}: not an identity ({parts[1]} vs {parts[2]})")
        else:
            rules.append(Rule(parts[0], lhs, rhs))
    return rules, rejected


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


def pure(e):
    if e[0] == "atom":
        return False
    if e[0] in ("Add", "Sub", "Mul"):
        return pure(e[1]) and pure(e[2])
    if e[0] in ("Neg", "Shl"):
        return pure(e[1])
    return True


def match(pat, e, binds):
    k = pat[0]
    if k == "V":
        old = binds.get(pat[1])
        if old is None:
            binds[pat[1]] = e
            return True
        return old == e
    if k == "C":
        return e == pat
    if e[0] != k:
        return False
    if k == "Neg":
        return match(pat[1], e[1], binds)
    if k == "Shl":
        return pat[2] == e[2] and match(pat[1], e[1], binds)
    return match(pat[1], e[1], binds) and match(pat[2], e[2], binds)


def subst(e, binds):
    k = e[0]
    if k == "V":
        return binds[e[1]]
    if k == "C":
        return e
    if k == "Neg":
        return ("Neg", subst(e[1], binds))
    if k == "Shl":
        return ("Shl", subst(e[1], binds), e[2])
    return (k, subst(e[1], binds), subst(e[2], binds))


def fold(e):
    """Constant folding with tern's wrapping."""
    k = e[0]
    if k in ("Add", "Sub", "Mul"):
        a, b = fold(e[1]), fold(e[2])
        if a[0] == "C" and b[0] == "C":
            return ("C", wrap(a[1] + b[1] if k == "Add" else a[1] - b[1] if k == "Sub" else a[1] * b[1]))
        return (k, a, b)
    if k == "Neg":
        a = fold(e[1])
        return ("C", wrap(-a[1])) if a[0] == "C" else ("Neg", a)
    if k == "Shl":
        a = fold(e[1])
        return ("C", wrap(a[1] * 3 ** e[2])) if a[0] == "C" else ("Shl", a, e[2])
    return e


def rewrite_once(rules, e):
    """One cost-lowering rewrite (innermost first, rules in database order) with pure bindings: (rule, e') or
    None."""
    k = e[0]
    if k in ("Add", "Sub", "Mul"):
        for side in (1, 2):
            r = rewrite_once(rules, e[side])
            if r:
                out = list(e)
                out[side] = r[1]
                return r[0], fold(tuple(out))
    elif k in ("Neg", "Shl"):
        r = rewrite_once(rules, e[1])
        if r:
            out = list(e)
            out[1] = r[1]
            return r[0], fold(tuple(out))
    c = cost(e)
    for rule in rules:
        binds = {}
        if match(rule.lhs, e, binds) and all(pure(b) for b in binds.values()):
            out = fold(subst(rule.rhs, binds))
            if cost(out) < c:
                return rule.name, out
    return None


def region_poly(e):
    """Normal form of a program expression (program variables and atoms are polynomial variables)."""
    k = e[0]
    if k == "name":
        return Poly.var(f"n:{e[1]}")
    if k == "atom":
        return Poly.var(f"a:{e[1]}")
    if k == "C":
        return Poly.const(e[1])
    if k == "Neg":
        return -region_poly(e[1])
    if k == "Shl":
        return region_poly(e[1]).scale(3 ** e[2])
    a, b = region_poly(e[1]), region_poly(e[2])
    return a + b if k == "Add" else a - b if k == "Sub" else a * b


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
FASTER = 0.97  # a measured rewrite is kept when it takes at most 97% of the original's time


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
    from .prove import P_walk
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
        cur, applied = e, []
        for _ in range(1000):
            r = rewrite_once(rules, cur)
            if r is None:
                break
            applied.append(r[0])
            cur = r[1]
        if not applied or cost(cur) >= cost(e):
            return n
        if not (region_poly(e) - region_poly(cur)).is_zero():  # never trusted: proved end to end
            if report is not None:
                report.append(f"{n.pos[0]}:{n.pos[1]}: rewrite not proved, kept the original")
            return n
        timing = ""
        if measured:  # the cost model proposes; a native benchmark decides
            m = measure_fn(e, cur)
            if m is None:
                if report is not None:
                    report.append(f"{n.pos[0]}:{n.pos[1]}: {show(e)}  =>  {show(cur)}: not measured (needs the "
                                  "native compiler on Apple Silicon), kept the original")
                return n
            t0, t1 = m
            if t1 > t0 * FASTER:
                if report is not None:
                    report.append(f"{n.pos[0]}:{n.pos[1]}: {show(e)}  =>  {show(cur)}: measured {t0} ns -> {t1} ns, "
                                  "not faster, kept the original")
                return n
            timing = f"; measured {t0} ns -> {t1} ns"
        count[0] += 1
        if report is not None:
            report.append(f"{n.pos[0]}:{n.pos[1]}: {show(e)}  =>  {show(cur)}  (cost {cost(e)} -> {cost(cur)}; "
                          f"rules {', '.join(applied)}; proved: same normal form{timing})")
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


def show(e):
    k = e[0]
    if k == "name":
        return e[1]
    if k == "atom":
        return "(...)"
    if k == "C":
        return str(e[1])
    if k == "Neg":
        return f"-({show(e[1])})"
    if k == "Shl":
        return f"({show(e[1])} << {e[2]})"
    return f"({show(e[1])} {dict(Add='+', Sub='-', Mul='*')[k]} {show(e[2])})"
