"""Static rules for `parallel for` bodies and `parallel <op>` reductions, shared by the
interpreter and the compiler.

`parallel for i in lo..hi { body }` means exactly the sequential loop over lo <= i < hi.
Running iterations concurrently (CPU threads, GPU threads) is only allowed to change
nothing observable, so the body must make iterations independent. The rules checked here
are syntactic; the compiler adds type rules on top (see `par_check` in compiler.py):

- The body may read any variable from outside the loop.
- It may write elements of outside arrays only as `a[i] = v`, with `a` an outside variable
  and the index exactly the loop variable. A written array may be read only as `a[i]` too
  (reading a[j] would see another iteration's write, or not, depending on timing).
- It may declare locals (`let`) and assign them; it may not assign outside variables or the
  loop variable (`let i = ...` shadowing the loop variable is rejected as well).
- No functions (`fn`), `return`, nested `parallel for`, list literals, field access,
  printing, `push`, or calls other than the pure, non-allocating builtins below and
  eligible top-level functions (next paragraph).
- Indexing must be of a variable (`a[j]`, not `f(x)[j]` or `a[j][k]`).

Calls to user functions: a body may call a top-level function `f` when f, and everything it
calls, transitively, is *parallel-safe*: it uses only its parameters and its own locals (no
outside variables: pass them as arguments), never assigns or writes outside state (no
`a[j] = v`, not even on a parameter), does not print / push / build lists / define functions /
use fields / call function values, and calls only pure builtins and parallel-safe top-level
functions. `return` is allowed. Recursion is allowed on the CPU and rejected on the GPU (a
kernel has no call stack). An outside array passed to a function counts as read at an
unknown index, so an array the body writes cannot be passed. Errors name the call chain:
"cannot call f() in the body: f() -> g() prints at line 7".

Reductions: `parallel sum i in lo..hi { body }` (also min, max, all, any; `gpu parallel ...`
on the GPU) is an expression. Its body follows the rules above, except that it cannot write
arrays at all, and it must end with an expression: the iteration's value. A reduction nested
inside a parallel body, or inside a function such a body calls, runs sequentially within its
iteration. Exact semantics (identical in every implementation, whatever the thread count):

- sum: values int or trit (a trit counts -1 / 0 / +1); the result is the int
  wrap(v_lo + ... + v_hi-1), the true sum reduced into the balanced 40-trit range (tern's
  wrapping +). Wrapping addition is addition in Z/3^40, which is associative and
  commutative, so any grouping (chunks per core, a GPU tree) gives the same bits as the
  sequential left-to-right sum. Empty range: 0.
- min / max: values int or trit (same type as the result). Empty range: run-time error.
- all / any: values logic; Kleene AND / OR (= min / max on false < unknown < true). Every
  iteration is evaluated (no short circuit, as `&` / `|`). Empty range: true / false.
- floats are rejected: float + is not associative (a parallel sum would depend on the
  grouping, so the interpreter's left-to-right sum could not be matched without fixing one
  grouping everywhere), and min / max disagree on -0.0 / NaN by order. Sum scaled ints instead.
- If iterations fail, the interpreter (and the GPU path) report the lowest failing i.

Two outside names may refer to the same array; that is checked when the loop starts (an
array written in the body must not also be used under another name): see `alias_error`.
"""

from dataclasses import dataclass, field

from . import msl
from . import parser as P
from .runtime import TernError

# binary (two's complement) bit operations on ints, for hash functions and packed data
BIT_BUILTINS = {"bit_and", "bit_or", "bit_xor", "bit_shl", "bit_shr"}
# GF(3) and the trit algebra on trits (tern/tvec.py; CPU only: not in msl.BUILTINS)
TRIT_BUILTINS = {"gf3_add", "gf3_sub", "gf3_mul", "consensus", "accept"}

# builtins a body may call: no allocation, no I/O, results depend only on the arguments
PURE_BUILTINS = {"abs", "min", "max", "sign", "int", "float", "logic", "trit", "len",
                 "tvec_get", "tvec_len", "tvec_count", "tvec_all", "tvec_any",
                 "tvec_dot", "tvec_hamming", "tvec_agree", "tvec_sum", "tvec_find", "tvec_matches",
                 *BIT_BUILTINS, *TRIT_BUILTINS}

CONSTANTS = {"INT_MAX"}

NOT_A_FUNCTION = object()  # resolve() result for a function value that is not a top-level function


@dataclass
class ParInfo:
    free: list = field(default_factory=list)  # outside names the body reads, in first-use order
    written: set = field(default_factory=set)  # outside arrays written as a[i]
    arrays: set = field(default_factory=set)  # outside names used as arrays (indexed or passed to len / tvec_* / a function)
    first_use: dict = field(default_factory=dict)  # free name -> its first Name node
    site_calls: dict = field(default_factory=dict)  # name called in the body -> what resolve() gave
    callees: list = field(default_factory=list)  # Func nodes called, transitively, in first-call order
    recursive: list = field(default_factory=list)  # call chains (names) that recurse


def label(node):
    return "parallel for" if isinstance(node, P.ParFor) else f"parallel {node.op}"


def ends_with_value(body):
    return bool(body.stmts) and not isinstance(
        body.stmts[-1], (P.Let, P.Assign, P.SetIndex, P.If, P.While, P.For, P.Break, P.Continue, P.Return, P.Func, P.ParFor,
                            P.Extern))


def analyze(node, resolve=None, resolve_global=None):
    """Check a ParFor / ParReduce body; return what it reads and writes. Raises TernError.
    resolve(name): the P.Func a call at the loop site names if it is a top-level function, None for
    a builtin (or not a function), NOT_A_FUNCTION for a function value. resolve_global(name): the
    same for a name inside a top-level function's body."""
    resolve = resolve or (lambda name: None)
    resolve_global = resolve_global or resolve
    info = ParInfo()
    var = node.var
    reduce = isinstance(node, P.ParReduce)
    prefix = label(node)
    nest = []  # reductions nested in the body that are being checked (writes are not allowed in them)
    other_reads = {}  # array name -> pos of a read at an index other than the loop variable
    checked = {}  # id(Func) -> None once checked (memo)

    def bad(msg, pos):
        raise TernError(f"{prefix}: {msg}", pos)

    def local(name, scopes):
        return any(name in s for s in scopes)

    def use(node, scopes):
        name = node.name
        if name != var and not local(name, scopes) and name not in info.free:
            info.free.append(name)
            info.first_use[name] = node

    def block(b, scopes):
        scopes = scopes + [set()]
        for s in b.stmts:
            stmt(s, scopes)

    def stmt(s, scopes):
        match s:
            case P.Let(name=name, value=value, pos=pos):
                if name == var:
                    bad(f"cannot rebind the loop variable {var!r}", pos)
                expr(value, scopes)
                scopes[-1].add(name)
            case P.Assign(name=name, value=value, pos=pos):
                if name == var:
                    bad(f"cannot assign to the loop variable {var!r}", pos)
                if not local(name, scopes):
                    bad(f"cannot assign to {name!r}, which is declared outside the loop "
                        f"(iterations would race); only a[{var}] = ... may write outside state", pos)
                expr(value, scopes)
            case P.SetIndex(obj=obj, index=index, value=value, pos=pos):
                if reduce or nest:
                    bad("a reduction body cannot write arrays (use a parallel for)", pos)
                if not isinstance(obj, P.Name) or local(obj.name, scopes) or obj.name == var:
                    bad(f"only arrays declared outside the loop can be written, as a[{var}] = ...", pos)
                if not (isinstance(index, P.Name) and index.name == var):
                    bad(f"an array may only be written at the loop index: {obj.name}[{var}] = ...", pos)
                info.written.add(obj.name)
                info.arrays.add(obj.name)
                use(obj, scopes)
                expr(value, scopes)
            case P.If(cond=cond, then=then, orelse=orelse):
                expr(cond, scopes)
                block(then, scopes)
                if orelse is not None:
                    stmt(orelse, scopes)
            case P.While(cond=cond, body=body):
                expr(cond, scopes)
                block(body, scopes)
            case P.For(var=v, lo=lo, hi=hi, body=body, pos=pos):
                if v == var:
                    bad(f"cannot rebind the loop variable {var!r}", pos)
                if hi is None:  # iterating an array reads it at every index
                    if not isinstance(lo, P.Name):
                        bad("only a variable can be iterated in the body (for x in a)", pos)
                    if not local(lo.name, scopes) and lo.name != var:
                        info.arrays.add(lo.name)
                        other_reads.setdefault(lo.name, pos)
                expr(lo, scopes)
                if hi is not None:
                    expr(hi, scopes)
                block(body, scopes + [{v}])
            case P.Break() | P.Continue():
                pass  # (only inside a loop nested in the body: parser.check_jumps)
            case P.Block():
                block(s, scopes)
            case P.Func(pos=pos):
                bad("cannot define functions in the body", pos)
            case P.Return(pos=pos):
                bad("cannot return from inside the body", pos)
            case P.ParFor(pos=pos):
                bad("parallel loops cannot be nested (a reduction can be: it runs sequentially "
                    "inside each iteration)", pos)
            case _:
                expr(s, scopes)

    def expr(e, scopes):
        match e:
            case P.Literal() | P.TritLit() | P.LogicLit():
                pass
            case P.Name():
                use(e, scopes)
            case P.Unary(operand=operand):
                expr(operand, scopes)
            case P.Binary(left=left, right=right):
                expr(left, scopes)
                expr(right, scopes)
            case P.Index(obj=obj, index=index, pos=pos):
                if not isinstance(obj, P.Name):
                    bad("only a variable can be indexed in the body (a[j])", pos)
                if not local(obj.name, scopes) and obj.name != var:
                    info.arrays.add(obj.name)
                    if not (isinstance(index, P.Name) and index.name == var and not local(var, scopes)):
                        other_reads.setdefault(obj.name, pos)
                expr(obj, scopes)
                expr(index, scopes)
            case P.Call(func=P.Name(name=name), args=args, pos=pos) if not local(name, scopes) and name != var:
                if name == "print":
                    bad("cannot print in the body (output order would depend on scheduling)", pos)
                if name == "push":
                    bad("cannot push in the body (it allocates and changes a length)", pos)
                target = resolve(name)
                info.site_calls[name] = target
                if isinstance(target, P.Func):
                    if len(args) != len(target.params):
                        bad(f"{name}() takes {len(target.params)} arguments, got {len(args)}", pos)
                    callee(target, [name], pos)
                    for a in args:  # the callee may index an array anywhere
                        if isinstance(a, P.Name) and not local(a.name, scopes) and a.name != var:
                            info.arrays.add(a.name)
                            other_reads.setdefault(a.name, a.pos)
                        expr(a, scopes)
                    return
                if target is NOT_A_FUNCTION:
                    bad(f"cannot call {name}() in the body: only top-level functions can be called "
                        f"(not closures or function values)", pos)
                if name not in PURE_BUILTINS:
                    bad(f"cannot call {name}() in the body; only pure builtins "
                        f"({', '.join(sorted(PURE_BUILTINS))}) and parallel-safe top-level functions are allowed", pos)
                for a in args:
                    if isinstance(a, P.Name) and not local(a.name, scopes) and a.name != var:
                        info.arrays.add(a.name)  # (only if it turns out to be an array: see alias_error)
                    expr(a, scopes)
            case P.Call(pos=pos):
                bad("cannot call function values in the body", pos)
            case P.ListLit(pos=pos):
                bad("cannot build lists in the body (it allocates)", pos)
            case P.Slice(pos=pos):
                bad("cannot slice in the body (it allocates)", pos)
            case P.Field(pos=pos):
                bad("field access is not supported in the body", pos)
            case P.Match(subject=subject, arms=arms):
                expr(subject, scopes)
                for arm in arms:
                    if isinstance(arm.body, P.Block):
                        block(arm.body, scopes)
                    else:
                        expr(arm.body, scopes)
            case P.Block():
                block(e, scopes)
            case P.ParReduce(var=v, lo=lo, hi=hi, body=body, pos=pos):
                expr(lo, scopes)
                expr(hi, scopes)
                nested_reduce(e, scopes)
            case _:
                bad(f"{type(e).__name__} is not supported in the body", e.pos)

    def nested_reduce(e, scopes):
        if e.var == var:
            bad(f"cannot rebind the loop variable {var!r}", e.pos)
        if not ends_with_value(e.body):
            raise TernError(f"{label(e)}: the body must end with an expression (the value of an iteration)", e.pos)
        nest.append(e)
        block(e.body, scopes + [{e.var}])
        nest.pop()

    # -- functions called from the body
    def callee(fnode, chain, site):
        """Check a called top-level function (and its callees). chain: names from the body's call down."""
        if id(fnode) in checked:
            return
        if fnode in stack:
            info.recursive.append(chain)
            return
        stack.append(fnode)
        where = " -> ".join(f"{n}()" for n in chain)

        def no(msg, pos):
            line = f" at line {pos[0]}" if pos else ""
            raise TernError(f"{prefix}: cannot call {chain[0]}() in the body: {where} {msg}{line}", site)

        def fn_block(b, scopes):
            scopes = scopes + [set()]
            for s in b.stmts:
                fn_stmt(s, scopes)

        def fn_stmt(s, scopes):
            match s:
                case P.Let(name=name, value=value):
                    fn_expr(value, scopes)
                    scopes[-1].add(name)
                case P.Assign(name=name, value=value, pos=pos):
                    if not local(name, scopes):
                        no(f"assigns {name!r}, which is declared outside it", pos)
                    fn_expr(value, scopes)
                case P.SetIndex(pos=pos):
                    no("writes an array element (only the loop body itself may write, as a[i] = ...)", pos)
                case P.If(cond=cond, then=then, orelse=orelse):
                    fn_expr(cond, scopes)
                    fn_block(then, scopes)
                    if orelse is not None:
                        fn_stmt(orelse, scopes)
                case P.While(cond=cond, body=body):
                    fn_expr(cond, scopes)
                    fn_block(body, scopes)
                case P.For(var=v, lo=lo, hi=hi, body=body, pos=pos):
                    if hi is None and not isinstance(lo, P.Name):
                        no("iterates over something other than a variable (for x in f(y))", pos)
                    fn_expr(lo, scopes)
                    if hi is not None:
                        fn_expr(hi, scopes)
                    fn_block(body, scopes + [{v}])
                case P.Break() | P.Continue():
                    pass
                case P.Block():
                    fn_block(s, scopes)
                case P.Return(value=value):
                    if value is not None:
                        fn_expr(value, scopes)
                case P.Func(pos=pos):
                    no("defines a nested function", pos)
                case P.ParFor(pos=pos):
                    no("runs a parallel for", pos)
                case P.Extern(pos=pos):
                    no("declares an extern function", pos)
                case _:
                    fn_expr(s, scopes)

        def fn_expr(e, scopes):
            match e:
                case P.Literal(value=v, pos=pos):
                    if isinstance(v, str):
                        no("uses a string", pos)
                case P.TritLit() | P.LogicLit():
                    pass
                case P.Name(name=name, pos=pos):
                    if not local(name, scopes) and name not in CONSTANTS:
                        no(f"reads {name!r} from outside it (functions called in a parallel body may use only "
                           f"their parameters and locals: pass {name} as an argument)", pos)
                case P.Unary(operand=operand):
                    fn_expr(operand, scopes)
                case P.Binary(left=left, right=right):
                    fn_expr(left, scopes)
                    fn_expr(right, scopes)
                case P.Index(obj=obj, index=index, pos=pos):
                    if not isinstance(obj, P.Name):
                        no("indexes something other than a variable (a[j][k], f(x)[j])", pos)
                    fn_expr(obj, scopes)
                    fn_expr(index, scopes)
                case P.Call(func=P.Name(name=name), args=args, pos=pos) if not local(name, scopes):
                    if name == "print":
                        no("prints", pos)
                    if name == "push":
                        no("pushes to a list", pos)
                    target = resolve_global(name)
                    if isinstance(target, P.Func):
                        if len(args) != len(target.params):
                            no(f"calls {name}() with {len(args)} arguments (it takes {len(target.params)})", pos)
                        callee(target, chain + [name], site)
                    elif name not in PURE_BUILTINS:
                        no(f"calls {name}(), which is not a pure builtin or a top-level function", pos)
                    for a in args:
                        fn_expr(a, scopes)
                case P.Call(pos=pos):
                    no("calls a function value", pos)
                case P.ListLit(pos=pos):
                    no("builds a list (it allocates)", pos)
                case P.Slice(pos=pos):
                    no("slices (it allocates)", pos)
                case P.Field(pos=pos):
                    no("uses a field", pos)
                case P.Match(subject=subject, arms=arms):
                    fn_expr(subject, scopes)
                    for arm in arms:
                        if isinstance(arm.body, P.Block):
                            fn_block(arm.body, scopes)
                        else:
                            fn_expr(arm.body, scopes)
                case P.Block():
                    fn_block(e, scopes)
                case P.ParReduce(var=v, lo=lo, hi=hi, body=body, pos=pos):
                    fn_expr(lo, scopes)
                    fn_expr(hi, scopes)
                    if not ends_with_value(body):
                        no(f"has a parallel {e.op} whose body does not end with an expression", pos)
                    fn_block(body, scopes + [{v}])
                case _:
                    no(f"uses {type(e).__name__}", e.pos)

        fn_block(fnode.body, [set(fnode.params)])
        stack.pop()
        checked[id(fnode)] = None
        if fnode not in info.callees:
            info.callees.append(fnode)

    stack = []
    if reduce and not ends_with_value(node.body):
        bad("the body must end with an expression (the value of an iteration)", node.pos)
    block(node.body, [])
    if node.target == "gpu" and info.recursive:
        chain = info.recursive[0]
        raise TernError(f"gpu {prefix}: {' -> '.join(f'{n}()' for n in chain)} is recursive; "
                        f"the GPU cannot run recursive functions (use the CPU: {prefix})", node.pos)
    for name in sorted(info.written & set(other_reads), key=lambda n: other_reads[n]):
        raise TernError(f"{prefix}: {name!r} is written as {name}[{var}] but also read at another index "
                        f"or passed to a function (iterations would race)", other_reads[name])
    return info


def walk(node):
    """Every node under node (itself first), pre-order: the order the compiler checks a body in.
    A gpu kernel / fn's body is typed GPU code (tern/gpuk.py): not descended into."""
    yield node
    if isinstance(node, P.GpuFunc):
        return
    for v in vars(node).values():
        for c in v if isinstance(v, list) else [v]:
            if isinstance(c, P.Arm):
                if c.guard is not None:
                    yield from walk(c.guard)
                yield from walk(c.body)
            elif isinstance(c, P.Node):
                yield from walk(c)


GPU_FLOAT = "float values are not supported on the GPU (Metal has no f64); use `parallel for` (CPU, exact f64)"


FLOATISH = ("f", "a", "l")  # expression kinds: float, floats, list[float]; "n" not float, "?" unknown
ARRAY_FNS = {"len", "tvec_get", "tvec_len", "tvec_count", "tvec_all", "tvec_any", "tvec_dot", "tvec_hamming",
             "tvec_agree", "tvec_sum", "tvec_find", "tvec_matches"}


def expr_kind(n, name_kind, local=None):
    """What kind of value expression n has, as far as can be told without types: "f" float, "a"
    floats, "l" list[float], "n" something else, "?" unknown. name_kind(name) classifies names."""
    def k(n):
        match n:
            case P.Literal(value=v):
                return "f" if type(v) is float else "n"
            case P.TritLit() | P.LogicLit():
                return "n"
            case P.Name(name=name):
                return local[name] if local is not None and name in local else name_kind(name)
            case P.Binary(op=op, left=l, right=r) if op in ("+", "-", "*", "/", "%"):
                kl, kr = k(l), k(r)
                return "a" if "a" in (kl, kr) else "f" if "f" in (kl, kr) else "n" if kl == kr == "n" else "?"
            case P.Binary():
                return "n"
            case P.Unary(op=op, operand=o):
                return k(o) if op == "-" else "n"
            case P.Index(obj=o):
                ko = k(o)
                return "f" if ko in ("a", "l") else "?" if ko == "?" else "n"
            case P.ListLit(items=items):
                ks = [k(x) for x in items]
                return "l" if "f" in ks else "n" if all(x == "n" for x in ks) else "?"
            case P.Call(func=P.Name(name=fname), args=args):
                if fname in ("abs", "min", "max") and args:
                    ks = [k(a) for a in args]
                    return "f" if "f" in ks else "n" if all(x == "n" for x in ks) else "?"
                return {"floats_zeros": "a", "ints_zeros": "n", "float": "f", "int": "n", "len": "n", "str": "n",
                        "tvec": "n", "logic": "n", "trit": "n", "sign": "n"}.get(fname, "?")
        return "?"
    return k(n)


def gpu_error(node, resolve, name_kind, strict):
    """The interpreter's check of a `gpu parallel` body, mirroring the compiler's (par_check_nodes):
    builtins the GPU lacks, then float values (Metal has no f64) at the first such node in the
    same (pre-order) walk, with the same messages. name_kind(name) classifies names from outside
    the body (expr_kind). strict: a name of unknown kind ("?") before the first offending node
    means the answer is unknown, so return None (the static pass; the loop-start pass knows every
    outside value). A float the walk can't see (a function's result) is caught when it is stored.
    Returns (message, pos) or None."""
    prefix = f"gpu {label(node)}"
    nodes = list(walk(node.body))
    fn_names, array_uses = set(), set()
    for n in nodes:
        if isinstance(n, (P.Index, P.SetIndex)):
            array_uses.add(id(n.obj))
        if isinstance(n, P.Call) and isinstance(n.func, P.Name):
            fn_names.add(id(n.func))
            if isinstance(resolve(n.func.name), P.Func):
                array_uses.update(id(a) for a in n.args)
                continue
            if n.func.name not in msl.BUILTINS:
                return f"{prefix}: {n.func.name}() is not supported on the GPU", n.pos
            if n.func.name in ARRAY_FNS and n.args:
                array_uses.add(id(n.args[0]))
    local = {node.var: "n"}
    for n in nodes:
        if isinstance(n, P.Let):
            local[n.name] = expr_kind(n.value, name_kind, local)
        elif isinstance(n, P.For):
            local[n.var] = "n" if n.hi is not None else "?"
        elif isinstance(n, P.ParReduce):
            local[n.var] = "n"
        elif not isinstance(n, P.Node) or id(n) in fn_names or isinstance(n, (P.Block, P.SetIndex, P.Assign)):
            continue
        else:
            kind = expr_kind(n, name_kind, local)
            if kind == "?" and isinstance(n, P.Name) and strict:
                return None
            if kind == "l" and id(n) in array_uses:
                return (f"{prefix}: list[float] values are not supported on the GPU (only arrays of int, trit "
                        f"and logic)"), n.pos
            if kind == "a" and id(n) not in array_uses:
                return (f"{prefix}: values of type floats are not allowed in the body (only int, float, trit, "
                        f"logic, and outside arrays read or written by index)"), n.pos
            if kind in FLOATISH:
                return f"{prefix}: {GPU_FLOAT}", n.pos
    return None


def gpu_static_check(prog):
    """Before the interpreter runs a program: gpu_error for every `gpu` loop, with names classified
    by every `let` / assignment of them in the program (a name bound to kinds that differ, a
    parameter or a pattern variable is unknown), so a program the compiler rejects fails before
    printing anything. Raises TernError."""
    funcs = {s.name: s for s in prog.stmts if isinstance(s, P.Func)}
    kinds = {}

    def note(name, kind):
        kinds[name] = kind if kinds.get(name, kind) == kind else "?"
    loops = []
    for n in walk(prog):
        match n:
            case P.Let(name=name, value=value) | P.Assign(name=name, value=value):
                note(name, expr_kind(value, lambda x: kinds.get(x, "?")))
            case P.Func(params=params):
                for p in params:
                    note(p, "?")
            case P.For(var=var, hi=hi):
                note(var, "n" if hi is not None else "?")
            case P.ParFor(var=var) | P.ParReduce(var=var):
                note(var, "n")
                if n.target == "gpu":
                    loops.append(n)
    for n in loops:
        err = gpu_error(n, funcs.get, lambda x: kinds.get(x, "?"), strict=True)
        if err:
            raise TernError(*err)


def alias_error(info, values, is_array):
    """Run-time check at loop start: a written array must not be reachable under another name.
    values: name -> value (or pointer); is_array(v) says whether a value is an array.
    Returns an error message or None."""
    for w in sorted(info.written):
        for other in info.free:
            if other != w and other in info.arrays and is_array(values[other]) and values[other] is values[w]:
                return (f"parallel for: {w!r} and {other!r} are the same array; an array written "
                        f"in the body cannot also be used under another name")
    return None
