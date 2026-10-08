"""Static rules for `parallel for` bodies, shared by the interpreter and the compiler.

`parallel for i in lo..hi { body }` means exactly the sequential loop over lo <= i < hi.
Running iterations concurrently (CPU threads, GPU threads) is only allowed to change
nothing observable, so the body must make iterations independent. The rules checked here
are syntactic; the compiler adds type rules on top (see `check_types` in compiler.py):

- The body may read any variable from outside the loop.
- It may write elements of outside arrays only as `a[i] = v`, with `a` an outside variable
  and the index exactly the loop variable. A written array may be read only as `a[i]` too
  (reading a[j] would see another iteration's write, or not, depending on timing).
- It may declare locals (`let`) and assign them; it may not assign outside variables or the
  loop variable (`let i = ...` shadowing the loop variable is rejected as well).
- No functions (`fn`), `return`, nested `parallel for`, list literals, field access,
  printing, `push`, or calls other than the pure, non-allocating builtins below.
- Indexing must be of a variable (`a[j]`, not `f(x)[j]` or `a[j][k]`).

Two outside names may refer to the same array; that is checked when the loop starts (an
array written in the body must not also be used under another name): see `alias_error`.
"""

from dataclasses import dataclass, field

from . import parser as P
from .runtime import TernError

# builtins a body may call: no allocation, no I/O, results depend only on the arguments
PURE_BUILTINS = {"abs", "min", "max", "sign", "int", "float", "logic", "trit", "len",
                 "tvec_get", "tvec_len", "tvec_count", "tvec_all", "tvec_any"}


@dataclass
class ParInfo:
    free: list = field(default_factory=list)  # outside names the body reads, in first-use order
    written: set = field(default_factory=set)  # outside arrays written as a[i]
    arrays: set = field(default_factory=set)  # outside names used as arrays (indexed or passed to len / tvec_*)
    first_use: dict = field(default_factory=dict)  # free name -> its first Name node


def analyze(node):
    """Check a ParFor's body; return what it reads and writes. Raises TernError."""
    info = ParInfo()
    var = node.var
    other_reads = {}  # array name -> pos of a read at an index other than the loop variable

    def bad(msg, pos):
        raise TernError(f"parallel for: {msg}", pos)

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
            case P.Block():
                block(s, scopes)
            case P.Func(pos=pos):
                bad("cannot define functions in the body", pos)
            case P.Return(pos=pos):
                bad("cannot return from inside the body", pos)
            case P.ParFor(pos=pos):
                bad("parallel loops cannot be nested", pos)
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
                    if not (isinstance(index, P.Name) and index.name == var):
                        other_reads.setdefault(obj.name, pos)
                expr(obj, scopes)
                expr(index, scopes)
            case P.Call(func=P.Name(name=name), args=args, pos=pos) if not local(name, scopes):
                if name == "print":
                    bad("cannot print in the body (output order would depend on scheduling)", pos)
                if name == "push":
                    bad("cannot push in the body (it allocates and changes a length)", pos)
                if name not in PURE_BUILTINS:
                    bad(f"cannot call {name}() in the body; only pure builtins are allowed "
                        f"({', '.join(sorted(PURE_BUILTINS))})", pos)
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
            case _:
                bad(f"{type(e).__name__} is not supported in the body", e.pos)

    block(node.body, [])
    for name in sorted(info.written & set(other_reads), key=lambda n: other_reads[n]):
        raise TernError(f"parallel for: {name!r} is written as {name}[{var}] but also read at another index "
                        f"(iterations would race)", other_reads[name])
    return info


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
