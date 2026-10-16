"""User-defined data types: records, sum types, tuples, and pattern matching.

Shared by the interpreter and the compiler:
- `TypeEnv` holds the declared types (`type Point = { x: int, y: int }`,
  `type Option[a] = Some(a) | None`) and their constructors.
- `check_program` is a static pass run before a program executes or compiles: it validates the
  declarations, the patterns (constructors, arities, record fields, repeated names) and the
  exhaustiveness of every `match` that uses guards or pattern nodes, and that `let` patterns are
  irrefutable. Both implementations therefore report these errors identically, before running.
- the interpreter's run-time values (`Variant`, `RecordVal`, `Constructor`; tuples are Python
  tuples) and their printed form;
- the prelude (`Option`, `Result` and helpers), available to every program.
"""

from pathlib import Path

from . import parser as P
from .runtime import Logic, TernError, Trit, show

# ground type names usable in annotations (the compiler's names for them)
GROUND = {"int", "float", "str", "trit", "logic", "unit", "tvec", "ints", "trits", "floats", "fmatrix",
          "tfloat", "rational", "decimal"}
# built-in type constructors with one type argument: list[T], chan[T], task[T], set[T] (and map[K, V])
CONTAINERS = ("list", "chan", "task", "set")
# FFI-only type names (tern/ffi.py): valid in extern declarations, not in annotations
C_TYPES = {"int64": "int", "int32": "int", "uint8": "int", "double": "float", "float32": "float", "bool": "logic",
           "cstr": "str", "ptr": None}

PRELUDE = """
type Option[a] = Some(a) | None
type Result[a, e] = Ok(a) | Err(e)
fn unwrap_or(o, default) { return match o { Some(x) => x, None => default } }
fn is_some(o) { return match o { Some(_) => true, None => false } }
fn is_none(o) { return match o { Some(_) => false, None => true } }
fn map_option(o, f) { return match o { Some(x) => Some(f(x)), None => None } }
fn and_then(o, f) { return match o { Some(x) => f(x), None => None } }
fn ok_or(o, e) { return match o { Some(x) => Ok(x), None => Err(e) } }
fn is_ok(r) { return match r { Ok(_) => true, Err(_) => false } }
fn is_err(r) { return match r { Ok(_) => false, Err(_) => true } }
fn result_or(r, default) { return match r { Ok(x) => x, Err(_) => default } }
fn map_result(r, f) { return match r { Ok(x) => Ok(f(x)), Err(e) => Err(e) } }
fn map_err(r, f) { return match r { Ok(x) => Ok(x), Err(e) => Err(f(e)) } }
fn and_then_result(r, f) { return match r { Ok(x) => f(x), Err(e) => Err(e) } }
fn ok(r) { return match r { Ok(x) => Some(x), Err(_) => None } }
fn opt_eq(a, b) { return match (a, b) { (Some(x), Some(y)) => x == y, _ => unknown } }
fn opt_ne(a, b) { return match (a, b) { (Some(x), Some(y)) => x != y, _ => unknown } }
fn get_env(name) { if has_env(name) { return Some(env(name)) }; return None }
"""
# sorting, list utilities, Deque, Heap, assertions (written in tern; see the file's header)
PRELUDE += (Path(__file__).parent / "std" / "prelude.tern").read_text()  # (see tern/std/__init__.py)
PRELUDE_FILE = "<prelude>"  # the file name prelude positions carry (errors in it name their caller)


def library_pos(pos):
    """Is pos in the prelude or a std module (tern/std), or the call inside a builtin's function value
    (compiler.builtin_values: (line, col, file, "builtin value"))? Errors there are reported at the
    user's call."""
    return len(pos) > 3 or len(pos) > 2 and (pos[2] == PRELUDE_FILE or str(pos[2]).startswith("tern/std/"))


def short(name):
    """A type / constructor name as declared: without the module prefix tern/modules.py adds."""
    return name.rsplit(".", 1)[-1]


def prelude_names():
    """Names the prelude defines (types, constructors, functions): visible in every module."""
    out = set()
    for s in P.parse(PRELUDE).stmts:
        out.add(s.name)
        if isinstance(s, P.TypeDecl):
            out.update(c for c, _ in s.variants or [])
    return out


class TypeEnv:
    """Declared types: name -> TypeDecl, constructor name -> (TypeDecl, tag)."""

    def __init__(self):
        self.decls, self.ctors = {}, {}

    def fields(self, decl):
        return [f for f, _ in decl.fields]

    def declare_all(self, decls):
        for d in decls:
            if not short(d.name)[:1].isupper():
                raise TernError(f"type name {d.name!r} must start with an uppercase letter", d.pos)
            if d.name in self.decls or d.name in GROUND or d.name in CONTAINERS:
                raise TernError(f"type {d.name!r} is already defined", d.pos)
            if len(set(d.params)) != len(d.params):
                raise TernError(f"type {d.name}: repeated type parameter", d.pos)
            for p in d.params:
                if p in GROUND or p in CONTAINERS or p[:1].isupper():
                    raise TernError(f"type parameter {p!r} must be a lowercase name that is not a type", d.pos)
            self.decls[d.name] = d
            if d.fields is not None:
                names = [f for f, _ in d.fields]
                if not names:
                    raise TernError(f"record type {d.name} needs at least one field", d.pos)
                if len(set(names)) != len(names):
                    raise TernError(f"record type {d.name}: repeated field", d.pos)
            else:
                for tag, (c, args) in enumerate(d.variants):
                    if not short(c)[:1].isupper():
                        raise TernError(f"constructor name {c!r} must start with an uppercase letter", d.pos)
                    if c in self.ctors:
                        raise TernError(f"constructor {c!r} is already defined", d.pos)
                    self.ctors[c] = (d, tag)
        for d in decls:
            for t in ([t for _, t in d.fields] if d.fields is not None else [t for _, ts in d.variants for t in ts]):
                self.check_type(t, d.params)

    def check_type(self, t, params, annotation=False):
        """Check that a type expression names known types with the right number of arguments.
        params: the type parameters in scope; annotation: in a `let` / `fn` annotation (where `_`
        stands for an inferred type) rather than a type declaration."""
        match t:
            case P.TyTuple(items=items):
                for i in items:
                    self.check_type(i, params, annotation)
            case P.TyFn(params=ps, ret=ret):
                for i in [*ps, ret]:
                    self.check_type(i, params, annotation)
            case P.TyName(name="tensor", args=args, pos=pos):
                from .tensor import MAX_RANK, is_dtype
                if len(args) != 2:
                    raise TernError(f"type tensor takes 2 type arguments (a dtype and a rank), got {len(args)}", pos)
                d, r = args
                if not (isinstance(d, P.TyName) and not d.args and (is_dtype(d.name) or d.name == "_")):
                    raise TernError(f"tensor dtype must be trit, ptrit, int8, int16, int32, int64, q1..q31, float32 or "
                                    f"float64, got {P.show_ty(d)}", d.pos)
                if not (isinstance(r, P.TyName) and not r.args and (r.name.isdigit() and 1 <= int(r.name) <= MAX_RANK
                                                                    or r.name == "_")):
                    raise TernError(f"tensor rank must be 1..{MAX_RANK}, got {P.show_ty(r)}", r.pos)
            case P.TyName(name=name, args=args, pos=pos) if name.isdigit():
                raise TernError(f"{name} is not a type (a number is only a tensor's rank)", pos)
            case P.TyName(name=name, args=args, pos=pos):
                for a in args:
                    self.check_type(a, params, annotation)
                want = (0 if name in params or name in GROUND or (annotation and name == "_")
                        else 2 if name == "map" else 1 if name in CONTAINERS
                        else len(self.decls[name].params) if name in self.decls else None)
                if want is None and name in C_TYPES:
                    use = f"; use {C_TYPES[name]}" if C_TYPES[name] else ""
                    raise TernError(f"{name!r} is a C type, only valid in extern declarations{use}", pos)
                if want is None:
                    if annotation and name[:1].islower() and "." not in name:
                        raise TernError(f"unknown type {name!r} (declare a type parameter as fn f[{name}](...))", pos)
                    raise TernError(f"unknown type {name!r}", pos)
                if len(args) != want:
                    raise TernError(f"type {name} takes {want} type arguments, got {len(args)}", pos)


# ------------------------------------------------------------------ static checks


def children(node):
    """Child nodes, arm guards and bodies included (patterns are checked separately). A gpu
    kernel / fn's body is typed GPU code, checked by tern/gpuk.py instead."""
    if isinstance(node, P.GpuFunc):
        return
    for v in vars(node).values():
        for c in v if isinstance(v, list) else [v]:
            if isinstance(c, P.Arm):
                if c.guard is not None:
                    yield c.guard
                yield c.body
            elif isinstance(c, P.Node) and not isinstance(c, (P.PVar, P.PCtor, P.PTuple, P.PRecord)):
                yield c


def nodes(node):
    yield node
    for c in children(node):
        yield from nodes(c)


def own_nodes(node):
    """nodes() without descending into nested function definitions."""
    yield node
    for c in children(node):
        if not isinstance(c, P.Func):
            yield from own_nodes(c)


def pattern_vars(pat):
    """The PVar nodes of a pattern, in order."""
    if isinstance(pat, P.PVar):
        return [pat]
    subs = pat.args if isinstance(pat, P.PCtor) else pat.items if isinstance(pat, P.PTuple) else \
        pat.pats if isinstance(pat, P.PRecord) else []
    return [v for s in subs for v in pattern_vars(s)]


def check_program(prog, env):
    """Register prog's type declarations in env and check its patterns (see the module doc)."""
    env.declare_all([s for s in prog.stmts if isinstance(s, P.TypeDecl)])
    check_annotations(prog, env)
    for n in nodes(prog):
        if isinstance(n, (P.Let, P.Func)):
            not_ctor(env, n.name, n.pos)
        if isinstance(n, P.Func):
            for p in n.params:
                not_ctor(env, p, n.pos)
        if isinstance(n, P.Match) and n.general:
            rows = []
            for arm in n.arms:
                norm = normalize(env, arm.pattern)
                if arm.guard is None:
                    rows.append([norm])
            witness = missing(env, rows, 1, n.pos)
            if witness is not None:
                raise TernError(f"non-exhaustive match: missing {witness[0]}", n.pos)
        if isinstance(n, P.LetPat):
            witness = missing(env, [[normalize(env, n.pattern)]], 1, n.pos)
            if witness is not None:
                raise TernError(f"refutable pattern in let: missing {witness[0]}", n.pos)
    check_try(prog, None)


def check_try(node, where):
    """`expr?` returns from the innermost enclosing function: an error at the top level (where is
    None) and in a parallel body (where is "parallel"), whose bodies are not functions."""
    if isinstance(node, P.Try) and where != "fn":
        raise TernError("'?' outside a function: it returns Err / None / unknown from the enclosing function"
                        if where is None else "'?' inside a parallel body (it would return from it)", node.pos)
    if isinstance(node, P.Func):  # falling off the end would return () where a value is expected
        own = list(own_nodes(node.body))
        tried = next((n for n in own if isinstance(n, P.Try)), None)
        if tried is not None and not any(isinstance(n, P.Return) for n in own):
            raise TernError(f"{node.name}() uses '?' but never returns a value: end it with "
                            f"`return Ok(...)` or `return Some(...)` (a logic value for `?` on logic)", tried.pos)
    for c in children(node):
        check_try(c, "fn" if isinstance(c, P.Func) else "parallel" if isinstance(c, (P.ParFor, P.ParReduce))
                  else where)


def check_annotations(node, env, params=()):
    """Check the type annotations of `let` / `fn` (tern/parser.py) in node: known type names,
    arities, and type parameters, which are in scope in the function's body (nested functions
    included) and must not be re-declared there."""
    for n in children(node):
        if isinstance(n, P.Func):
            for p in n.tparams:
                if p in GROUND or p in CONTAINERS or p == "_" or not p[:1].islower():
                    raise TernError(f"type parameter {p!r} must be a lowercase name that is not a type", n.pos)
                if p in params:
                    raise TernError(f"type parameter {p!r} is already declared by an enclosing function", n.pos)
                if p in env.decls:
                    raise TernError(f"type parameter {p!r} is the name of a type", n.pos)
            if len(set(n.tparams)) != len(n.tparams):
                raise TernError(f"fn {n.name}: repeated type parameter", n.pos)
            inner = (*params, *n.tparams)
            for a in [*(n.anns or []), n.ret_ann]:
                if a is not None:
                    env.check_type(a, inner, annotation=True)
            check_annotations(n, env, inner)
            continue
        if isinstance(n, (P.Let, P.LetPat)) and n.ann is not None:
            env.check_type(n.ann, params, annotation=True)
        check_annotations(n, env, params)


def not_ctor(env, name, pos):
    if name in env.ctors:
        raise TernError(f"{name!r} is a constructor and cannot be bound", pos)


def normalize(env, pat):
    """A pattern as None (matches anything), ("lit", kind, v), ("ctor", decl, tag, subs),
    ("tup", n, subs) or ("rec", decl, subs in field order); checks it on the way."""
    seen = set()
    for v in pattern_vars(pat):
        not_ctor(env, v.name, v.pos)
        if v.name in seen:
            raise TernError(f"{v.name!r} is bound twice in one pattern", v.pos)
        seen.add(v.name)
    return _norm(env, pat)


def _norm(env, pat):
    match pat:
        case ("wild",) | ("unit", _) | P.PVar():  # unit has one value: `()` covers it
            return None
        case (kind, v):
            return ("lit", kind, v)
        case P.PTuple(items=items):
            return ("tup", len(items), [_norm(env, i) for i in items])
        case P.PCtor(name=name, args=args, pos=pos):
            if name not in env.ctors:
                if name in env.decls and env.decls[name].fields is not None:
                    raise TernError(f"record pattern needs fields: {name} {{ ... }}", pos)
                raise TernError(f"unknown constructor {name!r}", pos)
            decl, tag = env.ctors[name]
            want = len(decl.variants[tag][1])
            if len(args) != want:
                raise TernError(f"{name} has {want} fields, the pattern gives {len(args)}", pos)
            return ("ctor", decl, tag, [_norm(env, a) for a in args])
        case P.PRecord(type_name=name, names=names, pats=pats, rest=rest, pos=pos):
            decl = env.decls.get(name)
            if decl is None or decl.fields is None:
                raise TernError(f"{name!r} is not a record type", pos)
            fields = env.fields(decl)
            for f in names:
                if f not in fields:
                    raise TernError(f"{name} has no field {f!r}", pos)
            if len(set(names)) != len(names):
                raise TernError(f"record pattern {name}: repeated field", pos)
            if not rest and len(names) != len(fields):
                absent = ", ".join(f for f in fields if f not in names)
                raise TernError(f"record pattern {name} is missing {absent} (add .. to ignore fields)", pos)
            by = dict(zip(names, pats))
            return ("rec", decl, [_norm(env, by[f]) if f in by else None for f in fields])
    raise TernError("bad pattern", getattr(pat, "pos", None))


def head(p):
    """What a normalized pattern's outermost constructor belongs to, for mixing checks."""
    if p[0] == "lit":
        return ("lit", p[1])
    if p[0] == "ctor":
        return ("sum", p[1].name)
    if p[0] == "tup":
        return ("tup", p[1])
    return ("rec", p[1].name)


def describe(h):
    if h[0] == "lit":
        return {"int": "integers", "trit": "trits", "logic": "logic values"}[h[1]]
    if h[0] == "tup":
        return f"{h[1]}-tuples"
    return h[1]


LIT_SHOW = {"trit": lambda v: f"'{'-0+'[v + 1]}'", "logic": lambda v: {-1: "false", 0: "unknown", 1: "true"}[v],
            "int": str}


def show_ctor(env, c, subs):
    """Witness text for constructor c (as from ctor_key) applied to sub-witnesses."""
    kind = c[0]
    if kind == "lit":
        return LIT_SHOW[c[1]](c[2])
    if kind == "tup":
        return f"({', '.join(subs)})"
    if kind == "rec":
        fields = [f for f, _ in env.decls[c[1]].fields]
        return f"{short(c[1])} {{ {', '.join(f'{f}: {s}' for f, s in zip(fields, subs))} }}"
    name = short(env.decls[c[1]].variants[c[2]][0])
    return f"{name}({', '.join(subs)})" if subs else name


def ctor_key(p):
    """(constructor, arity) of a non-wild normalized pattern."""
    if p[0] == "lit":
        return ("lit", p[1], p[2]), 0
    if p[0] == "ctor":
        return ("ctor", p[1].name, p[2]), len(p[3])
    if p[0] == "tup":
        return ("tup", p[1]), p[1]
    return ("rec", p[1].name), len(p[2])


def subs_of(p):
    return p[3] if p[0] == "ctor" else p[2]


def missing(env, rows, n, pos):
    """A list of n witness strings for values no row matches (Maranget's usefulness), or None."""
    if n == 0:
        return None if rows else []
    heads = [r[0] for r in rows if r[0] is not None]
    kinds = {head(p) for p in heads}
    if len(kinds) > 1:
        raise TernError(f"match patterns mix {' and '.join(sorted(describe(k) for k in kinds))}", pos)
    complete = None  # every constructor of the column's type, if the patterns name all of them
    if heads:
        p = heads[0]
        if p[0] == "ctor":
            decl = p[1]
            allc = [(("ctor", decl.name, t), len(a)) for t, (_, a) in enumerate(decl.variants)]
        elif p[0] in ("tup", "rec"):
            allc = [ctor_key(p)]
        elif p[1] in ("trit", "logic"):
            allc = [(("lit", p[1], v), 0) for v in (-1, 0, 1)]
        else:
            allc = None  # integers: never complete
        if allc is not None:
            used = {ctor_key(h)[0] for h in heads}
            if all(c in used for c, _ in allc):
                complete = allc
            else:
                absent = next(c for c, _ in allc if c not in used)
    if complete is not None:
        for c, arity in complete:
            spec = []
            for r in rows:
                if r[0] is None:
                    spec.append([None] * arity + r[1:])
                elif ctor_key(r[0])[0] == c:
                    spec.append(list(subs_of(r[0]) if arity else []) + r[1:])
            w = missing(env, spec, arity + n - 1, pos)
            if w is not None:
                return [show_ctor(env, c, w[:arity])] + w[arity:]
        return None
    w = missing(env, [r[1:] for r in rows if r[0] is None], n - 1, pos)
    if w is None:
        return None
    if heads and allc is not None:
        arity = dict(allc)[absent]
        return [show_ctor(env, absent, ["_"] * arity)] + w
    return ["_"] + w


# ------------------------------------------------------------------ interpreter values


def show_inner(v):
    """A value inside a record / variant / tuple: strings are quoted."""
    return f'"{v}"' if isinstance(v, str) else show(v)


class Variant:
    __slots__ = ("tname", "ctor", "tag", "args")

    def __init__(self, tname, ctor, tag, args):
        self.tname, self.ctor, self.tag, self.args = tname, ctor, tag, args

    def __str__(self):
        return f"{short(self.ctor)}({', '.join(show_inner(a) for a in self.args)})" if self.args else short(self.ctor)

    __repr__ = __str__


class RecordVal:
    __slots__ = ("tname", "fields")

    def __init__(self, tname, fields):
        self.tname, self.fields = tname, fields

    def __str__(self):
        return f"{short(self.tname)} {{ {', '.join(f'{k}: {show_inner(v)}' for k, v in self.fields.items())} }}"

    __repr__ = __str__


class Constructor:
    """A constructor with fields, as a function value."""

    def __init__(self, tname, name, tag, arity):
        self.tname, self.name, self.tag, self.arity = tname, name, tag, arity

    def __call__(self, *args):
        if len(args) != self.arity:
            raise TernError(f"{self.name}() takes {self.arity} arguments, got {len(args)}")
        return Variant(self.tname, self.name, self.tag, args)

    def __repr__(self):
        return f"<fn {self.name}>"


def constructor_values(decls):
    """name -> run-time value for the constructors of decls (unit constructors are values)."""
    out = {}
    for d in decls:
        for tag, (c, args) in enumerate(d.variants or []):
            out[c] = Constructor(d.name, c, tag, len(args)) if args else Variant(d.name, c, tag, ())
    return out


def match_pattern(pat, v, binds):
    """Does the interpreter value v match pat? Binds pattern variables into binds."""
    match pat:
        case ("wild",):
            return True
        case ("unit", _):
            return v is None
        case P.PVar(name=name):
            binds[name] = v
            return True
        case ("trit", x):
            return isinstance(v, Trit) and v.v == x
        case ("logic", x):
            return isinstance(v, Logic) and v.v == x
        case ("int", x):
            return type(v) is int and v == x
        case P.PCtor(name=name, args=args):
            return (isinstance(v, Variant) and v.ctor == name
                    and all(match_pattern(a, x, binds) for a, x in zip(args, v.args)))
        case P.PTuple(items=items):
            return (isinstance(v, tuple) and len(v) == len(items)
                    and all(match_pattern(a, x, binds) for a, x in zip(items, v)))
        case P.PRecord(type_name=name, names=names, pats=pats):
            return (isinstance(v, RecordVal) and v.tname == name
                    and all(match_pattern(p, v.fields[f], binds) for f, p in zip(names, pats)))
    return False


def with_prelude(prog):
    """prog with the prelude's types and the prelude functions it uses (and does not define itself),
    and the prelude functions those use, in front: for the compiler, which checks and compiles a
    whole program at once."""
    pre = P.parse(PRELUDE, PRELUDE_FILE)
    defined = set()
    for s in prog.stmts:
        if isinstance(s, (P.Func, P.Let)):
            defined.add(s.name)
        elif isinstance(s, P.LetPat):
            defined.update(v.name for v in pattern_vars(s.pattern))
    funcs = {s.name: s for s in pre.stmts if isinstance(s, P.Func)}
    keep, todo = set(), [n.name for n in nodes(prog) if isinstance(n, P.Name)]
    while todo:  # the prelude functions prog uses, and the ones they use
        name = todo.pop()
        if name in funcs and name not in keep and name not in defined:
            keep.add(name)
            todo.extend(n.name for n in nodes(funcs[name]) if isinstance(n, P.Name))
    stmts = [s for s in pre.stmts if isinstance(s, P.TypeDecl) or (isinstance(s, P.Func) and s.name in keep)]
    return P.Block(prog.pos, stmts + prog.stmts)
