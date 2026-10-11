"""Modules: loading imported files and linking them into one program.

    import geometry                 # geometry.tern; use as geometry.area(3)
    import shapes.circle as c       # shapes/circle.tern; use as c.area(3)
    from geometry import area, pi as PI

Imports are resolved statically, before anything runs, and the result is a single ordinary
program that the interpreter and the compiler both execute unchanged:

- Every top-level `let` / `fn` of an imported module is renamed to `<module>.<name>` (the
  module's dotted path, e.g. `shapes.circle.area`), and every reference to it, from its own module
  or an importer, is rewritten to that name. Identifiers can't contain '.', so these names never
  collide with user names; the compiler turns them into the symbols `_f_shapes.circle.area` /
  `_g_shapes.circle.r_N`. The main file's own names are not renamed.
- The program is the modules' top-level statements in dependency order (depth-first, in the
  order of the import statements, each module once, after everything it imports), then the
  main file's statements. A module imported several times is loaded and initialized once.
- Members whose name starts with `_` are private to their module; the rest are public. Imports
  are not re-exported.
- Name lookup is lexical: a name used in a file is a local (parameter, loop variable, `let` earlier in an
  enclosing block, `fn` anywhere in an enclosing block), else one of the file's own top-level
  definitions or imports, else a builtin. An undefined name in an imported module is an error
  when the program is loaded; in the main file it stays the run-time / compile-time error it was.

Positions in an imported module carry its path, so errors read "path/to/mod.tern:line:col: ...".
"""

import os
from dataclasses import fields
from pathlib import Path

from . import parser as P
from .runtime import TernError

DEFINITIONS = (P.Let, P.Func, P.TypeDecl, P.LetPat)  # top-level statements that define module members


def defined_names(s):
    """The member names a top-level definition defines (a type also defines its constructors;
    a `let` pattern its variables)."""
    from .datatypes import pattern_vars
    if isinstance(s, P.TypeDecl):
        return [s.name] + [c for c, _ in s.variants or []]
    if isinstance(s, P.LetPat):
        return [v.name for v in pattern_vars(s.pattern)]
    return [s.name]


def _builtin_names():
    from .datatypes import prelude_names
    from .interp import TASK_BUILTINS, builtins  # (lazy: interp imports this module)
    return set(builtins(print)) | {"print"} | set(TASK_BUILTINS) | prelude_names()


STD_DIR = Path(__file__).resolve().parent / "std"  # the standard library modules (json, bpe, npz, ...)


def search_path():
    """Directories from TERN_PATH (os.pathsep-separated), then the standard library."""
    return [Path(d) for d in os.environ.get("TERN_PATH", "").split(os.pathsep) if d] + [STD_DIR]


class Module:
    def __init__(self, name, path, display, prog, is_main=False):
        self.name, self.path, self.display, self.prog, self.is_main = name, path, display, prog, is_main
        # its own top-level definitions (name -> first position)
        self.defs = {}
        for s in prog.stmts:
            if isinstance(s, DEFINITIONS) or (isinstance(s, P.GpuFunc) and s.kernel):  # (gpu fns: gpu code only)
                for name in defined_names(s):
                    self.defs.setdefault(name, s.pos)
        self.externs = {d.name for s in prog.stmts if isinstance(s, P.Extern) for d in s.fns}
        self.scope = {}  # name -> ("def", mangled) | ("mod", Module) | ("imp", mangled, Module, pos)

    def mangle(self, name):
        return name if self.is_main else f"{self.name}.{name}"


class Linker:
    """Loads and links modules. One linker keeps its loaded modules (and the main scope's
    imports) across link() calls, so in the REPL a module is initialized once."""

    def __init__(self, search=None):
        self.search = search_path() if search is None else search
        self.modules = {}  # resolved path -> Module, loaded or being loaded
        self.loading = []  # import chain of modules being loaded (for cycles)
        self.order = []  # modules in initialization order
        self.prefixes = set()
        self.main_scope = {}
        self.main_dir = None
        self.builtins = None

    # -- loading
    def link(self, prog, path=None):
        """The main program prog (parsed from path, or from the REPL / a string when None) with
        its imports resolved: a Block of the new modules' statements followed by its own."""
        if path is not None:
            path = Path(path)
        if not any(isinstance(s, P.Import) for s in prog.stmts) and not self.main_scope:
            return prog  # nothing to resolve
        if self.main_dir is None:
            self.main_dir = path.parent if path is not None else Path(".")
        main = Module("__main__", path.resolve() if path is not None else None, str(path) if path else "<main>",
                      prog, is_main=True)
        main.scope = self.main_scope
        start = len(self.order)
        if main.path is not None:
            self.modules[main.path] = main
        self.loading.append(main)
        try:
            self.imports(main)
        finally:
            self.loading.pop()
        Resolver(self, main).run()
        stmts = [s for m in [*self.order[start:], main] for s in m.prog.stmts if not isinstance(s, P.Import)]
        return P.Block(prog.pos, stmts)

    def imports(self, module):
        """Load the modules module imports (depth first) and bind its import names."""
        for s in module.prog.stmts:
            if not isinstance(s, P.Import):
                continue
            dep = self.load(s, module)
            if s.names is None:
                self.bind(module, s.alias or s.path[-1], ("mod", dep), s.pos)
                continue
            for member, local, pos in s.names:
                if member not in dep.defs:
                    raise TernError(f"module {'.'.join(s.path)!r} has no member {member!r}", pos)
                if member.startswith("_"):
                    raise TernError(f"{member!r} is private to module {'.'.join(s.path)!r}", pos)
                self.bind(module, local, ("imp", dep.mangle(member), dep, member), pos)
        for name, pos in module.defs.items():
            b = module.scope.get(name)
            if b is not None and b[0] != "def":
                raise TernError(f"{name!r} is already imported in this file; rename one of them", pos)
            module.scope[name] = ("def", module.mangle(name))

    def bind(self, module, name, binding, pos):
        old = module.scope.get(name)
        if old is not None and old[0] != "def" and old[:2] != binding[:2]:
            raise TernError(f"{name!r} is already imported in this file", pos)
        module.scope[name] = binding

    def load(self, imp, importer):
        dotted = ".".join(imp.path)
        rel = Path(*imp.path).with_suffix(".tern")
        here = importer.path.parent if importer.path is not None else self.main_dir.resolve()
        display_here = Path(importer.display).parent if importer.path is not None else self.main_dir
        candidates = [(here / rel, display_here / rel)]
        candidates += [(d.resolve() / rel, d / rel) for d in [self.main_dir, *self.search]]
        for full, display in candidates:
            full = full.resolve()
            if full.is_file():
                break
        else:
            dirs = ", ".join(dict.fromkeys(str(d.parent) if str(d.parent) != "" else "." for _, d in candidates))
            raise TernError(f"cannot find module {dotted!r} ({rel} in: {dirs})", imp.pos)
        chain = [m.path for m in self.loading]
        if full in chain:
            cycle = [m.display for m in self.loading[chain.index(full):]] + [self.modules[full].display]
            raise TernError(f"import cycle: {' -> '.join(cycle)}", imp.pos)
        if full in self.modules:
            return self.modules[full]
        display = str(display)
        try:
            src = full.read_text()
        except OSError as e:
            raise TernError(f"cannot read module {dotted!r}: {e}", imp.pos) from None
        module = Module(self.prefix(full, dotted), full, display, P.parse(src, display))
        self.modules[full] = module
        self.loading.append(module)
        try:
            self.imports(module)
        finally:
            self.loading.pop()
        Resolver(self, module).run()
        self.order.append(module)
        return module

    def prefix(self, full, dotted):
        """The module's name in mangled symbols: its dotted path relative to the main file's
        directory or the search directory it is in, made unique."""
        name = dotted
        for root in [self.main_dir, *self.search]:
            try:
                name = ".".join(full.with_suffix("").relative_to(root.resolve()).parts)
                break
            except ValueError:
                continue
        base, n = name, 1
        while name in self.prefixes:  # (a component can't start with a digit, so this is unique)
            n += 1
            name = f"{base}.{n}"
        self.prefixes.add(name)
        return name

    def is_builtin(self, name):
        if self.builtins is None:
            self.builtins = _builtin_names()
        return name in self.builtins


class Resolver:
    """Rewrites the names of one file: references to its top-level definitions and imports
    become mangled names, `alias.member` becomes the member's mangled name."""

    def __init__(self, linker, module):
        self.linker, self.m = linker, module
        self.tparams = set()  # type parameters of the enclosing annotated functions

    def ann(self, t):
        """Rename the type names in an annotation (`let x: T`, `fn f(a: T) -> R`)."""
        if t is not None:
            self.type_expr(t, self.tparams)

    def run(self):
        for s in self.m.prog.stmts:
            if isinstance(s, (P.Import, P.Extern)):  # extern fns keep their C names
                continue
            if isinstance(s, P.Let):
                s.value = self.expr(s.value, [])
                self.ann(s.ann)
                s.name = self.m.mangle(s.name)
            elif isinstance(s, P.Func):
                s.name = self.m.mangle(s.name)
                self.func(s, [])
            elif isinstance(s, P.Assign):
                s.name = self.target(s.name, s.pos, [])
                s.value = self.expr(s.value, [])
            elif isinstance(s, P.TypeDecl):
                self.type_decl(s)
            elif isinstance(s, P.GpuFunc):
                self.gpu_func(s)
            elif isinstance(s, P.LetPat):  # its variables are module members
                s.value = self.expr(s.value, [])
                self.ann(s.ann)
                self.pattern(s.pattern, [], members=True)
            else:
                self.expr(s, [])

    def gpu_func(self, s):
        """A gpu kernel / fn (tern/gpuk.py): its name and the calls of this file's gpu fns in its body get
        the module's prefix; every other name in the body is a gpu builtin or local (not resolved)."""
        fns = self.__dict__.setdefault("gpu_fns", {g.name for g in self.m.prog.stmts
                                                   if isinstance(g, P.GpuFunc) and not g.kernel})

        def walk(n):
            if isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name in fns:
                n.func.name = self.m.mangle(n.func.name)
            for v in vars(n).values():
                for c in v if isinstance(v, list) else [v]:
                    if isinstance(c, P.Node):
                        walk(c)
        walk(s.body)
        s.name = self.m.mangle(s.name)

    # -- user-defined types (tern/datatypes.py): type and constructor names are members too
    def type_ref(self, name):
        """The mangled name of a type / constructor reference (unchanged if not a member)."""
        b = self.m.scope.get(name)
        return b[1] if b is not None and b[0] in ("def", "imp") else name

    def type_decl(self, s):
        s.name = self.m.mangle(s.name)
        if s.variants is not None:
            s.variants = [(self.m.mangle(c), ts) for c, ts in s.variants]
        for t in ([t for _, t in s.fields] if s.fields is not None else [t for _, ts in s.variants for t in ts]):
            self.type_expr(t, set(s.params))

    def type_expr(self, t, params):
        if isinstance(t, P.TyName):
            if "." in t.name:  # module.Type
                t.name = self.qualified_type(t)
            elif t.name not in params:
                t.name = self.type_ref(t.name)
            for a in t.args:
                self.type_expr(a, params)
        else:
            for a in (t.items if isinstance(t, P.TyTuple) else [*t.params, t.ret]):
                self.type_expr(a, params)

    def qualified_type(self, t):
        alias, member = t.name.split(".", 1)
        b = self.m.scope.get(alias)
        if b is None or b[0] != "mod" or "." in member:
            raise TernError(f"unknown type {t.name!r}", t.pos)
        dep = b[1]
        if member not in dep.defs:
            raise TernError(f"module {alias!r} has no member {member!r}", t.pos)
        if member.startswith("_"):
            raise TernError(f"{member!r} is private to module {alias!r}", t.pos)
        return dep.mangle(member)

    def pattern(self, pat, scopes, members=False):
        """Rename the constructors / record types a pattern names; return its variables (renamed
        to members for a top-level `let` pattern, else locals)."""
        if isinstance(pat, P.PVar):
            if members:
                pat.name = self.m.mangle(pat.name)
            return {pat.name}
        out = set()
        if isinstance(pat, P.PCtor):
            pat.name = self.type_ref(pat.name)
            subs = pat.args
        elif isinstance(pat, P.PRecord):
            pat.type_name = self.type_ref(pat.type_name)
            subs = pat.pats
        elif isinstance(pat, P.PTuple):
            subs = pat.items
        else:
            subs = []  # literal or _
        for sub in subs:
            out |= self.pattern(sub, scopes, members)
        return out

    def lookup(self, name, pos, scopes):
        """The binding of name, or None for a local / builtin / (in the main file) unknown name."""
        if any(name in sc for sc in scopes) or name in self.m.externs:
            return None
        b = self.m.scope.get(name)
        if b is None and not self.m.is_main and not self.linker.is_builtin(name):
            raise TernError(f"undefined name {name!r}", pos)
        return b

    def target(self, name, pos, scopes):
        b = self.lookup(name, pos, scopes)
        if b is None:
            return name
        if b[0] == "imp":
            raise TernError(f"cannot assign to imported name {name!r}; assign it in its module", pos)
        if b[0] == "mod":
            raise TernError(f"cannot assign to module {name!r}", pos)
        return b[1]

    def func(self, s, scopes):
        saved = self.tparams
        self.tparams = saved | set(s.tparams)
        for a in [*(s.anns or []), s.ret_ann]:
            self.ann(a)
        self.block(s.body.stmts, scopes + [set(s.params)])
        self.tparams = saved

    def block(self, stmts, scopes):
        scope = {s.name for s in stmts if isinstance(s, P.Func)}  # a block's functions see each other
        scopes = scopes + [scope]
        for s in stmts:
            if isinstance(s, P.Let):
                s.value = self.expr(s.value, scopes)
                self.ann(s.ann)
                scope.add(s.name)
            elif isinstance(s, P.Func):
                self.func(s, scopes)
            elif isinstance(s, P.Assign):
                s.name = self.target(s.name, s.pos, scopes)
                s.value = self.expr(s.value, scopes)
            elif isinstance(s, P.LetPat):
                s.value = self.expr(s.value, scopes)
                self.ann(s.ann)
                scope |= self.pattern(s.pattern, scopes)
            else:
                self.expr(s, scopes)

    def expr(self, node, scopes):
        if isinstance(node, P.Name):
            b = self.lookup(node.name, node.pos, scopes)
            if b is None:
                return node
            if b[0] == "mod":
                raise TernError(f"module {node.name!r} is not a value; use {node.name}.<name>", node.pos)
            node.name = b[1]
            return node
        if isinstance(node, P.Field) and isinstance(node.obj, P.Name):
            b = self.lookup(node.obj.name, node.obj.pos, scopes)
            if b is not None and b[0] == "mod":
                dep = b[1]
                if node.name not in dep.defs:
                    raise TernError(f"module {node.obj.name!r} has no member {node.name!r}", node.pos)
                if node.name.startswith("_"):
                    raise TernError(f"{node.name!r} is private to module {node.obj.name!r}", node.pos)
                return P.Name(node.obj.pos, dep.mangle(node.name))
        if isinstance(node, P.Block):
            self.block(node.stmts, scopes)
            return node
        if isinstance(node, P.RecordLit):
            node.type_name = self.type_ref(node.type_name)
        if isinstance(node, P.Match):  # pattern variables are locals of their arm
            node.subject = self.expr(node.subject, scopes)
            for arm in node.arms:
                inner = scopes + [self.pattern(arm.pattern, scopes)]
                if arm.guard is not None:
                    arm.guard = self.expr(arm.guard, inner)
                arm.body = self.sub(arm.body, inner)
            return node
        if isinstance(node, (P.ParFor, P.ParReduce)):  # the loop variable is a local of the body
            node.lo, node.hi = self.expr(node.lo, scopes), self.expr(node.hi, scopes)
            self.block(node.body.stmts, scopes + [{node.var}])
            return node
        if isinstance(node, P.For):  # the loop variable is a local of the body
            node.lo = self.expr(node.lo, scopes)
            if node.hi is not None:
                node.hi = self.expr(node.hi, scopes)
            self.block(node.body.stmts, scopes + [{node.var}])
            return node
        if isinstance(node, P.Func):  # (only as a statement; handled by block)
            self.func(node, scopes)
            return node
        for f in fields(node):
            if f.name != "pos":
                setattr(node, f.name, self.sub(getattr(node, f.name), scopes))
        return node

    def sub(self, v, scopes):
        if isinstance(v, P.Node):
            return self.expr(v, scopes)
        if isinstance(v, list):
            return [self.sub(x, scopes) for x in v]
        if isinstance(v, P.Arm):
            v.body = self.sub(v.body, scopes)
        return v
