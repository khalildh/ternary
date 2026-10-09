"""The standard library written in tern (tern/std/*.tern).

Builtins listed in BINDINGS are implemented once, in tern, and shared by both implementations:

- the compiler (tern/compiler.py) adds the std functions a program uses (and the functions they
  call) to the program, checks a builtin call with the builtin's own rules (so its error messages
  are unchanged) and compiles it as a call to the std function (monomorphized like any generic
  function);
- the interpreter (tern/interp.py) loads a std module the first time one of its builtins is
  called and runs the tern code; a thin Python wrapper validates the arguments first (the
  interpreter is dynamically typed, so it reports the type errors the compiler finds statically).

A std module is an ordinary tern module named `std.<file>`: its top-level names are mangled to
`std.<file>.<name>`, which user code can't spell, so a user program that defines `split` or
`len` changes nothing in the std code. A std module sees the prelude, its own definitions, and
the primitives below as `prim.<name>` (mangled to `prim.<name>`; user code can't reach them). It
does not call other builtins by name: those could be redefined by the user program.

Primitives (implemented twice, in Python here and inline in CodeGen.prim_call / in C) are the
low-level layer that tern can't express yet: raw hashing, unchecked byte access, allocation.
"""

from pathlib import Path

from .. import parser as P

STD_DIR = Path(__file__).parent

# builtin name -> (std module, function). map_* / set_* keep their checker rules (opaque map / set
# types, hashable keys); the string functions their fixed signatures (compiler.STD_BUILTINS).
BINDINGS = {
    **{name: ("map", name) for name in (
        "map_new", "set_new", "map_of", "set_of", "map_set", "map_get", "map_get_or", "map_has", "map_remove",
        "map_keys", "map_values", "map_items", "set_add", "set_has", "set_remove", "set_items")},
    "len.map": ("map", "map_len"),  # len(m) on a map or set
    **{name: ("strings", name) for name in (
        "split", "join", "replace", "trim", "starts_with", "ends_with", "contains", "find", "try_find")},
}

# prim.<name>: (signature for docs, semantics). Their types are in compiler.PRIM_TYPES.
PRIMS = {
    "hash": ("k -> int", "hash of a hashable key (int, trit, logic, str, tuples / user types of those), in [0, 2^62)"),
    "key_eq": ("k, k -> logic", "structural equality of two keys of one type"),
    "bit_and": ("int, int -> int", "bitwise AND of two non-negative ints"),
    "len": ("list[a] -> int", "length of a list"),
    "push": ("list[a], a -> ()", "append"),
    "list_truncate": ("list[a], int -> ()", "drop the elements from index n on (0 <= n <= len)"),
    "list_fill": ("list[a], int, a -> ()", "append n copies of a value"),
    "reserve": ("list[a], int -> ()", "make room for n more elements (capacity only: no element changes)"),
    "int_zeros": ("list[int], int -> ()", "the list becomes n zeros (old elements dropped), in "
                  "storage the collector doesn't scan"),
    "str_len": ("str -> int", "length in bytes"),
    "byte": ("str, int -> int", "the byte at i, 0..255; i is NOT checked (0 <= i < str_len)"),
    "str_slice": ("str, int, int -> str", "bytes a..b as a new string; NOT checked (0 <= a <= b <= str_len)"),
    "str_concat": ("list[str] -> str", "all the strings concatenated, in one allocation"),
    "fail": ("str -> a", "a runtime error with this message (panic)"),
}


def module_names():
    return sorted(p.stem for p in STD_DIR.glob("*.tern"))


def parse(module):
    """The std module's parsed and linked statements (names mangled to std.<module>.<name>)."""
    from ..modules import Linker, Module, Resolver
    path = STD_DIR / f"{module}.tern"
    display = f"tern/std/{module}.tern"
    m = Module(f"std.{module}", path, display, P.parse(path.read_text(), display))
    linker = Linker(search=[])
    prim = Module("prim", None, "<prim>", P.Block((0, 0), []))
    prim.defs = {name: (0, 0) for name in PRIMS}
    m.scope["prim"] = ("mod", prim)
    linker.imports(m)
    Resolver(linker, m).run()
    return m.prog.stmts


def used_bindings(prog):
    """The BINDINGS a program may call: builtin names it mentions that it does not define itself
    (a top-level `fn` / `let` of that name shadows the builtin), plus len on maps when it uses maps."""
    from ..datatypes import nodes
    defined = {s.name for s in prog.stmts if isinstance(s, (P.Func, P.Let))}
    used = {n.name for n in nodes(prog) if isinstance(n, P.Name)}
    out = {name for name in BINDINGS if name in used and name not in defined}
    if any(BINDINGS[name][0] == "map" for name in out):
        out.add("len.map")
    return out


def with_std(prog):
    """prog with the std types and functions it can call in front (for the compiler, which checks
    and compiles a whole program): the bound functions it uses and everything they reach."""
    from ..datatypes import nodes
    bound = used_bindings(prog)
    if not bound:
        return prog
    keep = []
    for module in sorted({BINDINGS[b][0] for b in bound}):
        stmts = parse(module)
        funcs = {s.name: s for s in stmts if isinstance(s, P.Func)}
        todo = [f"std.{module}.{BINDINGS[b][1]}" for b in bound if BINDINGS[b][0] == module]
        reach = set()
        while todo:
            name = todo.pop()
            if name in reach or name not in funcs:
                continue
            reach.add(name)
            todo += [n.name for n in nodes(funcs[name]) if isinstance(n, P.Name) and n.name in funcs]
        keep += [s for s in stmts if isinstance(s, P.TypeDecl) or (isinstance(s, P.Func) and s.name in reach)]
    return P.Block(prog.pos, keep + prog.stmts)


_PARSED = {}  # module -> statements, for the interpreter (which doesn't change them)


def parsed(module):
    if module not in _PARSED:
        _PARSED[module] = parse(module)
    return _PARSED[module]


_ENC = [None, b""]  # the last non-ASCII string prim.byte encoded, and its bytes


def _utf8(s):
    if _ENC[0] is not s:
        _ENC[0], _ENC[1] = s, s.encode()
    return _ENC[1]


def interp_prims():
    """The primitives for the interpreter: global name prim.<name> -> Python function."""
    from ..maps import canon
    from ..runtime import TernError, truth
    from ..stdlib import str_len

    def key_hash(k):
        return (k if type(k) is int else hash(canon(k))) & 0x3FFFFFFFFFFFFFFF

    def key_eq(a, b):
        if type(a) is type(b) and type(a) in (int, str):
            return truth(a == b)
        return truth(canon(a) == canon(b))

    def truncate(l, n):
        del l[n:]

    def fill(l, n, x):
        l.extend([x] * n)

    def int_zeros(l, n):
        l[:] = [0] * n

    def byte(s, i):
        return ord(s[i]) if s.isascii() else _utf8(s)[i]

    def str_slice(s, a, b):
        return s[a:b] if s.isascii() else _utf8(s)[a:b].decode()

    def fail(msg):
        raise TernError(msg)

    prims = {"hash": key_hash, "key_eq": key_eq, "bit_and": lambda a, b: a & b, "len": len,
             "push": lambda l, x: l.append(x), "list_truncate": truncate, "list_fill": fill,
             "reserve": lambda l, n: None, "int_zeros": int_zeros, "str_len": str_len,
             "byte": byte, "str_slice": str_slice, "str_concat": "".join, "fail": fail}
    assert set(prims) == set(PRIMS)
    return {f"prim.{name}": f for name, f in prims.items()}


def interp_fast():
    """Python transcriptions of a few hot std helpers, which the interpreter uses in place of the
    tern code (as it does for the prelude's sort): same arguments, same result, by construction.
    The tern code stays the definition (the compiler compiles it); change both together.
    tests/test_std.py runs the tern versions in the interpreter against these."""
    from ..maps import canon
    from ..runtime import TernError

    def key_hash(k):  # prim.hash
        return (k if type(k) is int else hash(canon(k))) & 0x3FFFFFFFFFFFFFFF

    def find_entry(m, k, h):  # std.map._find: the probe loop
        f = m.fields
        index = f["index"]
        mask = len(index) - 1
        if mask < 0:
            return -1
        keys = f["keys"]
        fp = h & 0x3FFFFFFF00000000  # the index word's fingerprint bits
        s = h & mask
        fast = type(k) in (int, str)
        while True:
            x = index[s]
            if x == 0:
                return -1
            if x > 0 and x & 0x3FFFFFFF00000000 == fp:
                i = (x & 0xFFFFFFFF) - 1
                y = keys[i]
                if (y == k if fast and type(y) is type(k) else canon(y) == canon(k)):
                    return i
            s = (s + 1) & mask

    def rebuild(f, need):  # std.map._rebuild
        size = 16
        while size < need * 4:
            size *= 2
        if size // 2 >= 2147483648:
            raise TernError("map too large")
        keys, vals, hashes = f["keys"], f["vals"], f["hashes"]
        live = [i for i, h in enumerate(hashes) if h >= 0]
        keys[:] = [keys[i] for i in live]
        vals[:] = [vals[i] for i in live]
        hashes[:] = [hashes[i] for i in live]
        index = f["index"]
        index[:] = [0] * size
        mask = size - 1
        for i, h in enumerate(hashes):
            s = h & mask
            while index[s] != 0:
                s = (s + 1) & mask
            index[s] = (h & 0x3FFFFFFF00000000) + i + 1
        f["meta"][1] = size // 2

    def put(m, k, v, replace):  # std.map._put
        f = m.fields
        h = key_hash(k)
        meta, keys = f["meta"], f["keys"]
        if len(keys) == meta[1]:
            rebuild(f, meta[0] + 1)
        index = f["index"]
        mask = len(index) - 1
        fp = h & 0x3FFFFFFF00000000
        s = h & mask
        free = -1
        fast = type(k) in (int, str)
        while True:
            x = index[s]
            if x == 0:
                break
            if x > 0:
                if x & 0x3FFFFFFF00000000 == fp:
                    i = (x & 0xFFFFFFFF) - 1
                    y = keys[i]
                    if (y == k if fast and type(y) is type(k) else canon(y) == canon(k)):
                        if replace.v > 0:
                            f["vals"][i] = v
                        return None
            elif free < 0:
                free = s
            s = (s + 1) & mask
        if free < 0:
            free = s
        index[free] = fp + len(keys) + 1
        keys.append(k)
        f["vals"].append(v)
        f["hashes"].append(h)
        meta[0] += 1
        return None

    def find_from(s, n, sub, m, start):  # std.strings._find_from
        if m == 0:
            return start
        if s.isascii() and sub.isascii():
            return s.find(sub, start)
        return _utf8(s).find(sub.encode(), start)

    return {"std.map._find": find_entry, "std.map._put": put, "std.strings._find_from": find_from}
