"""Maps and sets in the interpreter: argument checks and printing around the tern implementation.

The hash map itself is written in tern (tern/std/map.tern) and shared with the compiler. Here:

- `TMap`, the interpreter's map / set value: a handle on the std `Map` record (`rec`) that knows
  whether it is a set, so `type_name`, `print`, `len` and `==` treat it as the builtin type;
- the builtins' wrappers, which check what the compiler checks statically (a map where a map is
  needed, hashable keys) and then call the std function;
- `canon`, the key rules, used by those checks and by the prim.hash / prim.key_eq primitives.

`map[k, v]` and `set[k]` are mutable reference values, like lists. Iteration order is insertion
order (see tern/std/map.tern). Keys must be hashable: int, trit, logic, str, and tuples / records
/ sum values whose components are all hashable. Floats are rejected (0.1 + 0.2 != 0.3 and
nan != nan make float keys a trap), and so are tfloat / rational / decimal, lists, maps, sets,
functions and vectors. The compiler checks the same rule statically (Checker.check_hashable).
"""

from . import datatypes as D
from .runtime import Logic, TernError, Trit, show


class TMap:
    __slots__ = ("rec", "is_set")

    def __init__(self, rec, is_set):
        self.rec, self.is_set = rec, is_set

    def entries(self):
        f = self.rec.fields
        return [(k, v) for k, v, h in zip(f["keys"], f["vals"], f["hashes"]) if h >= 0]

    def __len__(self):
        return self.rec.fields["meta"][0]

    def __str__(self):
        if self.is_set:
            return "{" + ", ".join(D.show_inner(k) for k, _ in self.entries()) + "}"
        return "{" + ", ".join(f"{D.show_inner(k)}: {D.show_inner(v)}" for k, v in self.entries()) + "}"

    __repr__ = __str__


def key_name(v):
    from .interp import type_name  # (lazy: interp imports this module)
    return type_name(v)


def canon(v, what="map key"):
    """A hashable Python value that is equal for equal tern keys (and only for them)."""
    t = type(v)
    if t is int:
        return v
    if t is str:
        return ("s", v)
    if t is Trit:
        return ("t", v.v)
    if t is Logic:
        return ("l", v.v)
    if t is tuple:
        return ("T",) + tuple(canon(x, what) for x in v)
    if t is D.Variant:
        return ("V", v.tname, v.tag) + tuple(canon(x, what) for x in v.args)
    if t is D.RecordVal:
        return ("R", v.tname) + tuple(canon(x, what) for x in v.fields.values())
    raise TernError(f"{what}: {key_name(v)} is not hashable (keys are int, trit, logic, str, "
                    f"or tuples / user types of those)")


def need(name, m, is_set):
    if not isinstance(m, TMap) or m.is_set != is_set:
        raise TernError(f"{name}() needs a {'set' if is_set else 'map'}, got {key_name(m)}")
    return m.rec


def copy(m, copy_value):
    """A copy for a task boundary (tern/tasks.py): the record's lists are copied, values like messages."""
    f = m.rec.fields
    fields = dict(f, keys=list(f["keys"]), vals=[copy_value(v) for v in f["vals"]], hashes=list(f["hashes"]),
                  index=list(f["index"]), meta=list(f["meta"]))
    return TMap(D.RecordVal(m.rec.tname, fields), m.is_set)


def builtins(std):
    """The map / set builtins; std(module, fn) gives a Python callable running the std tern function."""

    def call(fn, *args):
        return std("map", fn)(*args)

    def map_of(items):
        if not isinstance(items, list):
            raise TernError(f"map_of() needs a list of (key, value) tuples, got {key_name(items)}")
        for it in items:
            if not (isinstance(it, tuple) and len(it) == 2):
                raise TernError(f"map_of() needs a list of (key, value) tuples, got an item {show(it)}")
            canon(it[0])
        return TMap(call("map_of", items), False)

    def set_of(items):
        if not isinstance(items, list):
            raise TernError(f"set_of() needs a list, got {key_name(items)}")
        for k in items:
            canon(k, "set element")
        return TMap(call("set_of", items), True)

    def keyed(name, is_set):  # name(m, k, ...): m a map (set), k hashable
        what = "set element" if is_set else "map key"

        def f(m, k, *rest):
            rec = need(name, m, is_set)
            canon(k, what)
            return call(name, rec, k, *rest)
        return f

    def listing(name, is_set):
        return lambda m: call(name, need(name, m, is_set))

    return {
        "map_new": lambda: TMap(call("map_new"), False),
        "set_new": lambda: TMap(call("set_new"), True),
        "map_of": map_of,
        "set_of": set_of,
        **{name: keyed(name, False) for name in ("map_set", "map_get", "map_get_or", "map_has", "map_remove")},
        **{name: keyed(name, True) for name in ("set_add", "set_has", "set_remove")},
        **{name: listing(name, False) for name in ("map_keys", "map_values", "map_items")},
        "set_items": listing("set_items", True),
    }
