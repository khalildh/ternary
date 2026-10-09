"""Maps and sets for the interpreter (the compiled counterpart is tern/rt_map.c).

`map[k, v]` and `set[k]` are mutable reference values, like lists. Iteration order (map_keys,
map_values, map_items, set_items) is insertion order: setting an existing key keeps its place,
removing a key and adding it again moves it to the end. That is exactly Python's dict, so a
TMap is a dict from a canonical key to (key, value).

Keys must be hashable: int, trit, logic, str, and tuples / records / sum values whose components
are all hashable. Floats are rejected (0.1 + 0.2 != 0.3 and nan != nan make float keys a trap),
and so are tfloat / rational / decimal, lists, maps, sets, functions and vectors. The compiler
checks the same rule statically (Checker.check_hashable).
"""

from . import datatypes as D
from .runtime import Logic, TernError, Trit, logic, show


class TMap:
    __slots__ = ("d", "is_set")

    def __init__(self, is_set):
        self.d, self.is_set = {}, is_set

    def __str__(self):
        if self.is_set:
            return "{" + ", ".join(D.show_inner(k) for k, _ in self.d.values()) + "}"
        return "{" + ", ".join(f"{D.show_inner(k)}: {D.show_inner(v)}" for k, v in self.d.values()) + "}"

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
    return m


def _some(v):
    return D.Variant("Option", "Some", 0, (v,))


NONE = D.Variant("Option", "None", 1, ())


def map_of(items):
    if not isinstance(items, list):
        raise TernError(f"map_of() needs a list of (key, value) tuples, got {key_name(items)}")
    m = TMap(False)
    for it in items:
        if not (isinstance(it, tuple) and len(it) == 2):
            raise TernError(f"map_of() needs a list of (key, value) tuples, got an item {show(it)}")
        map_set(m, it[0], it[1])
    return m


def set_of(items):
    if not isinstance(items, list):
        raise TernError(f"set_of() needs a list, got {key_name(items)}")
    s = TMap(True)
    for k in items:
        set_add(s, k)
    return s


def map_set(m, k, v):
    need("map_set", m, False)
    c = canon(k)
    old = m.d.get(c)
    m.d[c] = (k if old is None else old[0], v)  # an existing key keeps its place (and first spelling)


def map_get(m, k):
    e = need("map_get", m, False).d.get(canon(k))
    return NONE if e is None else _some(e[1])


def map_get_or(m, k, default):
    e = need("map_get_or", m, False).d.get(canon(k))
    return default if e is None else e[1]


def map_remove(m, k):
    return logic(1 if need("map_remove", m, False).d.pop(canon(k), None) is not None else -1)


def set_add(s, k):
    need("set_add", s, True)
    c = canon(k, "set element")
    if c not in s.d:
        s.d[c] = (k, None)


def set_remove(s, k):
    return logic(1 if need("set_remove", s, True).d.pop(canon(k, "set element"), None) is not None else -1)


def copy(m, copy_value):
    """A copy for a task boundary (tern/tasks.py): keys are immutable, values copied like messages."""
    c = TMap(m.is_set)
    c.d = {ck: (k, copy_value(v)) for ck, (k, v) in m.d.items()}
    return c


BUILTINS = {
    "map_new": lambda: TMap(False),
    "set_new": lambda: TMap(True),
    "map_of": map_of,
    "set_of": set_of,
    "map_set": map_set,
    "map_get": map_get,
    "map_get_or": map_get_or,
    "map_has": lambda m, k: logic(1 if canon(k) in need("map_has", m, False).d else -1),
    "map_remove": map_remove,
    "map_keys": lambda m: [k for k, _ in need("map_keys", m, False).d.values()],
    "map_values": lambda m: [v for _, v in need("map_values", m, False).d.values()],
    "map_items": lambda m: [(k, v) for k, v in need("map_items", m, False).d.values()],
    "set_add": set_add,
    "set_has": lambda s, k: logic(1 if canon(k, "set element") in need("set_has", s, True).d else -1),
    "set_remove": set_remove,
    "set_items": lambda s: [k for k, _ in need("set_items", s, True).d.values()],
}
