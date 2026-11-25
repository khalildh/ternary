"""List index bounds checks removed where the index is proven in range (tern/ranges.py inbounds_indexes,
tern/tc/ranges.tern): which accesses lose their check, that compiled output still equals the
interpreter's, and that an out-of-range index is still reported where the proof does not hold.
ternc's assembly is checked against compiler.py's by tests/test_tc.py (tests/tc_corpus/inbounds.tern)."""

import re

import pytest

from tern import target
from tern.compiler import compile_source

from test_compiler import interpret, native


def checks(src, fn):
    """(bounds-checked, unchecked) list / ints accesses in the assembly of function fn."""
    asm = compile_source(src)
    m = re.search(rf"\n_f_{fn}\w*:\n(.*?)\nLend_f_{fn}", asm, re.S)
    body = m.group(1)
    accesses = len(re.findall(r"(ldr|str) x\d+, \[x9, x1, lsl #3\]", body))
    checked = body.count("b.hs Llcold")
    return checked, accesses - checked


PROVED = [
    ("read", """
fn f(xs) {
    let s = 0
    for i in 0..len(xs) { s = s + xs[i] * 3 + 1 }
    return s
}
print(f([1, 2, 3]))
""", 1),
    ("read and write, lo > 0, builtins", """
fn f(xs) {
    for i in 2..len(xs) {
        xs[i] = xs[i] + min(xs[i], 2)
        print(str(xs[i]))
    }
}
let l = [1, 2, 3, 4]
f(l)
print(l)
""", 4),
    ("ints", """
fn f(v: ints) {
    for i in 0..len(v) { v[i] = i * i }
}
let v = ints_zeros(4)
f(v)
print(v)
""", 1),
    ("nested", """
fn f(m) {
    let t = 0
    for i in 0..len(m) {
        let r = m[i]
        for j in 0..len(r) {
            t = t + r[j]
            if t > 100 { break }
        }
    }
    return t
}
print(f([[1, 2], [], [3]]))
""", 2),
]

KEPT = [
    ("push", """
fn f(xs) {
    let s = 0
    for i in 0..len(xs) {
        s = s + xs[i]
        if i == 0 { push(xs, 5) }
    }
    return s
}
print(f([1, 2]))
"""),
    ("pop", """
fn f(xs) {
    let s = 0
    for i in 0..len(xs) {
        s = s + xs[i]
        pop(xs)
    }
    return s
}
print(f([1, 2, 3, 4]))
"""),
    ("reassigned", """
fn f(xs) {
    let s = 0
    for i in 0..len(xs) {
        s = s + xs[i]
        xs = [1]
    }
    return s
}
print(f([1, 2, 3]))
"""),
    ("passed to a function", """
fn g(l) {
    let _ = pop(l)
}
fn f(xs) {
    let s = 0
    for i in 0..len(xs) {
        s = s + xs[i]
        g(xs)
    }
    return s
}
print(f([1, 2, 3]))
"""),
    ("an alias pops", """
fn f(xs) {
    let ys = xs
    let s = 0
    for i in 0..len(xs) {
        s = s + xs[i]
        pop(ys)
    }
    return s
}
print(f([1, 2, 3]))
"""),
    ("a closure pops", """
fn f(xs) {
    fn shrink() {
        pop(xs)
    }
    let s = 0
    for i in 0..len(xs) {
        s = s + xs[i]
        shrink()
    }
    return s
}
print(f([1, 2, 3]))
"""),
    ("index shadowed", """
fn f(xs) {
    let s = 0
    for i in 0..len(xs) {
        let i = i + 1
        s = s + xs[i]
    }
    return s
}
print(f([1, 2, 3]))
"""),
    ("another list", """
fn f(xs, ys) {
    let s = 0
    for i in 0..len(xs) { s = s + ys[i] }
    return s
}
print(f([1, 2, 3], [4, 5]))
"""),
    ("bound past the length", """
fn f(xs) {
    let s = 0
    for i in 0..len(xs) + 1 { s = s + xs[i] }
    return s
}
print(f([1, 2]))
"""),
    ("negative start", """
fn f(xs) {
    let s = 0
    for i in -1..len(xs) { s = s + xs[i] }
    return s
}
print(f([1, 2]))
"""),
    ("len shadowed", """
fn f(xs) {
    fn len(l) {
        return 5
    }
    let s = 0
    for i in 0..len(xs) { s = s + xs[i] }
    return s
}
print(f([1, 2]))
"""),
]


@pytest.mark.parametrize("name, src, n", PROVED, ids=[p[0] for p in PROVED])
def test_proved_accesses_are_unchecked(name, src, n):
    assert checks(src, "f") == (0, n)


@pytest.mark.parametrize("name, src", KEPT, ids=[k[0] for k in KEPT])
def test_unproved_accesses_keep_their_check(name, src):
    checked, unchecked = checks(src, "f")
    assert checked >= 1 and unchecked == 0


def test_programs_using_tasks_keep_checks():
    src = """
fn worker(c) {
    send(c, 1)
}
fn f(xs) {
    let s = 0
    for i in 0..len(xs) { s = s + xs[i] }
    return s
}
let c = chan()
let t = spawn worker(c)
print(recv(c))
print(f([1, 2]))
"""
    assert checks(src, "f") == (1, 0)


compiled = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs a native target to run compiled code")


@compiled
@pytest.mark.parametrize("name, src", [(p[0], p[1]) for p in PROVED] + KEPT,
                         ids=[p[0] for p in PROVED] + [k[0] for k in KEPT])
def test_compiled_equals_interpreter(name, src, tmp_path):
    assert native(src, tmp_path) == interpret(src)


@compiled
@pytest.mark.parametrize("name", ["pop", "reassigned", "passed to a function", "an alias pops", "a closure pops",
                                  "index shadowed", "another list", "bound past the length", "negative start"])
def test_out_of_range_still_reported(name, tmp_path):
    src = dict(KEPT)[name]
    out, code = interpret(src)
    assert code == 1
    assert native(src, tmp_path)[1] != 0
