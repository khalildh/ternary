"""The checker's definition groups (strongly connected components of the call graph) follow
names as the program binds them: a local variable, parameter, loop variable, pattern variable or
nested `fn` that shares a top-level function's name is not a call of it. Before, such a name made a
false cycle (the prelude's concat has `let out`; a user `fn out()` that reaches concat closed it),
and a generic function in the cycle was checked monomorphically ("type mismatch: (int, int) vs
int"). These run the checker and code generation (no clang needed); tests/test_generics.py runs
the same programs natively against the interpreter."""

import pytest

from tern.compiler import compile_source
from tern.interp import Interpreter

PROGRAMS = {
    # the prelude's concat binds `out`; the user function out() reaches concat at two types
    "prelude_local_named_like_a_function": ("""
fn fa(l: list[(int, int)]) -> int {
    return len(concat(l, l))
}
fn fb(l: list[int]) -> int {
    return len(concat(l, l)) + fa([(1, 2)])
}
fn out() {
    print(fb([1]))
}
out()
""", "4\n"),
    # each helper binds `go` locally in a different way; go() reaches every helper at two types
    "every_kind_of_local_binding": ("""
fn hp(go) { return len(go) }
fn hf(xs) {
    let n = 0
    for go in xs { n = n + 1 }
    return n
}
fn hm(xs) { return match Some(len(xs)) { Some(go) => go, None => 0 } }
fn hl(xs) {
    let (go, b) = (len(xs), 0)
    return go + b
}
fn hn(xs) {
    fn go(v) { return len(v) }
    return go(xs)
}
fn hs(xs) {
    let go = len(xs)
    return go
}
fn ta(l: list[(int, int)]) -> int { return hp(l) + hf(l) + hm(l) + hl(l) + hn(l) + hs(l) }
fn tb(l: list[str]) -> int { return hp(l) + hf(l) + hm(l) + hl(l) + hn(l) + hs(l) }
fn go() { print(ta([(1, 2), (3, 4)]), tb(["a"])) }
go()
""", "12 6\n"),
    # a use before the shadowing `let` is still a call: g stays a callee of f (checked first)
    "use_before_shadowing_is_a_call": ("""
fn g(x) { return x }
fn f(a) {
    let r = g(a)
    let g = 1
    return r + g
}
fn k() { return g("s") }
print(f(2), k())
""", "3 s\n"),
    # `let g = g(...)`: the value is evaluated before the binding, so it calls g
    "let_value_reads_the_outer_name": ("""
fn g(x) { return [x] }
fn f() {
    let g = g(1)
    return len(g)
}
fn h() { return g("s")[0] }
print(f(), h())
""", "1 s\n"),
    # nested functions: a sibling's local named like another sibling is not a call of it
    "nested_local_named_like_a_sibling": ("""
fn outer() {
    fn wrap(x) {
        let other = [x]
        return other
    }
    fn other() { return len(wrap(1)) + len(wrap("s")) }
    return other()
}
print(outer())
""", "2\n"),
    # real mutual recursion still forms one group
    "mutual_recursion": ("""
fn even(n) { if n == 0 { return true }; return odd(n - 1) }
fn odd(n) { if n == 0 { return false }; return even(n - 1) }
print(even(10), odd(7), even(3))
""", "true true false\n"),
}


def interpret(src):
    out = []
    Interpreter(out=out.append).run(src)
    return "".join(line + "\n" for line in out)


@pytest.mark.parametrize("name", list(PROGRAMS))
def test_call_groups_follow_bindings(name):
    src, want = PROGRAMS[name]
    assert interpret(src) == want
    assert "main" in compile_source(src)  # checks and generates code without a type error
