"""Interpreter vs compiler: programs that used to behave differently now behave the same.

Each case runs `python -m tern f.tern` and `python -m tern.compiler f.tern --run` and compares
stdout, stderr (the rendered diagnostic: position, source line, caret, hint) and the exit status.
docs/LANGUAGE.md §26 lists the differences that remain.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tern import target
from tern import compiler, parser as P
from tern.diagnostics import check_source
from tern.runtime import TernError

pytestmark = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)

ROOT = Path(__file__).resolve().parent.parent


def run(args, cwd):
    r = subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True, timeout=120, cwd=cwd,
                       env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin"})
    return r.stdout, r.stderr, r.returncode


def both(src, tmp_path):
    """(interpreted, compiled) results as (stdout, stderr, exit status), after asserting they agree."""
    (tmp_path / "prog.tern").write_text(src)
    interp = run(["tern", "prog.tern"], tmp_path)
    comp = run(["tern.compiler", "prog.tern", "--run"], tmp_path)
    assert comp == interp, f"interpreted: {interp}\ncompiled: {comp}"
    return interp


# -- 1. float vector with a float scalar

FLOATS_SCALAR = """\
let v = floats_zeros(3)
v[0] = 1.5
v[2] = -2.25
print((v * 2.0)[0])
print((2.0 * v)[0], (v + 1.0)[0], (v - 1.0)[2], (v / 2.0)[0], (3.0 - v)[2], (3.0 / v)[0])
let k = 0.5
let u = k * v + v * k - 1.0
print(u)
print(3.0 / v)
print(v / 0.0, 0.0 * (v / 0.0))
fn scale(x: floats, s: float) {
    return x * s
}
print(scale(v, 3.0), len(1.0 + v))
"""


def test_floats_scalar_ops(tmp_path):
    out, err, code = both(FLOATS_SCALAR, tmp_path)
    assert code == 0, err
    assert out.splitlines()[:2] == ["3.0", "3.0 2.5 -3.25 0.75 5.25 2.0"]
    assert "inf" in out and "nan" in out


def test_floats_scalar_in_parallel_for(tmp_path):
    src = ("let v = floats_zeros(4)\nlet w = floats_zeros(4)\nv[1] = 2.0\nlet s = v * 0.5\n"
           "parallel for i in 0..4 {\n    w[i] = s[i] + 1.0\n}\nprint(w, s)\n")
    out, err, code = both(src, tmp_path)
    assert code == 0 and out.startswith("<floats [1, 2, 1, 1] len 4>"), (out, err)


def test_ints_scalar_rejected_by_both(tmp_path):
    (tmp_path / "prog.tern").write_text("let w = ints_zeros(3)\nprint((w * 2)[0])\n")
    for args in (["tern", "prog.tern"], ["tern.compiler", "prog.tern", "--run"]):
        out, err, code = run(args, tmp_path)
        assert code == 1 and out == "" and "ints" in err and "int" in err and "loop over the elements" in err, err


# -- 2. extern naming a missing C symbol: an error at the declaration in both, called or not

@pytest.mark.parametrize("call", ["", "print(no_such_c_function(1))\n"])
def test_missing_extern_symbol(tmp_path, call):
    src = 'print("before")\nextern "c" fn no_such_c_function(a: int) -> int\n' + call
    out, err, code = both(src, tmp_path)
    assert code == 1 and out == ""
    assert "prog.tern:2:12: error: cannot find C function 'no_such_c_function'" in err
    assert "hint:" in err


def test_missing_extern_library(tmp_path):
    out, err, code = both('extern "no_such_lib_qq" fn f(a: int) -> int\nprint(1)\n', tmp_path)
    assert code == 1 and "cannot load library 'no_such_lib_qq'" in err and "prog.tern:1:" in err


def test_extern_found_in_named_library(tmp_path):
    out, err, code = both('extern "m" fn hypot(x: float, y: float) -> float\nprint(hypot(3.0, 4.0))\n', tmp_path)
    assert (out, code) == ("5.0\n", 0), err  # (hypot is correctly rounded everywhere; cbrt isn't in glibc)


def test_link_error_maps_extern_symbol():
    """A link failure on an extern's symbol (normally caught earlier by dlsym) is the same TernError."""
    prog = P.parse('extern fn zz_gone(a: int) -> int\nprint(1)\n')
    r = subprocess.CompletedProcess([], 1, "", 'Undefined symbols for architecture arm64:\n  "_zz_gone", referenced from:\n')
    with pytest.raises(TernError, match="cannot find C function 'zz_gone'") as e:
        compiler.link_error(r, [], prog)
    assert e.value.pos[0] == 1
    r = subprocess.CompletedProcess([], 1, "", 'Undefined symbols:\n  "_other", referenced from:\n')
    with pytest.raises(subprocess.CalledProcessError):
        compiler.link_error(r, [], prog)


# -- 3. element assignment on a string

def test_string_element_assignment(tmp_path):
    out, err, code = both('let s = "abc"\ns[0] = 65\nprint(s)\n', tmp_path)
    assert code == 1 and out == ""
    assert "prog.tern:2:2: error: strings are immutable; element assignment is not supported" in err
    assert "hint: build a new string instead" in err


# -- 4. floats in gpu loops: rejected by both with the compiler's message; CPU loops take floats

GPU_FLOAT = "float values are not supported on the GPU (Metal has no f64)"


@pytest.mark.parametrize("src, where, msg", [
    ("let v = floats_zeros(4)\ngpu parallel for i in 0..4 {\n    v[i] = 1.5\n}\nprint(v[0])\n", "3:5", GPU_FLOAT),
    ("print(1)\nlet out = ints_zeros(4)\ngpu parallel for i in 0..4 {\n    out[i] = int(2.5) + i\n}\n", "4:18", GPU_FLOAT),
    ("let out = ints_zeros(4)\nlet s = 2.5\ngpu parallel for i in 0..4 {\n    let t = int(s)\n    out[i] = t\n}\n",
     "4:17", GPU_FLOAT),
    ("let xs = [1.5, 2.5]\nlet out = ints_zeros(2)\ngpu parallel for i in 0..2 {\n    out[i] = int(xs[i])\n}\n",
     "4:20", GPU_FLOAT),
    ("print(0)\nlet out = ints_zeros(4)\ngpu parallel for i in 0..4 {\n    out[i] = int(float(i))\n}\n", "4:23",
     "float() is not supported on the GPU"),
    ("let k = 1.5\nlet n = gpu parallel sum i in 0..4 {\n    i + int(k)\n}\nprint(n)\n", "3:13", GPU_FLOAT),
    ("fn f() {\n    let out = ints_zeros(2)\n    gpu parallel for i in 0..2 { out[i] = int(0.5) }\n}\nprint(1)\n",
     "3:47", GPU_FLOAT),
    ("let t = tvec(['+', '-'])\nlet out = ints_zeros(2)\ngpu parallel for i in 0..2 {\n    out[i] = tvec_count(t, '+')\n}\n",
     "4:24", "tvec_count() is not supported on the GPU"),
    ("let v = floats_zeros(2)\nlet out = ints_zeros(2)\ngpu parallel for i in 0..2 {\n    out[i] = len(v)\n}\n",
     "4:18", GPU_FLOAT),
])
def test_gpu_floats_rejected(tmp_path, src, where, msg):
    out, err, code = both(src, tmp_path)
    assert code == 1 and out == "", (out, err)
    assert f"prog.tern:{where}: error: gpu parallel" in err and msg in err, err
    assert "hint:" in err


def test_cpu_parallel_floats_and_gpu_ints_run(tmp_path):
    src = ("let v = floats_zeros(4)\nparallel for i in 0..4 {\n    v[i] = float(i) * 0.5\n}\n"
           "let out = ints_zeros(4)\nlet xs = [1, 2, 3, 4]\ngpu parallel for i in 0..4 {\n    out[i] = abs(xs[i] - 3)\n}\n"
           "print(v[3], out[0], out[3])\n")
    out, err, code = both(src, tmp_path)
    assert (out, code) == ("1.5 2 1\n", 0), err


# -- 5. tern.check reports code-generation errors, with hints

@pytest.mark.parametrize("src, msg", [
    ("fn f(a, b, c, d, e, g, h, i, j) { return a + j }\nprint(f(1, 2, 3, 4, 5, 6, 7, 8, 9))\n",
     "the compiler passes at most 8 arguments"),
    ("fn f(a, b, c, d, e, g, h, i, j) { return a + j }\nprint(join(spawn f(1, 2, 3, 4, 5, 6, 7, 8, 9)))\n",
     "f(): the compiler passes at most 8 arguments"),
    ("let v = floats_zeros(4)\ngpu parallel for i in 0..4 { v[i] = 1.5 }\n", GPU_FLOAT),
    ('extern fn no_such_c_function(a: int) -> int\n', "cannot find C function"),
    ("let t = tvec(['+'])\nlet out = ints_zeros(2)\ngpu parallel for i in 0..2 { out[i] = tvec_count(t, '+') }\n",
     "tvec_count() is not supported on the GPU"),
])
def test_check_reports_codegen_errors(tmp_path, src, msg):
    diags = check_source(src)
    assert diags and diags[0].severity == "error" and msg in diags[0].message, diags
    assert diags[0].hint
    f = tmp_path / "prog.tern"
    f.write_text(src)
    out, _, code = run(["tern.check", "prog.tern", "--json"], tmp_path)
    assert code == 1 and msg in json.loads(out)[0]["message"]


# -- 6. every compiled call passes at most 8 arguments (not only calls of nested functions)

@pytest.mark.parametrize("src", [
    "fn f(a, b, c, d, e, g, h, i, j) { return a }\nprint(1)\nlet x = f(1, 2, 3, 4, 5, 6, 7, 8, 9)\n",
    "fn outer() {\n    fn f(a, b, c, d, e, g, h, i, j) { return a }\n    return f(1, 2, 3, 4, 5, 6, 7, 8, 9)\n}\n"
    "print(1)\nlet x = outer()\n",
    "type R = R(int, int, int, int, int, int, int, int, int)\nprint(1)\nlet r = R(1, 2, 3, 4, 5, 6, 7, 8, 9)\n",
    # spawn passed the arguments in registers past x7 (garbage, or a crash deep-copying a "list")
    "fn f(a, b, c, d, e, g, h, i, j, k) { return a + k }\nprint(1)\nlet t = spawn f(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)\n"
    "let x = join(t)\n",
    "fn f(a, b, c, d, e, g, h, i, j, k) { return len(k) }\nprint(1)\n"
    'let t = spawn f(1, 2, 3, 4, 5, 6, 7, 8, [9], ["ten"])\nlet x = join(t)\n',
    "fn outer() {\n    fn f(a, b, c, d, e, g, h, i, j) { return a }\n    return join(spawn f(1, 2, 3, 4, 5, 6, 7, 8, 9))\n}\n"
    "print(1)\nlet x = outer()\n",
    "fn f(a, b, c, d, e, g, h, i, j) { return a }\nlet h = f\nprint(1)\nlet x = h(1, 2, 3, 4, 5, 6, 7, 8, 9)\n",
    "fn f(a, b, c, d, e, g, h, i, j) { return a }\nlet out = ints_zeros(2)\nprint(1)\n"
    "parallel for i in 0..2 { out[i] = f(i, 2, 3, 4, 5, 6, 7, 8, 9) }\n",
    "fn f(a, b, c, d, e, g, h, i, j) { return a }\nlet out = ints_zeros(2)\nprint(1)\n"
    "gpu parallel for i in 0..2 { out[i] = f(i, 2, 3, 4, 5, 6, 7, 8, 9) }\n",
])
def test_nine_arguments_is_a_compile_error(tmp_path, src):
    (tmp_path / "prog.tern").write_text(src)
    assert run(["tern", "prog.tern"], tmp_path)[::2] == ("1\n", 0)  # documented difference (§26)
    out, err, code = run(["tern.compiler", "prog.tern", "--run"], tmp_path)
    assert code == 1 and "at most 8 arguments" in err and "group them" in err


# -- fuzz findings (tests/test_fuzz_findings.py): recursion too deep for either stack

def test_stack_overflow_same_error(tmp_path):
    src = "fn r(n) {\n    if n <= 0 { return 0 }\n    return r(n - 1) + 1\n}\nprint(r(20000))\nprint(r(5000000))\n"
    out, err, code = both(src, tmp_path)
    assert (out, code) == ("20000\n", 1) and "stack overflow (recursion too deep)" in err, err


# a stack overflow in a spawned task used to crash the compiled program (no alternate signal
# stack on the task's thread) and was "stack overflow in a task" at the spawn in the interpreter
@pytest.mark.parametrize("main", [
    "print(join(spawn task(20000)))\nprint(join(spawn task(5000000)))\nprint(1)\n",
    # the main thread blocked in recv while the task overflows
    "let c = chan()\nlet t = spawn task2(c)\nprint(recv(c))\n",
])
def test_stack_overflow_in_task_same_error(tmp_path, main):
    src = ("fn r(n) {\n    if n <= 0 { return 0 }\n    return r(n - 1) + 1\n}\n"
           "fn task(n) {\n    return r(n)\n}\n"
           "fn task2(c) {\n    send(c, r(5000000))\n    return 0\n}\n" + main)
    out, err, code = both(src, tmp_path)
    assert code == 1 and "error: stack overflow (recursion too deep)" in err, err
    assert out == ("20000\n" if "20000" in main else "")


def test_stack_overflow_in_parallel_body(tmp_path):
    src = ("fn r(n) {\n    if n <= 0 { return 0 }\n    return r(n - 1) + 1\n}\nlet out = ints_zeros(64)\n"
           "parallel for i in 0..64 {\n    out[i] = r(5000000 + i)\n}\nprint(1)\n")
    out, err, code = both(src, tmp_path)
    assert (out, code) == ("", 1) and "error: stack overflow (recursion too deep)" in err, err


# print / str / format of maps, sets and lists used to be a compile error ("print is not defined
# on map[str, int]"); lists of strings printed Python's repr in the interpreter (['a'])
PRINT_COLLECTIONS = r"""
type R = { name: str, m: map[str, int] }
type V = A(set[int]) | B
type Tree = Node(list[Tree]) | Leaf(str)
let m = map_new()
map_set(m, "a", 1)
map_set(m, "b", 2)
let s = set_new()
set_add(s, 3)
set_add(s, -1)
print(m)
print(s)
print(str(m), str(s), len(m), format("<{}|{}>", m, s))
let e = map_new()
map_set(e, 1, "x")
print(map_remove(e, 1), e, set_new(), str(set_new()))
let mm = map_new()
map_set(mm, (1, "k"), [1, 2])
map_set(mm, (2, "q\"x"), [])
print(mm)
let nest = map_new()
map_set(nest, "in", m)
map_set(nest, "empty", map_new())
print(nest)
print(R { name: "r", m: m }, A(s), B, Some(m), (m, s, "t"))
print([m, m], [s], [[s]], str([e]))
let big = map_new()
for i in 0..40 { map_set(big, i, i * i) }
for i in 0..40 {
    if i % 3 != 0 { map_remove(big, i) }
}
map_set(big, 5, -5)
print(big)
let mf = map_new()
map_set(mf, '+', 1.5)
map_set(mf, '-', 2.0)
let ml = map_new()
map_set(ml, true, Some("q"))
map_set(ml, unknown, None)
print(mf, ml, map_of([("r", rational(1, 3))]), map_of([(1, tvec_of(5))]))
print(["a", "b"], [1.5, 2.0], ['+', '0'], [true, unknown], [[1], []], [(1, "x")], [Some("a"), None])
print(Node([Leaf("a"), Node([])]), [ints_zeros(2)], [floats_zeros(1)], [decimal(3)])
let r: Result[int, map[str, int]] = Err(m)
print(r)
print(unwrap(r))
"""


def test_print_maps_sets_lists(tmp_path):
    out, err, code = both(PRINT_COLLECTIONS, tmp_path)
    assert code == 1 and 'unwrap() on Err({"a": 1, "b": 2})' in err, err
    lines = out.splitlines()
    assert lines[:4] == ['{"a": 1, "b": 2}', "{3, -1}", '{"a": 1, "b": 2} {3, -1} 2 <{"a": 1, "b": 2}|{3, -1}>',
                         "true {} {} {}"]
    assert lines[4] == '{(1, "k"): [1, 2], (2, "q"x"): []}'
    assert lines[6] == ('R { name: "r", m: {"a": 1, "b": 2} } A({3, -1}) B Some({"a": 1, "b": 2}) '
                        '({"a": 1, "b": 2}, {3, -1}, "t")')
    assert lines[8] == ("{0: 0, 3: 9, 6: 36, 9: 81, 12: 144, 15: 225, 18: 324, 21: 441, 24: 576, 27: 729, "
                        "30: 900, 33: 1089, 36: 1296, 39: 1521, 5: -5}")
    assert lines[10] == """["a", "b"] [1.5, 2.0] ['+', '0'] [true, unknown] [[1], []] [(1, "x")] [Some("a"), None]"""


def test_print_maps_in_tasks(tmp_path):
    """print locks stdout once tasks exist; a map crossing a task boundary is a copy."""
    src = ('fn work(m, k) {\n    map_set(m, k, len(m))\n    print(m)\n    return m\n}\n'
           'let m = map_of([("a", 0)])\nlet t = spawn work(m, "b")\nlet r = join(t)\nprint(m, r, str([r]))\n')
    out, err, code = both(src, tmp_path)
    assert (out, code) == ('{"a": 0, "b": 1}\n{"a": 0} {"a": 0, "b": 1} [{"a": 0, "b": 1}]\n', 0), err


# builtins as function values (`map(xs, len)`) were "undefined name 'len'" in compiled code
BUILTIN_VALUES = r"""
fn apply(f, x) { return f(x) }
fn apply2(f, x, y) { return f(x, y) }
let m = map_of([("a", 1), ("b", 2)])
let s = set_of([1, 2, 3])
print(apply(len, m), apply(len, s), apply(len, "héllo"), apply(len, [1, 2]), apply(len, ints_zeros(4)),
      apply(len, floats_zeros(5)), apply(len, tvec_of(13)))
print(map([[1], [2, 3], []], len), map(["ab", "c"], len), map([m, map_new()], len), map([s], len))
let f = len
print(f("xyz"), f("q"))
print(map([1, -2], str), map(["x"], str), map([-1, 4], abs), map([1.5, -2.5], abs))
print(apply2(max, 3, 9), apply2(min, 2.5, -1.0), apply2(map_get, m, "z"), apply2(map_get_or, m, "a"))
let l = []
apply2(push, l, 5)
print(apply(pop, l), l, map([2.6, -1.4], int), map([Some(1)], unwrap), map([1, 2], float))
print(apply(map_keys, m), apply2(starts_with, "abc", "ab"), apply(sqrt, 9.0), apply2(bit_xor, 6, 3))
let c = chan()
apply2(send, c, 7)
print(apply(recv, c), apply(tern, 5), apply(tfloat, 2))
print(apply(parse_int, "12x"))
"""


def test_builtins_as_values(tmp_path):
    src = BUILTIN_VALUES.replace("apply2(map_get_or, m, \"a\")", "apply(len, m)")
    out, err, code = both(src, tmp_path)
    assert out.splitlines()[:2] == ["2 3 6 2 4 5 40", "[1, 2, 0] [2, 1] [2, 0] [3]"], out
    # the runtime error is at the call of the value (inside apply), as interpreted
    assert code == 1 and "prog.tern:2:26: error: parse_int(): cannot parse '12x'" in err, err


@pytest.mark.parametrize("src, msg", [
    ("fn apply(f, x) { return f(x) }\napply(print, 1)\n",
     "2:7: print can't be used as a function value in compiled code"),
    ("fn apply(f, x) { return f(x) }\nlet s = apply(format, \"x\")\n",
     "2:15: format can't be used as a function value in compiled code"),
    # a type error in a builtin's wrapper names the use
    ("fn apply(f, x) { return f(x) }\nprint(apply(abs, 1))\nprint(apply(len, 5))\n", "3:13: len() is not defined on int"),
])
def test_builtin_value_compile_errors(tmp_path, src, msg):
    (tmp_path / "prog.tern").write_text(src)
    out, err, code = run(["tern.compiler", "prog.tern", "--run"], tmp_path)
    where, text = msg.split(": ", 1)
    assert code == 1 and f"prog.tern:{where}: error: {text}" in err, err
    diags = check_source(src)
    assert diags and text in diags[0].message and diags[0].hint, diags


# random numbers in tasks: compiled, one unlocked generator was shared by the task threads (a
# race; the numbers depended on timing); interpreted, tasks drew in scheduler order. Now every
# task has its own generator, derived at spawn from the spawner's state and spawn count.
RANDOM_TASKS = r"""
fn worker(id, n, out) {
    let s = 0
    for i in 0..n {
        s = (s * 7 + rand_int(0, 1000)) % 1000003
        if i % 100 == 0 { sleep_ms(0) }
    }
    send(out, (id, s))
    return rand_int(0, 999)
}
fn nested(out) {
    let t = spawn worker(99, 50, out)
    let l = [1, 2, 3, 4, 5]
    shuffle(l)
    return join(t) * 1000 + l[0] * 100 + rand_int(0, 99)
}
let early = spawn worker(0, 10, chan())     # spawned before main draws: from the default seed
SEED
let a = rand_int(0, 1000000)
let out = chan()
let ts = []
for k in 1..6 { push(ts, spawn worker(k, 3000, out)) }
let n = spawn nested(out)
let b = rand_int(0, 1000000)
let got = ints_zeros(100)
for k in 0..6 {
    let (id, v) = recv(out)
    got[id] = v
}
print(a, b, got[1], got[2], got[3], got[4], got[5], got[99], join(early))
for t in ts { print(join(t)) }
print(join(n), rand_float())
"""


@pytest.mark.parametrize("seed", ["rand_seed(42)", "rand_seed(-7)", "let unseeded = 0"])
def test_random_numbers_in_tasks(tmp_path, seed):
    from tern.tasks import run_schedules
    src = RANDOM_TASKS.replace("SEED", seed)
    (tmp_path / "prog.tern").write_text(src)
    env = {"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "TERN_SEED": "5"}
    interp = subprocess.run([sys.executable, "-m", "tern", "prog.tern"], capture_output=True, text=True,
                            timeout=120, cwd=tmp_path, env=env)
    assert interp.returncode == 0, interp.stderr
    comp = subprocess.run([sys.executable, "-m", "tern.compiler", "prog.tern"], capture_output=True, text=True,
                          timeout=120, cwd=tmp_path, env=env)
    assert comp.returncode == 0, comp.stderr
    for _ in range(3):  # real threads, different timings: always the interpreter's numbers
        r = subprocess.run([str(tmp_path / "prog")], capture_output=True, text=True, timeout=60, env=env)
        assert (r.stdout, r.returncode) == (interp.stdout, 0), r.stderr
    # every interleaving the interpreter's seeded scheduler tries gives the same output
    import os
    old = os.environ.get("TERN_SEED")
    os.environ["TERN_SEED"] = "5"
    try:
        results = run_schedules(src, seeds=range(4))
    finally:
        if old is None:
            del os.environ["TERN_SEED"]
        else:
            os.environ["TERN_SEED"] = old
    assert list(results) == [interp.stdout], results


def test_random_single_task_unchanged(tmp_path):
    """Spawning doesn't draw from the spawner: main's sequence is the one without tasks."""
    src = ("fn f(x) {\n    return rand_int(0, 100) + x\n}\nrand_seed(11)\nlet a = rand_int(0, 1000000)\n"
           "let t = spawn f(1)\nlet b = rand_int(0, 1000000)\nlet c = join(t)\nrand_seed(11)\n"
           "print(a == rand_int(0, 1000000), b == rand_int(0, 1000000), a, b)\n")
    out, err, code = both(src, tmp_path)
    plain = both("rand_seed(11)\nprint(rand_int(0, 1000000), rand_int(0, 1000000))\n", tmp_path)[0]
    assert (out, code) == ("true true " + plain, 0), (out, err)


# a tensor inside a tuple / list / record / variant / map: the compiled print helper named the
# printer after the type (`_rt_print_tensor[int8, 1]`), which clang could not assemble
PRINT_TENSORS = """\
type R = { name: str, t: tensor[int8, 1] }
type V = A(tensor[int8, 1]) | B
let t = tensor([1, 2, 3], "int8")
let f = tensor([1.5, -2.0], "float32")
let z = zeros("int16", [2, 2])
let q = tensor([1, -1, 0], "trit")
print(t, (t, 5))
print([t, t], str([t]), str(t), format("<{}>", (f, "x")))
print(R { name: "r", t: t }, A(t), B, Some(f), [(f, t)])
let m = map_of([("a", t)])
print(m, [m], str(m), [z], (q, z), Some([q]))
"""


def test_print_tensors_nested(tmp_path):
    out, err, code = both(PRINT_TENSORS, tmp_path)
    assert code == 0, err
    assert out.splitlines()[0] == "<tensor int8 [3]: [1, 2, 3]> (<tensor int8 [3]: [1, 2, 3]>, 5)"
    assert '{"a": <tensor int8 [3]: [1, 2, 3]>}' in out and "[<tensor int16 [2, 2]: [[0, 0], [0, 0]]>]" in out
