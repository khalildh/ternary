"""`parallel for` (CPU threads and Metal GPU) and element assignment `a[i] = v`.

The interpreter runs parallel loops sequentially and defines the semantics; compiled CPU-parallel
and GPU loops must print exactly what it prints (ints / trits / logic bit-exact on the GPU)."""

import functools
import os
import platform
import random
import shutil
import subprocess

import pytest

from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import INT_MAX, TernError

needs_clang = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def interpret(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        return "".join(line + "\n" for line in out), None
    except TernError as e:
        return "".join(line + "\n" for line in out), str(e)


def native(src, tmp_path, **env):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60, env={**os.environ, **env})
    return r.stdout, r.returncode, r.stderr


def same(src, tmp_path, **env):
    """Compiled output == interpreter output; an error must have the interpreter's message."""
    want, err = interpret(src)
    out, code, stderr = native(src, tmp_path, **env)
    assert out == want
    if err is None:
        assert code == 0, stderr
    else:
        assert code == 1
        msg = stderr.strip().removeprefix("error: ")
        assert msg and err.endswith(msg), (err, stderr)
    return stderr


@functools.cache
def metal_device():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "probe"
        build("let a = [0]\ngpu parallel for i in 0..1 { a[i] = 1 }\n", exe)
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60,
                           env={**os.environ, "TERN_GPU_LOG": "1"})
        return "no Metal device" not in r.stderr and "threads" in r.stderr


def needs_gpu():
    if platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"):
        pytest.skip("needs clang on Apple Silicon")
    if not metal_device():
        pytest.skip("no Metal device")


# ------------------------------------------------------------ interpreter semantics


def run(src):
    out = []
    Interpreter(out=out.append).run(src)
    return out


def test_element_assignment():
    assert run("""
    let l = [1, 2, 3]
    l[0] = 10
    l[2] = l[0] + l[1]
    let v = ints_zeros(4)
    v[3] = -7
    let f = floats_zeros(2)
    f[1] = 2.5
    print(l[0], l[1], l[2], v[3], v[0], len(v), f[1], f[0])
    """) == ["10 2 12 -7 0 4 2.5 0.0"]


@pytest.mark.parametrize("src, msg", [
    ("let l = [1, 2]\nl[2] = 0", "index 2 out of range for length 2"),
    ("let l = [1, 2]\nl[-1] = 0", "index -1 out of range for length 2"),
    ("let v = ints_zeros(3)\nv[0] = 1.5", "cannot store float in ints"),
    ("let v = floats_zeros(3)\nv[0] = 1", "cannot store int in floats"),
    ("let t = tvec(['+'])\nt[1] = '-'", "index 1 out of range for length 1"),
    ("let x = 3\nx[0] = 1", "cannot index int"),
    ("let v = ints_zeros(-1)", "non-negative"),
])
def test_element_assignment_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        run(src)


def test_parallel_for_is_the_sequential_loop():
    assert run("""
    let n = 7
    let sq = ints_zeros(n)
    parallel for i in 0..n { sq[i] = i * i }
    let seq = ints_zeros(n)
    let i = 0
    while i < n { seq[i] = i * i; i = i + 1 }
    let same = true
    i = 0
    while i < n { same = same & sq[i] == seq[i]; i = i + 1 }
    let e = [5]
    parallel for j in 3..3 { e[j] = 0 }
    parallel for j in 4..1 { e[j] = 0 }
    let off = [0, 0, 0, 0]
    parallel for j in 1..3 { off[j] = j }
    print(same, sq[6], e[0], off[0], off[1], off[2], off[3], i)
    """) == ["true 36 5 0 1 2 0 7"]


def test_loop_names_are_contextual():
    # parallel / gpu / for / in stay ordinary names elsewhere
    assert run("let parallel = 1\nlet gpu = 2\nlet in = 3\nlet for = 4\nprint(parallel + gpu + in + for)") == ["10"]


REJECTED = [
    ("let s = 0\nparallel for i in 0..3 { s = s + i }", "cannot assign to 's'"),
    ("let a = [1, 2, 3]\nparallel for i in 0..3 { push(a, i) }", "cannot push"),
    ("parallel for i in 0..3 { print(i) }", "cannot print"),
    ("let a = [1, 2, 3, 4]\nparallel for i in 0..3 { a[i + 1] = i }", "only be written at the loop index"),
    ("let a = [1, 2, 3, 4]\nparallel for i in 0..3 { let j = i\na[j] = 1 }", "only be written at the loop index"),
    ("let a = [1, 2, 3, 4]\nparallel for i in 0..3 { a[i] = a[i + 1] }", "also read at another index"),
    ("let a = [1, 2, 3]\nparallel for i in 0..3 { let i = 2 }", "cannot rebind the loop variable"),
    ("let a = [1, 2, 3]\nparallel for i in 0..3 { i = 2 }", "cannot assign to the loop variable"),
    ("let a = [1, 2, 3]\nparallel for i in 0..3 { parallel for j in 0..3 { a[j] = 0 } }", "cannot be nested"),
    ("parallel for i in 0..3 { fn f() { return 1 } }", "cannot define functions"),
    ("fn g() { parallel for i in 0..3 { return 1 } }\ng()", "cannot return"),
    ("let k = 2\nfn f(x) { return x + k }\nlet a = [1, 2, 3]\nparallel for i in 0..3 { a[i] = f(i) }",
     r"cannot call f\(\) in the body: f\(\) reads 'k' from outside it"),
    ("let a = [1, 2, 3]\nparallel for i in 0..3 { a[i] = len([i]) }", "cannot build lists"),
    ("let a = [1, 2, 3]\nparallel for i in 0..3 { let b = a }", "must be|not allowed"),
    ("let a = [[1], [2]]\nparallel for i in 0..2 { let x = a[i][0] }", "only a variable can be indexed"),
    ("let a = [1, 2, 3]\nlet b = [0, 0, 0]\nparallel for i in 0..3 { b[i] = tern(a[i]) }", "cannot call tern"),
]


@pytest.mark.parametrize("src, msg", REJECTED)
def test_rejected_by_interpreter(src, msg):
    with pytest.raises(TernError, match=msg):
        run(src)


@needs_clang
@pytest.mark.parametrize("src, msg", REJECTED + [
    ("let x = tfloat(1)\nlet a = [0, 0]\nparallel for i in 0..2 { let y = x + x }", "not allowed in the body"),
    ("let v = tvec(['+'])\nlet a = [0]\nparallel for i in 0..1 { let w = v & v }", "not allowed in the body"),
    ("let a = floats_zeros(3)\ngpu parallel for i in 0..3 { a[i] = 1.0 }", "Metal has no f64"),
    ("let a = [0, 0]\ngpu parallel for i in 0..2 { a[i] = int(float(i)) }", "not supported on the GPU"),
    ("let v = tvec(['+'])\nlet a = [0]\ngpu parallel for i in 0..1 { a[i] = tvec_count(v, '+') }", "not supported on the GPU"),
])
def test_rejected_by_compiler(src, msg):
    with pytest.raises(TernError, match=msg):
        compile_source(src)


# ------------------------------------------------------------ compiled == interpreter

PROGRAMS = [
    # element assignment in sequential code, every container
    """
    let l = [1, 2, 3]
    l[1] = 20
    let v = ints_zeros(3)
    v[2] = l[1] * 3
    let f = floats_zeros(2)
    f[0] = 0.25
    f[1] = f[0] * 2.0
    let ts = ['+', '0']
    ts[1] = -ts[0]
    print(l[0], l[1], l[2], v[0], v[2], f[0], f[1], ts[1], len(f))
    """,
    # arithmetic that wraps, balanced division, shifts, trit-wise logic, match, while, trits, logic
    """
    let n = 200
    let xs = ints_zeros(n)
    let ys = ints_zeros(n)
    let k = 0
    while k < n { xs[k] = (k - 100) * 61054211 * 97 + k; ys[k] = k * k - 7 * k + 3; k = k + 1 }
    let big = INT_MAX - 5
    let r = ints_zeros(n)
    let tr = []
    let lg = []
    k = 0
    while k < n { push(tr, '0'); push(lg, false); k = k + 1 }
    PAR for i in 0..n {
        let x = xs[i]
        let y = ys[i]
        let acc = x * y + big * (y + 1) - x / (y + 1) + x % 7 + (x << 3) - (y >> 2)
        acc = acc + (x & y) - (x | -y) + rot x
        let steps = 0
        let c = i + 1
        while c != 1 { c = match c % 2 { 0 => c / 2, _ => 3 * c + 1 }; steps = steps + 1 }
        r[i] = acc + steps
        tr[i] = match x <=> y { '-' => rot sign(x), '0' => '0', '+' => -sign(y) & '+' }
        lg[i] = (x > y) | (y == 3) & logic(sign(x))
    }
    k = 0
    let h = 0
    while k < n { h = h * 31 + r[k] + int(tr[k]); print(r[k], tr[k], lg[k]); k = k + 1 }
    print(h)
    """,
    # reads of other arrays at any index, len, tvec elements, outer scalars of each type
    """
    let src = [5, -3, 8, 0, 2, 9, -1]
    let v = tvec(['+', '-', '0', '+', '+', '-', '0'])
    let out = ints_zeros(7)
    let scale = -4
    let t = '-'
    let flag = true
    PAR for i in 0..len(src) {
        let j = len(src) - 1 - i
        let s = src[j] * scale + int(v[i]) + int(tvec_get(v, j)) + tvec_len(v)
        if flag & v[i] == t { out[i] = -s } else { out[i] = s + min(i, 3) + max(-i, -2) + abs(src[i]) }
    }
    print(out)
    """,
]


@needs_clang
@pytest.mark.parametrize("src", PROGRAMS)
def test_cpu_parallel_matches_interpreter(src, tmp_path):
    same(src.replace("PAR", "parallel"), tmp_path)
    same(src.replace("PAR", "parallel"), tmp_path, TERN_PARALLEL="seq")


@needs_clang
def test_cpu_parallel_floats(tmp_path):
    same("""
    let n = 1000
    let x = floats_zeros(n)
    let y = floats_zeros(n)
    let k = 0
    while k < n { x[k] = float(k) * 0.37 - 50.0; k = k + 1 }
    let a = 1.5
    parallel for i in 0..n { y[i] = a * x[i] * x[i] - x[i] / (float(i) + 1.0) }
    print(y[0], y[1], y[500], y[999], int(y[77]))
    """, tmp_path)


@needs_clang
def test_cpu_parallel_large_and_in_functions(tmp_path):
    same("""
    fn collatz_all(n) {
        let steps = ints_zeros(n)
        parallel for i in 0..n {
            let c = i + 1
            let s = 0
            while c != 1 { if c % 2 == 0 { c = c / 2 } else { c = 3 * c + 1 }; s = s + 1 }
            steps[i] = s
        }
        return steps
    }
    fn id(x) { return x }
    fn fill(a, v) { parallel for i in 0..len(a) { a[i] = v } }
    let s = collatz_all(3000)
    let best = 0
    let k = 0
    while k < len(s) { if s[k] > s[best] { best = k }; k = k + 1 }
    print(best + 1, s[best])
    let l = [0, 0, 0]
    fill(l, 7)
    let ts = ['0', '0']
    fill(ts, '+')
    print(l[0], l[2], ts[1], id(3))
    fn outer(base) {
        let bias = base * 2
        fn inner(a) { parallel for i in 0..len(a) { a[i] = a[i] + bias + base } }
        bias = bias + 1
        return inner
    }
    let f = outer(10)
    let z = [1, 2, 3]
    f(z)
    gpu parallel for i in 0..len(z) { z[i] = -z[i] }
    print(z[0], z[1], z[2])
    """, tmp_path)


@needs_clang
@pytest.mark.parametrize("src, env", [
    ("let a = [1, 2, 3]\nparallel for i in 0..4 { a[i] = 0 }", {}),
    ("let a = [1, 2, 3]\nlet b = [1, 0, 1]\nparallel for i in 0..3 { a[i] = 6 / b[i] }", {}),
    ("let a = [1, 2, 3]\nparallel for i in 0..3 { if logic(sign(i - 1)) { a[i] = 1 } }", {}),
    ("let a = [1, 2, 3]\nlet b = a\nparallel for i in 0..3 { a[i] = b[i] }", {}),
    ("let a = ints_zeros(3)\nlet b = a\nparallel for i in 0..3 { a[i] = len(b) }", {}),
])
def test_cpu_errors_match(src, env, tmp_path):
    same(src, tmp_path, **env)


# ------------------------------------------------------------ GPU (Metal)


@pytest.mark.parametrize("src", PROGRAMS[1:])
def test_gpu_matches_interpreter(src, tmp_path):
    needs_gpu()
    stderr = same(src.replace("PAR", "gpu parallel"), tmp_path, TERN_GPU_LOG="1")
    assert "threads" in stderr  # really ran on the GPU
    same(src.replace("PAR", "gpu parallel"), tmp_path, TERN_GPU_COPY="1")
    same(src.replace("PAR", "gpu parallel"), tmp_path, TERN_PARALLEL="cpu")


def test_gpu_int_ops_bit_exact(tmp_path):
    """Every int operator on random operands, extremes included (exercises the 40-trit wrap)."""
    needs_gpu()
    rng = random.Random(7)
    edge = [0, 1, -1, 2, 3, -3, INT_MAX, -INT_MAX, INT_MAX - 1, 3**20, -(3**20), (3**20 - 1) // 2, 3**39, -(3**39)]
    vals = edge + [rng.randint(-INT_MAX, INT_MAX) for _ in range(300)] + [rng.randint(-10**6, 10**6) for _ in range(100)]
    pairs = [(rng.choice(vals), rng.choice(vals)) for _ in range(1500)] + [(a, b) for a in edge for b in edge]
    xs = ", ".join(str(a) for a, _ in pairs)
    ys = ", ".join(str(b) for _, b in pairs)
    src = f"""
    let xs = [{xs}]
    let ys = [{ys}]
    let n = len(xs)
    let add = ints_zeros(n)
    let sub = ints_zeros(n)
    let mul = ints_zeros(n)
    let div = ints_zeros(n)
    let mod = ints_zeros(n)
    let tand = ints_zeros(n)
    let tor = ints_zeros(n)
    let trot = ints_zeros(n)
    let shl = ints_zeros(n)
    let shr = ints_zeros(n)
    let cmp = ints_zeros(n)
    gpu parallel for i in 0..n {{
        let a = xs[i]
        let b = ys[i]
        add[i] = a + b
        sub[i] = a - b
        mul[i] = a * b
        if b != 0 {{ div[i] = a / b; mod[i] = a % b }}
        tand[i] = a & b
        tor[i] = a | b
        trot[i] = rot a
        let k = abs(b % 45)
        shl[i] = a << k
        shr[i] = a >> k
        cmp[i] = int(a <=> b) + match a < b {{ true => 10, false => 20, unknown => 30 }}
    }}
    let k = 0
    while k < n {{
        print(add[k], sub[k], mul[k], div[k], mod[k], tand[k], tor[k], trot[k], shl[k], shr[k], cmp[k])
        k = k + 1
    }}
    """
    same(src, tmp_path)


@pytest.mark.parametrize("src", [
    "let a = [1, 2, 3]\ngpu parallel for i in 0..4 { a[i] = 0 }",
    "let a = [1, 2, 3]\nlet b = [1, 0, 1]\ngpu parallel for i in 0..3 { a[i] = 6 / b[i] }",
    "let a = [1, 2, 3]\ngpu parallel for i in 0..3 { if logic(sign(i - 1)) { a[i] = 1 } }",
    "let a = [1, 2, 3]\nlet b = a\ngpu parallel for i in 0..3 { a[i] = b[i] }",
    # iteration 1 writes a[1] before failing: the CPU replay must see the old value (writes are buffered)
    "let a = [1, 2, 3]\nlet b = [5, 6]\ngpu parallel for i in 0..3 { a[i] = a[i] + 10\nlet x = b[a[i] - 10] }",
])
def test_gpu_errors_match(src, tmp_path):
    needs_gpu()
    same(src, tmp_path)


def test_gpu_large_and_zero_copy(tmp_path):
    needs_gpu()
    src = """
    let n = 40000
    let x = ints_zeros(n)
    let k = 0
    while k < n { x[k] = k * 7919 - 1000000; k = k + 1 }
    let y = ints_zeros(n)
    gpu parallel for i in 0..n { y[i] = x[i] * x[i] * x[i] + (x[i] & 0t+-0+-0+) }
    let h = 0
    k = 0
    while k < n { h = h * 3 + y[k]; k = k + 1 }
    print(h, y[0], y[n - 1])
    """
    stderr = same(src, tmp_path, TERN_GPU_LOG="1")
    assert "40000 threads, 2 buffers, 0 copied" in stderr
