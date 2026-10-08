"""Parallelism level 5: user-function calls in parallel bodies and `parallel sum / min / max / all /
any` reductions. Interpreter == compiled sequential (TERN_PARALLEL=seq) == CPU-parallel
(TERN_PARALLEL=cpu, GPU loops on the CPU) == GPU (default), bit for bit; rejection tests;
reduction associativity at the 40-trit wraparound."""

import os
import random
import subprocess

import pytest

from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import INT_MAX, MODULUS, TernError, wrap

from test_parallel import interpret, metal_device, needs_clang, run


def all_ways(src, tmp_path):
    """Run src in the interpreter and compiled three ways; every output (and error) must agree."""
    want, err = interpret(src)
    exe = tmp_path / "prog"
    build(src, exe)
    for mode in ("seq", "cpu", ""):
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60,
                           env={**os.environ, "TERN_PARALLEL": mode})
        assert r.stdout == want, (mode, r.stdout, want)
        if err is None:
            assert r.returncode == 0, (mode, r.stderr)
        else:
            assert r.returncode == 1, (mode, r.stderr)
            msg = r.stderr.strip().removeprefix("error: ")
            assert msg and err.endswith(msg), (mode, err, r.stderr)
    return want, err


# ------------------------------------------------------------ semantics in the interpreter


def test_reduction_semantics():
    assert run("""
    let a = [3, -1, 4, -1, 5]
    print(parallel sum i in 0..5 { a[i] }, parallel min i in 0..5 { a[i] }, parallel max i in 0..5 { a[i] })
    print(parallel sum i in 0..0 { 1 }, parallel all i in 0..0 { false }, parallel any i in 0..0 { true })
    print(parallel sum i in 0..5 { sign(a[i]) }, parallel min i in 0..5 { sign(a[i]) })
    print(parallel all i in 0..5 { logic(sign(a[i])) }, parallel any i in 0..5 { logic(sign(a[i])) })
    print(parallel all i in 0..3 { match i { 0 => true, 1 => unknown, _ => true } })
    print(parallel sum i in 0..3 { INT_MAX })
    let total = parallel sum i in 0..10 {
        let sq = i * i
        sq - 1
    }
    print(total)
    """) == ["10 -1 5", "0 true false", "1 '-'", "false true", "unknown", f"{wrap(3 * INT_MAX)}", "275"]


def test_reduction_names_are_contextual():
    assert run("let parallel = 2\nlet sum = 3\nprint(parallel + sum)") == ["5"]


def test_empty_min_is_an_error():
    with pytest.raises(TernError, match=r"parallel min over an empty range \(3..1\)"):
        run("print(parallel min i in 3..1 { i })")


def test_calls_in_bodies():
    assert run("""
    fn sq(x) { return x * x }
    fn f(x, k) {
        let y = sq(x) + k
        if y > 10 { return y % 7 }
        return y
    }
    fn fact(n) { if n < 2 { return 1 }; return n * fact(n - 1) }
    fn row_dot(w, x, r) { return parallel sum j in 0..len(x) { w[r * len(x) + j] * x[j] } }
    let w = [1, 2, 3, 4, 5, 6]
    let x = [1, 0, -1]
    let out = ints_zeros(4)
    parallel for i in 0..4 { out[i] = f(i, 3) + fact(i) }
    print(out[0], out[1], out[2], out[3])
    print(parallel sum r in 0..2 { row_dot(w, x, r) })
    """) == ["4 5 9 4", "-4"]


# ------------------------------------------------------------ associativity at the wraparound


def test_wrapping_sum_is_associative_and_commutative():
    """wrap(a + b) is addition in Z/3^40 on balanced representatives: every grouping and order
    of a wrapping sum gives the same bits, in particular chunked and tree sums."""
    rng = random.Random(5)
    edges = [INT_MAX, -INT_MAX, INT_MAX - 1, -INT_MAX + 1, 0, 1, -1, (MODULUS - 1) // 4]
    for _ in range(300):
        n = rng.randint(1, 60)
        xs = [rng.choice(edges) if rng.random() < 0.5 else rng.randint(-INT_MAX, INT_MAX) for _ in range(n)]
        seq = 0
        for x in xs:
            seq = wrap(seq + x)
        assert seq == wrap(sum(xs))
        chunks = rng.randint(1, n)
        size, extra = divmod(n, chunks)
        parts, start = [], 0
        for c in range(chunks):  # rt_par.c's chunking
            end = start + size + (c < extra)
            acc = xs[start]
            for x in xs[start + 1:end]:
                acc = wrap(acc + x)
            parts.append(acc)
            start = end
        acc = parts[0]
        for p in parts[1:]:
            acc = wrap(acc + p)
        assert acc == seq
        tree = xs + [0] * ((1 << (len(xs) - 1).bit_length()) - len(xs))  # the GPU's threadgroup tree, identity-padded
        while len(tree) > 1:
            tree = [wrap(tree[k] + tree[k + len(tree) // 2]) for k in range(len(tree) // 2)]
        assert tree[0] == seq
        shuffled = xs[:]
        rng.shuffle(shuffled)
        assert wrap(sum(shuffled)) == seq


@needs_clang
def test_wraparound_sums_all_ways(tmp_path):
    # 3^40 / 2 wraps many times over: sums of values at and near +-INT_MAX, products that wrap,
    # mixed signs; n not a multiple of any chunk or threadgroup size
    out, err = all_ways("""
    let n = 100003
    let a = ints_zeros(n)
    parallel for i in 0..n {
        let s = 1
        if i % 3 == 0 { s = -1 }
        a[i] = s * (INT_MAX - i % 17)
    }
    print(parallel sum i in 0..n { a[i] }, gpu parallel sum i in 0..n { a[i] })
    print(gpu parallel sum i in 0..n { a[i] * (i + 1) }, parallel sum i in 0..n { a[i] * (i + 1) })
    print(gpu parallel sum i in 0..n { INT_MAX }, gpu parallel sum i in 0..n { -INT_MAX + i })
    print(gpu parallel max i in 0..n { a[i] * i }, gpu parallel min i in 0..n { a[i] * i })
    print(gpu parallel sum i in 5..6 { a[i] }, gpu parallel sum i in 6..5 { a[i] })
    """, tmp_path)
    assert err is None and len(out.splitlines()) == 5


# ------------------------------------------------------------ compiled == interpreter, all ways


@needs_clang
def test_calls_and_reductions_all_ways(tmp_path):
    out, err = all_ways("""
    fn sq(x) { return x * x }
    fn h(x, k) {
        let y = sq(x) + k
        if y > 10 { return y % 7 }
        return y
    }
    fn dot(w, x, row, m) { return parallel sum j in 0..m { w[row * m + j] * x[j] } }
    fn tdot(t, x, m) { return parallel sum j in 0..m { int(tvec_get(t, j)) * x[j] } }
    fn mix(a) {
        let z = a * 2654435761 + 12345
        return (z >> 7) & 0t++++++++++++
    }
    fn clamp(v) { return match v <=> 0 { '-' => '-', '0' => '0', '+' => '+' } }
    fn fact(n) { if n < 2 { return 1 }; return n * fact(n - 1) }
    let n = 1000
    let m = 7
    let w = ints_zeros(n * m)
    let x = [-3, -2, -1, 0, 1, 2, 3]
    let tv = tvec(['+', '-', '0', '+', '+', '-', '0'])
    parallel for i in 0..n * m { w[i] = (i * 37) % 11 }
    let a = ints_zeros(n)
    let b = ints_zeros(n)
    let t = ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
    gpu parallel for i in 0..n { a[i] = h(i, 3) + dot(w, x, i, m) + tdot(tv, x, m) + mix(i) }
    parallel for i in 0..n { b[i] = h(i, 3) + dot(w, x, i, m) + tdot(tv, x, m) + mix(i) + fact(i % 25) }
    gpu parallel for i in 0..10 { t[i] = clamp(a[i] - 50) }
    print(a[0], a[1], a[n - 1], b[n - 1], t[0], t[9])
    print(gpu parallel sum i in 0..n { a[i] * INT_MAX }, parallel sum i in 0..n { b[i] })
    print(gpu parallel max i in 0..n { a[i] }, gpu parallel min i in 0..n { a[i] }, gpu parallel min i in 0..n { clamp(a[i]) })
    print(gpu parallel all i in 0..n { a[i] > -100000000000 }, gpu parallel any i in 0..n { logic(sign(a[i] - 5000000000)) })
    print(gpu parallel sum i in 0..n { sign(a[i]) }, parallel max i in 0..n { sign(b[i]) })
    print(gpu parallel sum i in 0..20000 { mix(i) * mix(i + 1) }, parallel sum i in 0..20000 { mix(i) * mix(i + 1) })
    """, tmp_path)
    assert err is None and len(out.splitlines()) == 6


@needs_clang
@pytest.mark.parametrize("body, msg", [
    # the lowest failing iteration's message, from a function called on the GPU / CPU
    ("fn d(x) { return 100 / (x - 7) }\nlet a = ints_zeros(20)\ngpu parallel for i in 0..20 { a[i] = d(i) }\nprint(a[0])",
     "division by zero"),
    ("fn d(x) { return 100 / (x - 7) }\nprint(gpu parallel sum i in 0..20 { d(i) })", "division by zero"),
    ("fn g(v, k) { return v[k] }\nlet v = [1, 2, 3]\nprint(gpu parallel max i in 0..4 { g(v, i) })",
     "index 3 out of range for length 3"),
    ("print(gpu parallel min i in 4..4 { i })", "parallel min over an empty range (4..4)"),
    ("let a = [1]\nprint(gpu parallel sum i in 0..1 { parallel max j in 0..0 { a[j] } })",
     "parallel max over an empty range (0..0)"),
    ("let a = [1, 2]\nprint(gpu parallel all i in 0..3 { a[i] > 0 })", "index 2 out of range for length 2"),
])
def test_errors_all_ways(body, msg, tmp_path):
    _, err = all_ways(body, tmp_path)
    assert err is not None and msg in err


# ------------------------------------------------------------ rejected


REJECTED = [
    ("fn f(x) { print(x); return x }\nlet a = [0, 0]\nparallel for i in 0..2 { a[i] = f(i) }",
     r"cannot call f\(\) in the body: f\(\) prints at line 1"),
    ("fn g(x) { return [x] }\nfn f(x) { return len(g(x)) }\nlet a = [0, 0]\nparallel for i in 0..2 { a[i] = f(i) }",
     r"f\(\) -> g\(\) builds a list"),
    ("fn f(v, x) { v[0] = x; return 0 }\nlet a = [0, 0]\nlet b = [0]\nparallel for i in 0..2 { a[i] = f(b, i) }",
     r"f\(\) writes an array element"),
    ("let k = 2\nfn f(x) { return x + k }\nprint(parallel sum i in 0..3 { f(i) })",
     r"f\(\) reads 'k' from outside it"),
    ("fn f(x) { let y = 0; fn g() { return y }; return g() }\nprint(parallel sum i in 0..3 { f(i) })",
     r"f\(\) defines a nested function"),
    ("fn f(v) { return v[0] }\nlet a = [1, 2]\nparallel for i in 0..2 { a[i] = f(a) }",
     r"'a' is written as a\[i\] but also read at another index or passed to a function"),
    ("fn run() {\n    fn g(x) { return x }\n    return parallel sum i in 0..3 { g(i) }\n}\nprint(run())",
     r"only top-level functions can be called"),
    ("let a = [0, 0]\nprint(parallel sum i in 0..2 { a[i] = 1\n i })", "a reduction body cannot write arrays"),
    ("print(parallel sum i in 0..2 { let x = i })", "must end with an expression"),
    ("let a = [0, 0]\nparallel for i in 0..2 { a[i] = parallel sum j in 0..2 { parallel for k in 0..1 { a[k] = 0 }\n j } }",
     "cannot be nested"),
    ("let a = [1.5, 2.5]\nprint(parallel sum i in 0..2 { a[i] })", "float"),
    ("print(parallel all i in 0..2 { i })", "logic|int"),
]


@pytest.mark.parametrize("src, msg", REJECTED)
def test_rejected_by_interpreter(src, msg):
    with pytest.raises(TernError, match=msg):
        run(src)


@needs_clang
@pytest.mark.parametrize("src, msg", REJECTED + [
    ("fn fact(n) { if n < 2 { return 1 }; return n * fact(n - 1) }\nprint(gpu parallel sum i in 0..3 { fact(i) })",
     r"fact\(\) -> fact\(\) is recursive; the GPU cannot run recursive functions"),
    ("fn f(x) { return int(float(x) * 0.5) }\nlet a = [0, 0]\ngpu parallel for i in 0..2 { a[i] = f(i) }",
     r"in f\(\) \(line 1\): float"),
    ("fn f(x) { return tfloat(x) + tfloat(1) }\nlet a = [0, 0]\nparallel for i in 0..2 { a[i] = int(f(i)) }",
     r"cannot call f\(\)|in f\(\)"),
])
def test_rejected_by_compiler(src, msg):
    with pytest.raises(TernError, match=msg):
        compile_source(src)


@needs_clang
def test_training_demo_all_ways(tmp_path):
    """examples/parallel_train.tern (2 steps): the same losses and checksum in the interpreter,
    compiled sequentially, on the CPU cores and on the GPU."""
    from pathlib import Path
    src = (Path(__file__).parent.parent / "examples" / "parallel_train.tern").read_text()
    assert "let steps = 6" in src
    out, err = all_ways(src.replace("let steps = 6", "let steps = 2"), tmp_path)
    assert err is None and "checksum" in out
