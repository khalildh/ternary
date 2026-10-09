"""Slicing `a[lo..hi]` (tvec, lists, ints, floats, strings) and tvec element assignment with
value semantics (copy-on-write in compiled code): interpreter semantics, then compiled vs
interpreted."""

import random

import pytest

from tern import tvec as T
from tern.compiler import build
from tern.runtime import NEG, POS, ZERO, TernError, trit

from test_tvec import PRELUDE, interpret, native, needs_arm64, run

SIZES = [0, 1, 63, 64, 65, 127, 128, 129, 1000]


def rand_trits(n, seed):
    rng = random.Random(seed)
    return [rng.choice((NEG, ZERO, POS)) for _ in range(n)]


def check_valid(v):
    assert v.p & v.n == 0 and v.p >> v.len == 0 and v.n >> v.len == 0


# ---------------------------------------------------------------- interpreter semantics


@pytest.mark.parametrize("n", SIZES)
def test_slice_reference(n):
    xs = rand_trits(n, n)
    v = T.from_list(xs)
    los = sorted({*range(min(n, 130) + 1), n // 2, max(n - 1, 0), n})
    for lo in los:
        for hi in sorted({lo, lo + 1, lo + 63, lo + 64, lo + 65, lo + 128, n} & set(range(lo, n + 1))):
            s = T.slice_(v, lo, hi)
            check_valid(s)
            assert s.len == hi - lo and T.to_list(s) == xs[lo:hi]


@pytest.mark.parametrize("n", [1, 64, 65, 129])
def test_set_reference(n):
    xs = rand_trits(n, 3 * n)
    v = T.from_list(xs)
    for i in sorted({0, 63, 64, n - 1} & set(range(n))):
        for t in (NEG, ZERO, POS):
            w = T.with_(v, i, t)
            check_valid(w)
            assert T.to_list(w) == xs[:i] + [t] + xs[i + 1:]
    assert T.to_list(v) == xs  # unchanged


def test_value_semantics_interpreted():
    out = run("""
    let v = tvec(['+', '0', '-', '+'])
    let w = -v
    let u = v
    v[0] = '-'
    print(v, w, u)
    fn f(x) {
        x[1] = '+'
        return x
    }
    print(f(v), v)
    """)
    assert out == ["<tvec 4:-0-+> <tvec 4:-0+-> <tvec 4:+0-+>", "<tvec 4:-+-+> <tvec 4:-0-+>"]


def test_slices_interpreted():
    out = run("""
    let v = tvec(['+', '0', '-', '+'])
    let l = [1, 2, 3, 4]
    let s = l[1..3]
    s[0] = 9
    print(v[1..3], v[2..2], l[0], s[0], len(s), len(l[4..4]), "héllo"[0..3], "abc"[1..3])
    let x = ints_zeros(5)
    x[2] = 7
    let f = floats_zeros(3)
    f[1] = 1.5
    print(len(x[1..4]), x[1..4][1], f[1..3][0], len(f[0..0]))
    """)
    assert out == ["<tvec 2:0-> <tvec 0:> 1 9 2 0 hé bc", "3 7 1.5 0"]


@pytest.mark.parametrize("src, msg", [
    ("tvec_zeros(3)[2..4]", "slice 2..4 out of range for length 3"),
    ("tvec_zeros(3)[2..1]", "slice 2..1 out of range for length 3"),
    ("tvec_zeros(3)[0 - 1..1]", "slice -1..1 out of range"),
    ("[1, 2][0..3]", "slice 0..3 out of range for length 2"),
    ('"héllo"[0..2]', "slice 0..2 is not on a UTF-8 character boundary"),
    ("tvec_zeros(3)['+'..1]", "slice bounds must be ints"),
    ("5[0..1]", "cannot slice int"),
    ("let v = tvec_zeros(3)\nv[3] = '+'", "index 3 out of range for length 3"),
    ("let v = tvec_zeros(3)\nv[0] = 1", "cannot store int in tvec"),
    ("let xs = [tvec_zeros(3)]\nxs[0][1] = '+'", "tvec element assignment needs a variable"),
    ("let v = tvec_zeros(3)\nv[0..1] = v", "cannot assign to a slice"),
    ("let v = tvec_zeros(3)\nparallel for i in 0..3 { v[i] = '+' }", "'v' is tvec, not a list or vector that can be written"),
    ("tvec_zeros(3) < tvec_zeros(3)", "'<' is not defined on tvecs"),
])
def test_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        run(src)


@pytest.mark.parametrize("src, msg", [
    ("let xs = [tvec_zeros(3)]\nxs[0][1] = '+'", "tvec element assignment needs a variable"),
    ("let v = tvec_zeros(3)\nv[0] = 1", "type mismatch: int vs trit"),
    ("let v = tvec_zeros(3)\nparallel for i in 0..3 { v[i] = '+' }", "tvec element assignment is not supported"),
    ("let v = tvec_zeros(3)\nparallel for i in 0..3 { let k = len(v[0..i]) }", "cannot slice in the body"),
    ("print(len(5[0..1]))", "cannot slice int"),
])
def test_compiler_rejects(src, msg, tmp_path):
    with pytest.raises(TernError, match=msg):
        build(src, tmp_path / "prog")


# ---------------------------------------------------------------- compiled vs interpreted


@needs_arm64
@pytest.mark.parametrize("n", SIZES)
def test_slices_differential(n, tmp_path):
    """Every start alignment (0..129 covers every bit offset in a word and in a 128-trit chunk)
    with lengths around word / chunk boundaries; each slice is checked against the list slice
    (equality masks padding, the counts would see garbage there)."""
    src = PRELUDE + f"""
    let a = rand_tvec({n})
    let xs = tvec_list(a)
    let lens = [0, 1, 2, 63, 64, 65, 127, 128, 129, 300]
    let lo = 0
    let bad = 0
    let total = 0
    while lo <= {n} {{
        let k = 0
        while k <= len(lens) {{
            let hi = {n}
            if k < len(lens) {{ hi = lo + lens[k] }}
            if hi <= {n} {{
                let s = a[lo..hi]
                let r = tvec(xs[lo..hi])
                if s != r {{ bad = bad + 1 }}
                if len(s) != hi - lo {{ bad = bad + 1 }}
                if tvec_count(s, '+') != tvec_count(r, '+') {{ bad = bad + 1 }}
                if tvec_count(s, '-') != tvec_count(r, '-') {{ bad = bad + 1 }}
                if rot rot rot s != s {{ bad = bad + 1 }}
                total = total + tvec_int(s) % 1000 + tvec_count(rot s, '+')
            }}
            k = k + 1
        }}
        if lo < 130 {{ lo = lo + 1 }} else {{ lo = lo + 97 }}
    }}
    print(bad, total)
    if {n} > 2 {{ print(a[1..{n} - 1], a[{n} / 2..{n}], -a[0..{n} / 3], a[0..1] == a[1..2]) }}
    """
    out = native(src, tmp_path)
    assert out == interpret(src)
    assert out[1] == 0 and out[0].startswith("0 ")


@needs_arm64
@pytest.mark.parametrize("n", [1, 63, 64, 65, 129, 1000])
def test_assignment_differential(n, tmp_path):
    """Writes at every word / chunk boundary, a full rewrite loop (copy once, then in place),
    and aliases taken before, during and after."""
    src = PRELUDE + f"""
    let a = rand_tvec({n})
    let orig = a
    let neg = -a
    let i = 0
    let mid = a
    while i < {n} {{
        a[i] = match i % 3 {{ 0 => '0', 1 => '+', _ => '-' }}
        if i == {n} / 2 {{ mid = a }}
        i = i + 1
    }}
    print(a, tvec_count(a, '+'), tvec_count(a, '-'))
    print(orig == orig, tvec_count(orig, '+'), tvec_count(neg, '-') == tvec_count(orig, '+'), neg == -orig)
    print(tvec_count(mid, '0'), mid == a)
    let ks = [0, 1, 62, 63, 64, 65, 126, 127, 128, 129, {n} - 1]
    let k = 0
    while k < len(ks) {{
        if ks[k] < {n} {{
            let before = a
            a[ks[k]] = '+'
            print(ks[k], a[ks[k]], before[ks[k]], tvec_count(a, '+') - tvec_count(before, '+'))
            a[ks[k]] = '-'
        }}
        k = k + 1
    }}
    print(tvec_count(a, '-'), tvec_count(rot a, '+'), tvec_int(a))
    """
    out = native(src, tmp_path)
    assert out == interpret(src)
    assert out[1] == 0


ALIASING = """
let v = tvec(['+', '0', '-', '+'])
let w = -v
v[0] = '-'
print(v, w)
let u = v
v[1] = '+'
print(v, u)
let xs = [v]
v[2] = '+'
print(v, xs[0])
push(xs, v)
v[3] = '0'
print(v, xs[1], xs[0])
let n = -v
v[0] = '+'
print(v, n)
fn mutate(x) {
    x[0] = '0'
    return x
}
let r = mutate(v)
print(r, v)
r[1] = '-'
print(r, v)
fn id(x) { return x }
let g = id(v)
v[0] = '-'
print(g, v)
let sl = v[0..2]
v[1] = '0'
print(sl, v)
let m = match v[0] { '-' => v, _ => w }
v[0] = '0'
print(m, v)
fn make() {
    let c = tvec_zeros(3)
    fn bump(i) {
        c[i] = '+'
        return c
    }
    return bump
}
let b = make()
let s1 = b(0)
let s2 = b(1)
let s3 = b(2)
print(s1, s2, s3)
let gv = tvec_zeros(4)
fn setg(i) { gv[i] = '+' }
let before = gv
setg(1)
let middle = gv
setg(2)
print(before, middle, gv)
let big = tvec_zeros(300)
let snap = big
let i = 0
let half = big
while i < 300 {
    big[i] = '-'
    if i == 150 { half = big }
    i = i + 1
}
print(tvec_count(big, '-'), tvec_count(snap, '-'), tvec_count(half, '-'))
let fv = tvec(['+', '-', '0'])
let seen = 0
for t in fv {
    fv[0] = '0'
    if t == '+' { seen = seen + 1 }
}
for k in 0..3 { fv[k] = '-' }
print(seen, fv)
let p = big
big[0] = '+'
print(tvec_count(p, '-'), tvec_count(big, '-'), p[0], big[0])
"""


@needs_arm64
def test_aliasing_differential(tmp_path):
    out = native(ALIASING, tmp_path)
    assert out == interpret(ALIASING)
    assert out[1] == 0
    lines = out[0].splitlines()
    assert lines[0] == "<tvec 4:-0-+> <tvec 4:-0+->"
    assert lines[-3] == "300 0 151"
    assert lines[-2] == "1 <tvec 3:--->"  # the loop iterates the tvec as it was at loop start
    assert lines[-1] == "300 299 '-' '+'"


@needs_arm64
def test_other_slices_differential(tmp_path):
    src = """
    let l = [1, 2, 3, 4, 5]
    let s = l[1..4]
    s[0] = 20
    push(s, 6)
    print(l[1], s[0], len(s), len(l), len(l[5..5]), len(l[0..0]))
    let nested = [[1], [2, 3]]
    let t = nested[0..2]
    t[1][0] = 9
    print(nested[1][0], len(t))
    let x = ints_zeros(6)
    x[3] = 7
    let y = x[2..5]
    y[0] = 5
    print(len(y), y[0], y[1], x[2], len(x[6..6]))
    let f = floats_zeros(4)
    f[2] = 2.5
    let g = f[1..4]
    g[0] = 1.25
    print(len(g), g[0], g[1], f[1])
    let str = "héllo wörld"
    print(str[0..3], str[3..6], len(str[7..13]), str[7..13], len(str[4..4]))
    """
    out = native(src, tmp_path)
    assert out == interpret(src)
    assert out[1] == 0


@needs_arm64
@pytest.mark.parametrize("src", [
    "print(1)\nprint(tvec_zeros(5)[3..6])",
    "print(tvec_zeros(5)[3..2])",
    "print(tvec_zeros(0)[0..1])",
    "print(len(tvec_zeros(1000)[0 - 1..10]))",
    "print(len([1, 2][1..3]))",
    "print(len(ints_zeros(2)[0..3]))",
    "print(len(floats_zeros(2)[2..3]))",
    'print("héllo"[1..2])',
    'print("héllo"[0..7])',
    "let v = tvec_zeros(5)\nv[5] = '+'",
    "let v = tvec_zeros(0)\nv[0] = '+'",
    "let v = tvec_zeros(129)\nv[0 - 1] = '-'",
])
def test_errors_differential(src, tmp_path):
    out = native(src, tmp_path)
    assert out == interpret(src)
    assert out[1] == 1
