"""The lexer and parser written in tern (tern/std/tlex.tern, tern/std/tparse.tern; docs/selfhost.md track 2) against
tern/lexer.py + tern/parser.py: the same AST text as astdump.dump_program, byte for byte, and the same syntax errors.

The interpreter runs the tern parser at a few KB of source per second, so this runs a representative subset; the
whole corpus (every .tern file, LANGUAGE.md, the snippets of tests/*.py) is scripts/tparse_corpus.py.
"""

import re
from pathlib import Path

import pytest

from tern import astdump
from tern import parser as P
from tern.interp import Interpreter
from tern.lexer import tokenize
from tern.runtime import TernError

ROOT = Path(__file__).resolve().parent.parent
DUMPER = (ROOT / "examples" / "tparse_dump.tern").read_text()

# corpus files covering learn / auto lowering, imports, extern, gpu kernels, fused blocks, records and patterns
FILES = ["examples/learn_demo.tern", "tern/std/backend.tern", "tern/std/sexpr.tern", "examples/demo.tern",
         "examples/bench_fused_multi.tern", "tests/gpu_kernels.tern"]

SNIPPETS = [
    # literals, strings, escapes, unicode columns, multi-line strings
    'let x = 0t+-0+\nlet y = 0t-\nlet f = 3.25\nlet g = 0.10000000000000001\nlet t = \'-\'\nprint(x, y, -f, t, unknown)\n',
    'print("héllo", 1, "a\\"b\\\\c\\n\\t\\r", "→", 2)\nlet s = "two\nlines" ; let n = 1\n',
    'let big = 6078832729528464400\nlet z = 0007\nprint(big, z, 1.50, 100.0, 12345678901234567.0)\n',
    # types, records, patterns
    'type P = { x: int, y: list[Option[int]] }\ntype T[a] =\n    | Leaf\n    | Node(T[a], a, T[a])\n'
    'let p = P { x: 1, y: [] }\nlet q = P {\n    x: 2,\n    ..p\n}\nlet P { x, y: _ } = q\n'
    'match t { Node(Leaf, v, r) if v > 0 => v, Node(_, v, _) => -v, Leaf => 0 }\n'
    'match p { P { x: 1, .. } => 1, P { x, y } => x }\n',
    'fn f[a, b](x: a, g: fn(a) -> b, t: (int, str)) -> list[b] { return [g(x)] }\nlet u: () = ()\n'
    'let (a, (b, c)): (int, (str, float)) = (1, ("x", 2.0),)\nprint(t.0, (t.1).0, u)\n',
    'for (k, v) in items { print(k) }\nfor _ in 0..3 { continue }\nfor i in xs { if i == 2 { break } }\n'
    'while true { match x { 1 => break, _ => continue } }\n',
    'from a.b import (\n    c,\n    d as e,\n)\nimport m.n as k\nextern "libm" fn cos(x: float64) -> float64\n'
    'extern framework "Metal" {\n    fn f(p: ptr, n: int32)\n    fn g() -> ptr\n}\n',
    'gpu kernel k(x: buf[int64], n: uint32)\n    group [16, 16] {\n    x[0] = 1\n}\ngpu fn h(a: int64) -> int64 { return a }\n'
    'parallel for i in 0..n { a[i] = i }\ngpu parallel for i in 0..n { a[i] = i }\n'
    'let s = parallel sum i in 0..n { i * i }\nlet m = gpu parallel max i in 0..n { a[i] }\n',
    'let t = spawn f(1, 2)\nlet r = rot -x\nlet v = f(x)?.y[2..3]\nlet w = a @ b << 2 >> 1 % 3\n'
    'let c = a <=> b\nlet l = a < b & c | -d\nlet (q, n) = fused { let u = x * 2; assign(d, u); (u, tsum(u)) }\n',
    'fn g() {\n    return\n}\nfn h() { return () }\nx[1][2] = 3\nprint(match k { \'+\' => 1, \'0\' => 0, \'-\' => -1 })\n',
    # lowered constructs: invariant / decreases / theorem, auto loops and reductions, learn
    'theorem t(n) {\n    requires n >= 0\n    ensures n + 0 == n\n}\nfn s(n) {\n    let acc = 0\n    let i = 0\n'
    '    while i < n {\n        invariant acc == 0 * i\n        decreases n - i\n        i = i + 1\n    }\n    return acc\n}\n',
    'let sq = [1, 2, 3]\nauto parallel for i in 0..3 { sq[i] = i }\nauto gpu parallel for j in 0..len(sq) { sq[j] = 0 }\n'
    'let total = auto gpu parallel sum i in 0..3 { sq[i] }\ntotal = auto gpu parallel max i in 0..3 { sq[i] }\n',
    'let xs = [1, 2, 3]\nlearn fit by gradient {\n    knob a in -9..10 = 0\n    knob w[2]: trit\n    frozen b = 2\n'
    '    must Near(3 * x + 2, 1) on a * x + b forall x in xs\n    must Exact(4) on abs(a) + w[0] * 2 + min(a, b) for x in 0..2\n'
    '    minimize abs(a) + abs(b)\n    rounds 5\n}\nprint(fit.valid, a, w, b)\n',
    # learn: by blocks, knob ... from, forall over tuples, requires, and the twins of the functions claims call
    'fn g(x, k) {\n    let m = x\n    for i in 0..k { print(i) }\n    if x < 0 { return -m }\n    if m > 9 { return 9 }\n'
    '    return m << 1\n}\nfn rec(n) {\n    if n <= 0 { return 0 }\n    return rec(n - 1)\n}\nfn two(x) { return x }\n'
    'fn two(x) { return x }\nfn nest(x) {\n    fn i(y) { return y }\n    return i(x)\n}\nlet ps = [(1, 2), (3, 1)]\n'
    'learn l by blocks {\n    knob w[2]: trit from [1, 0]\n    knob a in 0..3\n'
    '    must Exact(max(u, v)) on g(u, 2) + w[0] * v + a forall (u, v) in ps requires -4 <= u & u <= 4 | v == 0\n'
    '    must Within(min(x, 0), abs(x) + 1) on rec(x) + two(x) + nest(x) + int(sign(x)) + a forall x in [1]\n'
    '    must Sign(x <=> 0) on x + a forall x in 0..3 requires x != 0\n    block 2\n    beam 3\n}\nprint(l.valid, w, a)\n',
]

ERRORS = [
    "fn stop() { break }", "let x = 1 < 2 < 3", 'let s = "a\\q"', "print((1,))", "match x { 1 => 2 }",
    "match t { '+' => 1, '-' => 2 }", "match l { true => 1 }", "match x { 1 => 2, '+' => 3 }",
    "let x = 99999999999999999999", "let x = 0t+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+", "let x = 0t", "let x = (1",
    "x = $", "let t = 'x'", 'let s = "abc', "let s = [1\n", "for i in 0..3 { let y = 1 + match i { _ => break } }",
    "parallel for i in 0..3 { continue }", "let a = [1]\na[0..1] = 2",
    "fn f[]() {}", "fn g() { type C = D }", "spawn 3", "t.0.1", "let p' = 3", "let x = 1 2", "if x { y } else",
    "fn f(x { }", "let = 3", "gpu kernel k(x) group 1 { }", "gpu kernel k(x: int64) { }", "fn f() { gpu fn g() { } }",
    "fn f() { import m }", "from a import", "extern fn f(x) -> int", "for i in xs [1]", "let x = fused { y = 1; 2 }",
    "theorem t(x) {\n    ensures x\n}", "theorem t(x) {\n    requires x > 0\n}", "fn f() {\ntheorem t(x) { ensures x == x }\n}",
    "learn l { }", "learn l { knob a in 0..3 }", "learn l by magic { knob a in 0..3 }",
    "learn l {\n    knob a in 0..3\n    minimize a\n}\na = 2", "learn l {\n    frozen a = 2\n    must Exact(2) on a\n}\npush(a, 1)",
    "learn l {\n    knob a[0] in 0..3\n}", "learn l {\n    knob a in 0..3\n    must Exact(x) on a forall (x) in [1]\n}",
    "learn l {\n    knob a in 0..3\n    must Exact(x) on a forall (x, y) in 0..3\n}",
    "learn l {\n    knob a in 0..3\n    minimize a\n    temperature 3\n}", "let s = auto parallel sum i in 0..3 { i }", "match x { Some(y) z }",
    "print(1 +\n)", "let x = [1, 2", "{", "}", "let x = \"a\\", "x = 1 = 2", "let s = \"é\" $", "a.b = 3",
]


def run_tern_parser(paths, tmp_path, jumps=False):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    argv = ["--out", str(out_dir), "--file"] + (["--jumps"] if jumps else []) + [str(p) for p in paths]
    Interpreter(out=lambda line: None, argv=argv).run(DUMPER)
    return [(out_dir / f"{i + 1}.out").read_text() for i in range(len(paths))]


def python_text(src, file, jumps=False):
    try:
        if jumps:
            P.parse(src, file)
        return astdump.dump_program(src, file)
    except TernError as e:
        return f"error: {e.pos[0]}:{e.pos[1]}: {e.msg}\n"


def test_dumps_identical(tmp_path):
    paths = [ROOT / f for f in FILES]
    for i, src in enumerate(SNIPPETS):
        p = tmp_path / f"snippet{i}.tern"
        p.write_text(src)
        paths.append(p)
    got = run_tern_parser(paths, tmp_path)
    bad = []
    for p, g in zip(paths, got):
        want = python_text(p.read_text(), str(p))
        assert not want.startswith("error"), (p, want)
        if g != want:
            bad.append(f"{p}:\n  tern {g[:300]!r}\n  py   {want[:300]!r}")
    assert not bad, "\n".join(bad)


def test_same_errors(tmp_path):
    paths = []
    for i, src in enumerate(ERRORS):
        p = tmp_path / f"err{i}.tern"
        p.write_text(src)
        paths.append(p)
    got = run_tern_parser(paths, tmp_path, jumps=True)
    bad = []
    for p, src, g in zip(paths, ERRORS, got):
        want = python_text(src, str(p), jumps=True)
        assert want.startswith("error"), (src, want)
        if g != want:
            bad.append(f"{src!r}: tern {g.strip()!r} / py {want.strip()!r}")
    assert not bad, "\n".join(bad)


# equations { ... } (tern/equations.py, lowered by tern/std/tequations.tern): facts, rules, queries, backward
# chaining, gradients through a fixpoint, sparse relations, softmax / pooling / windows / diagonals
EQUATIONS = [
    "equations {\n    Parent(Alice, Bob)\n    Parent(Bob, Chris)\n    Anc(x, y) :- Parent(x, y)\n"
    "    Anc(x, z) :- Anc(x, y), Parent(y, z)\n    Root(x) :- Parent(x, y), not Child(x)\n    Child(y) :- Parent(x, y)\n"
    "    Anc(Alice, x)?\n    Anc(Bob, Chris)?\n    Root(x)?\n}\n",
    "equations backward {\n    objects A, B, C\n    E(A, B)\n    E(B, C)\n    R(x, y) :- E(x, y)\n"
    "    R(x, z) :- R(x, y), E(y, z)\n    R(B, x)?\n}\n",
    "let W = tensor([[0.0, 1.0], [1.0, 0.0]], \"float64\")\nlet I = tensor([1.0, 0.0], \"float64\")\n"
    "let E = tensor([[0, 1]], \"int64\")\nequations {\n    S[i, 0] = I[i]\n    S[i, t + 1] = W[i, j] S[j, t]\n"
    "    L = S[i, t] S[i, t]\n    C[p, p'.] = softmax(W[p, d] W[p', d] / sqrt(2.0))\n    P[x / 2] max= I[x]\n"
    "    D[i, i] = W[i, j]\n    sparse N(2, 2) = E\n    G[n] = N(n, m) I[m]\n    grad L wrt W, I\n    C?\n}\n",
]

EQ_ERRORS = [
    "equations {\n}", "equations {\n    A[i] = B[i]", "equations {\n    A[i, k] = B[i, j]\n}",
    "equations {\n    E(A, B)\n    W(x) :- E(x, y), not W(y)\n}", "equations {\n    B[i, j] = B[i, k] A[k, j]\n}",
    "equations {\n    A[i] = p' B[i]\n}", "equations {\n    A[i] = B[i] ^ 0\n}", "equations {\n    E(x)\n}",
    "equations {\n    A[i] => 2\n}", "equations {\n    grad L wrt A\n}",
]


def test_equations(tmp_path):
    paths = []
    for i, src in enumerate(EQUATIONS + EQ_ERRORS):
        p = tmp_path / f"eq{i}.tern"
        p.write_text(src)
        paths.append(p)
    got = run_tern_parser(paths, tmp_path, jumps=True)
    bad = []
    for i, (p, g) in enumerate(zip(paths, got)):
        want = python_text(p.read_text(), str(p), jumps=True)
        assert want.startswith("error") == (i >= len(EQUATIONS)), (p.read_text(), want)
        if g != want:
            bad.append(f"{p.read_text()!r}:\n  tern {g[:300]!r}\n  py   {want[:300]!r}")
    assert not bad, "\n".join(bad)


def test_tokens_match_python_lexer():
    src = (ROOT / "tern/std/sexpr.tern").read_text() + '\nlet s = "é→\\n" + "x" ; let p\'\' = 0t+- # c\n(1,\n2)\nlet q = a && b || c &\n d | Lt == Gt\n'
    prog = r'''import tlex
let t = unwrap(tlex.lex(args()[0]))
for i in 0..len(t.kind) {
    let v = match t.kind[i] == tlex.K_TRIT { true => str(t.num[i]), _ => t.val[i] }
    print(format("{} {} {}:{}", tlex.KIND_NAMES[t.kind[i]], tlex.py_repr(v), t.line[i], t.col[i]))
}
'''
    out = []
    Interpreter(out=out.append, argv=[src]).run(prog)
    want = [f"{t.kind} {'' if t.value is None else str(t.value)!r} {t.pos[0]}:{t.pos[1]}" for t in tokenize(src)]
    assert out == want


def test_api_in_tern():
    """tparse.parse gives the SX tree sexpr.parse reads from the Python dump; errors are (message, line, col)."""
    prog = r'''import tparse
import sexpr
let src = "fn f(n) {\n    for i in 0..n { print(i) }\n}\nlet r = f(3)\n"
let ast = unwrap(tparse.parse(src, ""))
let xs = sexpr.items(ast)
print(len(xs), sexpr.kind(xs[0]), sexpr.str_of(sexpr.field(xs[0], 0)), sexpr.line(xs[1]), sexpr.col(xs[1]))
let dumped = tparse.dump_program(ast)
print(tparse.dump(unwrap(sexpr.parse(dumped))) == tparse.dump(ast))
print(tparse.parse("let x = (1,)", ""))
print(tparse.parse("fn f() { continue }", ""), tparse.parse_program("fn f() { continue }", "") == Err(("", 0, 0)))
'''
    out = []
    Interpreter(out=out.append).run(prog)
    assert out == ["2 Func f 4 1", "true",
                   'Err(("a tuple needs at least two items: write (a, b), or (a) for grouping", 1, 9))',
                   "Err((\"'continue' outside a loop (it cannot leave the function to reach a loop around the call)\""
                   ", 1, 10)) false"], out


def test_dumper_cli_matches_astdump(tmp_path):
    """examples/tparse_dump.tern prints what `python -m tern.astdump prog.tern` prints."""
    src = "from m import a\nlet x = a(1)\n"
    p = tmp_path / "p.tern"
    p.write_text(src)
    out = []
    Interpreter(out=out.append, argv=["--file", str(p)]).run(DUMPER.replace('write_file("/dev/stdout", text)',
                                                                               "print(text)"))
    assert out[0].rstrip("\n") == astdump.dump_program(src, str(p)).rstrip("\n"), out
    assert re.search(r'\(tuple "a" "a" \(tuple 1 15 ".*p\.tern"\)\)', out[0])
