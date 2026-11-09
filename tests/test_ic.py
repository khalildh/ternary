"""The Interaction Calculus (docs/ic.md): the reference reducer tern/ic_ref.py on known results and on random
superposed programs against a direct evaluator, and the tern reducer tern/std/ic.tern against the reference (normal
forms, collapse, every interaction count), interpreted and compiled."""

import itertools
import random
import subprocess
import sys

import pytest

from tern import ic_ref, target
from tern.compiler import build
from tern.interp import Interpreter
from ternary.paths import ROOT

native = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)

EXAMPLES = sorted((ROOT / "examples" / "ic").glob("*.ic"))


def church(n: int) -> str:
    """Church numeral n with unlabeled chained dups (n copies of f)."""
    if n == 0:
        return "λf λx x"
    s, cur, names = "λf ", "f", []
    for i in range(n - 1):
        s += f"!{{f{i} r{i}}} = {cur}; "
        names.append(f"f{i}")
        cur = f"r{i}"
    names.append(cur)
    body = "x"
    for nm in reversed(names):
        body = f"({nm} {body})"
    return s + "λx " + body


def value(src: str) -> str:
    return ic_ref.run(src)[0]


# ---------------------------------------------------------------- the reference


def test_basics():
    assert value("(λx x 5)") == "5"
    assert value("(&0{λx (+ x 1) λx (* x 10)} 7)") == "&0{8 70}"
    assert value("!&0{a b} = &0{1 2}; (+ a b)") == "3"  # same label: the branches pair up
    assert value("!&1{a b} = &0{1 2}; (+ a b)") == "&0{2 4}"  # different labels: copies, correlated by label 0
    assert value("(+ &0{1 2 3} 10)") == "&0{11 12 13}"
    assert value("λx λy x") == "λx0 λx1 x0"
    assert value("!&0{a b} = λx x; (a b)") == "λx0 x0"
    assert value("(λx * 3)") == "*"
    assert value("(- 3 10)") == "-7" and value("(== 2 2)") == "1" and value("(< 2 1)") == "0"
    assert value("@id = λx x\n@main = (@id (@id 4))") == "4"


def test_errors():
    for src, msg in [
        ("λx (x x)", "used twice"),
        ("y", "unbound variable y"),
        ("@a = @a\n@main = @a", "refers to itself"),
        ("&0{1}", "2 or 3 branches"),
        ("!&0{a b} = &0{1 2 3}; a", "label 0 is used with"),
        ("(f", "unclosed"),
        ("@x = 1", "no main term"),
    ]:
        with pytest.raises(ic_ref.ICError, match=msg):
            ic_ref.run(src)


def test_church_arithmetic():
    succ = "λn (+ n 1)"
    for a, b in itertools.product(range(0, 5), range(1, 4)):
        add = f"(λm λn λf !{{f1 f2}} = f; λx (m f1 (n f2 x)) {church(a)} {church(b)} {succ} 0)"
        mul = f"(λm λn λf (m (n f)) {church(a)} {church(b)} {succ} 0)"
        pw = f"({church(b)} {church(a)} {succ} 0)"
        assert value(add) == str(a + b)
        assert value(mul) == str(a * b)
        assert value(pw) == str(a**b)


def test_not_tower_is_linear():
    """(2^N not true): optimal sharing composes the nots, the interactions grow linearly in N."""
    counts = []
    for n in [8, 16, 32, 64]:
        src = f"@c2 = {church(2)}\n@not = λb λt λf (b f t)\n@main = ({church(n)} @c2 @not λt λf t)"
        out, st = ic_ref.run(src)
        assert out == "λx0 λx1 x0"
        counts.append(st["interactions"])
    d = [b - a for a, b in zip(counts, counts[1:])]
    assert d[1] == 2 * d[0] and d[2] == 2 * d[1]  # +c per unit of N
    assert counts[-1] < 2000


def test_interactions_do_not_depend_on_the_round_order():
    """Strong confluence: reducing a round's pairs in another order gives the same counts and normal form."""
    src = f"@c2 = {church(2)}\n@main = (@c2 @c2 @c2 λn (+ n 1) &5{{0 100}})"
    net = ic_ref.compile_term(*ic_ref.parse(src))
    rng = random.Random(1)
    st = ic_ref.reduce(net)
    a = (ic_ref.show(ic_ref.readback(net)), st)
    net2 = ic_ref.compile_term(*ic_ref.parse(src))
    while net2.next:  # the same rounds, each shuffled
        pairs = net2.next
        net2.next = []
        rng.shuffle(pairs)
        net2.stats["rounds"] += 1
        start, net2.made = net2.live, 0
        for x, y in pairs:
            if net2.K[x] > ic_ref.ROOT and net2.K[y] > ic_ref.ROOT and net2.P[4 * x] == 4 * y:
                ic_ref._interact(net2, x, y)
        net2.peak = max(net2.peak, start + net2.made)
        net2.free.extend(net2.dead)
        net2.dead = []
    b = (ic_ref.show(ic_ref.readback(net2)), dict(net2.stats, peak=net2.peak))
    assert a == b


# Random superposed arithmetic: the normal form under every choice of the labels equals the source term evaluated
# directly under the same choice.


def _gen(rng, depth, free):
    """A term over the variables in `free` (each to be used at most once): returns (term text, used vars)."""
    r = rng.random()
    if depth == 0 or r < 0.2:
        if free and rng.random() < 0.6:
            v = free.pop(rng.randrange(len(free)))
            return v, [v]
        return str(rng.randint(-3, 6)), []
    if r < 0.45:
        lab = rng.randint(0, 2)
        k = 2 if lab < 2 else 3
        parts, used = [], []
        for _ in range(k):
            t, u = _gen(rng, depth - 1, free)
            parts.append(t)
            used += u
        return f"&{lab}{{{' '.join(parts)}}}", used
    if r < 0.75:
        op = rng.choice(["+", "-", "*", "+", "-", "*", "==", "!=", "<", "<=", ">", ">=", "/", "%", "?"])
        a, ua = _gen(rng, depth - 1, free)
        if op in ("/", "%"):  # a nonzero divisor: the branch a switch erases may already be computed
            return f"({op} {a} {rng.choice([-3, -2, 2, 3, 5])})", ua
        b, ub = _gen(rng, depth - 1, free)
        if op == "?":
            c, uc = _gen(rng, depth - 1, free)
            return f"(? {c} {a} {b})", uc + ua + ub
        return f"({op} {a} {b})", ua + ub
    if r < 0.9:
        # a let through a lambda: (λx body arg)
        x = f"v{rng.randrange(10**6)}"
        arg, ua = _gen(rng, depth - 1, free)
        free.append(x)
        body, ub = _gen(rng, depth - 1, free)
        if x in free:
            free.remove(x)
        return f"(λ{x} {body} {arg})", ua + [u for u in ub if u != x]
    # a duplication with a label of its own (5, 6: two / three names)
    lab = rng.choice([5, 6])
    names = [f"w{rng.randrange(10**6)}" for _ in range(2 if lab == 5 else 3)]
    val, uv = _gen(rng, depth - 1, free)
    free.extend(names)
    body, ub = _gen(rng, depth - 1, free)
    for n in names:
        if n in free:
            free.remove(n)
    return f"!&{lab}{{{' '.join(names)}}} = {val}; {body}", uv + [u for u in ub if u not in names]


def _direct(t, env, venv):
    """Evaluate a parsed term with the superpositions resolved by env (label -> branch); dups copy."""
    tag = t[0]
    if tag == "num":
        return ic_ref.wrap(t[1])
    if tag == "var":
        return venv[t[1]]
    if tag == "sup":
        return _direct(t[2][env[t[1]]], env, venv)
    if tag == "op":
        return ic_ref.apply_op(t[1], _direct(t[2], env, venv), _direct(t[3], env, venv))
    if tag == "swi":
        return _direct(t[2] if _direct(t[1], env, venv) != 0 else t[3], env, venv)
    if tag == "app":
        lam = t[1]
        assert lam[0] == "lam"
        return _direct(lam[2], env, {**venv, lam[1]: _direct(t[2], env, venv)})
    if tag == "dup":
        v = _direct(t[3], env, venv)
        return _direct(t[4], env, {**venv, **{n: v for n in t[2]}})
    raise AssertionError(t)


def _resolve_nf(t, env):
    if t[0] == "sup":
        return _resolve_nf(t[2][env[t[1]]], env)
    assert t[0] == "num", t
    return t[1]


def test_random_superpositions_match_direct_evaluation():
    rng = random.Random(7)
    checked = 0
    for _ in range(300):
        src, _ = _gen(rng, 4, [])
        _, main = ic_ref.parse(src)
        net = ic_ref.compile_term({}, main)
        ic_ref.reduce(net)
        nf = ic_ref.readback(net)
        # every choice of the labels 0, 1 (2 branches) and 2 (3 branches)
        for c0, c1, c2 in itertools.product(range(2), range(2), range(3)):
            env = {0: c0, 1: c1, 2: c2}
            assert _resolve_nf(nf, env) == _direct(main, env, {}), src
            checked += 1
    assert checked == 300 * 12


def test_collapse():
    t = ic_ref.readback(_reduced("&9{(+ &1{10 20 30} 0) (* !&0{a b} = &1{1 2 3}; a 1)}"))
    assert [ic_ref.show(b) for b in ic_ref.collapse(t)] == ["10", "20", "30", "1", "2", "3"]
    t = ic_ref.readback(_reduced("&0{1 &1{2 3}}"))
    assert [ic_ref.show(b) for b in ic_ref.collapse(t)] == ["1", "2", "3"]  # only reached labels branch
    t = ic_ref.readback(_reduced("&0{&0{1 2} &0{3 4}}"))
    assert [ic_ref.show(b) for b in ic_ref.collapse(t)] == ["1", "4"]  # one choice per label


def _reduced(src):
    net = ic_ref.compile_term(*ic_ref.parse(src))
    ic_ref.reduce(net)
    return net


# ---------------------------------------------------------------- the tern reducer against the reference

DRIVER = """
import ic
let progs = [{progs}]
for src in progs {{
    match ic.run(src, 1000000) {{
        Ok(d) => {{
            let bs: list[str] = []
            for b in ic.collapse(d.term) {{ push(bs, ic.show(b)) }}
            print(d.text + " ; " + d.stats + " ; " + join(bs, " | "))
        }}
        Err(e) => print("error: " + e)
    }}
}}
"""


def _tern_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t") + '"'


def _expected(src: str) -> str:
    try:
        defs, main = ic_ref.parse(src)
        net = ic_ref.compile_term(defs, main)
        st = ic_ref.reduce(net, 1000000)
        t = ic_ref.readback(net)
    except ic_ref.ICError as e:
        return f"error: {e}"
    return f"{ic_ref.show(t)} ; {ic_ref.show_stats(st)} ; " + " | ".join(ic_ref.show(b) for b in ic_ref.collapse(t))


def _corpus():
    rng = random.Random(3)
    progs = [p.read_text(encoding="utf-8") for p in EXAMPLES if p.name != "not_tower.ic"]
    progs += [
        f"@c2 = {church(2)}\n@not = λb λt λf (b f t)\n@main = ({church(12)} @c2 @not λt λf t)",
        f"({church(3)} {church(2)} λn (+ n 1) 0)",
        "λx λy (x &3{y 1 2})",
        "!&0{a b} = λx x; (a b)",
        "\\x (x \\y y)",
        "(/ 1 0)",
        "(+ (/ -7 2) (? &0{0 5} (% 8 3) (/ 9 2)))",
        "# comment\n(λx * 3)",
        # errors
        "λx (x x)",
        "y",
        "&0{1}",
        "(f",
        "@x = 1",
        "!&0{a b} = &0{1 2 3}; a",
    ]
    for _ in range(40):
        progs.append(_gen(rng, 4, [])[0])
    return progs


def _driver_src(progs):
    return DRIVER.replace("{{", "{").replace("}}", "}").replace("{progs}", ", ".join(_tern_str(p) for p in progs))


def test_tern_interpreted_matches_reference():
    progs = _corpus()
    out = []
    Interpreter(out=out.append).run(_driver_src(progs))
    assert out == [_expected(p) for p in progs]


@native
def test_tern_compiled_matches_reference(tmp_path):
    progs = _corpus()
    exe = str(tmp_path / "ic_driver")
    build(_driver_src(progs), exe)
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [_expected(p) for p in progs]


def test_cli_matches_reference():
    """examples/ic_run.tern prints what python -m tern.ic_ref prints, on the example programs."""
    for p in EXAMPLES:
        for flags in (["--stats"], ["--collapse"]):
            ref = subprocess.run(
                [sys.executable, "-m", "tern.ic_ref", str(p), *flags], capture_output=True, text=True, cwd=ROOT
            )
            tern = subprocess.run(
                [sys.executable, "-m", "tern", str(ROOT / "examples" / "ic_run.tern"), str(p), *flags],
                capture_output=True,
                text=True,
                cwd=ROOT,
            )
            assert ref.returncode == 0 and tern.returncode == 0, (ref.stderr, tern.stderr)
            assert tern.stdout == ref.stdout, p.name


# ---------------------------------------------------------------- the fast reducers: same normal form and counts

FAST_DRIVER = """
import ic
fn counts(net: ic.Net) -> str {
    let s = net.st
    return format("interactions={} anni={} comm={} eras={} oper={} refs={}", s[0], s[1], s[2], s[3], s[4], s[9])
}
fn one(src: str, how: int) -> str {
    match ic.parse(src) {
        Err(e) => { return "error: " + e }
        Ok(p) => {
            match ic.compile(p) {
                Err(e) => { return "error: " + e }
                Ok(net) => {
                    let r = ic.reduce(net, 1000000)
                    if how == 1 { r = ic.reduce_fast(net, 1000000) }
                    if how == 2 { r = ic.reduce_native(net, 1000000) }
                    match r {
                        Err(e) => { return "error: " + e }
                        Ok(n) => {
                            match ic.readback(net) {
                                Err(e) => { return "error: " + e }
                                Ok(t) => {
                                    let extra = ""
                                    if how == 2 { extra = " ; " + ic.show_stats(net) }
                                    return ic.show(t) + " ; " + counts(net) + extra
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
let progs = [PROGS]
for src in progs { print(one(src, 1)); print(one(src, 2)) }
"""


def _fast_expected(src: str) -> str:
    try:
        defs, main = ic_ref.parse(src)
        net = ic_ref.compile_term(defs, main)
        st = ic_ref.reduce(net, 1000000)
        t = ic_ref.readback(net)
    except ic_ref.ICError as e:
        return f"error: {e}"
    keys = ["interactions", "anni", "comm", "eras", "oper", "refs"]
    return f"{ic_ref.show(t)} ; " + " ".join(f"{k}={st[k]}" for k in keys)


def _fast_driver(progs):
    return FAST_DRIVER.replace("PROGS", ", ".join(_tern_str(p) for p in progs))


def test_fast_and_native_reducers_match_reference():
    """reduce_fast (a stack, tern) and reduce_native (rt_ic.c / ic_native.py): the reference's normal form and every
    order-free count (rounds and peak belong to the schedule)."""
    progs = [p for p in _corpus() if "(/ 1 0)" not in p]
    out = []
    Interpreter(out=out.append).run(_fast_driver(progs))
    fast, native = out[0::2], out[1::2]
    want = [_fast_expected(p) for p in progs]
    assert fast == want
    assert [n if n.startswith("error") else n.rsplit(" ; ", 1)[0] for n in native] == want  # (less its show_stats)


@native
def test_native_reducer_compiled_equals_interpreted(tmp_path):
    """rt_ic.c and its Python twin: the same normal forms and counts, peak included."""
    progs = [p for p in _corpus() if "(/ 1 0)" not in p]
    src = _fast_driver(progs)
    out = []
    Interpreter(out=out.append).run(src)
    exe = str(tmp_path / "ic_fast")
    build(src, exe)
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == out
