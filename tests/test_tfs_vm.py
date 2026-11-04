"""The interpreter inside the weights (docs/tfs_vm.md): the net examples/wire/vm_net.tern against its spec tfs/vm.py.
At every position the net forces exactly the spec's token or is silent (code and fire exactly 0), and every attention
read is exact; the spec (the machine read from the tape) agrees with the reference interpreter (`execute`, the
instruction set run directly) on every followed run; programs (sum, factorial, fibonacci, gcd), errors, negative
values, a long run; the incremental decoder; the interpreter merged beside the filesystem and the calculator."""

import numpy as np
import pytest

from tfs import calc as C
from tfs import circuit as CI
from tfs import ref
from tfs import tools as TL
from tfs import vm as M

V0 = 70


@pytest.fixture(scope="module")
def vm(tmp_path_factory):
    d = tmp_path_factory.mktemp("vm_net")
    lay = M.Layout(V0)
    out = M.export(d, lay, V0 + M.S)
    assert "17 attention heads" in out
    return CI.Circuit(d, M.features(lay), V0 + M.S), lay


def check(net, lay, toks):
    want = M.forced(lay, toks)
    f = net.forward(toks)
    fired = 0
    for p, w in enumerate(want):
        code, fire = f["code"][p], int(f["fire"][p])
        if w is None:
            assert fire == 0 and not code.any(), f"position {p}: the net is not silent"
            assert f["notfire"][p] == net.nb
        else:
            assert fire == 1 and np.all(np.abs(code) == 1), f"position {p}: no forced token"
            assert net.decode_code(code) == w, f"position {p}: {net.decode_code(code)} != {w}"
            fired += 1
    for h in net.heads:
        assert f["exact"][h.name].all(), f"head {h.name}: an inexact read"
    return fired, len(toks) - fired


def result(lay, toks):
    """The value between the last halt and done of a transcript (None: an error, or no result)."""
    if lay.DONE not in toks:
        return None
    e = len(toks) - 1 - toks[::-1].index(lay.DONE)
    h = len(toks) - 1 - toks[::-1].index(lay.HALT)
    ds = toks[h + 1:e]
    v = int("".join(str(lay.dval[t]) for t in ds if t != lay.MINUS))
    return -v if ds[0] == lay.MINUS else v


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def test_programs(vm):
    """The library programs give Python's answers, through the spec and through the net."""
    import math
    net, lay = vm
    cases = [("sum", (n,), n * (n + 1) // 2) for n in (1, 4, 9)] + [("fact", (n,), math.factorial(n)) for n in (1, 5, 9)]
    cases += [("fib", (n,), fib(n)) for n in (0, 1, 7)] + [("gcd", (x, y), math.gcd(x, y)) for x, y in ((48, 18),
                                                                                                    (17, 5), (0, 9))]
    toks = [0]
    for k, args, want in cases:
        r, tr = M.run(lay, M.PROGRAMS[k](*args))
        assert r == want, (k, args, r)
        t = M.follow(lay, toks + [3] + lay.program(M.PROGRAMS[k](*args)))
        assert t[len(toks) + 1 + len(lay.program(M.PROGRAMS[k](*args))):] == tr
        assert result(lay, t) == want
        toks = t
    fired, _ = check(net, lay, toks)
    assert fired > 400


def test_long_run(vm):
    """Steps are bounded only by the context: sum 1..60 is 182 steps, 650 forced tokens."""
    net, lay = vm
    toks = M.follow(lay, [0, *lay.program(M.PROGRAMS["sum"](60))])
    assert result(lay, toks) == 1830
    assert sum(t in lay.at for t in toks) == 182          # 2 + 3 x 60 steps
    fired, _ = check(net, lay, toks)
    assert fired > 600


def test_errors_and_negatives(vm):
    net, lay = vm
    A = M.assemble
    progs = {
        "overflow": (A("set a 1; set b 9; mul a b; dig a 9; sub b 1; jnz b 2"), None),     # 10^6 - 1 then x 10
        "div0": (A("set a 5; div a b"), None),
        "mod_neg": (A("sub a 4; mod a 3"), None),
        "far_jump": (A("set a 1; jnz a 5"), None),               # target past n = 2
        "neg": (A("set a 3; sub a 9"), -6),
        "neg_dig": (A("sub a 4; dig a 2"), -38),                 # 10 (-4) + 2
        "jlt": (A("sub b 2; jlt b 3; set a 7; set a b"), -2),
        "jgt": (A("set b 4; add a b; sub b 1; jgt b 1"), 10),
        "regs": (A("set c 6; set d c; mul d d; div d 4; set a d; mod a 5"), 4),  # 36 / 4 = 9, mod 5
        "max": (A("set a 9; dig a 9; dig a 9; dig a 9; dig a 9; dig a 9"), 999999),
        "min": (A("set b 9; dig b 9; dig b 9; dig b 9; dig b 9; dig b 9; sub a b"), -999999),
        "empty": ([], 0),
    }
    toks = [0]
    for k, (p, want) in progs.items():
        r, tr = M.run(lay, p)
        assert r == want and (want is not None or tr[-1] == lay.ERR), (k, r, lay.show(tr))
        toks = M.follow(lay, toks + [4] + lay.program(p))
    body = lay.encode(A("set a 1"))
    bad = [body[:-1], body + [lay.op["add"]], lay.encode([("set", "a", 1)] * 17), lay.encode([("set", 3, "a")]),
           lay.encode([("add", "a", "a"), ("jz", "a", 0)])[:3] + [lay.op["jz"], lay.op["add"], 0 + lay.digits[0]]]
    for b in bad:                                                 # 3n + 2 tokens, 3n + 1, 17 instructions, ill-typed
        assert M.execute(lay, b)[-1] == lay.ERR
        toks = M.follow(lay, toks + [4, lay.RUN, *b, lay.GO])
        assert toks[-1] == lay.ERR
    toks = M.follow(lay, toks + [4, lay.GO])                      # no <|run|>
    assert toks[-1] == lay.ERR
    check(net, lay, toks)


def test_reference(vm):
    """The spec reads the machine from the tape; execute runs the instruction set. On followed runs they agree."""
    _, lay = vm
    rng = np.random.default_rng(7)
    halted = 0
    for _ in range(300):
        body = lay.encode(M.random_program(rng))
        got = M.follow(lay, [0, lay.RUN, *body, lay.GO], 300)[len(body) + 3:]
        want = M.execute(lay, body, 300)
        assert got == want[:len(got)] and (len(got) == len(want) or len(got) == 300)
        halted += want[-1] == lay.DONE
    assert halted > 20


def test_sessions(vm):
    net, lay = vm
    rng = np.random.default_rng(0)
    fired = silent = 0
    for _ in range(6):
        a, b = check(net, lay, M.session(lay, rng, n_runs=int(rng.integers(2, 5))))
        fired, silent = fired + a, silent + b
    assert fired > 500 and silent > 300


def test_soup(vm):
    """Streams that leave the trace (a VM token or a base token instead of the forced one, a stray <|go|> or <|run|>):
    the spec is a function of the stream, and the net matches it everywhere."""
    net, lay = vm
    rng = np.random.default_rng(11)
    pool = list(range(V0, V0 + M.S)) + list(range(1, 8))
    for _ in range(5):
        sp = M.Spec(lay)
        toks = [0]
        nxt = sp.feed(0)
        for _ in range(250):
            r = rng.random()
            x = nxt if nxt is not None and r < 0.9 else lay.RUN if r < 0.93 else lay.GO if r < 0.96 \
                else int(rng.choice(pool))
            toks.append(x)
            nxt = sp.feed(x)
        check(net, lay, toks)


def test_decoder(vm):
    net, lay = vm
    toks = M.session(lay, np.random.default_rng(1), n_runs=3)
    f = net.forward(toks)
    d = net.decoder()
    for p, t in enumerate(toks):
        code, fire, notfire = d.step(t)
        assert np.array_equal(code, f["code"][p]) and fire == f["fire"][p] and notfire == f["notfire"][p]


# ------------------------------------------------------------------ merged beside the filesystem and the calculator

SMALL = [V0, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    """One merge with the three tools (blocks: vm, calc, fs: the filesystem's code width is its layout's, so its
    block is last; the toy run adds the interpreter to a filesystem step instead, both 9 bits)."""
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as MG
    d = tmp_path_factory.mktemp("vm_merge")
    rng = np.random.default_rng(0)
    c = IH.Cfg(*SMALL)
    V, D, NL, H, F = SMALL[:5]
    parts = [rng.normal(0, 0.05, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D),
                  rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    tr = IH.Trainer(c, IH.from_float(c, np.concatenate(parts).astype(np.float32)), seed=0, steps=20, warmup=2)
    for _ in range(2):
        w = rng.integers(0, V, (c.N + 1,))
        tr.step(w[:-1], w[1:])
    src = d / "run" / "step_00002"
    G.save_trainer(tr, src)
    out = d / "tools" / "step_00002"
    MG.merge(src, out, log=lambda s: None, tools=["vm", "calc", "fs"])
    return src, out


def mixed(ts, rng, n=8):
    """Runs, calculator calls, file writes (some holding a program: quoted when read back), reads; forced followed."""
    fs, ca, v = ts.get("fs").lay, ts.get("calc").lay, ts.get("vm").lay
    specs = [t.spec() for t in ts.tools]
    toks, nxt = [], None

    def emit(x):
        nonlocal nxt
        toks.append(x)
        got = [s.feed(x) for s in specs]
        nxt = next((g for g in got if g is not None), None)

    def put(xs):
        for x in xs:
            while nxt is not None:
                emit(nxt)
            emit(x)

    def prog():
        k = list(M.PROGRAMS)[int(rng.integers(4))]
        return v.program(M.PROGRAMS[k](*([int(rng.integers(1, 6))] if k != "gcd" else [12, 8])))

    put([0])
    for i in range(n):
        put([int(x) for x in rng.choice(range(1, 12), int(rng.integers(0, 3)))])
        k = i % 4
        if k == 0:
            put(prog())
        elif k == 1:
            put(ca.call(int(rng.integers(100)), "add", int(rng.integers(100))))
        elif k == 2:
            put([fs.WRITE, 5, fs.TEXT, 3, *prog(), fs.END])
        else:
            put([fs.READ, 5, fs.END])
        while nxt is not None:
            emit(nxt)
    return toks


def test_merge_exact(merged):
    from tfs import merge as MG
    src, out = merged
    assert MG.check(src, out, k=4) > 0
    ts = TL.Toolset.load(out)
    assert [(t.kind, t.lo) for t in ts.blocks()] == [("vm", V0), ("calc", V0 + M.S), ("fs", V0 + M.S + C.S)]
    assert [t.kind for t in ts.tools] == ["fs", "calc", "vm"]                 # priority
    assert np.load(out / "E.npy").shape[0] == V0 + M.S + C.S + ref.S


def test_merged_silent_and_forced(merged):
    """Where every tool is silent the logits are the base's (reserved tokens B nb lower); elsewhere the composite
    spec's token is the argmax by more than B. A program written into a file and read back is quoted: the
    filesystem's copy wins over the interpreter, which fires at the copied <|go|>, and then stays silent."""
    from tern import intref as R
    from tfs import model as FM
    _, out = merged
    m = FM.ToolModel(out)
    ts = m.tools
    toks = mixed(ts, np.random.default_rng(3))
    want = ts.forced(toks)
    d = m.decoder(tmax=len(toks))
    res = ts.M == -1
    n_forced = {"fs": 0, "calc": 0, "vm": 0}
    both = 0
    for p, t in enumerate(toks):
        lg = d.step(t)
        base = d.last[0]
        if want[p] is None:
            assert all(f == 0 for _, f in d.outs.values()), p
            assert np.array_equal(lg[~res], base[~res])
            assert np.array_equal(lg[res], R.sat(base[res] - TL.B * ts.nb, 32))
        else:
            assert int(np.argmax(lg)) == want[p]
            assert np.sort(lg)[-1] - np.sort(lg)[-2] > TL.B
            n_forced[next(k for k, (_, f) in d.outs.items() if f)] += 1
            both += d.outs["fs"][1] and d.outs["vm"][1]
    assert min(n_forced.values()) > 5 and both > 0


def test_judge():
    """vm_sft's semantic program score: a program is judged by running it (execute) on the input and on others."""
    from tfs import vm_sft as S
    lay = M.Layout(V0)
    rng = np.random.default_rng(0)
    ref = lay.program(M.PROGRAMS["sum"](7))
    assert S.judge(lay, "sum", (7,), ref + [1], rng) == "template"
    other = M.two("b", 7) + [("add", "a", "b"), ("sub", "b", 1), ("jgt", "b", 2)]      # jgt for jnz: the same sums
    assert S.judge(lay, "sum", (7,), lay.program(other), rng) == "same function"
    assert S.judge(lay, "sum", (7,), lay.program(M.two("a", 28)), rng) == "this input only"   # the answer, set
    assert S.judge(lay, "sum", (7,), lay.program(M.two("a", 27)), rng) == "wrong"
    assert S.judge(lay, "sum", (7,), [1, 2, 3], rng) == "wrong"
    loop = M.two("b", 7) + [("jz", 0, 2)]
    assert S.judge(lay, "sum", (7,), lay.program(loop), rng) == "wrong"
