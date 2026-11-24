"""Compiled tools beside the integer hybrid (docs/tfs_tools.md). The calculator net (examples/wire/calc_net.tern on
toolnet.tern) against its spec (tfs/calc.py) on random sessions and edge cases: at every position it forces exactly the
spec's token or is silent (code and fire exactly 0), every attention read is exact, the incremental decoder is the
teacher-forced forward. Then several tools in one merged model (tfs/tools.py, tfs/merge.py, tfs/model.py): the old
tokens' logits bit for bit, the base's logits wherever every tool is silent, the composite spec's token forced
everywhere else, and the arbiter (a stored text holding a calculator call is quoted by the filesystem, not run)."""

import json

import numpy as np
import pytest

from tfs import calc as C
from tfs import circuit as CI
from tfs import ref
from tfs import tools as TL

V0 = 70


@pytest.fixture(scope="module")
def calc(tmp_path_factory):
    d = tmp_path_factory.mktemp("calc_net")
    lay = C.Layout(V0)
    out = C.export(d, lay, V0 + C.S)
    assert "22 attention heads" in out
    return CI.Circuit(d, C.features(lay), V0 + C.S), lay


@pytest.fixture(scope="module")
def calc_base_digits(tmp_path_factory):
    """Digits and minus mapped to base-vocabulary tokens (a tokenizer's "0".."9" and "-")."""
    d = tmp_path_factory.mktemp("calc_net_b")
    lay = C.Layout(V0, digits=list(range(40, 50)), minus=39)
    C.export(d, lay, V0 + C.S)
    return CI.Circuit(d, C.features(lay), V0 + C.S), lay


def check(net, lay, toks, want=None):
    want = want if want is not None else C.forced(lay, toks)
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
    for h in net.heads:                    # every head's target is at or before the position: every read is exact
        assert f["exact"][h.name].all(), f"head {h.name}: an inexact read"
    return fired, len(toks) - fired


def answer(lay, a, op, b):
    toks = [0, 5, *lay.call(a, op, b)]
    sp = C.Spec(lay)
    nxt = None
    for t in toks:
        nxt = sp.feed(t)
    out = []
    while nxt is not None:
        out.append(nxt)
        toks.append(nxt)
        nxt = sp.feed(nxt)
    return toks, out


def text(lay, out):
    names = {lay.minus: "-", lay.DONE: "$", lay.ERR: "E", **{t: str(v) for v, t in enumerate(lay.digits)}}
    return "".join(names[t] for t in out)


def test_spec_examples(calc):
    net, lay = calc
    cases = [(12, "add", 34, "46$"), (5, "sub", 17, "-12$"), (0, "sub", 0, "0$"), (99999999, "add", 99999999,
             "199999998$"), (12345678, "mul", 87654321, "1082152022374638$"), (99999999, "mul", 99999999,
             "9999999800000001$"), (100, "div", 7, "E"), (100, "div", 0, "E"), (0, "div", 5, "0$"),
             (99999999, "div", 3, "33333333$"), (7, "mul", 0, "0$")]
    toks = [0]
    for a, op, b, want in cases:
        t, out = answer(lay, a, op, b)
        assert text(lay, out) == want, (a, op, b, text(lay, out))
        toks += t[1:]
    fired, _ = check(net, lay, toks)
    assert fired == sum(len(w) for *_, w in cases)


def test_malformed(calc):
    net, lay = calc
    d = lay.own
    bad = [[lay.CALC, lay.EQ], [lay.CALC, d[1], lay.EQ], [lay.CALC, lay.ADD, d[1], lay.EQ], [lay.CALC, d[1], lay.ADD,
           lay.EQ], [lay.EQ], [lay.CALC, *[d[1]] * 9, lay.ADD, d[2], lay.EQ], [lay.CALC, d[1], lay.ADD, *[d[2]] * 9,
           lay.EQ], [lay.CALC, d[1], 7, lay.ADD, d[2], lay.EQ], [lay.CALC, d[1], lay.ADD, lay.SUB, d[2], lay.EQ],
           [lay.CALC, d[1], lay.EQ, lay.ADD, d[2], lay.EQ], [lay.ADD, d[2], lay.EQ], [lay.CALC, d[1], lay.CALC, lay.ADD,
           d[2], lay.EQ], [lay.CALC, d[1], lay.ADD, d[2], lay.DONE, lay.EQ]]
    toks = [0]
    for b in bad:
        toks += [3, *b]
        want = C.forced(lay, toks)
        assert want[-1] == lay.ERR, b
        toks.append(lay.ERR)
    check(net, lay, toks)
    # an answer the transcript does not follow: the rest of it at the same offsets, then silence
    toks2 = [0, *lay.call(12, "mul", 34), 5, 6, 7, 8, 9, 10]
    want = C.forced(lay, toks2)
    assert [w for w in want if w is not None] == [*lay.number(408), lay.DONE]
    check(net, lay, toks2, want)


def test_sessions(calc):
    net, lay = calc
    rng = np.random.default_rng(0)
    fired = silent = 0
    for s in range(16):
        toks = C.session(lay, rng, n_calls=int(rng.integers(4, 12)))
        a, b = check(net, lay, toks)
        fired, silent = fired + a, silent + b
    assert fired > 300 and silent > 1000


def test_fuzz_arithmetic(calc):
    """Many well-formed calls of every operator and operand length against Python's integers."""
    net, lay = calc
    rng = np.random.default_rng(5)
    toks = [0]
    n = 0
    for op in ("add", "sub", "mul", "div"):
        for na in range(1, C.ND + 1):
            for _ in range(3):
                a, b = C.operand(rng, na), C.operand(rng, int(rng.integers(1, C.ND + 1)))
                if op == "div":
                    b = C.operand(rng, int(rng.integers(1, 5))) or 1
                    a = (a // b) * b if rng.random() < 0.8 else a
                t, out = answer(lay, a, op, b)
                r = C.OPS[op](a, b)
                assert text(lay, out) == ("E" if r is None else f"{r}$")
                toks += t[1:]
                n += 1
    check(net, lay, toks)


def test_base_digits(calc_base_digits):
    net, lay = calc_base_digits
    t, out = answer(lay, 5, "sub", 17)
    assert out == [39, 41, 42, lay.DONE]
    rng = np.random.default_rng(3)
    for _ in range(4):
        check(net, lay, C.session(lay, rng, n_calls=8))


def test_decoder(calc):
    net, lay = calc
    toks = C.session(lay, np.random.default_rng(1), n_calls=6)
    f = net.forward(toks)
    d = net.decoder()
    for p, t in enumerate(toks):
        code, fire, notfire = d.step(t)
        assert np.array_equal(code, f["code"][p]) and fire == f["fire"][p] and notfire == f["notfire"][p]


def test_arbiter():
    ts = TL.Toolset.plan(V0, ["calc", "fs"])
    assert [t.kind for t in ts.tools] == ["fs", "calc"] and [t.kind for t in ts.blocks()] == ["calc", "fs"]
    # 360 + 139 fits 9 bits, + 19 does not: the filesystem's code widens with the vocabulary (docs/tfs_tools.md)
    wide = TL.Toolset.plan(360, ["fs", "calc"])
    assert wide.V == 518 and wide.nb == 10 and wide.get("fs").lay.nb == 10
    nb = ts.nb
    a = np.ones(nb, np.int64)
    b = -np.ones(nb, np.int64)
    g = ts.arbitrate([(a, 1), (b, 1)])
    assert np.array_equal(g[0][0], a) and g[0][1] == 1 and not g[1][0].any() and g[1][1] == 0
    g = ts.arbitrate([(0 * a, 0), (b, 1)])
    assert np.array_equal(g[1][0], b) and g[1][1] == 1
    silent = ts.bump([(0 * a, 0), (0 * a, 0)])
    assert np.array_equal(silent, TL.B * nb * ts.M)


# ------------------------------------------------------------------ several tools in one merged model

SMALL = [V0, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


@pytest.fixture(scope="module", params=["fresh", "added"])
def merged(tmp_path_factory, request):
    """fresh: one merge with both tools (blocks: calc, fs); added: the calculator added to a filesystem-merged step
    (blocks: fs, calc; the filesystem's ids unchanged)."""
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("tools_merge")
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
    if request.param == "fresh":
        M.merge(src, out, log=lambda s: None, tools=["calc", "fs"])
        return src, out
    mid = d / "fs" / "step_00002"
    M.merge(src, mid, log=lambda s: None)
    M.merge(mid, out, log=lambda s: None, tools=["calc"])
    return mid, out


def test_merge_exact(merged):
    from tfs import merge as M
    src, out = merged
    assert M.check(src, out, k=4) > 0
    m = json.loads((out / "tools.json").read_text())
    los = [(t["kind"], t["lo"]) for t in m["tools"]]
    assert los in ([("fs", V0 + C.S), ("calc", V0)], [("fs", V0), ("calc", V0 + ref.S)])
    assert np.load(out / "E.npy").shape[0] == V0 + C.S + ref.S


def test_merged_silent_and_forced(merged):
    """Where every tool is silent: every token the model may write has the base logit and every reserved token (of
    either tool) is B nb lower. Where one fires: the composite spec's token is the argmax by more than B."""
    from tern import intref as R
    from tfs import model as FM
    _, out = merged
    m = FM.ToolModel(out)
    ts = m.tools
    toks = TL.mixed_session(ts, np.random.default_rng(3), n_calls=10)[:240]
    want = ts.forced(toks)
    kinds = {t.kind for t in ts.tools}
    assert kinds == {"fs", "calc"}
    d = m.decoder(tmax=len(toks))
    res = ts.M == -1
    n_forced = {"fs": 0, "calc": 0}
    for p, t in enumerate(toks):
        lg = d.step(t)
        base = d.last[0]
        if want[p] is None:
            assert all(f == 0 for _, f in d.outs.values())
            assert np.array_equal(lg[~res], base[~res])
            assert np.array_equal(lg[res], R.sat(base[res] - TL.B * ts.nb, 32))
        else:
            assert int(np.argmax(lg)) == want[p]
            assert np.sort(lg)[-1] - np.sort(lg)[-2] > TL.B
            n_forced[next(k for k, (_, f) in d.outs.items() if f)] += 1
    assert n_forced["fs"] > 5 and n_forced["calc"] > 5


def test_quoted_call(merged, tmp_path):
    """A mounted file whose text holds a calculator call without its answer: reading it, the filesystem copies the
    text and the calculator, which also fires at the copied <|calc_eq|>, is kept out by the arbiter."""
    from tfs import disk
    from tfs import model as FM
    _, out = merged
    m = FM.ToolModel(out)
    fs, ca = m.tools.get("fs").lay, m.tools.get("calc").lay
    body = (ca.CALC, ca.own[1], ca.ADD, ca.own[2], ca.EQ, ca.own[7])
    img = tmp_path / "q.tfs"
    disk.save(img, fs.v0, [((5,), body)])
    d = m.decoder(mount=img)
    lg = d.feed([0, *d.mount.prefix, fs.READ, 5, fs.END])
    got = []
    for _ in range(len(body) + 1):
        t = int(np.argmax(lg))
        got.append(t)
        lg = d.step(t)
        if t == ca.EQ:
            assert d.outs["calc"][1] == 1 and d.outs["fs"][1] == 1       # both fire; the filesystem wins
    assert got == [fs.DATA, *body]
    assert int(np.argmax(lg)) == fs.DONE


def test_legacy_step(merged, tmp_path):
    """A step with only tfs/ (merged before tools.json) is the filesystem alone."""
    import shutil
    _, out = merged
    leg = tmp_path / "step"
    shutil.copytree(out / "tfs", leg / "tfs")
    ts = TL.Toolset.load(leg)
    assert [t.kind for t in ts.tools] == ["fs"] and ts.V == ts.tools[0].lo + ref.S
