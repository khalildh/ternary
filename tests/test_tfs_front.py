"""The front net (tfs/front.py, examples/wire/front_net.tern, docs/tools_front.md): the compiled net against its spec
at every position of random multi-tool sessions (the filesystem, the calculator, the list tool, the echo and bind:
every published wire the spec's value), the result registry (results numbered per turn, their numbers, quoted ones
marked), quoted calls dead (a call copied out of a stored text opens nothing), and the echo re-expressed on it
(examples/wire/echo_front_net.tern): the same code and fire as the echo's own net at every position, the composite
spec met, the incremental decoder equal to the forward, the front decoder shared or owned."""

import numpy as np
import pytest

from tfs import calc as C
from tfs import front as FR
from tfs import sort as SO
from tfs import tools as TL

V0 = 70
U, E, A = 2, 4, 3           # the toy's <|user|>, <|end|>, <|assistant|>


@pytest.fixture(scope="module")
def ts(tmp_path_factory):
    """fs, calc, sort, the echo, bind and the front net (no tokens of its own: the blocks are test_tfs_bind's)."""
    d = tmp_path_factory.mktemp("front_tools")
    plan = TL.Toolset.plan(V0, ["fs", "calc", "sort", "echo", "bind", "front"])
    plan.export(d, log=lambda s: None)
    return TL.Toolset.load(d)


@pytest.fixture(scope="module")
def tsf(tmp_path_factory):
    """The same blocks with the echo replaced by its front-net version (the same ids: echo_front has the echo's S)."""
    d = tmp_path_factory.mktemp("front_echo")
    plan = TL.Toolset.plan(V0, ["fs", "calc", "sort", "echo_front", "bind", "front"])
    plan.export(d, log=lambda s: None)
    return TL.Toolset.load(d)


class Session:
    def __init__(self, ts):
        self.ts, self.specs, self.toks, self.nxt = ts, [t.spec() for t in ts.tools], [], None
        self.put([0])

    def emit(self, x):
        self.toks.append(int(x))
        got = [s.feed(int(x)) for s in self.specs]
        self.nxt = next((g for g in got if g is not None), None)

    def put(self, xs):
        for x in xs:
            self.emit(x)
            while self.nxt is not None:
                self.emit(self.nxt)
        return self

    def after(self, xs):
        n = len(self.toks)
        self.put(xs)
        return self.toks[n:]

    def user(self, *parts):
        ids = [U]
        for p in parts:
            ids += p if isinstance(p, list) else [p]
        return self.put(ids + [E, A])


def random_session(ts, rng, n=10):
    """test_tfs_bind's generator: user turns with numbers in either tool's digits, skeletons with every reference
    kind, literal calls, files holding skeletons, reads, echoes."""
    fs, ca, so, bl = (ts.get(k).lay for k in ("fs", "calc", "sort", "bind"))
    el = (ts.get("echo") or ts.get("echo_front")).lay
    s = Session(ts)
    words = [int(x) for x in range(5, 30) if x not in (U, E, A)]
    for _ in range(n):
        parts = [int(rng.choice(words))]
        nums = 0                                                                # at most K numbers in a turn
        for _ in range(int(rng.integers(0, 5))):
            if rng.random() < 0.3 and nums <= 5:
                xs = [int(x) for x in rng.integers(0, 100, int(rng.integers(2, 4)))]
                parts.append(so.call("sort", xs)[1:-1])
                nums += len(xs)
            elif nums < 8:
                parts.append((ca if rng.random() < 0.5 else so).number(int(rng.integers(0, 1000))))
                nums += 1
            parts.append(int(rng.choice(words)))
        s.user(*parts)
        for _ in range(int(rng.integers(1, 4))):
            r = rng.random()
            refs = [*bl.U[:3], bl.LAST, bl.ALL, bl.INIT, bl.TAIL, *bl.R[:3], bl.RALL]
            lists = [bl.ALL, bl.INIT, bl.TAIL, bl.RALL, bl.U[0], bl.R[0]]
            if r < 0.35:
                op = [ca.ADD, ca.SUB, ca.MUL, ca.DIV][int(rng.integers(4))]
                a = refs[int(rng.integers(len(refs)))] if rng.random() < 0.8 else None
                b = refs[int(rng.integers(len(refs)))] if rng.random() < 0.8 else None
                skel = [bl.BIND, ca.CALC, *([a] if a is not None else ca.number(int(rng.integers(0, 50)))), op,
                        *([b] if b is not None else so.number(int(rng.integers(1, 9)))), ca.EQ]
                if rng.random() < 0.1:
                    skel.insert(2, int(rng.choice(words)))
                s.put(skel)
            elif r < 0.55:
                op = so.opid[["sort", "desc", "rev", "min", "max", "kth"][int(rng.integers(6))]]
                skel = [bl.BIND, op, lists[int(rng.integers(len(lists)))]]
                if op == so.opid["kth"]:
                    skel += [so.ARG, refs[int(rng.integers(len(refs)))]]
                s.put(skel + [so.GO])
            elif r < 0.65:
                s.put(ca.call(int(rng.integers(0, 100)), ["add", "sub", "mul"][int(rng.integers(3))],
                              int(rng.integers(0, 100))))
            elif r < 0.75:
                text = [int(rng.choice(words)) for _ in range(int(rng.integers(0, 3)))]
                if rng.random() < 0.5:
                    text += [bl.BIND, ca.CALC, bl.U[0], ca.ADD, bl.U[1], ca.EQ]
                elif rng.random() < 0.5:
                    text += ca.call(int(rng.integers(0, 50)), "add", int(rng.integers(0, 50)))
                s.put([fs.WRITE, int(rng.choice(words[:3])), fs.TEXT, *text, fs.END])
            elif r < 0.85:
                s.put([fs.READ, int(rng.choice(words[:3])), fs.END])
            else:
                s.put([int(rng.choice(words)), el.RES])
            if rng.random() < 0.5:
                s.put([el.RES])
        s.put([E])
    return s.toks


def composed(ts, toks, outs=None):
    """(composite spec per position, the composed nets' token per position (None: silent))."""
    want = ts.forced(toks)
    outs = outs if outs is not None else {t.kind: t.net.forward(toks) for t in ts.tools}
    got = []
    for p in range(len(toks)):
        g = ts.arbitrate([(outs[t.kind]["code"][p], outs[t.kind]["fire"][p]) for t in ts.tools])
        fire = sum(f for _, f in g)
        code = sum(c for c, _ in g)
        assert fire in (0, 1)
        if fire == 0:
            assert not np.any(code), f"position {p}: code without a fire"
            got.append(None)
        else:
            got.append(int(sum(1 << b for b in range(len(code)) if code[b] > 0)))
    return want, got


def test_declarations(ts):
    fr = ts.get("front")
    d = fr.decl
    assert fr.S == 0 and fr.tokens() == [] and fr.reserved() == []
    assert [g["tool"] for g in d["groups"]] == ["echo", "fs", "calc", "sort"]
    assert [t["kind"] for t in d["dst"]] == ["calc", "sort"]
    assert d["bind"]["lo"] == ts.get("bind").lo and d["K"] == FR.K and d["J"] == FR.J
    assert set(FR.PUBLISHED(d)) <= set(fr.net.names)
    assert ts.tools[0].kind == "front"                                  # first in priority: stepped first
    assert TL.spans_of(fr, {t.kind for t in ts.tools}) is None


def test_front_vs_spec(ts):
    """Every published wire equals the spec's value at every position of random sessions."""
    fr = ts.get("front")
    sp = fr.spec()
    names = FR.PUBLISHED(fr.decl)
    counts = dict(positions=0, starts=0, closes=0, quoted=0, calls=0, bind_open=0)
    for seed in range(6):
        toks = random_session(ts, np.random.default_rng(seed))
        out = fr.net.forward(toks)
        assert not np.any(out["fire"]) and not np.any(out["code"])       # it forces nothing
        view = sp.view(toks)
        got = fr.net.published(out, names)
        for n in names:
            assert np.array_equal(got[n], view[n]), (seed, n, np.nonzero(got[n] != view[n])[0][:5])
        counts["positions"] += len(toks)
        counts["starts"] += int(view["start"].sum())
        counts["closes"] += int(sum(view[f"ridx{i}"].sum() for i in range(fr.decl["J"])))
        counts["quoted"] += int(view["qres"].sum())
        counts["calls"] += int(view["call_open"].sum())
        counts["bind_open"] += int(view["bind_open"].sum())
    assert counts["starts"] > 100 and counts["closes"] > 30 and counts["quoted"] > 3 and counts["calls"] > 50
    assert counts["bind_open"] > 20, counts


def test_registry(ts):
    """Results are numbered per turn with their numbers parsed; a read-back file is a quoted (untrusted) result; a
    reference as of a <|bind|> finds result j, number k."""
    fs, ca, so, el, bl = (ts.get(k).lay for k in ("fs", "calc", "sort", "echo", "bind"))
    fr = ts.get("front")
    sp = fr.spec()
    s = Session(ts)
    s.put([fs.WRITE, 5, fs.TEXT, 9, *ca.number(77), 10, fs.END])
    s.user(10, so.call("sort", [9, 2, 5])[1:-1], 11, ca.number(13))
    s.put(so.call("sort", [9, 2, 5]))                                   # result 1: 2 , 5 , 9
    s.put(ca.call(40, "mul", 13))                                       # result 2: 520
    s.put([el.RES])                                                     # result 3: the echo of 520
    s.put([fs.READ, 5, fs.END])                                         # result 4: the file (quoted)
    # result 5: <|arg_r1|> is the LATEST result's first number as of the <|bind|>: the file's 77, not the 520 of
    # result 2 (bind today has no "result j": the registry's ridx is what a <|arg_r{j}_{k}|> reference would key on)
    s.put([bl.BIND, ca.CALC, bl.R[0], ca.ADD, bl.U[1], ca.EQ])
    toks = s.toks
    view = sp.view(toks)
    reg = sp.registry(toks, view)
    assert [(j, q, [len(n) for n in [nums]][0]) for j, _, q, nums in reg] == \
        [(1, False, 3), (2, False, 1), (3, False, 1), (4, True, 1), (5, False, 1)]
    val = lambda st, L: int("".join(str(sp.dval[toks[st + i]]) for i in range(L)))  # noqa: E731
    assert [[val(*n) for n in nums] for _, _, _, nums in reg] == [[2, 5, 9], [520], [520], [77], [79]]
    assert toks[reg[3][1]] == fs.DONE and toks[reg[4][1]] == ca.DONE
    out = fr.net.forward(toks)
    got = fr.net.published(out, FR.PUBLISHED(fr.decl))
    for n in got:
        assert np.array_equal(got[n], view[n]), n
    # a quoted call: the stored text's digits are not a live call's; inside the read-back span nothing is live
    r = toks.index(fs.DATA)
    assert all(view["inside"][r + 1:reg[3][1]]) and not any(view["call_open"][r + 1:reg[3][1] + 1])
    # a live call: active between the opener and the closer, the calculator's
    c0 = toks.index(ca.CALC)
    assert view["call_open"][c0] == 1 and view["active0"][c0] == 1 and view["active1"][c0] == 0
    assert view["call_open"][toks.index(ca.EQ)] == 0
    # the numbers of the user turn, as of any position after it: 9 2 5 13 (K = 8)
    p = len(toks) - 1
    assert [view[f"uv{i}"][p] for i in range(5)] == [1, 1, 1, 1, 0]
    assert [val(view[f"us{i}"][p], view[f"uL{i}"][p]) for i in range(4)] == [9, 2, 5, 13]
    assert view["nu3"][p] == 1 and view["nu_any"][p] == 1


def test_quoted_call_dead(ts):
    """A stored text holding a calculator call, read back: the copied opener opens no call (the front marks the span
    quoted: dead), and the composed nets stay the filesystem's copy."""
    fs, ca = ts.get("fs").lay, ts.get("calc").lay
    fr = ts.get("front")
    s = Session(ts)
    s.user(10)
    s.put([fs.WRITE, 6, fs.TEXT, *ca.call(1, "add", 2), fs.END])
    n = len(s.toks)
    s.put([fs.READ, 6, fs.END])
    toks = s.toks
    view = fr.spec().view(toks)
    c = n + 3 + 1 + 0                                                   # the copied <|calc|>
    assert toks[c] == ca.CALC and view["inside"][c] == 1 and view["call_open"][c] == 0
    live = toks.index(ca.CALC)                                          # the live one (in the write's text)
    assert view["call_open"][live] == 1
    want, got = composed(ts, toks)
    assert want == got


def test_echo_front_equals_echo(ts, tsf):
    """The echo on the front net forces exactly what the echo's own net forces, at every position of random sessions,
    and the composed toolset meets its composite spec."""
    assert tsf.get("echo_front").lo == ts.get("echo").lo and tsf.V == ts.V
    e, ef, fr = ts.get("echo").net, tsf.get("echo_front").net, tsf.get("front").net
    assert ef.front is fr and len(ef.imports) == 3 * len(tsf.get("front").decl["groups"]) + 1
    n = 0
    for seed in range(6):
        toks = random_session(ts, np.random.default_rng(10 + seed))
        a, b = e.forward(toks), ef.forward(toks)
        assert np.array_equal(a["fire"], b["fire"]) and np.array_equal(a["code"], b["code"]), seed
        for w in ("o", "okc", "clean", "s", "L", "good", "live", "c_copy", "c_end", "c_none"):
            assert np.array_equal(a["vals"][e.names[w]], b["vals"][ef.names[w]]), (seed, w)
        n += int(a["fire"].sum())
    assert n > 50
    for seed in range(3):
        toks = random_session(tsf, np.random.default_rng(20 + seed))
        want, got = composed(tsf, toks)
        assert want == got, seed


def test_decoder(ts, tsf):
    """The incremental decoders equal the forwards: the front's, and the consumer's with its own front decoder and
    with the shared one (made first, as tfs/model.py makes them)."""
    toks = random_session(tsf, np.random.default_rng(7), n=5)
    fr, ef = tsf.get("front").net, tsf.get("echo_front").net
    f, g = fr.forward(toks), ef.forward(toks)
    names = FR.PUBLISHED(tsf.get("front").decl)
    d = ef.decoder()
    assert d.own
    for p, t in enumerate(toks):
        code, fire, _ = d.step(t)
        assert fire == g["fire"][p] and np.array_equal(code, g["code"][p])
    fd = fr.decoder()
    d = ef.decoder()
    assert d.fd is fd and not d.own
    for p, t in enumerate(toks):
        fd.step(t)
        code, fire, _ = d.step(t)
        assert fire == g["fire"][p] and np.array_equal(code, g["code"][p])
        for n in names:
            assert fd.cols[p][fr.names[n]] == f["vals"][fr.names[n], p], (p, n)


SMALL = [V0, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    """A tiny hybrid merged with the front net and the echo on it (test_tfs_echo's fixture with the front)."""
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("front_merge")
    rng = np.random.default_rng(0)
    c = IH.Cfg(*SMALL)
    V, D, NL, _, F = SMALL[:5]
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
    out = d / "front" / "step_00002"
    M.merge(src, out, log=lambda s: None, tools=["fs", "sort", "echo_front", "front"])
    return out


def test_merged_silent_and_forced(merged):
    """The merged decoder with the front net stepped first and shared by the echo: where no tool fires every token a
    model may write has the base logit and every reserved token is B nb lower; where one fires the composite spec's
    token is the argmax by more than B."""
    from tern import intref as R
    from tfs import model as FM
    m = FM.ToolModel(merged)
    ts = m.tools
    assert ts.tools[0].kind == "front" and (merged / "front" / "front.json").exists()
    el, so, fs = ts.get("echo_front").lay, ts.get("sort").lay, ts.get("fs").lay
    s = Session(ts)
    s.put(so.call("desc", [5, 12, 3], None) + [el.RES, 9])
    s.put([fs.WRITE, 5, fs.TEXT, 9, el.RES, fs.END, fs.READ, 5, fs.END, el.RES, 4, el.RES])
    toks = s.toks
    want = ts.forced(toks)
    d = m.decoder(tmax=len(toks))
    assert not d.decs[1].own and d.decs[1].fd is d.decs[0]              # the front's decoder, shared
    res = ts.M == -1
    n = 0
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
            n += int(d.outs["echo_front"][1] == 1)
    assert n > 5
