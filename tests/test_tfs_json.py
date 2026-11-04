"""The JSON mask (docs/tfs_json.md): a compiled tool that masks instead of forcing. Its positional spec (tfs/jsonmask.py)
against an independent pushdown grammar on every prefix the mask allows (and every short one, exhaustively), the net
(examples/wire/json_net.tern) against the spec on valid and garbage streams, the incremental decoder against the
forward, and the masking output mode of tfs/tools.py in a merged model with the filesystem and the calculator:
where the mask is inactive the logits are bit for bit the forcing tools' alone; where it is active every allowed
token keeps the base logit exactly and every other is at least B nb lower; a forcing tool still wins inside a region."""

import json

import numpy as np
import pytest

from tfs import jsonmask as JM
from tfs import tools as TL

V0 = 70
WORDS = list(range(5, 40))


def lay0():
    return JM.Layout(V0, specials=(0, 1, 2, 3, 4))


def walk(lay, toks):
    """(spec classes, grammar classes) at every position in a region of a mask-following stream (None outside)."""
    sp, g, out = JM.Spec(lay), None, []
    for t in toks:
        st = sp.feed(t)
        if t == lay.BEGIN and (g is None or g.expect == "done"):
            g = JM.Grammar(lay)
        elif g is not None and g.expect != "done":
            assert g.feed_cls(lay.cls(t)), "the mask allowed a token the grammar does not"
        out.append((st, g.allowed() if g is not None and g.expect != "done" else None))
    return out


def test_spec_is_the_grammar():
    lay = lay0()
    rng = np.random.default_rng(0)
    n = 0
    for _ in range(150):
        for st, ga in walk(lay, JM.follow(lay, rng, 150, WORDS)):
            assert st == ga
            n += ga is not None
    assert n > 10000


def test_exhaustive_short():
    """Every class sequence of a region up to 10 tokens the grammar allows (one word token): spec = grammar."""
    lay = lay0()
    word = WORDS[0]
    n = 0

    def rec(toks, g, depth):
        nonlocal n
        sp = JM.Spec(lay)
        st = None
        for t in toks:
            st = sp.feed(t)
        assert st == g.allowed(), [lay.cls(t) for t in toks]
        n += 1
        if depth == 0:
            return
        for c in sorted(g.allowed()):
            if c == 1:
                continue
            g2 = JM.Grammar(lay)
            for t in toks[2:]:
                g2.feed_cls(lay.cls(t))
            assert g2.feed_cls(c)
            rec(toks + [word if c == lay.WORD_CLS else lay.lo + c], g2, depth - 1)

    rec([0, lay.BEGIN], JM.Grammar(lay), 10)
    assert n == 25522                  # every prefix of up to 10 tokens


def test_complete():
    """Every valid value (random, up to the depth limit) is allowed token by token, and renders as JSON."""
    lay = lay0()
    rng = np.random.default_rng(1)
    for _ in range(1000):
        v = JM.value_tokens(lay, rng, WORDS)
        toks = [0, lay.BEGIN, *v, lay.END]
        sp, st = JM.Spec(lay), None
        for t in toks:
            if st is not None:
                assert lay.cls(t) in st
            st = sp.feed(t)
        assert st is None and JM.valid_region(lay, v + [lay.END])
        json.loads(lay.render(v, lambda t: f"w{t}"))


def test_depth_limit_and_tags():
    lay = lay0()
    sp = JM.Spec(lay)
    for t in [0, lay.BEGIN, lay.AO[1], lay.AO[2], lay.AO[3], lay.AO[4]]:
        st = sp.feed(t)
    assert lay.AO[4] - lay.lo not in st and lay.OO[4] - lay.lo not in st      # depth 5 is out
    assert st == {lay.STR - lay.lo, lay.TRUE - lay.lo, lay.FALSE - lay.lo, lay.NULL - lay.lo,
                  lay.AC[4] - lay.lo}
    st = sp.feed(lay.AC[4])
    assert st == {lay.COMMA - lay.lo, lay.AC[3] - lay.lo}                      # only the right depth's close


# ------------------------------------------------------------------ the net

@pytest.fixture(scope="module")
def jnet(tmp_path_factory):
    d = tmp_path_factory.mktemp("json_net")
    lay = lay0()
    V = V0 + lay.S
    out = JM.export(d, lay, V)
    assert "5 attention heads" in out and "28 mask classes" in out
    return TL.MaskCircuit(d, JM.features(lay), V), lay


def garbage(lay, rng, n, V):
    """Random tokens, the JSON block often: any stream, valid or not."""
    toks = [0]
    for _ in range(n):
        r = rng.random()
        toks.append(int(rng.integers(lay.lo, lay.lo + lay.S)) if r < 0.5 else lay.BEGIN if r < 0.55 else
                    int(rng.integers(0, V)))
    return toks


def check_net(net, lay, toks):
    f = net.forward(toks)
    sp = JM.Spec(lay)
    act = 0
    for p, t in enumerate(toks):
        st = sp.feed(t)
        deny, active = net.mask(f["vals"][:, p])
        assert int(f["fire"][p]) == 0 and not f["code"][p].any()
        if st is None:
            assert active == 0 and not deny.any(), f"position {p}: not silent"
        else:
            act += 1
            assert active == 1
            assert {c for c in range(lay.NCLS) if deny[c] == 0} == st, f"position {p}"
            assert set(np.unique(deny)) <= {0, 1}
    for h in net.heads:
        assert f["exact"][h.name].all(), f"head {h.name}: an inexact read"
    return act


def test_net_is_the_spec(jnet):
    net, lay = jnet
    rng = np.random.default_rng(2)
    n = 0
    for s in range(6):
        n += check_net(net, lay, JM.follow(lay, rng, 300, WORDS))
        n += check_net(net, lay, garbage(lay, rng, 300, net.V))
    assert n > 1500


def test_decoder(jnet):
    net, lay = jnet
    toks = JM.follow(lay, np.random.default_rng(3), 120, WORDS)
    f = net.forward(toks)
    d = net.decoder()
    for p, t in enumerate(toks):
        d.step(t)
        assert np.array_equal(d.cols[-1], f["vals"][:, p])
    assert not d.inexact


# ------------------------------------------------------------------ in a merged model, beside forcing tools

SMALL = [V0, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("json_merge")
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
    mid = d / "fs" / "step_00002"
    M.merge(src, mid, log=lambda s: None, tools=["calc", "fs"])
    out = d / "json" / "step_00002"
    M.merge(mid, out, log=lambda s: None, tools=["json"])          # added to a merged step: the others' ids kept
    return mid, out


def session(ts, rng):
    """BOS, words, calculator calls, JSON regions written by a random mask-follower, a file written with a JSON
    region as its text and read back (the filesystem copies it: forced inside a region); every forced token
    followed."""
    fs, ca, js = ts.get("fs").lay, ts.get("calc").lay, ts.get("json").lay
    specs = [t.spec() for t in ts.tools]
    jspec = ts.get("json").mask_spec()
    toks, nxt, st = [], None, None

    def emit(x):
        nonlocal nxt, st
        toks.append(x)
        got = [s.feed(x) for s in specs]
        st = jspec.feed(x)
        nxt = next((g for g in got if g is not None), None)

    def put(xs):
        for x in xs:
            while nxt is not None:
                emit(nxt)
            emit(x)

    def region():
        put([js.BEGIN])
        for _ in range(200):
            if st is None:
                return
            cls = sorted(st)
            c = 1 if 1 in cls and rng.random() < 0.3 else int(rng.choice(cls))
            put([int(rng.choice(WORDS)) if c == js.WORD_CLS else js.lo + c])

    put([0])
    for k in range(6):
        put([int(x) for x in rng.choice(WORDS, 2)])
        r = k % 3
        if r == 0:
            region()
        elif r == 1:
            put(ca.call(int(rng.integers(100)), "add", int(rng.integers(100))))
        else:
            n0 = len(toks)
            put([fs.WRITE, 7, fs.TEXT])
            region()
            text = toks[n0 + 3:]
            put([fs.END])
            put([fs.READ, 7, fs.END])
            while nxt is not None:
                emit(nxt)
            assert toks[-len(text) - 1:-1] == text          # the copy, forced
    while nxt is not None:
        emit(nxt)
    return toks


def test_merged_mask(merged):
    """Inactive: the logits are the forcing tools' alone, bit for bit. Active, nothing forced: allowed tokens keep the
    base logit exactly, every other token is >= B nb lower. Forced (a file's JSON text read back): the forced token
    wins, the mask is off."""
    from tern import intref as R
    from tfs import model as FM
    _, out = merged
    m = FM.ToolModel(out)
    ts = m.tools
    assert [t.kind for t in ts.tools] == ["fs", "calc", "json"]
    js = ts.get("json")
    jspec = js.mask_spec()
    rng = np.random.default_rng(4)
    toks = session(ts, rng)
    want = ts.forced(toks)
    d = m.decoder(tmax=len(toks))
    n = {"inactive": 0, "active": 0, "forced_in_region": 0, "forced": 0}
    for p, t in enumerate(toks):
        lg = d.step(t)
        st = jspec.feed(t)
        base = d.last[0]
        outs = [d.outs[k.kind] for k in ts.tools]
        deny, active = d.masks["json"]
        if want[p] is not None:
            assert int(np.argmax(lg)) == want[p] and np.sort(lg)[-1] - np.sort(lg)[-2] > TL.B
            n["forced_in_region" if st is not None else "forced"] += 1
        if st is None:
            assert active == 0 and not deny.any()
            assert np.array_equal(lg, ts.logits(base, outs))          # the forcing tools' logits, bit for bit
            n["inactive"] += want[p] is None
        elif want[p] is None:
            n["active"] += 1
            ok = np.array([js.lay.cls(x) in st for x in range(ts.V)])
            assert np.array_equal(ts.allowed([d.masks.get(k.kind) for k in ts.tools]), ok)
            assert np.array_equal(lg[ok], base[ok])                    # allowed: the base logits exactly
            assert np.all(lg[~ok] <= R.sat(base[~ok] - TL.B * ts.nb, 32))
            assert lg[ok].min() - lg[~ok].max() >= TL.B * ts.nb - (base.max() - base.min())
            assert int(np.argmax(lg)) == int(np.flatnonzero(ok)[np.argmax(base[ok])])
    assert min(n.values()) > 5, n


def test_old_step_unchanged(merged):
    """The step merged without the mask loads as before, and its decoder reports no masks."""
    from tfs import model as FM
    mid, _ = merged
    m = FM.ToolModel(mid)
    assert not m.tools.Mk
    d = m.decoder()
    d.step(0)
    assert d.masks == {}
