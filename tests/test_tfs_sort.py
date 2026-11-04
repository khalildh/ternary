"""The list tool (docs/tfs_sort.md): the compiled net examples/wire/sort_net.tern against its spec tfs/sort.py. At every
position the net forces exactly the spec's token or is silent (code and fire exactly 0), on transcripts that follow
the forced tokens and on ones that do not; every hard read the answer uses is exact; the incremental decoder is the
teacher-forced forward; merged beside the filesystem the logits are the base's wherever no tool fires."""

import numpy as np
import pytest

from tfs import circuit as CI
from tfs import sort as SO
from tfs import tools as TL

V0 = 70


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    d = tmp_path_factory.mktemp("sort_net")
    lay = SO.Layout(V0)
    out = SO.export(d, lay, V0 + SO.S)
    assert "35 attention heads" in out
    return CI.Circuit(d, SO.features(lay), V0 + SO.S), lay


def check(net, lay, toks, want=None):
    want = want if want is not None else SO.forced(lay, toks)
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
            if w != lay.ERR:             # every hard read is exact where an answer is written (count heads: spread)
                for h in net.heads:
                    if not h.name.startswith(("cnt_", "kth_")):
                        assert f["exact"][h.name][p], f"position {p}: head {h.name} read inexactly"
    return fired, len(toks) - fired


def answer(lay, call):
    toks = [0, 5, *call]
    sp = SO.Spec(lay)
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
    names = {lay.SEP: ",", lay.DONE: "$", lay.ERR: "E", **{t: str(v) for v, t in enumerate(lay.digits)}}
    return "".join(names[t] for t in out)


CASES = [("sort", [31, 7, 31, 0, 999, 7, 7], None, "0,7,7,7,31,31,999$"), ("desc", [5, 50, 500, 5], None,
         "500,50,5,5$"), ("uniq", [3, 1, 3, 2, 1, 3], None, "1,2,3$"), ("rev", [1, 22, 333], None, "333,22,1$"),
         ("min", [40, 4, 400], None, "4$"), ("max", [40, 4, 400], None, "400$"), ("kth", [9, 3, 9, 1], 2, "9$"),
         ("kth", [9, 3, 9, 1], 3, "3$"), ("count", [7, 70, 7, 700, 7], 7, "3$"), ("count", [1, 2], 5, "0$"),
         ("sort", [42], None, "42$"), ("uniq", [8, 8, 8], None, "8$"), ("rev", [0], None, "0$"),
         ("sort", list(range(31, -1, -1)), None, ",".join(map(str, range(32))) + "$"),
         ("desc", [1023 % 1000, 0, 512, 511, 513, 32, 31, 33], None, "513,512,511,33,32,31,23,0$"),
         ("kth", list(range(32)), 32, "0$"), ("count", [999] * 32, 999, "32$")]


def test_spec_examples(net):
    nt, lay = net
    toks, n = [0], 0
    for op, items, arg, want in CASES:
        t, out = answer(lay, lay.call(op, items, arg))
        assert text(lay, out) == want, (op, items, arg, text(lay, out))
        assert SO.result(op, items, arg) == [int(x) for x in want[:-1].split(",")]
        toks += t[1:]
        n += len(out)
    fired, _ = check(nt, lay, toks)
    assert fired == n


def test_malformed(net):
    nt, lay = net
    d = lay.own
    bad = [[lay.GO], [lay.SORT, lay.GO], [lay.SORT, lay.SEP, d[1], lay.GO], [lay.SORT, d[1], lay.SEP, lay.GO],
           [lay.SORT, d[1], d[2], d[3], d[4], lay.GO], [lay.SORT, d[1], 7, lay.GO], [lay.KTH, d[1], lay.GO],
           [lay.KTH, d[1], lay.ARG, d[2], lay.GO], [lay.KTH, d[1], lay.ARG, d[0], lay.GO],
           [lay.SORT, d[1], lay.ARG, d[1], lay.GO], [lay.COUNT, d[1], lay.ARG, lay.GO],
           [lay.COUNT, d[1], lay.ARG, d[1], lay.ARG, d[1], lay.GO], [lay.SORT, d[1], lay.DONE, d[2], lay.GO],
           lay.call("sort", list(range(33))), [lay.MIN, d[1], lay.GO, d[2], lay.GO]]
    toks = [0]
    for b in bad:
        toks += [3, *b]
        want = SO.forced(lay, toks)
        assert want[-1] == lay.ERR, b
        toks.append(lay.ERR)
    check(nt, lay, toks)


def test_sessions(net):
    nt, lay = net
    rng = np.random.default_rng(0)
    fired = silent = 0
    for _ in range(6):
        a, b = check(nt, lay, SO.session(lay, rng, n_calls=3, nmax=32))
        fired, silent = fired + a, silent + b
    assert fired > 300 and silent > 300


def test_off_script(net):
    """Transcripts that do not follow the answer: none followed, or now and then another digit, a separator or a
    word in place of the forced token. The net follows the token-driven rule on what was written."""
    nt, lay = net
    rng = np.random.default_rng(1)
    for _ in range(3):
        check(nt, lay, SO.session(lay, rng, n_calls=4, nmax=10, follow=False))
    for _ in range(4):
        sp = SO.Spec(lay)
        toks, nxt = [], None
        for t in [0] + [t for _ in range(3) for t in [4] + SO.random_call(lay, rng, 0.1, 16)]:
            toks.append(t)
            nxt = sp.feed(t)
            while nxt is not None and len(toks) < 2000:
                r = rng.random()
                x = (lay.digits[int(rng.integers(10))] if r < 0.06 else lay.SEP if r < 0.09 else 5 if r < 0.1
                     else nxt)
                toks.append(x)
                nxt = sp.feed(x)
        check(nt, lay, toks)


def test_base_digits(tmp_path):
    lay = SO.Layout(V0, digits=list(range(40, 50)))
    SO.export(tmp_path, lay, V0 + SO.S)
    nt = CI.Circuit(tmp_path, SO.features(lay), V0 + SO.S)
    _, out = answer(lay, lay.call("sort", [12, 3], own=True))
    assert out == [43, lay.SEP, 41, 42, lay.DONE]
    rng = np.random.default_rng(3)
    for _ in range(2):
        check(nt, lay, SO.session(lay, rng, n_calls=3, nmax=8))


def test_decoder(net):
    nt, lay = net
    toks = SO.session(lay, np.random.default_rng(2), n_calls=3, nmax=8)
    f = nt.forward(toks)
    d = nt.decoder()
    for p, t in enumerate(toks):
        code, fire, notfire = d.step(t)
        assert np.array_equal(code, f["code"][p]) and fire == f["fire"][p] and notfire == f["notfire"][p]


# ------------------------------------------------------------------ merged beside the filesystem

SMALL = [V0, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("sort_merge")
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
    M.merge(src, mid, log=lambda s: None)
    out = d / "tools" / "step_00002"
    M.merge(mid, out, log=lambda s: None, tools=["sort"])
    return mid, out


def test_merged_silent_and_forced(merged):
    """The list tool added to a filesystem step: the old tokens' logits bit for bit; where no tool fires, every token
    a model may write has the base logit and every reserved token is B nb lower; where one fires, the composite spec's
    token is the argmax by more than B. Files whose text holds a list call are quoted by the filesystem, not run."""
    from tern import intref as R
    from tfs import merge as M
    from tfs import model as FM
    mid, out = merged
    assert M.check(mid, out, k=3) > 0
    m = FM.ToolModel(out)
    ts = m.tools
    fs, so = ts.get("fs").lay, ts.get("sort").lay
    rng = np.random.default_rng(4)
    specs = [t.spec() for t in ts.tools]
    toks, nxt = [], None

    def emit(x):
        nonlocal nxt
        toks.append(x)
        got = [s.feed(x) for s in specs]
        nxt = next((g for g in got if g is not None), None)
        while nxt is not None:
            x, nxt = nxt, None
            toks.append(x)
            got = [s.feed(x) for s in specs]
            nxt = next((g for g in got if g is not None), None)

    emit(0)
    for i in range(6):
        call = SO.random_call(so, rng, 0.15, 6)
        if i % 3 == 2:
            for x in [fs.WRITE, 5, fs.TEXT, *call, fs.END, fs.READ, 5, fs.END]:
                emit(x)
        else:
            for x in call:
                emit(x)
    want = ts.forced(toks)
    d = m.decoder(tmax=len(toks))
    res = ts.M == -1
    n_forced = {"fs": 0, "sort": 0}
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
    assert n_forced["fs"] > 5 and n_forced["sort"] > 5
