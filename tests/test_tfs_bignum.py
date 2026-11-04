"""Arithmetic on numbers of any length as a compiled tool (docs/tfs_bignum.md): the digit-serial net
examples/wire/bignum_net.tern against its spec (tfs/bignum.py) and Python's integers. At every position the net forces
exactly the spec's token or is silent (code and fire exactly 0), and every attention read is exact; a transcript that
follows the forced tokens gets the true sum, difference, product or comparison, for operands far past the
calculator's 8 digits."""

import numpy as np
import pytest

from tfs import bignum as BG
from tfs import circuit as CI
from tfs import tools as TL

V0 = 70


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    d = tmp_path_factory.mktemp("bignum_net")
    lay = BG.Layout(V0)
    out = BG.export(d, lay, V0 + BG.S)
    assert "36 attention heads" in out
    return BG.net_of(d, lay, V0 + BG.S), lay


def check(net, lay, toks, want=None):
    want = want if want is not None else BG.forced(lay, toks)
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
    for h in net.heads:                    # every target is clamped to the position or before: every read is exact
        assert f["exact"][h.name].all(), f"head {h.name}: an inexact read"
    return fired, len(toks) - fired


def solve(lay, a, op, b, pre=(0, 5)):
    toks, out = BG.run(lay, [*pre, *lay.call(a, op, b)])
    return toks, out, lay.text(BG.answer_of(lay, out))


def test_spec_examples(big):
    net, lay = big
    cases = [(12, "add", 34), (99, "add", 1), (0, "add", 0), (5, "sub", 17), (1000, "sub", 999), (7, "sub", 7),
             (0, "sub", 9), (12, "mul", 34), (0, "mul", 55), (55, "mul", 0), (999, "mul", 999), (1, "mul", 1),
             (12, "cmp", 13), (13, "cmp", 13), (14, "cmp", 13), (100, "cmp", 99), (9, "cmp", 10),
             (100, "div", 7), (7, "div", 100), (0, "div", 9), (5, "div", 5), (999999, "div", 999999), (1000, "div", 10),
             (42, "div", 1), (123456789, "div", 3)]
    toks = [0]
    for a, op, b in cases:
        t, out, ans = solve(lay, a, op, b, pre=(5,))
        assert ans == BG.true_result(a, op, b), (a, op, b, ans)
        assert len(out) <= BG.response_len(len(str(a)), op, len(str(b)))
        toks += t
    check(net, lay, toks)


def test_long_operands(big):
    """60-digit sums, differences and comparisons; a 30 x 25-digit product; 60 digits by 6 (exact, through the
    net)."""
    net, lay = big
    rng = np.random.default_rng(7)
    toks = [0]
    for op, na, nb in [("add", 60, 60), ("add", 61, 3), ("sub", 60, 60), ("sub", 2, 62), ("cmp", 60, 60),
                       ("mul", 30, 25), ("div", 60, 6), ("div", 61, 1), ("div", 3, 6)]:
        a, b = BG.operand(rng, na), BG.operand(rng, nb)
        t, out, ans = solve(lay, a, op, b, pre=(5,))
        assert ans == BG.true_result(a, op, b)
        toks += t
    a = BG.operand(rng, 60)
    t, _, ans = solve(lay, a, "cmp", a, pre=(5,))
    assert ans == "same"
    check(net, lay, toks + t)


def test_spec_against_integers():
    """The spec followed, against Python's integers, at every operand length up to 70 (spec only: fast)."""
    lay = BG.Layout(V0)
    rng = np.random.default_rng(11)
    for op in BG.OPS:
        for na in range(1, 71, 3):
            nb = int(rng.integers(1, {"mul": 25, "div": BG.DB + 1}.get(op, 71)))
            a, b = BG.operand(rng, na), BG.operand(rng, nb)
            if op == "div":
                b = b or 1
            elif rng.random() < 0.3:
                a, b = b, a
            assert solve(lay, a, op, b)[2] == BG.true_result(a, op, b), (a, op, b)


def test_malformed(big):
    net, lay = big
    d = lay.digits
    bad = [[lay.CALL, lay.EQ], [lay.CALL, d[1], lay.EQ], [lay.CALL, lay.ADD, d[1], lay.EQ],
           [lay.CALL, d[1], lay.ADD, lay.EQ], [lay.EQ], [lay.CALL, d[0], d[1], lay.ADD, d[2], lay.EQ],
           [lay.CALL, d[1], lay.MUL, d[0], d[2], lay.EQ], [lay.CALL, d[1], 7, lay.ADD, d[2], lay.EQ],
           [lay.CALL, d[1], lay.ADD, lay.SUB, d[2], lay.EQ], [lay.CALL, d[1], lay.EQ, lay.ADD, d[2], lay.EQ],
           [lay.ADD, d[2], lay.EQ], [lay.CALL, d[1], lay.CALL, lay.ADD, d[2], lay.EQ],
           [lay.CALL, d[1], lay.ADD, d[2], lay.DONE, lay.EQ], [lay.CALL, d[4], lay.DIV, d[0], lay.EQ],
           [lay.CALL, d[4], lay.DIV, d[1], *[d[0]] * BG.DB, lay.EQ],
           [lay.CALL, d[1], lay.MUL, *[d[1]] * (BG.NJ + 1), lay.EQ]]
    toks = [0]
    for b in bad:
        toks += [3, *b]
        assert BG.forced(lay, toks)[-1] == lay.ERR, b
        toks.append(lay.ERR)
    check(net, lay, toks)
    t, out, ans = solve(lay, 1, "mul", int("1" * BG.NJ))        # NJ multiplier digits: still a call
    assert ans == "1" * BG.NJ


def test_sessions(big):
    net, lay = big
    rng = np.random.default_rng(0)
    fired = silent = 0
    for s in range(8):
        toks = BG.session(lay, rng, n_calls=int(rng.integers(3, 8)), nd=10)
        a, b = check(net, lay, toks)
        fired, silent = fired + a, silent + b
    assert fired > 500 and silent > 200


def test_unfollowed(big):
    """Transcripts that do not follow the forced tokens: the net reads what is there, as the spec does."""
    net, lay = big
    rng = np.random.default_rng(4)
    vocab = list(range(1, 12)) + lay.digits + lay.carries
    for s in range(6):
        toks = BG.session(lay, rng, n_calls=4, nd=6, follow=False)
        k = len(toks) // 2
        toks = toks[:k] + [int(x) for x in rng.choice(vocab, 30)] + toks[k:]
        check(net, lay, toks)
    t, out, _ = solve(lay, 345, "mul", 67)
    noisy = list(t)
    for p in range(len(t) - len(out), len(t)):
        if rng.random() < 0.2:
            noisy[p] = int(rng.choice(vocab))
    check(net, lay, noisy)


def test_divmod10():
    """The carry and digit of every step value s in 0 .. 99 (the net's nine threshold bits)."""
    for s in range(100):
        cv = sum(max(s - 10 * t + 1, 0) - max(s - 10 * t, 0) for t in range(1, 10))
        assert (cv, s - 10 * cv) == divmod(s, 10)


def test_decoder(big):
    net, lay = big
    toks = BG.session(lay, np.random.default_rng(1), n_calls=3, nd=5)
    from tfs import net as N
    a = BG.operand(np.random.default_rng(2), 40)
    toks = toks + BG.run(lay, [5, *lay.call(a, "mul", 987)])[0]
    assert len(toks) > 300                 # past the fast decoder's first cache size
    f = net.forward(toks)
    for d in (net.decoder(), N.Decoder(net)):     # the preallocated caches, and tfs/net.py's own decoder
        for p, t in enumerate(toks):
            code, fire, notfire = d.step(t)
            assert np.array_equal(code, f["code"][p]) and fire == f["fire"][p] and notfire == f["notfire"][p]
        assert not d.inexact


# ------------------------------------------------------------------ in a merged model, beside the filesystem

SMALL = [V0, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


@pytest.fixture(scope="module", params=["fresh", "added"])
def merged(tmp_path_factory, request):
    """fresh: one merge with both tools (blocks: big, fs); added: this tool added to a filesystem-merged step
    (blocks: fs, big; the filesystem's ids unchanged)."""
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("big_merge")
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
        M.merge(src, out, log=lambda s: None, tools=["big", "fs"])
        return src, out
    mid = d / "fs" / "step_00002"
    M.merge(src, mid, log=lambda s: None)
    M.merge(mid, out, log=lambda s: None, tools=["big"])
    return mid, out


def test_merge_exact(merged):
    import json
    from tfs import merge as M
    from tfs import ref
    src, out = merged
    assert M.check(src, out, k=4) > 0
    m = json.loads((out / "tools.json").read_text())
    los = sorted((t["kind"], t["lo"]) for t in m["tools"])
    assert los in ([("big", V0), ("fs", V0 + BG.S)], [("big", V0 + ref.S), ("fs", V0)])


def test_merged_silent_and_forced(merged):
    """Where every tool is silent: the base's logits on every token a model writes, B nb lower on the reserved ones.
    Where one fires: the composite spec's token is the argmax by more than B."""
    from tern import intref as R
    from tfs import model as FM
    _, out = merged
    m = FM.ToolModel(out)
    ts = m.tools
    toks = BG.mixed_session(ts, np.random.default_rng(3), n_calls=10)[:400]
    want = ts.forced(toks)
    d = m.decoder(tmax=len(toks))
    res = ts.M == -1
    n_forced = {"fs": 0, "big": 0}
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
    assert n_forced["fs"] > 5 and n_forced["big"] > 50


def test_quoted_call(merged, tmp_path):
    """A stored text holding a call: read back, the filesystem copies it, this tool fires at the copied eq too but the
    arbiter keeps it out, and after the copy it stays silent (the position after the eq is not <|big_row|>)."""
    from tfs import disk
    from tfs import model as FM
    _, out = merged
    m = FM.ToolModel(out)
    fs, bg = m.tools.get("fs").lay, m.tools.get("big").lay
    body = (bg.CALL, bg.digits[1], bg.ADD, bg.digits[2], bg.EQ, bg.digits[7])
    img = tmp_path / "q.tfs"
    disk.save(img, fs.v0, [((5,), body)])
    d = m.decoder(mount=img)
    lg = d.feed([0, *d.mount.prefix, fs.READ, 5, fs.END])
    got = []
    for _ in range(len(body) + 1):
        t = int(np.argmax(lg))
        got.append(t)
        lg = d.step(t)
        if t == bg.EQ:
            assert d.outs["big"][1] == 1 and d.outs["fs"][1] == 1       # both fire; the filesystem wins
    assert got == [fs.DATA, *body]
    assert int(np.argmax(lg)) == fs.DONE
    d.step(fs.DONE)
    for t in (3, 4, 5):
        d.step(t)
        assert d.outs["big"][1] == 0
