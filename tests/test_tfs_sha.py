"""The SHA-256 tool in a merged model (docs/wire_sha256.md "Calling it from a model"): its tfs/tools.py entry beside
the filesystem and the echo, the quoted-call guard (a <|sha|> ... <|sha_go|> copied by the filesystem does not start
the tool: it is silent after the copier's close), the digest declared as the echo's span, the SFT turns, the merge
(the old tokens' logits bit for bit, the code width grown) and the display rendering.

At every position the composed nets force exactly the composite spec's token or are silent (code and fire exactly 0);
the spec (tfs/sha_tool.py) is checked against hashlib in tests/test_wire_sha256.py."""

import hashlib

import numpy as np
import pytest

from tfs import echo as EC
from tfs import sha_tool as SH
from tfs import tools as TL

V0 = 70


@pytest.fixture(scope="module")
def ts(tmp_path_factory):
    """fs, sha and the echo in one toolset, nets exported and loaded (no hybrid)."""
    d = tmp_path_factory.mktemp("sha_tools")
    plan = TL.Toolset.plan(V0, ["fs", "sha", "echo"])
    plan.export(d, log=lambda s: None)
    return TL.Toolset.load(d)


def run(ts, toks):
    """(composite spec per position, composed (token or None) per position)."""
    want = ts.forced(toks)
    outs = [t.net.forward(toks) for t in ts.tools]
    got = []
    for p in range(len(toks)):
        g = ts.arbitrate([(o["code"][p], o["fire"][p]) for o in outs])
        fire = sum(f for _, f in g)
        code = sum(c for c, _ in g)
        assert fire in (0, 1)
        if fire == 0:
            assert not np.any(code), f"position {p}: code without a fire"
            got.append(None)
        else:
            got.append(int(sum(1 << b for b in range(len(code)) if code[b] > 0)))
    return want, got


class Session:
    """A transcript with every forced token followed (the composite spec), unless written with emit()."""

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


def test_entry(ts):
    sh, fs, el = ts.get("sha"), ts.get("fs"), ts.get("echo")
    kinds = [t.kind for t in ts.tools]
    assert kinds.index("echo") < kinds.index("fs") < kinds.index("sha")     # after the filesystem in priority
    assert sh.S == SH.S == 261 and ts.V == V0 + 139 + 261 + 3
    assert ts.nb == (ts.V - 1).bit_length() == 9
    assert set(sh.reserved()) == {sh.lay.ANS, sh.lay.DONE, sh.lay.ERR}
    assert all(ts.M[t] == -1 for t in sh.reserved()) and ts.M[sh.lay.CALL] == 0 and ts.M[sh.lay.lo] == 0
    sp = TL.spans_of(sh, kinds)
    assert len(sp) == 1 and sp[0].opens == {sh.lay.ANS} and sp[0].closes == {sh.lay.DONE}
    assert sp[0].breaks == {sh.lay.CALL, sh.lay.GO, sh.lay.ERR} and not sp[0].quotes
    assert el.lay.RES not in sh.reserved() and fs.lo == V0


def test_spec_guard():
    """The spec alone: a call followed by anything but its forced bytes is dropped at the first non-byte."""
    lay = SH.Layout(V0)
    toks, out = SH.run(lay, [0, *lay.call(b"abc")])
    assert SH.digest_of(lay, out) == hashlib.sha256(b"abc").hexdigest()
    assert SH.forced(lay, toks) == [SH.step(lay, toks[:p + 1]) for p in range(len(toks))]
    q = [0, 5, *lay.call(b"hi"), lay.lo + 1, 12, lay.lo + 3, 6]       # 12: the copier's close after the copied go
    f = SH.forced(lay, q)
    assert f[q.index(lay.GO)] is not None and all(x is None for x in f[q.index(12):])
    # a non-byte at e + 1 + E that is not <|sha_ans|> (E bytes after a quoted go, then the close)
    call = lay.call(b"")
    q2 = [0, *call] + [lay.lo + 5] * SH.BLK + [12, lay.lo + 6, lay.lo + 7]
    assert all(x is None for x in SH.forced(lay, q2)[len(call) + 1 + SH.BLK:])


def test_net_guard(ts):
    """The net alone against the spec on the guard's transcripts (every position, every hard read exact)."""
    sh = ts.get("sha")
    net, lay = sh.net, sh.lay
    call = lay.call(b"")
    for q in ([0, 5, *lay.call(b"hi"), lay.lo + 1, lay.lo + 2, 12, lay.lo + 3, lay.lo + 4, 6, 7],
              [0, *call] + [lay.lo + 5] * SH.BLK + [12] + [lay.lo + 6] * 5):
        want = SH.forced(lay, q)
        f = net.forward(q)
        for p, w in enumerate(want):
            if w is None:
                assert int(f["fire"][p]) == 0 and not f["code"][p].any(), f"position {p}: not silent"
            else:
                assert int(f["fire"][p]) == 1 and net.decode_code(f["code"][p]) == w, f"position {p}"
        for h in net.heads:
            assert f["exact"][h.name].all(), f"head {h.name}: an inexact read"


def test_quoted_by_the_filesystem(ts):
    """A stored text that holds a call (written without its response: the write's text is closed at the go), read
    back: the filesystem's copy wins at the copied go (the arbiter) and the tool is silent after <|fs_done|> (the
    guard), so the reply goes on as the model's. A live call after that: the digest, echoed by <|result|>."""
    fs, sh, el = (ts.get(k).lay for k in ("fs", "sha", "echo"))
    s = Session(ts)
    s.put([9, fs.WRITE, 5, fs.TEXT, *sh.call(b"hi")[:-1]])
    s.emit(sh.GO)                                    # the tool would force a row byte here: the text is closed instead
    s.put([fs.END])                                  # (the write acknowledged)
    s.put([fs.READ, 5, fs.END])
    k = len(s.toks)
    assert s.toks[k - 4:] == [sh.lo + ord("h"), sh.lo + ord("i"), sh.GO, fs.DONE]   # the copy
    s.put([9, 10])
    k2 = len(s.toks)
    s.put([el.RES])                                  # the read's text echoed: the quoted call copied once more
    assert s.toks[k2:] == [el.RES, sh.CALL, sh.lo + ord("h"), sh.lo + ord("i"), sh.GO, el.END]
    n = len(s.toks)
    s.put([11, *sh.call(b"abc"), el.RES, 12])
    want, got = run(ts, s.toks)
    assert want == got
    assert all(w is None for w in want[k - 1:k2]) and want[n - 1] is None    # silent after each copier's close
    resp = s.toks[n + 1 + len(sh.call(b"abc")):]
    assert len([t for t in resp if sh.is_byte(t)]) >= SH.BLK
    a = resp.index(sh.ANS)
    dig = resp[a + 1:a + 33]
    assert bytes(sh.byte(t) for t in dig) == hashlib.sha256(b"abc").digest() and resp[a + 33] == sh.DONE
    r = resp.index(el.RES)
    assert resp[r + 1:r + 34] == dig + [el.END]      # the echo: the digest, never the rows


def test_echo_after_error(ts):
    sh, el = ts.get("sha").lay, ts.get("echo").lay
    s = Session(ts)
    s.put([sh.CALL, sh.lo + 1, 7, sh.GO])
    assert s.toks[-1] == sh.ERR
    s.put([el.RES])
    assert s.toks[-1] == el.NONE


def test_sft_turns(tmp_path):
    """The SFT turn: every forced token the composite spec's and mask 0; the restatement echoes the true digest."""
    from tfs import sft
    from tfs import sha_sft as SS
    plan = TL.Toolset.plan(V0, ["fs", "sha", "echo"])
    lay, elay = plan.get("sha").lay, plan.get("echo").lay
    enc = lambda s: [1 + (sum(map(ord, w)) % 40) for w in s.split()]       # a stand-in word encoder (ids < V0)
    tm = {"user": 41, "assistant": 42, "end": 43}
    rng = np.random.default_rng(3)
    for _ in range(3):
        msg = SS.message(rng, ["paris", "tea"])
        assert 1 <= len(msg) <= SS.MAXLEN and msg.isascii()
        u, r, m = SS.turn(lay, enc, tm, msg, elay)
        toks = [0, *u, *r]
        mask = [0] * (1 + len(u)) + m
        want = plan.forced(toks)
        for p in range(len(toks) - 1):
            if want[p] is not None:
                assert toks[p + 1] == want[p] and mask[p + 1] == 0
        assert SS.answer_of(enc, elay, r) == tuple(lay.lo + b for b in hashlib.sha256(msg).digest())
        assert r[:len(msg) + 2] == lay.call(msg) and all(mask[1 + len(u) + i] == 1 for i in range(len(msg) + 2))


def test_render():
    lay = SH.Layout(V0)
    toks, out = SH.run(lay, [0, *lay.call(b"abc")])
    names = lambda ids: " ".join(f"t{x}" for x in ids)
    txt = SH.render(lay, toks[1:] + [3], names)
    assert txt == ('t326 "abc" <|sha_go|> [816 rows] t328 ' + hashlib.sha256(b"abc").hexdigest() + " t329 t3")
    assert SH.render(lay, [lay.lo + 0xba, lay.lo + 0x78], names) == "ba78"


SMALL = [V0, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("sha_merge")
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
    mid = d / "fs" / "step_00002"
    M.merge(src, mid, log=lambda s: None, tools=["fs", "echo"])
    out = d / "sha" / "step_00002"
    M.merge(mid, out, log=lambda s: None, tools=["sha"])
    return mid, out


def test_merged_silent_and_forced(merged):
    """sha added to a step with the filesystem and the echo: V 212 -> 473 (code width 8 -> 9 bits: the other nets
    exported again), the old tokens' logits bit for bit; where no tool fires every token a model may write has the
    base logit and every reserved token is B nb lower; where one fires the composite spec's token is the argmax by
    more than B (a live call, its echo, a call quoted by the filesystem)."""
    from tern import intref as R
    from tfs import merge as M
    from tfs import model as FM
    mid, out = merged
    assert M.check(mid, out, k=3) > 0
    m = FM.ToolModel(out)
    ts = m.tools
    assert ts.V == V0 + 139 + 3 + 261 and ts.nb == 9
    fs, sh, el = (ts.get(k).lay for k in ("fs", "sha", "echo"))
    s = Session(ts)
    s.put([9, fs.WRITE, 5, fs.TEXT, *sh.call(b"x")[:-1]])
    s.emit(sh.GO)
    s.put([fs.END])                                  # (the write acknowledged)
    s.put([fs.READ, 5, fs.END, 9, *sh.call(b"hello"), el.RES, 4])
    toks = s.toks
    want = ts.forced(toks)
    d = m.decoder(tmax=len(toks))
    res = ts.M == -1
    n = {"fs": 0, "sha": 0, "echo": 0}
    for p, t in enumerate(toks):
        lg = d.step(t)
        base = d.last[0]
        if want[p] is None:
            assert all(f == 0 for _, f in d.outs.values()), f"position {p}"
            assert np.array_equal(lg[~res], base[~res])
            assert np.array_equal(lg[res], R.sat(base[res] - TL.B * ts.nb, 32))
        elif p != toks.index(sh.GO):                 # (the overridden row byte: the transcript closed the text)
            assert int(np.argmax(lg)) == want[p]
            assert np.sort(lg)[-1] - np.sort(lg)[-2] > TL.B
            n[next(k for k, (_, f) in d.outs.items() if f)] += 1
    assert n["sha"] == SH.response_len(5) and n["echo"] == 33 and n["fs"] > 3
    r = len(toks) - 1 - toks[::-1].index(el.RES)
    assert bytes(sh.byte(x) for x in toks[r + 1:r + 33]) == hashlib.sha256(b"hello").digest()
