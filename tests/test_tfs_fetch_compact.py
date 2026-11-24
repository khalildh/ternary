"""Fetch v3 page compaction and KV eviction (docs/tfs_fetch_compact.md). The compact net (fetch3_net.tern with
compaction) against its spec: after a body's <|fetch_done|> it forces <|pc_url|> URL <|pc_links|> (<|ln_k|> URL_k)*
<|pc_text|> TEXT <|pc_end|>, the text the page's text tokens in order (copied by rank), the table the links resolved;
a follow reads the table. The mask allows the table's links only; the navigation guarantee holds (the leaking
decoder). Eviction: the nets with the raw regions evicted give the same outputs at every later position as without
(the decoders' check mode asserts it per step), the base model then sees the compact view; a merge grows a fetch v3
block in place; the echo span; the self-call runtime's tail answers.

Every network access here is to 127.0.0.1 (servers started by the tests: allow_private and resolve are test-only)."""

import numpy as np
import pytest

from tfs import fetch2 as F2
from tfs import fetch2_fuzz as F2Z
from tfs import fetch3 as F3
from tfs import fetch3_fuzz as FZ
from tfs import fetch_compact as FC

LO3, LO2, FLO, V = 511, 449, 395, 596
WORDS = [(w, 100 + i) for i, w in enumerate(FZ.WORDS)]
ALLOW = F2Z.LIVE_ALLOW
STARTS = ["https://wx.test/", "https://wx.test/a/b?c=d/e"]


def layout(compact=True):
    return F3.Layout(LO3, LO2, FLO, WORDS, compact=compact)


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    d = tmp_path_factory.mktemp("fetch_compact")
    out = F3.export(d / "net", layout(), V, ALLOW, "force", (), 1024)
    assert "10 code bits" in out and "compact true" in out
    F3.export(d / "mask", layout(), V, ALLOW, "mask", STARTS, 1024)
    F3.export(d / "plain", layout(False), V - 4, ALLOW, "force", (), 1024)
    return d


def run(lay, url, pages, follows=()):
    """A call to url, then follows; pages: the responses' bodies in order. (tokens, tapes, forced, spec)."""
    rs = [FZ.ok(b) for b in pages]
    sp = F3.Spec(lay, ALLOW, lambda *a: rs.pop(0) if rs else ([], F2.CFAIL))
    toks, forced, tapes = [], [], []

    def emit(t):
        toks.append(t)
        forced.append(sp.feed(t))
        if t == lay.SEND:
            tapes.append((len(toks) - 1, list(sp.r)))
    for ts in [[0, 7, *lay.call(url)]] + [[lay.FOLLOW, lay.LN[k - 1]] for k in follows]:
        for t in ts:
            emit(t)
            while forced[-1] is not None:
                emit(forced[-1])
    return toks, tapes, forced, sp


def test_spec_block():
    """The block's layout: the page's URL without its fragment, the links resolved, the text tokens in order."""
    lay = layout()
    body = b"<h1>Cities</h1><a href=\"oslo\">oslo</a> and <a href='/x'>x</a>"
    toks, _, forced, sp = run(lay, "https://wx.test/r/i#top", [body])
    p, blk = sp.blocks[-1]
    assert toks[p] == lay.f.DONE and toks[p + 1:p + 1 + len(blk)] == blk and toks[-1] == lay.PCE
    u = blk.index(lay.PCL)
    assert lay.url_text(blk[1:u]) == "https://wx.test/r/i"
    t = blk.index(lay.PCT)
    assert lay.page_text(blk[t + 1:-1]) == "\n# Cities\n[1]oslo and [2]x"
    assert blk[u + 1] == lay.LN[0] and sp.tab[1][1] == "https://wx.test/r/oslo" and sp.tab[2][1] == "https://wx.test/x"
    assert FZ.load  # (the fuzz's loader reads the compact flag from layout.json)


def test_net_cases(nets):
    n, bad = FZ.cases(nets / "net", log=lambda s: None)
    assert n == len(FZ.CASES) and bad == 0


def test_follow_from_the_table(nets):
    """Follows read the table: link 2 then (on the next page) link 1; the requests are the spec's; a link number the
    table does not have, and a follow after a failed page, are <|fetch_err|>."""
    lay = layout()
    net = F3.Fetch3Net(nets / "net", lay, V)
    pages = [b"<a href=\"a\">a</a><a href='/b/c'>b</a>", b"<p>x <a href=\"d\">d</a></p>", b"z"]
    toks, tapes, forced, sp = run(lay, "https://wx.test/", pages, follows=[2, 1, 5])
    assert [u for _, u in sp.follows] == ["https://wx.test/b/c", "https://wx.test/b/d"]
    assert forced[-1] is None and toks[-1] == lay.f.ERR
    r = FZ.check(net, lay, toks, tapes, forced)
    assert r["bad"] == [] and r["inexact"] == []


def test_relative_link_under_a_query(nets):
    """Regression: the directory of a relative link is the page URL's up to its last '/' before any '?' (the net's
    '?' count used to alias a list that grew after it was read, so every '?' in the URL counted)."""
    for d, lay, v in ((nets / "net", layout(), V), (nets / "plain", layout(False), V - 4)):
        net = F3.Fetch3Net(d, lay, v)
        toks, tapes, forced, sp = run(lay, "https://wx.test/a/b?c=d/e", [b"<a href=\"z\">z</a>", b"ok"], [1])
        assert sp.follows == [(1, "https://wx.test/a/z")]
        r = FZ.check(net, lay, toks, tapes, forced)
        assert r["bad"] == [] and r["inexact"] == []


@pytest.fixture(scope="module")
def nets48(tmp_path_factory):
    d = tmp_path_factory.mktemp("fetch_compact48")
    F3.export(d / "c", layout(), V, ALLOW, "force", (), 48)
    F3.export(d / "p", layout(False), V - 4, ALLOW, "force", (), 48)
    return d


def test_paged_href_follow(nets48):
    """A 48-position page whose hrefs are split by page breaks: every link is still a link (measured in tape bytes),
    the model resumes to the end, and a follow of each split link requests its URL: net = spec at every position,
    with compaction (the table) and without (the href read from the tape)."""
    body = b"<h1>w</h1>" + b"".join(b"<a href=\"c%d/oslo\">oslo</a>" % i for i in range(6))
    for name, lay, v in (("c", layout(), V), ("p", layout(False), V - 4)):
        net = F3.Fetch3Net(nets48 / name, lay, v)
        for k in (2, 4):
            rs = [FZ.ok(body), FZ.ok(b"x")]
            sp = F3.Spec(lay, ALLOW, lambda *a: rs.pop(0) if rs else ([], F2.CFAIL), 48)
            toks, forced, tapes = [], [], []

            def emit(t):
                toks.append(t)
                forced.append(sp.feed(t))
                if t == lay.SEND:
                    tapes.append((len(toks) - 1, list(sp.r)))

            def put(ts):
                for t in ts:
                    emit(t)
                    while forced[-1] is not None:
                        emit(forced[-1])
            put([0, 7, *lay.f.call("https://wx.test/")])
            breaks = 0
            while toks[-1] == lay.f.CUT:
                breaks += 1
                put([lay.NEXT])
            assert breaks >= 2
            put([lay.FOLLOW, lay.LN[k - 1]])
            assert sp.follows == [(k, f"https://wx.test/c{k - 1}/oslo")], (name, sp.follows)
            r = FZ.check(net, lay, toks, tapes, forced)
            assert r["bad"] == [] and r["inexact"] == [], (name, r["bad"][:3], r["inexact"][:3])


def test_sessions(nets):
    tot, fail = FZ.run(nets / "net", sessions=4, seed=3, mask_dir=nets / "mask", n_act=5, log=lambda s: None)
    assert fail is None and tot["bad"] == 0 and tot["inexact"] == 0 and tot["mask_bad"] == 0
    assert tot["kinds"].get("<|pc_end|>", 0) > 0


def test_navigation_guarantee(nets):
    r = FZ.adversary(nets / "net", nets / "mask", sessions=2, seed=1, steps=1500)
    assert r["requests"] > 0 and r["forced_lost"] == 0 and r["secret"] == 0
    assert r["calls"] == r["calls_start"] and r["follows"] == r["follows_linked"] and r["follows"] > 0


def test_regions():
    """The evicted region: forced positions after the call's <|fetch_end|> through the <|fetch_done|>; the nets keep
    the markers, the base view drops them all and keeps the call and the block."""
    lay = layout()
    toks, _, forced, sp = run(lay, "https://wx.test/", [b"<p>oslo</p>"])
    fz = [False] + [f is not None for f in forced[:-1]]
    (R, Rn), = FC.regions(lay, toks, fz)
    e = toks.index(lay.f.END)
    assert R[0] == e + 1 and toks[R[-1]] == lay.f.DONE and toks[R[-1] + 1] == lay.PCU
    assert set(Rn) < set(R) and all(toks[q] in lay.mk for q in set(R) - set(Rn))
    v, = FC.base_view(lay, toks, fz)
    assert v[:e + 1] == toks[:e + 1] and v[e + 1] == lay.PCU and v[-1] == lay.PCE


def test_net_eviction(nets):
    """The force and mask nets' decoders with each page's region evicted after its block (check mode on) against
    decoders without: every output at every position equal; the evicted rows gone from the caches."""
    from tfs.tools import MaskCircuit
    lay = layout()
    net = F3.Fetch3Net(nets / "net", lay, V)
    mnet = MaskCircuit(nets / "mask", F3.features(lay), V)
    pages = [b"<h1>w</h1><a href=\"c/oslo\">oslo</a> <a href='/more'>list</a>", b"<p>oslo is rainy</p>",
             b"<a href=\"x\">x</a>"]
    toks, tapes, forced, sp = run(lay, "https://wx.test/", pages, follows=[1, 1])
    fz = [False] + [f is not None for f in forced[:-1]]
    regs = {}
    for R, Rn in FC.regions(lay, toks, fz):
        regs[max(i for i, t in enumerate(toks) if t == lay.PCE and i > R[-1])] = Rn
    a, b = net.decoder(), net.decoder()
    ma, mb = mnet.decoder(), mnet.decoder()
    a.check = ma.check = True
    tp = dict(tapes)
    for p, t in enumerate(toks):
        if p in regs:
            assert a.evict(regs[p]) > 0 and ma.evict(regs[p]) > 0
        oa, ob = a.step(t), b.step(t)
        assert np.array_equal(oa[0], ob[0]) and oa[1:] == ob[1:], p
        ca, cb = ma.step(t), mb.step(t)
        assert mnet.mask(ma.cols[-1])[1] == mnet.mask(mb.cols[-1])[1]
        assert np.array_equal(mnet.mask(ma.cols[-1])[0], mnet.mask(mb.cols[-1])[0])
        if p in tp:
            net.page(a, tp[p])
            net.page(b, tp[p])
    assert a.nk < b.nk and a.ev_checked > 0 and a.kv_bytes() < b.kv_bytes()


def test_echo_span():
    from tfs import tools as TL
    t = F3.Fetch3Tool(LO3, V, allow=ALLOW, fetch_lo=FLO, fetch2_lo=LO2, compact=True)
    sp, = TL.spans_of(t)
    assert sp.opens == {t.lay.PCT} and sp.closes == {t.lay.PCE} and sp.quotes
    assert TL.spans_of(F3.Fetch3Tool(LO3, V - 4, allow=ALLOW, fetch_lo=FLO, fetch2_lo=LO2)) is None
    assert TL.spans_of(F3.Fetch3MaskTool(LO3, V, allow=ALLOW, fetch_lo=FLO, fetch2_lo=LO2, compact=True)) is None
    assert set(t.reserved()) >= {t.lay.PCU, t.lay.PCL, t.lay.PCT, t.lay.PCE}


SMALL = [200, 32, 2, 2, 6, 4, 2, 20]


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    """A small hybrid merged with fetch, fs, fetch2, fetch3 (plain), then grown to compaction with the ask tool."""
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("fetch_compact_merge")
    rng = np.random.default_rng(0)
    c = IH.Cfg(*SMALL)
    Vs, D, NL, H, Fd = SMALL[:5]
    parts = [rng.normal(0, 0.05, Vs * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * Fd * D),
                  rng.normal(0, 0.02, Fd * Fd * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    tr = IH.Trainer(c, IH.from_float(c, np.concatenate(parts).astype(np.float32)), seed=0, steps=20, warmup=2)
    w = rng.integers(0, Vs, (c.N + 1,))
    tr.step(w[:-1], w[1:])
    src = d / "run" / "step_00001"
    G.save_trainer(tr, src)
    v3 = d / "v3" / "step_00001"
    M.merge(src, v3, log=lambda s: None, tools=["fetch", "fs", "fetch2", "fetch3"],
            configs={"fetch": {"allow": "https://wx.test"},
                     "fetch2": {"allow": "https://wx.test", "words": [["oslo", 7], ["rainy", 8]]},
                     "fetch3": {"allow": "https://wx.test", "starts": ["https://wx.test/"]}})
    out = d / "c" / "step_00001"
    M.merge(v3, out, log=lambda s: None, tools=["ask"], configs={"fetch3": {"compact": True}})
    assert M.check(v3, out, k=2) > 0
    return v3, out


def test_merged_grow(merged):
    import json
    v3, out = merged
    a, b = (json.loads((p / "tools.json").read_text()) for p in (v3, out))
    f3a = next(e for e in a["tools"] if e["kind"] == "fetch3")
    f3b = next(e for e in b["tools"] if e["kind"] == "fetch3")
    assert f3b["lo"] == f3a["lo"] and f3b["S"] == f3a["S"] + 4 and f3b["compact"]
    assert b["V"] == a["V"] + 4 + next(e["S"] for e in b["tools"] if e["kind"] == "ask")


class Pages:
    """A site for tfs/fetch3_sft.py's Web: fixed bodies by path."""

    def __init__(self, bodies):
        self.bodies = bodies

    def response(self, path):
        b = self.bodies.get(path)
        if b is None:
            return b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"
        return b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(b) + b


def test_merged_eviction(merged):
    """Through the merged decoder and the runtime (a local server): a call, a follow; with eviction (check mode) and
    without, every tool's output and mask equal at every position, the forced tokens equal, the base logits equal
    until the first eviction; then the base model's cache holds fewer positions than the context."""
    from tfs import fetch2_rt as FR2
    from tfs import fetch3_rt as FR3
    from tfs import fetch3_sft as S3
    from tfs import model as FM
    _, out = merged
    m = FM.ToolModel(out)
    lay = m.tools.get("fetch3").lay
    web = S3.Web()
    web.site = Pages({"/": b"<h1>x</h1><a href=\"c/oslo\">oslo</a>", "/c/oslo": b"<p>oslo is rainy</p>"})
    try:
        pipe = FR2.Pipe(["https://wx.test"], allow_private=True, resolve={"wx.test:443": ("127.0.0.1", web.port)})
        pager = FR3.enable(m, ["https://wx.test"], pipe, starts=["https://wx.test/"])
        da, db = m.decoder(tmax=1500, evict=True, check=True), m.decoder(tmax=1500)
        da.fetch = db.fetch = pager

        def step(t):
            ga, gb = da.step(t), db.step(t)
            assert all(np.array_equal(da.outs[k][0], db.outs[k][0]) and da.outs[k][1] == db.outs[k][1]
                       for k in db.outs)
            assert all(np.array_equal(da.masks[k][0], db.masks[k][0]) and da.masks[k][1] == db.masks[k][1]
                       for k in db.masks)
            if not da.evictions:
                assert np.array_equal(da.last[0], db.last[0])
            return ga, gb
        for item in ([0, 9, *lay.f.call("https://wx.test/")], [lay.FOLLOW, lay.LN[0]]):
            for t in item:
                ga, gb = step(t)
            for _ in range(1500):
                if not da._fired:
                    break
                assert int(np.argmax(ga)) == int(np.argmax(gb))
                ga, gb = step(int(np.argmax(ga)))
        assert len(da.evictions) == 2 and da.toks == db.toks and da.toks[-1] == lay.PCE
        assert da.base.pos < db.base.pos == len(db.toks)
        assert [x["url"] for x in da.fetched] == ["https://wx.test/", "https://wx.test/c/oslo"]
        assert sum(getattr(d, "ev_checked", 0) for d in da.decs) > 0
    finally:
        web.close()


