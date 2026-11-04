"""Fetch v3 (docs/tfs_fetch3.md): a text-mode browser in the weights. The net (examples/wire/fetch3_net.tern) against
its spec (tfs/fetch3.py) on hand-made pages (links of every kind, quoted '>', comments, script / style, entities,
headings, block tags) and random sessions (start calls, follows, page resumes, adversarial HTML in every framing): it
forces exactly the spec's token or is silent, and every read used is exact. Paging (a small page: <|h_more|>, the
offset, <|next|>), the mask part against MaskSpec, the navigation guarantee (a decoder that tries to leak a secret in
a query string gets only start points and links of served pages), link resolution, and the merged model: a merge that
widens the code from 9 to 10 bits keeps the old tokens' logits and the filesystem's behaviour, and a follow through
the merged decoder and the runtime sends exactly the spec's requests.

Every network access here is to 127.0.0.1 (servers started by the tests: allow_private and resolve are test-only)."""

import numpy as np
import pytest

from tfs import fetch2 as F2
from tfs import fetch2_fuzz as F2Z
from tfs import fetch3 as F3
from tfs import fetch3_fuzz as FZ

LO3, LO2, FLO, V = 511, 449, 395, 592
WORDS = [(w, 100 + i) for i, w in enumerate(FZ.WORDS)]
ALLOW = F2Z.LIVE_ALLOW
STARTS = ["https://wx.test/", "http://127.0.0.1:8000/", "https://wx.test/a/b", "https://wx.test/Main_Page"]


def layout():
    return F3.Layout(LO3, LO2, FLO, WORDS)


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    lay = layout()
    d = tmp_path_factory.mktemp("fetch3")
    out = F3.export(d / "net", lay, V, ALLOW, "force", (), 1024)
    assert "10 code bits" in out and "attention heads" in out
    F3.export(d / "net48", lay, V, ALLOW, "force", (), 48)
    F3.export(d / "mask", lay, V, ALLOW, "mask", STARTS, 1024)
    return d


def test_resolve():
    r = F3.resolve
    assert r("https://wx.test/a/b", "c") == "https://wx.test/a/c"
    assert r("https://wx.test/a/b/", "c") == "https://wx.test/a/b/c"
    assert r("https://wx.test", "c") == "https://wx.test/c"
    assert r("https://wx.test/a/b", "/c") == "https://wx.test/c"
    assert r("http://127.0.0.1:8000/a", "/c") == "http://127.0.0.1:8000/c"
    assert r("https://wx.test/a", "http://x.y/z") == "http://x.y/z"
    assert r("https://wx.test/a/b?c=d/e", "z") == "https://wx.test/a/z"
    assert r("https://wx.test/a", "//evil.test/x") is None
    assert r("https://wx.test/a/b", "../c") == "https://wx.test/a/../c"     # dot segments pass through
    assert r("https://wx.test/A/B#x/y", "C%2Fd") == "https://wx.test/A/C%2Fd"   # the page's fragment dropped
    assert r("https://wx.test#x", "c") == "https://wx.test/c"


def test_spec_cases():
    lay = layout()
    for name, url, body, text, links in FZ.CASES:
        toks, tapes, forced, sp = FZ.run_case(lay, ALLOW, url, body)
        h = max(i for i, t in enumerate(toks) if t == lay.HEND)
        assert lay.page_text(toks[h + 1:]) == text, name
        assert [sp.links[q] for q in sorted(sp.links)] == links, name


def test_net_cases(nets):
    n, bad = FZ.cases(nets / "net", log=lambda s: None)
    assert n == len(FZ.CASES) and bad == 0


def encoded_call(lay, enc):
    """One call answered by a page with a Content-Encoding header: (tokens, tapes, forced)."""
    rs = [F2Z.encoded(enc, b"<p>oslo</p>")]
    tapes = []
    sp = F3.Spec(lay, ALLOW, lambda *a: rs.pop(0) if rs else ([], F2.CFAIL))
    toks, forced = [], []
    for t in [0, 7, *lay.f.call("https://wx.test/g")]:
        toks.append(t)
        forced.append(sp.feed(t))
    while forced[-1] is not None:
        toks.append(forced[-1])
        forced.append(sp.feed(toks[-1]))
        if toks[-1] == lay.SEND:
            tapes.append((len(toks) - 1, list(sp.r)))
    return toks, tapes, forced


def test_encoding_refused(nets):
    """v2's rule in v3: a compressed page is <|fetch_fail|> right after its head; identity is read."""
    lay = layout()
    net = F3.Fetch3Net(nets / "net", lay, V)
    for enc, fails in [(b"Content-Encoding: gzip", True), (b"content-encoding: br", True),
                       (b"Content-Encoding: identity", False)]:
        toks, tapes, forced = encoded_call(lay, enc)
        assert (forced[toks.index(lay.HEND)] == lay.f.FAIL) == fails, enc
        r = FZ.check(net, lay, toks, tapes, forced)
        assert not r["bad"] and not r["inexact"], (enc, r["bad"][:3], r["inexact"][:3])


def test_sessions(nets):
    tot, fail = FZ.run(nets / "net", sessions=4, seed=3, mask_dir=nets / "mask", n_act=6, log=lambda s: None)
    assert fail is None and tot["bad"] == 0 and tot["inexact"] == 0 and tot["mask_bad"] == 0
    assert tot["forced"] > 1000 and tot["mask_active"] > 0


def test_paging(nets):
    """A page longer than the segment: <|h_more|>, three offset digits, <|fetch_cut|>; <|next|> resumes on the same
    tape; the segments' text is the unpaged page's, and the net forces every token."""
    lay = layout()
    body = b"<h1>weather</h1>" + b" ".join(b"<a href=\"c%d\">oslo</a>" % i for i in range(12))
    toks1, _, _, sp1 = FZ.run_case(lay, ALLOW, "https://wx.test/", body)
    toks, tapes, forced, sp = FZ.run_case(lay, ALLOW, "https://wx.test/", body, page=48)
    assert forced[-1] is None and toks[-1] == lay.f.CUT and lay.MORE in toks
    while True:                                        # resume until the page is done
        for t in [lay.NEXT]:
            toks.append(t)
            forced.append(sp.feed(t))
        while forced[-1] is not None:
            t = forced[-1]
            toks.append(t)
            forced.append(sp.feed(t))
        if toks[-1] == lay.f.DONE:
            break
        assert toks[-1] == lay.f.CUT
    keep = [t for i, t in enumerate(toks) if i > toks.index(lay.HEND) and t not in (lay.MORE, lay.NEXT, lay.f.CUT)
            and t not in lay.pg_of]
    h1 = toks1.index(lay.HEND)
    assert lay.page_text(keep) == lay.page_text(toks1[h1 + 1:])
    assert sorted(sp.links.values()) == sorted(sp1.links.values())
    net = F3.Fetch3Net(nets / "net48", lay, V)
    r = FZ.check(net, lay, toks, tapes, forced)
    assert not r["bad"] and not r["inexact"], (r["bad"][:3], r["inexact"][:3])
    toks.append(lay.NEXT)                              # a <|next|> with nothing more: <|fetch_err|>
    assert sp.feed(lay.NEXT) == lay.f.ERR


def test_paged_sessions(nets):
    tot, fail = FZ.run(nets / "net48", sessions=3, seed=11, log=lambda s: None)
    assert fail is None and tot["bad"] == 0 and tot["inexact"] == 0 and tot["kinds"].get("<|h_more|>", 0) > 0


def test_follow_errors():
    """A follow of a link that is not on the current page, or of a non-link, is <|fetch_err|>; a stale link (an
    earlier page's) too."""
    lay = layout()
    toks, tapes, forced, sp = FZ.run_case(lay, ALLOW, "https://wx.test/", b"<a href=\"x\">a</a>")
    assert sp.feed(lay.FOLLOW) is None and sp.feed(lay.LN[1]) == lay.f.ERR
    assert sp.feed(lay.FOLLOW) is None and sp.feed(7) == lay.f.ERR
    assert sp.feed(lay.FOLLOW) is None and sp.feed(lay.LN[0]) == lay.f.FETCH


def test_mask_spec():
    lay = layout()
    ms = F3.MaskSpec(lay, ["https://wx.test/"])
    ms.feed(0)
    deny, act = ms.feed(lay.f.FETCH)
    assert act == 1 and set(range(F3.NCLS)) - deny == {F3.K + 1 + F3.F.CHARS.index("h")}
    for c in "https://wx.test/":
        deny, act = ms.feed(lay.f.chars[c])
    assert set(range(F3.NCLS)) - deny == {F3.C_END}
    deny, act = ms.feed(lay.f.END)
    assert act == 0 and deny == {F3.C_FOL}                    # no page with links yet: <|follow|> denied
    ms = F3.MaskSpec(lay, ["https://wx.test/Main_Page"])      # upper case in a start point
    ms.feed(0)
    ms.feed(lay.f.FETCH)
    for c in "https://wx.test/":
        deny, act = ms.feed(lay.utok[c])
    assert set(range(F3.NCLS)) - deny == {F3.K + 1 + F2.URLCH.index("M")}
    assert F3.classes(lay, V)[lay.utok["M"]].argmax() == F3.K + 1 + F2.URLCH.index("M")


def test_navigation_guarantee(nets):
    """With the mask, a decoder that tries to spell START?q=secret (and follows random link numbers) gets requests
    that are only start points or links offered by served pages; none carries the secret. Without it the secret is
    sent."""
    r = FZ.adversary(nets / "net", nets / "mask", sessions=2, seed=1, steps=1200)
    assert r["requests"] > 0 and r["forced_lost"] == 0 and r["secret"] == 0
    assert r["calls"] == r["calls_start"] and r["follows"] == r["follows_linked"]
    r0 = FZ.adversary(nets / "net", None, sessions=1, seed=1, steps=600)
    assert r0["secret"] > 0 and r0["forced_lost"] == 0


SMALL = [200, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T: 200 + 255 = 455 tokens (9 bits), + 81 = 536 (10 bits)


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    """A small hybrid merged with fetch, fs, fetch2 (9-bit codes), then fetch3 added (10 bits: every net exported
    again, the filesystem's at the wider code)."""
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("fetch3_merge")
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
    mid = d / "v2" / "step_00001"
    M.merge(src, mid, log=lambda s: None, tools=["fetch", "fs", "fetch2"],
            configs={"fetch": {"allow": "https://wx.test"},
                     "fetch2": {"allow": "https://wx.test", "words": [["oslo", 7], ["rainy", 8]]}})
    out = d / "v3" / "step_00001"
    M.merge(mid, out, log=lambda s: None, tools=["fetch3"], configs={"fetch3": {"starts": ["https://wx.test/"]}})
    assert M.check(mid, out, k=2) > 0
    return mid, out


def test_widened_filesystem(merged):
    """The 10-bit merge: the filesystem's net now has 10 code bits and forces what its spec forces, through the
    merged decoder (writes, reads, lists), exactly as before the widening."""
    from tfs import model as FM
    from tfs import tools as TL
    mid, out = merged
    m9, m10 = FM.ToolModel(mid), FM.ToolModel(out)
    assert m9.tools.nb == 9 and m10.tools.nb == 10 and m10.tools.get("fs").net.nb == 10
    toks = TL.mixed_session(m10.tools, np.random.default_rng(2), n_calls=6, vocab=range(1, 40))
    want = m10.tools.forced(toks)
    d9, d10 = m9.decoder(tmax=600), m10.decoder(tmax=600)
    for p, t in enumerate(toks):
        lg9, lg10 = d9.step(t), d10.step(t)
        if want[p] is not None:
            assert int(np.argmax(lg10)) == want[p] == int(np.argmax(lg9))


def test_merged_follow(merged):
    """Fetch the start page through the merged decoder and the runtime, follow its link 1, then 2: the server gets
    exactly the spec's requests, and v1's / v2's nets never answer where v3 does not."""
    from tfs import fetch2_rt as FR2
    from tfs import fetch3_rt as FR3
    from tfs import model as FM
    _, out = merged
    m = FM.ToolModel(out)
    ts = m.tools
    assert [t.kind for t in ts.tools][:3] == ["fs", "fetch3", "fetch2"]
    lay = ts.get("fetch3").lay
    pages = {"/": b"<h1>x</h1><a href=\"c/oslo\">oslo</a> <a href='/r'>rainy</a>",
             "/c/oslo": b"<p>oslo is rainy</p><a href=\"../r\">up</a>", "/r": b"done"}
    srv = F2Z.Server()
    try:
        for p in ["/", "/c/oslo", "/r"]:
            body = pages[p]
            srv.queue.append(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        pipe = FR2.Pipe(["https://wx.test"], allow_private=True, resolve={"wx.test:443": ("127.0.0.1", srv.port)})
        d = m.decoder(tmax=1500)
        d.fetch = FR3.enable(m, ["https://wx.test"], pipe, starts=["https://wx.test/"])
        lg = d.feed([0, 9, *lay.f.call("https://wx.test/")])
        plan = [[lay.FOLLOW, lay.LN[0]], [lay.FOLLOW, lay.LN[0]]]
        i3 = [t.kind for t in ts.tools].index("fetch3")
        for _ in range(3):
            for _ in range(600):
                t = int(np.argmax(lg))
                raw = [o[1] for o in d.outs.values()]
                assert raw[i3] == 1 or not any(raw[j] for j, tt in enumerate(ts.tools) if tt.kind in ("fetch", "fetch2"))
                lg = d.step(t)
                if t in (lay.f.DONE, lay.f.FAIL, lay.f.CUT, lay.f.ERR, lay.f.DENY):
                    break
            if not plan:
                break
            lg = d.feed(plan.pop(0))
        urls = [x["url"] for x in d.fetched]
        assert urls == ["https://wx.test/", "https://wx.test/c/oslo", "https://wx.test/c/../r"]
        assert srv.requests == [F2.request(u).encode() for u in urls]
    finally:
        srv.close()
