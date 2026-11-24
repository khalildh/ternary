"""Fetch v2 (docs/tfs_fetch2.md): the protocol in the net. The net (examples/wire/fetch2_net.tern) against its spec
(tfs/fetch2.py) on hand-made responses (framing, chunked, redirects and their limits, malformed heads and bodies, cuts,
refused connections, markup, entities, words) and on random sessions: at every position it forces exactly the spec's
token or is silent (code and fire exactly 0), and every read the output depends on is exact. The incremental decoder
with the runtime (tfs/fetch2_rt.py) against a local server: the bytes the server got are the spec's request, the
decoder's tokens the spec's. Then the merged model: v2 answers the call (v1's net is shadowed), the base's logits
where no tool fires, off by default in the chat.

Every network access here is to 127.0.0.1 (a server started by the test): the loopback exception (allow_private) and
the target mapping (resolve) exist for tests only."""

import json

import numpy as np
import pytest

from tfs import fetch2 as F2
from tfs import fetch2_fuzz as FZ
from tfs import fetch2_rt as FR2
from tfs.fetch2_fuzz import CASES, last_kind, ok, run_call, text_of

LO, FLO, V = 449, 395, 511
WORDS = [(w, 100 + i) for i, w in enumerate(FZ.WORDS)]


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    d = tmp_path_factory.mktemp("fetch2_net")
    lay = F2.Layout(LO, FLO, WORDS)
    out = F2.export(d, lay, V, FZ.LIVE_ALLOW)
    assert "93 attention heads" in out and "(3 allowed origins, 12 words)" in out
    return F2.Fetch2Net(d, lay, V), lay, d


def test_spec_cases():
    lay = F2.Layout(LO, FLO, WORDS)
    for name, url, rs, want, text in CASES:
        toks, tapes, forced = run_call(lay, url, rs)
        assert last_kind(lay, forced) == want, name
        if text is not None:
            assert text_of(lay, toks) == text, (name, text_of(lay, toks))


def test_request_bytes():
    lay = F2.Layout(LO, FLO, WORDS)
    assert F2.connect_line("https://wx.test/a?b=1") == "wx.test:443"
    assert F2.connect_line("http://127.0.0.1:8000") == "127.0.0.1:8000"
    assert F2.request("http://127.0.0.1:8000") == "GET / HTTP/1.1\r\nHost: 127.0.0.1:8000\r\nUser-Agent: " \
        "tern-fetch/0.1 (+https://ternary.dev)\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n"
    toks, tapes, forced = run_call(lay, "https://wx.test/a/b?q=1", [ok(b"x")])
    sch, target, req = FR2.parse_block(lay, toks[:toks.index(lay.SEND)])
    assert (sch, target) == ("https", "wx.test:443") and req.startswith(b"GET /a/b?q=1 HTTP/1.1\r\nHost: wx.test\r\n")


def test_url_characters():
    """v2's URLs: upper case, %XX escapes in either case, a fragment that is never sent nor checked."""
    allow = ["https://wx.test"]
    assert F2.verdict("https://wx.test/Wiki/Ternary_%28x%29", allow) == "ok"
    assert F2.verdict("https://wx.test#frag", allow) == "ok" and F2.verdict("https://wx.test.evil#x", allow) == "deny"
    assert F2.verdict("https://WX.test/a", allow) == "deny"           # the host is compared as written
    assert F2.verdict("HTTPS://wx.test/a", allow) == "err"            # so is the scheme
    assert F2.verdict("https://wx.test/a b", allow) == "err" and F2.verdict("https://wx.test/(", allow) == "err"
    assert F2.verdict("https:#//wx.test", allow) == "err"
    assert F2.request("https://wx.test/A%2Fb#Sec") == F2.request("https://wx.test/A%2Fb")
    assert F2.request("https://wx.test#x").startswith("GET / HTTP/1.1\r\nHost: wx.test\r\n")
    assert F2.connect_line("https://wx.test#x:99") == "wx.test:443"
    assert F2.location(b"\nLocation: https://wx.test/Wiki/Ternary#H\r") == "https://wx.test/Wiki/Ternary#H"
    lay = F2.Layout(LO, FLO, WORDS)
    url = "https://wx.test/Oslo%2Fnow#Top"
    assert lay.url_text(lay.call(url)[1:-1]) == url and lay.call(url)[1:9] == lay.f.call("https://")[1:9]
    assert lay.url_text([lay.tid[32]]) is None                       # a space is no URL character
    assert len(lay.upper_ids) == 27 and all(lay.lo <= t < lay.lo + 52 for t in lay.upper_ids)
    old, new = F2.Fetch2Tool(LO, V, fetch_lo=FLO), F2.Fetch2Tool(LO, V, fetch_lo=FLO, url_upper=True)
    assert set(old.reserved()) - set(new.reserved()) == set(lay.upper_ids)     # writable only in new merges
    assert "url_upper" not in old.config() and new.config()["url_upper"] is True
    toks, _, forced = run_call(lay, "https://wx.test/Oslo#Top", [ok(b"x")])
    sch, target, req = FR2.parse_block(lay, toks[:toks.index(lay.SEND)])
    assert req.startswith(b"GET /Oslo HTTP/1.1\r\nHost: wx.test\r\n")


def test_encodings():
    """Content-Encoding: refused unless exactly ' identity' then CR (the request asks for identity)."""
    def head(*hs):
        b = b"HTTP/1.1 200 OK\r\n" + b"".join(h + b"\r\n" for h in hs) + b"\r\n"
        return list(b), len(b) - 1
    for h, want in [(b"Content-Encoding: gzip", b"gzip"), (b"content-encoding: br", b"br"),
                    (b"Content-Encoding:deflate", b"deflate"), (b"Content-Encoding: identity, gzip", b"identity, gzip"),
                    (b"Content-Encoding: identity", None), (b"CONTENT-ENCODING: IDENTITY", None),
                    (b"X-Content-Encoding: gzip", None), (b"Content-Encoding: ", b"(empty)")]:
        for pos in (0, 1):
            hs = [h, b"Content-Length: 0"] if pos == 0 else [b"Content-Length: 0", h]
            assert F2.encoding_refused(*head(*hs)) == want, (h, pos)
    assert F2.encoding_refused(*head(b"Content-Encoding: identity", b"Content-Encoding: gzip")) == b"gzip"
    assert F2.refusal(b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\n\r\n\x1f\x8b") == "content-encoding: gzip"
    assert F2.refusal(b"HTTP/1.1 200 OK\r\n\r\nx") is None
    lay = F2.Layout(LO, FLO, WORDS)
    toks, _, forced = run_call(lay, "https://wx.test/g", [FZ.encoded(b"Content-Encoding: gzip")])
    assert forced[toks.index(lay.HEND)] == lay.f.FAIL                  # right after the head: no body byte read


def test_user_agent(tmp_path):
    """The User-Agent is baked into the net at export (an agent config, --fetch-agent): the net forces exactly the
    spec's request with it; CR / LF and non-ASCII are refused; a net exported before (no version.txt) is exported
    again when a tool loads it."""
    ua = "my-bot/1.0 (+mailto:ops@example.org)"
    with pytest.raises(ValueError):
        F2.check_agent("x\r\nX-Evil: 1")
    with pytest.raises(ValueError):
        F2.check_agent("")
    lay = F2.Layout(LO, FLO, WORDS, ua)
    d = tmp_path / "net"
    F2.export(d, lay, V, FZ.LIVE_ALLOW)
    assert F2.read_agent(d) == ua and F2.current(d, ua) and not F2.current(d, F2.AGENT)
    n = F2.Fetch2Net(d, lay, V)
    toks, tapes, forced = run_call(lay, "https://wx.test/a", [ok(b"x")])
    check(n, toks, tapes, forced)
    req = FR2.parse_block(lay, toks[:toks.index(lay.SEND)])[2]
    assert b"\r\nUser-Agent: " + ua.encode() + b"\r\nAccept-Encoding: identity\r\n" in req
    t = F2.Fetch2Tool(LO, V, allow=FZ.LIVE_ALLOW, fetch_lo=FLO, words=[list(w) for w in WORDS], agent=ua)
    assert t.config()["agent"] == ua and "agent" not in F2.Fetch2Tool(LO, V, fetch_lo=FLO).config()
    (d / "version.txt").unlink()                                  # as a step merged before this code
    t.load(d)
    assert t.net.agent == ua and not (d / "version.txt").exists()    # a fresh export loaded; the step untouched


def test_words_and_entities():
    lay = F2.Layout(LO, FLO, WORDS)
    toks, _, _ = run_call(lay, "https://wx.test/w", [ok(b"<p>oslo is rainy &amp; cold.</p>")])
    body = toks[toks.index(lay.HEND) + 1:]
    words = [lay.word_of[t] for t in body if t in lay.word_of]
    assert words == ["oslo", "is", "rainy", "cold"]


def check(net, toks, tapes, forced):
    r = FZ.check(net, net.lay, toks, tapes, forced)
    assert not r["bad"], r["bad"][:5]
    assert not r["inexact"], r["inexact"][:5]
    return r


def test_net_cases(net):
    n, lay, _ = net
    for name, url, rs, want, text in CASES:
        toks, tapes, forced = run_call(lay, url, rs)
        check(n, toks, tapes, forced)


def test_sessions(net):
    _, _, d = net
    tot, fail = FZ.run(d, sessions=6, seed=5, log=lambda s: None)
    assert fail is None and tot["bad"] == 0 and tot["inexact"] == 0 and tot["forced"] > 1000


def test_live(net):
    """The decoder with the runtime against a local server: the bytes sent are the spec's, the tokens too."""
    _, _, d = net
    tot, fail = FZ.live(d, sessions=3, seed=2, log=lambda s: None)
    assert fail is None and tot["bad"] == 0 and tot["sends"] > 0 and tot["requests_exact"] == tot["sessions"]


def test_silent_without_calls(net):
    n, lay, _ = net
    toks = [0, 5, 6, lay.f.FETCH, lay.f.chars["a"], 9, 11, lay.f.DONE, 3]
    f = n.forward(toks)
    want = F2.forced(lay, FZ.LIVE_ALLOW, lambda *a: ([], F2.CFAIL), toks)
    for p, w in enumerate(want):
        if w is None:
            assert int(f["fire"][p]) == 0 and not f["code"][p].any()


def test_pipe_refuses():
    with pytest.raises(ValueError):
        FR2.Pipe(["https://wx.test"], resolve={"wx.test:443": ("127.0.0.1", 1)})
    p = FR2.Pipe(["https://wx.test"])
    body, term, rec = p.send("https", "evil.test:443", b"GET / HTTP/1.1\r\n\r\n")
    assert term == F2.CFAIL and "allowlist" in rec["error"]
    p = FR2.Pipe(["http://127.0.0.1:8000"])
    body, term, rec = p.send("http", "127.0.0.1:8000", b"GET / HTTP/1.1\r\n\r\n")
    assert term == F2.CFAIL and "non-public" in rec["error"]


def test_head_cap():
    """The head has its own cap (max_head), apart from the body's (max_bytes), both within the tape: a 5.7 KB head
    (GitHub's) still leaves the body its 8192 bytes; a head over the cap is cut (the net then fails)."""
    big = b"HTTP/1.1 200 OK\r\nSet-Cookie: " + b"c" * 5650 + b"\r\n\r\n"
    body, term = FR2.caps(big + b"x" * 20000)
    assert term == F2.CUT and len(body) == len(big) + 8192
    assert FR2.caps(big + b"x" * 10) == (big + b"x" * 10, F2.EOF)
    body, term = FR2.caps(b"HTTP/1.1 200 OK\r\nX: " + b"y" * 9000 + b"\r\n\r\nz")
    assert term == F2.CUT and len(body) == FR2.MAX_HEAD
    body, term = FR2.caps(big + b"x" * 20000, max_head=1024)
    assert term == F2.CUT and len(body) == 1024                     # the CRLF CRLF past the cap: cut in the head
    worst = b"HTTP/1.1 200 OK\r\nX: " + b"y" * 8160 + b"\r\n\r\n"
    body, term = FR2.caps(worst + b"x" * 9000)
    assert term == F2.CUT and len(body) == min(len(worst) + 8192, F2.PMAX)
    srv = FZ.Server()
    try:
        srv.queue.append(big + b"x" * 20000)
        p = FR2.Pipe(["https://wx.test"], allow_private=True, resolve={"wx.test:443": ("127.0.0.1", srv.port)})
        body, term, rec = p.send("https", "wx.test:443", b"GET / HTTP/1.1\r\n\r\n")
        assert term == F2.CUT and bytes(body) == big + b"x" * 8192
    finally:
        srv.close()


def test_pipe_caps_and_cache(tmp_path):
    srv = FZ.Server()
    try:
        resp = b"HTTP/1.1 200 OK\r\nContent-Length: 300\r\n\r\n" + b"x" * 300
        p = FR2.Pipe(["https://wx.test"], allow_private=True, resolve={"wx.test:443": ("127.0.0.1", srv.port)},
                     max_bytes=100, log=tmp_path / "log.jsonl")
        srv.queue.append(resp)
        body, term, rec = p.send("https", "wx.test:443", b"GET /a HTTP/1.1\r\n\r\n")
        head = resp.index(b"\r\n\r\n") + 4                 # max_bytes caps the body: the head is apart
        assert term == F2.CUT and len(body) == head + 100 and srv.requests[-1] == b"GET /a HTTP/1.1\r\n\r\n"
        p = FR2.Pipe(["https://wx.test"], allow_private=True, resolve={"wx.test:443": ("127.0.0.1", srv.port)},
                     cache=tmp_path / "pages.tfs")
        srv.queue.append(resp)
        b1, t1, r1 = p.send("https", "wx.test:443", b"GET /b HTTP/1.1\r\n\r\n")
        b2, t2, r2 = p.send("https", "wx.test:443", b"GET /b HTTP/1.1\r\n\r\n")
        assert t1 == t2 == F2.EOF and b1 == b2 == list(resp) and r2["cached"] and r1["sha256"] == r2["sha256"]
        assert len(srv.requests) == 2
        assert json.loads((tmp_path / "log.jsonl").read_text().splitlines()[0])["term"] == "cut"
    finally:
        srv.close()


SMALL = [70, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    """A small hybrid merged with fetch, the filesystem and fetch2 (blocks: fetch, fs, fetch2)."""
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("fetch2_merge")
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
    out = d / "tools" / "step_00001"
    M.merge(src, out, log=lambda s: None, tools=["fetch", "fs", "fetch2"],
            configs={"fetch": {"allow": "https://wx.test"},
                     "fetch2": {"allow": "https://wx.test", "words": [["oslo", 7], ["rainy", 8]]}})
    assert M.check(src, out, k=2) > 0
    return out


def test_merged_fetch2(merged):
    """A fetch through the merged decoder with the pipe to a local server: the request sent is the net's, the
    response parsed and copied, the words forced as base tokens; v1's net never answers; the base's logits (reserved
    tokens B nb lower) where no tool fires."""
    from tern import intref as R
    from tfs import model as FM
    from tfs import tools as TL
    m = FM.ToolModel(merged)
    ts = m.tools
    assert [t.kind for t in ts.tools] == ["fs", "fetch2", "fetch"]
    lay = ts.get("fetch2").lay
    srv = FZ.Server()
    try:
        srv.queue.append(b"HTTP/1.1 200 OK\r\nContent-Length: 20\r\n\r\n<p>oslo is rainy</p>")
        pipe = FR2.Pipe(["https://wx.test"], allow_private=True, resolve={"wx.test:443": ("127.0.0.1", srv.port)})
        d = m.decoder(tmax=400)
        d.fetch = FR2.enable(m, ["https://wx.test"], pipe)
        res = ts.M == -1
        prompt = [0, 9, *lay.f.call("https://wx.test/oslo")]
        lg = None
        for t in prompt:
            lg = d.step(t)
            if t != lay.f.END:
                assert all(fi == 0 for _, fi in d.outs.values())
                assert np.array_equal(lg[~res], d.last[0][~res])
                assert np.array_equal(lg[res], R.sat(d.last[0][res] - TL.B * ts.nb, 32))
        got = []
        for _ in range(300):
            t = int(np.argmax(lg))
            assert np.sort(lg)[-1] - np.sort(lg)[-2] > TL.B
            assert d.outs["fetch"][1] == 0 or d.outs["fetch2"][1] == 1
            got.append(t)
            lg = d.step(t)
            if t in (lay.f.DONE, lay.f.FAIL, lay.f.CUT):
                break
        assert got[-1] == lay.f.DONE and 7 in got and 8 in got
        assert srv.requests == [F2.request("https://wx.test/oslo").encode()]
        assert len(d.fetched) == 1 and d.fetched[0]["url"] == "https://wx.test/oslo"
        assert all(fi == 0 for _, fi in d.outs.values())
    finally:
        srv.close()


def test_chat_off_by_default(merged):
    """The chat's runtime: off without origins (every call denied, no pipe); with origins never the loopback exception
    (a local target is refused by the address check, so the response is <|fetch_fail|>)."""
    from tfs import fetch_rt as FR
    from tfs import model as FM
    m = FM.ToolModel(merged)
    pager, allow = FR.for_chat(m, None, allow=None)
    assert pager is None and allow == [] and m.tools.get("fetch2").allow == []
    lay = m.tools.get("fetch2").lay
    lg = m.decoder(tmax=200).feed([0, *lay.f.call("https://wx.test/a")])
    assert int(np.argmax(lg)) == lay.f.DENY
    m = FM.ToolModel(merged)
    pager, allow = FR.for_chat(m, None, allow="http://127.0.0.1:8000")
    assert pager is not None and not pager.pipe.allow_private
    d = m.decoder(tmax=400)
    d.fetch = pager
    lg = d.feed([0, *lay.f.call("http://127.0.0.1:8000/x")])
    for _ in range(200):
        t = int(np.argmax(lg))
        lg = d.step(t)
        if t in (lay.f.DONE, lay.f.FAIL, lay.f.CUT):
            break
    assert t == lay.f.FAIL and "non-public" in d.fetched[0]["error"]
