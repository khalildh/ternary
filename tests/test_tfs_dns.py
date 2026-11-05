"""DNS in the net (docs/tfs_dns.md). The net (examples/wire/dns_net.tern) against its spec (tfs/dns.py Spec) on
hand-made answers (one per rule: compression pointers, CNAME chains, private / mixed / special addresses, NXDOMAIN,
NODATA then AAAA, TC, wrong IDs, mismatched questions, pointer loops, forward / out-of-range pointers, pointers into
the header or a label, truncated packets, too many records) and random sessions: it forces exactly the spec's token
or is silent, and every read used is exact. The spec's outcomes against an independent resolver (`ref_resolve`) and,
if installed, dnspython. The address tables against Python's ipaddress (the net is never more permissive than fetch
v1's runtime). The runtime: DnsUdp against a stub server on 127.0.0.1, its allowlist and the training guard; DnsPipe
connects only to the address the net chose, for its host. The merge: adding the DNS block widens the code from 9 to
10 bits and keeps the old tokens' logits; a fetch through the merged decoder resolves in the net and the site gets
exactly the spec's request, from the chosen address; a private answer is refused in the weights (nothing is sent).

Every network access here is to 127.0.0.1 (servers started by the tests; the loopback mappings are test-only)."""

import ipaddress

import numpy as np
import pytest

from tfs import dns as D
from tfs import dns_fuzz as DZ

LO, FLO = 592, 395
V = LO + D.S                             # 929: still 10 code bits
LO2 = 449                                # fetch v2's block in the v3 toy
ALLOW = ["https://wx.test", "http://a-b.example.org:8080"]


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    d = tmp_path_factory.mktemp("dns") / "net"
    out = D.export(d, D.Layout(LO, FLO), V, ALLOW)
    assert "10 code bits" in out and "attention heads" in out
    return d


def test_query_bytes():
    q = D.query("wx.test", 1, 0x1234)
    assert q == bytes.fromhex("123401000001000000000000") + b"\x02wx\x04test\x00" + bytes([0, 1, 0, 1])
    assert D.qname_host(q) == "wx.test"
    with pytest.raises(ValueError):
        D.check_name("127.0.0.1")
    with pytest.raises(ValueError):
        D.check_allow(["http://127.0.0.1:8000"])


def test_spec_query_from_the_checked_url():
    """The query the spec forces is the host of the URL, labels split, the ID the marker's position."""
    lay = D.Layout(LO, FLO)
    sp = D.Spec(lay, ALLOW, lambda q: (b"", D.CFAIL))
    toks = [0, lay.f.FETCH, *lay.f.url("http://a-b.example.org:8080/x?y=1"), lay.f.END]
    out = [sp.feed(t) for t in toks]
    assert out[-1] == lay.Q4
    k = len(toks)
    got = []
    t = sp.feed(lay.Q4)
    while t in lay.byte_of:
        got.append(lay.byte_of[t])
        t = sp.feed(t)
    assert t == lay.SEND
    assert bytes(got) == D.query("a-b.example.org", 1, k)
    # denied and malformed calls: silence (fetch v2 / v3 answer them)
    for url in ["https://evil.test/x", "ftp://wx.test", "https://wx.test.evil/x"]:
        sp = D.Spec(lay, ALLOW, lambda q: (b"", D.CFAIL))
        assert [sp.feed(t) for t in [0, lay.f.FETCH, *lay.f.url(url), lay.f.END]][-1] is None


def test_address_tables():
    """Every address the tables call public is public for Python's ipaddress (v1's runtime rule); the IPv4 table is
    exactly v1's on CPython 3.11's ranges, the IPv6 one only global unicast minus special ranges (stricter)."""
    rng = np.random.default_rng(0)
    samples = [bytes(rng.integers(0, 256, 4).tolist()) for _ in range(20000)]
    for p, n in D.V4_REFUSE:
        base = int.from_bytes(bytes(p) + bytes(4 - len(p)), "big")
        for off in (0, 1, (1 << (32 - n)) - 1, 1 << (32 - n)):
            samples.append(((base + off) % (1 << 32)).to_bytes(4, "big"))
    for a in samples:
        ip = ipaddress.ip_address(a)
        if D.public4(a):
            assert ip.is_global and not ip.is_multicast, ip
    for a in DZ.PRIV4:
        assert not D.public4(bytes(a))
    for a in DZ.PUB4:
        assert D.public4(bytes(a))
    for a in DZ.PRIV6:
        assert not D.public6(a), a.hex()
    for a in DZ.PUB6:
        assert D.public6(a) and ipaddress.ip_address(a).is_global
    for _ in range(20000):
        a = bytes(rng.integers(0, 256, 16).tolist())
        if D.public6(a):
            ip = ipaddress.ip_address(a)
            assert ip.is_global and not ip.is_multicast, ip


def test_ref_resolve():
    q = D.query("wx.test", 1, 7)
    pub, priv = bytes([93, 184, 216, 34]), bytes([10, 0, 0, 1])
    assert D.ref_resolve(DZ.answer(q, [("wx.test", 1, 1, 9, pub)]), q, 1) == ("ip", pub)
    assert D.ref_resolve(DZ.answer(q, [("wx.test", 1, 1, 9, pub), ("wx.test", 1, 1, 9, priv)]), q, 1)[0] == "priv"
    assert D.ref_resolve(DZ.answer(q, [("wx.test", 5, 1, 9, ("name", "a.cdn.test")), ("a.cdn.test", 1, 1, 9, pub)]),
                         q, 1) == ("ip", pub)
    assert D.ref_resolve(DZ.answer(q, [], rcode=3), q, 1) == ("nx",)
    assert D.ref_resolve(DZ.answer(q, []), q, 1) == ("next",)
    assert D.ref_resolve(DZ.answer(q, [(bytes([0xc0, len(q)]), 1, 1, 9, pub)]), q, 1)[0] == "bad"


def test_names_by_labels():
    """Names are compared by their labels, case-insensitively, however they are written: in full, compressed to their
    first occurrence, partly compressed against the chain name's own bytes; a pointer elsewhere is not matched
    (fail-closed), never a false match. Against ref_resolve (real decompression) on the same answers."""
    lay = D.Layout(LO, FLO)
    pub, priv = bytes([93, 184, 216, 34]), bytes([10, 0, 0, 5])
    url = "https://wx.test/x"

    def outcome(build):
        sp = D.Spec(lay, ALLOW, lambda q: (build(q), D.EOF))
        toks = [0, lay.f.FETCH, *lay.f.url(url), lay.f.END]
        nxt = None
        for t in toks:
            nxt = sp.feed(t)
        while nxt is not None and nxt not in (lay.IP4, lay.Q6, lay.PRIV, lay.BAD, lay.NONE, lay.NX, lay.TC):
            nxt = sp.feed(nxt)
        q = sp.sent[0][0]
        return {lay.IP4: "ip", lay.Q6: "next", lay.PRIV: "priv", lay.BAD: "bad"}.get(nxt), \
            D.ref_resolve(build(q), q, 1)[0]
    for build, want in [
        (lambda q: DZ.answer(q, [("wx.test", 1, 1, 9, pub)], compress=False), "ip"),
        (lambda q: DZ.answer(q, [("WX.Test", 1, 1, 9, pub)], compress=False), "ip"),
        (lambda q: DZ.answer(q, [("wx.test", 5, 1, 9, ("name", "E.CDN.test", "u")), ("e.cdn.TEST", 1, 1, 9, pub)],
                             compress=False), "ip"),
        (lambda q: DZ.answer(q, [("wx.test", 5, 1, 9, ("name", "e.wx.test")), (("e.wx.test", "u"), 1, 1, 9, pub)]),
         "ip"),
        (lambda q: DZ.answer(q, [("wx.test", 1, 1, 9, pub), (("WX.TEST", "u"), 1, 1, 9, priv)]), "priv"),
        (lambda q: DZ.answer(q, [("other.test", 1, 1, 9, pub)], compress=False), "next"),
        (lambda q: DZ.answer(q, [("wx.test.x", 1, 1, 9, pub)], compress=False), "next"),
        (lambda q: DZ.answer(q, [("x.wx.test", 1, 1, 9, pub)], compress=False), "next"),
    ]:
        got, ref = outcome(build)
        assert got == want == ref, (got, want, ref)
    # a private address of another name refuses the answer too (stricter than the reference)
    got, ref = outcome(lambda q: DZ.answer(q, [("other.test", 1, 1, 9, priv), ("wx.test", 1, 1, 9, pub)]))
    assert got == "priv" and ref == "ip"


def test_tc_retries_over_tcp():
    """A truncated UDP answer: <|d_tc|>, then the same query (a new ID) after <|d_t4|> and <|d_send|>, answered over
    TCP and parsed the same way; TC in the TCP answer ends the fetch."""
    lay = D.Layout(LO, FLO)
    pub = bytes([93, 184, 216, 34])
    seen = []

    def udp(q):
        seen.append(("udp", q))
        return DZ.answer(q, [], flags=(0x83, 0x80)), D.EOF

    def tcp(q):
        seen.append(("tcp", q))
        return DZ.answer(q, [("wx.test", 1, 1, 9, bytes([1, 2, 3, k])) for k in range(30)] +
                         [("wx.test", 1, 1, 9, pub)]), D.EOF
    sp = D.Spec(lay, ALLOW, udp, tcp)
    toks = [0, lay.f.FETCH, *lay.f.url("https://wx.test/x"), lay.f.END]
    nxt = None
    for t in toks:
        nxt = sp.feed(t)
    while nxt is not None:
        toks.append(nxt)
        nxt = sp.feed(nxt)
    assert [s[0] for s in seen] == ["udp", "tcp"] and seen[0][1][2:] == seen[1][1][2:] != seen[0][1]
    assert lay.TC in toks and lay.T4 in toks and D.address_of(lay, toks)[1] == bytes([1, 2, 3, 0])
    assert sum(t == lay.SEND for t in toks) == 2
    sp = D.Spec(lay, ALLOW, udp, lambda q: (DZ.answer(q, [], flags=(0x83, 0x80)), D.EOF))
    out = [sp.feed(t) for t in [0, lay.f.FETCH, *lay.f.url("https://wx.test/x"), lay.f.END]]
    toks = []
    nxt = out[-1]
    while nxt is not None:
        toks.append(nxt)
        nxt = sp.feed(nxt)
    assert toks[-2:] == [lay.TC, lay.f.FAIL] and toks.count(lay.TC) == 2
@pytest.fixture(scope="module")
def net2(tmp_path_factory):
    """The net with fetch v2's block (LO2: the v3 toy's): v2's URL characters and verdict."""
    d = tmp_path_factory.mktemp("dns2") / "net"
    D.export(d, D.Layout(LO, FLO, LO2), V, ALLOW)
    return d


def test_v2_url_characters():
    """With fetch v2 merged: a call with upper case, escapes and a fragment is resolved (its host lower case, the
    fragment not part of it), the copy of the call is the call; scheme and host are compared as written."""
    lay = D.Layout(LO, FLO, LO2)
    url = "https://wx.test/Oslo%2Fnow#Top"
    sp = D.Spec(lay, ALLOW, lambda q: (b"", D.CFAIL))
    assert [sp.feed(t) for t in [0, *lay.call(url)]][-1] == lay.Q4
    assert D.host_of(url) == "wx.test" and D.host_of("https://wx.test#x") == "wx.test"
    for u, want in [("https://wx.test#x", True), ("https://wx.test.evil#x", False), ("https://WX.test/a", False),
                    ("HTTPS://wx.test/a", False)]:
        sp = D.Spec(lay, ALLOW, lambda q: (b"", D.CFAIL))
        assert ([sp.feed(t) for t in [0, *lay.call(u)]][-1] == lay.Q4) == want, u
    v1 = D.Layout(LO, FLO)                       # without fetch v2: v1's characters (upper case is not a URL char)
    assert v1.url_text(lay.call(url)[1:-1]) is None


def test_v2_url_net(net2):
    tot, fail = DZ.run(net2, sessions=4, seed=9, n_calls=3, log=lambda *a: None)
    assert fail is None and tot["bad"] == 0 and tot["inexact"] == 0 and tot["sends"] >= 4
    tot = DZ.live(net2, sessions=2, seed=2, n_calls=2, log=lambda *a: None)
    assert tot["wrong"] == 0 and tot["inexact"] == 0 and tot["queries_equal"] == tot["sessions"]


def test_redirect_to_another_host(net2):
    """With fetch v2 merged: at a redirect's <|h_req|> (fetch's scheme marker right after <|h_redirN|>, the connect
    line of an allowed origin) the net resolves that host (a new query and answer) and copies the marker, the line and
    <|h_req|>; at the request after a call, at its own copy, and for a connect line off the allowlist it is silent."""
    lay, net = DZ.load(net2)
    pub = {"wx.test": bytes([93, 184, 216, 34]), "a-b.example.org": bytes([151, 101, 1, 69])}
    sp = D.Spec(lay, net.allow, lambda q: (DZ.answer(q, [(D.qname_host(q), 1, 1, 60, pub[D.qname_host(q)])]), D.EOF))
    toks, forced, tapes = [], [], []
    nxt = None

    def emit(t):
        nonlocal nxt
        toks.append(t)
        nxt = sp.feed(t)
        forced.append(nxt)
        if t == lay.SEND:
            tapes.append((len(toks) - 1, list(sp.r)))

    def put(ts):
        for t in ts:
            while nxt is not None:
                emit(nxt)
            emit(t)

    def line(m, s):
        return [m, *[lay.utok[c] for c in s], lay.H_REQ]
    put([0, *lay.call("https://wx.test/go")])
    put(line(lay.H_TLS, "wx.test:443") + [lay.utok[c] for c in "GET/"])          # the call's request: silent
    assert nxt is None and sum(t == lay.SEND for t in toks) == 1
    put([lay.H_REDIR[0], *line(lay.H_TCP, "a-b.example.org:8080")])             # a redirect to another host
    while nxt is not None:
        emit(nxt)
    assert [D.qname_host(q) for q, _ in sp.sent] == ["wx.test", "a-b.example.org"]
    assert D.address_of(lay, toks)[1] == pub["a-b.example.org"]
    assert toks[-len(line(lay.H_TCP, "a-b.example.org:8080")) - 1:] == [lay.GO, *line(lay.H_TCP, "a-b.example.org:8080")]
    put([lay.utok[c] for c in "GET/"] + [lay.H_REDIR[1], *line(lay.H_TLS, "evil.test:443")])   # off the allowlist
    put([lay.H_REDIR[2], *line(lay.H_TLS, "a-b.example.org:8080")])            # the wrong scheme for that origin
    assert nxt is None and len(sp.sent) == 2
    r = DZ.check(net, toks, tapes, forced)
    assert not r["bad"] and not r["inexact"] and r["forced"] > 150


def test_net_cases(net):
    res = DZ.cases(net, log=lambda *a: None)
    assert len(res) >= 50
    assert all(r[1] for r in res), [r for r in res if not r[1]]


def test_sessions(net):
    tot, fail = DZ.run(net, sessions=6, seed=3, n_calls=3, log=lambda *a: None)
    assert fail is None and tot["bad"] == 0 and tot["inexact"] == 0
    assert tot["sends"] >= 6 and tot["forced"] > 1000


def test_live_stub(net):
    """The incremental decoder with DnsUdp and DnsTcp against the stub server on 127.0.0.1 (UDP and TCP on one
    port): every token the spec's, the queries the server received the net's bytes."""
    tot = DZ.live(net, sessions=3, seed=3, n_calls=2, log=lambda *a: None)
    assert tot["wrong"] == 0 and tot["inexact"] == 0 and tot["sends"] >= 2 and tot["tcp_sends"] >= 1
    assert tot["queries_equal"] == tot["sessions"]


def test_dnsudp_guard_and_allowlist():
    from tfs import dns_rt as DR
    from tfs import io_ops as IO
    srv = DZ.StubDNS(zone={("wx.test", 1): [("wx.test", 1, 1, 60, bytes([1, 2, 3, 4]))]})
    try:
        udp = DR.DnsUdp(("127.0.0.1", srv.port), allow=["https://wx.test"], timeout=1.0, loopback=True)
        b, t, rec = udp.exchange(D.query("wx.test", 1, 5))
        assert t == D.EOF and D.ref_resolve(bytes(b), D.query("wx.test", 1, 5), 1) == ("ip", bytes([1, 2, 3, 4]))
        b, t, rec = udp.exchange(D.query("evil.test", 1, 5))
        assert t == D.CFAIL and "allowlist" in rec["error"] and rec["status"] == "refused" and len(srv.got) == 1
        assert udp.records[0]["status"] == "ok"
        # through tfs/io_ops.py's IO: a refusal is logged with its status ("refused") and reason, an answer "ok"
        io = IO.IO(udp)
        assert io.call(0, "dns", "dns.udp", [D.query("evil.test", 1, 5).hex()]) is None
        assert io.entries[-1]["status"] == "refused" and io.entries[-1]["why"].startswith("refused")
        assert io.call(1, "dns", "dns.udp", [D.query("wx.test", 1, 5).hex()])["status"] == "ok"
        assert io.entries[-1]["status"] == "ok" and IO.verify(io.entries) == 2
        assert len(srv.got) == 2
        with IO.training(), pytest.raises(IO.IOGuardError):
            udp.exchange(D.query("wx.test", 1, 5))
        assert len(srv.got) == 2
    finally:
        srv.close()


def test_dnstcp_guard_allowlist_and_statuses():
    """DnsTcp: the 2-byte length prefix both ways to the same resolver (the stub's TCP side), the same checks as
    DnsUdp, the training guard, real statuses (ok, cut past max_bytes, short, refused, timeout / error)."""
    from tfs import dns_rt as DR
    from tfs import io_ops as IO
    big = [("wx.test", 1, 1, 60, bytes([1, 2, 3, k])) for k in range(32)]    # 537 bytes
    srv = DZ.StubDNS(zone={("wx.test", 1): big})
    try:
        q = D.query("wx.test", 1, 5)
        udp = DR.DnsUdp(("127.0.0.1", srv.port), allow=["https://wx.test"], timeout=1.0, loopback=True)
        b, t, rec = udp.exchange(q)                          # > 512 bytes: the stub truncates over UDP
        assert t == D.EOF and b[2] & 2 and rec["transport"] == "udp"
        tcp = DR.DnsTcp.like(udp)
        b, t, rec = tcp.exchange(q)
        assert t == D.EOF and rec["status"] == "ok" and rec["transport"] == "tcp" and len(b) > 512
        assert D.ref_resolve(bytes(b), q, 1) == ("ip", bytes([1, 2, 3, 0])) and srv.got_tcp == [q]
        small = DR.DnsTcp(("127.0.0.1", srv.port), allow=["https://wx.test"], max_bytes=100, loopback=True)
        b, t, rec = small.exchange(q)
        assert t == D.CUT and len(b) == 100 and rec["status"] == "cut"
        b, t, rec = tcp.exchange(D.query("evil.test", 1, 5))
        assert t == D.CFAIL and rec["status"] == "refused" and len(srv.got_tcp) == 2
        io = IO.IO(tcp)
        assert io.call(0, "dns", "dns.tcp", [q.hex()])["status"] == "ok"
        with IO.training(), pytest.raises(IO.IOGuardError):
            tcp.exchange(q)
        assert len(srv.got_tcp) == 3
    finally:
        srv.close()
    srv = DZ.StubDNS(fn_tcp=lambda q: None)
    try:                                                     # closed without an answer
        b, t, rec = DR.DnsTcp(("127.0.0.1", srv.port), timeout=1.0, loopback=True).exchange(q)
        assert t == D.CFAIL and rec["status"] == "error" and b == []
    finally:
        srv.close()


def test_dnspipe_connects_only_to_the_chosen_address():
    from tfs import dns_rt as DR
    from tfs import fetch2 as F2
    from tfs import fetch2_fuzz as F2Z
    srv = F2Z.Server()
    try:
        srv.queue.append(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
        pipe = DR.DnsPipe(["https://wx.test"], loopback={"93.184.216.34": srv.port}, timeout=2.0)
        req = F2.request("https://wx.test/x").encode()
        _, term, rec = pipe.send("https", "wx.test:443", req)
        assert term == F2.CFAIL and "no address" in rec["error"]               # nothing chosen yet
        pipe.chosen = ("other.test", "93.184.216.34")
        assert pipe.send("https", "wx.test:443", req)[1] == F2.CFAIL           # chosen for another host
        pipe.chosen = ("wx.test", "10.0.0.5")
        assert pipe.send("https", "wx.test:443", req)[1] == F2.CFAIL           # not public (defense in depth)
        pipe.chosen = ("wx.test", "93.184.216.34")
        body, term, rec = pipe.send("https", "wx.test:443", req)
        assert term == F2.EOF and bytes(body).endswith(b"ok") and srv.requests == [req]
    finally:
        srv.close()


SMALL = [200, 32, 2, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T: 200 + 255 = 455 tokens (9 bits), + 337 = 792 (10 bits)


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    """A small hybrid merged with fetch, fs, fetch2 (9-bit codes), then dns added (10 bits: every net exported
    again)."""
    from grow import core as G
    from tern import intref_hybrid as IH
    from tfs import merge as M
    d = tmp_path_factory.mktemp("dns_merge")
    rng = np.random.default_rng(0)
    c = IH.Cfg(*SMALL)
    Vs, Dd, NL, H, Fd = SMALL[:5]
    parts = [rng.normal(0, 0.05, Vs * Dd)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, Dd), rng.normal(0, 0.05, 3 * Dd * Dd), rng.normal(0, 0.02, Dd * Dd),
                  1 + rng.normal(0, 0.1, Dd), rng.uniform(-Dd ** -0.5, Dd ** -0.5, 2 * Fd * Dd),
                  rng.normal(0, 0.02, Fd * Fd * Dd)]
    parts.append(1 + rng.normal(0, 0.1, Dd))
    tr = IH.Trainer(c, IH.from_float(c, np.concatenate(parts).astype(np.float32)), seed=0, steps=20, warmup=2)
    w = rng.integers(0, Vs, (c.N + 1,))
    tr.step(w[:-1], w[1:])
    src = d / "run" / "step_00001"
    G.save_trainer(tr, src)
    mid = d / "v2" / "step_00001"
    M.merge(src, mid, log=lambda s: None, tools=["fetch", "fs", "fetch2"],
            configs={"fetch": {"allow": "https://wx.test"},
                     "fetch2": {"allow": "https://wx.test", "words": [["oslo", 7], ["rainy", 8]]}})
    out = d / "dns" / "step_00001"
    M.merge(mid, out, log=lambda s: None, tools=["dns"])
    assert M.check(mid, out, k=2) > 0
    return mid, out


def _fetch(m, url, udp, pipe, steps=500):
    from tfs import dns_rt as DR
    pager = DR.enable(m, ["https://wx.test"], udp, pipe)          # the nets rebuilt first: then the decoder
    d = m.decoder(tmax=1200)
    d.fetch = pager
    lay = m.tools.get("fetch2").lay
    lg = d.feed([0, 9, *lay.f.call(url)])
    for _ in range(steps):
        t = int(np.argmax(lg))
        lg = d.step(t)
        if t in (lay.f.DONE, lay.f.FAIL, lay.f.CUT, lay.f.ERR, lay.f.DENY):
            break
    return d


def test_merged_fetch_through_dns(merged):
    """The merged decoder: <|fetch_end|> -> the DNS net's query (the stub on 127.0.0.1 answers 93.184.216.34), the
    answer parsed, the address chosen, the call copied, fetch v2's request; the site (the tests' mapping of that
    address) receives exactly the spec's request; the transcript names the address."""
    from tfs import dns_rt as DR
    from tfs import fetch2 as F2
    from tfs import fetch2_fuzz as F2Z
    from tfs import model as FM
    _, out = merged
    m = FM.ToolModel(out)
    assert m.tools.nb == 10 and [t.kind for t in m.tools.tools][:2] == ["fs", "dns"]
    stub = DZ.StubDNS(zone={("wx.test", 1): [("wx.test", 5, 1, 60, ("name", "edge.cdn.test")),
                                             ("edge.cdn.test", 1, 1, 60, bytes([93, 184, 216, 34]))]})
    srv = F2Z.Server()
    try:
        body = b"oslo is rainy"
        srv.queue.append(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        udp = DR.DnsUdp(("127.0.0.1", stub.port), allow=["https://wx.test"], timeout=2.0, loopback=True)
        pipe = DR.DnsPipe(["https://wx.test"], loopback={"93.184.216.34": srv.port}, timeout=5.0)
        d = _fetch(m, "https://wx.test/oslo", udp, pipe)
        dlay = m.tools.get("dns").lay
        toks = d.decs[0].tokens
        assert D.address_of(dlay, toks)[1] == bytes([93, 184, 216, 34])
        assert srv.requests == [F2.request("https://wx.test/oslo").encode()]
        assert len(stub.got) == 1 and D.qname_host(stub.got[0]) == "wx.test"
        assert toks[-1] == m.tools.get("fetch2").lay.f.DONE
        # the composite spec (every tool's, in priority order) forces exactly what the decoder forced
        m.tools.get("dns").respond = lambda q: (DZ.answer(q, stub.zone[(D.qname_host(q), q[-3])]), D.EOF)
        resp = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body
        m.tools.get("fetch2").respond = lambda sch, target, req: (list(resp), F2.EOF)
        want = m.tools.forced(toks)
        assert all(w is None or w == t for w, t in zip(want[:-1], toks[1:]))
        assert sum(w is not None for w in want) > 150
    finally:
        stub.close()
        srv.close()


def test_merged_private_refused_in_the_weights(merged):
    """A stub answering 10.0.0.5 (mapped to the site, so that only the net stands in the way): the net forces
    <|d_priv|> <|fetch_fail|>, and the site receives nothing."""
    from tfs import dns_rt as DR
    from tfs import fetch2_fuzz as F2Z
    from tfs import model as FM
    _, out = merged
    m = FM.ToolModel(out)
    stub = DZ.StubDNS(zone={("wx.test", 1): [("wx.test", 1, 1, 60, bytes([93, 184, 216, 34])),
                                             ("wx.test", 1, 1, 60, bytes([10, 0, 0, 5]))]})
    srv = F2Z.Server()
    try:
        udp = DR.DnsUdp(("127.0.0.1", stub.port), allow=["https://wx.test"], timeout=2.0, loopback=True)
        pipe = DR.DnsPipe(["https://wx.test"], loopback={"10.0.0.5": srv.port, "93.184.216.34": srv.port})
        d = _fetch(m, "https://wx.test/oslo", udp, pipe)
        dlay = m.tools.get("dns").lay
        toks = d.decs[0].tokens
        assert dlay.PRIV in toks and toks[-1] == dlay.f.FAIL and srv.requests == []
    finally:
        stub.close()
        srv.close()


def test_merged_truncated_answer_over_tcp(merged):
    """The stub truncates its UDP answer (40 A records); the net retries over TCP (DnsTcp, derived from the DnsUdp
    by the pager), parses the long answer, chooses its first address, and the site receives the request there."""
    from tfs import dns_rt as DR
    from tfs import fetch2 as F2
    from tfs import fetch2_fuzz as F2Z
    from tfs import model as FM
    _, out = merged
    m = FM.ToolModel(out)
    recs = [("wx.test", 1, 1, 60, bytes([93, 184, 216, 34]))] + \
        [("wx.test", 1, 1, 60, bytes([1, 1, 1, k])) for k in range(1, 31)]
    stub = DZ.StubDNS(zone={("wx.test", 1): recs})
    srv = F2Z.Server()
    try:
        srv.queue.append(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
        udp = DR.DnsUdp(("127.0.0.1", stub.port), allow=["https://wx.test"], timeout=2.0, loopback=True)
        pipe = DR.DnsPipe(["https://wx.test"], loopback={"93.184.216.34": srv.port}, timeout=5.0)
        d = _fetch(m, "https://wx.test/oslo", udp, pipe, steps=1500)
        dlay = m.tools.get("dns").lay
        toks = d.decs[0].tokens
        assert dlay.TC in toks and dlay.T4 in toks and len(stub.got) == 1 and len(stub.got_tcp) == 1
        assert D.address_of(dlay, toks)[1] == bytes([93, 184, 216, 34])
        assert srv.requests == [F2.request("https://wx.test/oslo").encode()]
    finally:
        stub.close()
        srv.close()


def test_dns_off_is_runtime_dns(merged):
    """enable(..., dns=False): the DNS net is rebuilt with no origins and never fires; fetch v2 runs as without it."""
    from tfs import dns_rt as DR
    from tfs import fetch2 as F2
    from tfs import fetch2_fuzz as F2Z
    from tfs import fetch2_rt as FR2
    from tfs import model as FM
    _, out = merged
    m = FM.ToolModel(out)
    srv = F2Z.Server()
    try:
        srv.queue.append(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
        pipe = FR2.Pipe(["https://wx.test"], allow_private=True, resolve={"wx.test:443": ("127.0.0.1", srv.port)})
        pager = DR.enable(m, ["https://wx.test"], None, pipe, dns=False)    # the nets rebuilt first
        d = m.decoder(tmax=800)
        d.fetch = pager
        lay = m.tools.get("fetch2").lay
        lg = d.feed([0, 9, *lay.f.call("https://wx.test/oslo")])
        for _ in range(300):
            t = int(np.argmax(lg))
            assert d.outs["dns"][1] == 0
            lg = d.step(t)
            if t in (lay.f.DONE, lay.f.FAIL):
                break
        assert srv.requests == [F2.request("https://wx.test/oslo").encode()]
    finally:
        srv.close()
