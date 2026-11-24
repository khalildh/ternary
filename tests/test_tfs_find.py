"""The find tool (docs/tfs_find.md): a keyword search over the latest compact page of fetch v3, compiled
(examples/wire/find_net.tern). The spec on hand-made pages (link entries, passages, one hit per segment, the first N,
folded case, words only in hrefs, no page, malformed calls, quoted find tokens); the net against the spec on random
sessions (and with page breaks), the mask part against MaskSpec, eviction of the raw regions, the navigation guarantee
with find (the leaking chooser), the echo span, the toolset's checks.

No network: the pages are the fetch v3 spec's responses (tfs/fetch3.py Spec with a respond callback)."""

import numpy as np
import pytest

from tfs import echo as EC
from tfs import fetch2 as F2
from tfs import fetch3 as F3
from tfs import fetch3_fuzz as FZ
from tfs import find as FD
from tfs import find_fuzz as Z

W = dict(Z.WORDS)


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    d = tmp_path_factory.mktemp("find")
    info = Z.build(d)
    assert "find net: 10 code bits" in info
    return Z.load(d)


class Run:
    """A transcript through the composite spec (find first, then fetch v3), every forced token followed."""

    def __init__(self, bodies, groups=Z.GROUPS, page=F3.PAGE):
        self.f3, self.lay = Z.layouts()
        rs = [FZ.ok(b) if isinstance(b, bytes) else b for b in bodies]
        self.s3 = F3.Spec(self.f3, Z.ALLOW, lambda *a: rs.pop(0) if rs else ([], F2.CFAIL), page)
        self.sf = FD.Spec(self.lay, groups)
        self.ms = FD.MaskSpec(self.lay)
        self.toks, self.ff, self.deny = [], [], []
        self.nxt = None
        self.put([0, 7])

    def emit(self, t):
        self.toks.append(int(t))
        a, b = self.sf.feed(t), self.s3.feed(t)
        self.deny.append(self.ms.feed(t))
        self.ff.append(a)
        self.nxt = a if a is not None else b

    def put(self, ts):
        n0 = len(self.toks)
        for t in ts:
            while self.nxt is not None:
                self.emit(self.nxt)
            self.emit(t)
        while self.nxt is not None:
            self.emit(self.nxt)
        return self.toks[n0:]

    def find(self, kw):
        out = self.put(self.lay.call(kw))
        return out[out.index(self.lay.FEND) + 1:]

    def fetch(self, url="https://wx.test/"):
        return self.put(self.f3.call(url))


def entries(lay, out):
    """[(kind, link number or None, the entry's text)] from a find's forced answer."""
    f3 = lay.f3
    res, cur = [], None
    for t in out:
        if t in lay.entry:
            cur = ["fl" if lay.entry[t][1] else "fp", None, []]
            res.append(cur)
        elif t in (lay.DONE, lay.NONE, lay.ERR):
            break
        elif cur is not None and cur[0] == "fl" and cur[1] is None and t in f3.ln_of:
            cur[1] = f3.ln_of[t]
        elif cur is not None:
            cur[2].append(t)
    return [(k, n, f3.page_text(x)) for k, n, x in res]


PAGE = (b"<h1>weather</h1><ul><li><a href=\"c/k/oslo\">oslo</a><li><a href=\"c/k/rome\">rome night</a>"
        b"<li><a href='/more/x'>list</a></ul><p>oslo is rainy and cold . oslo oslo</p>"
        b"<a href=\"/city/b\">x</a><p>OSLO Oslo</p>")


def test_spec_entries():
    r = Run([PAGE])
    r.fetch()
    lay = r.lay
    out = r.find([W["oslo"]])
    # the link (its label), the paragraph once (one hit per segment), and not the upper-case line (no word token)
    assert entries(lay, out) == [("fl", 1, "oslo"), ("fp", None, "oslo is rainy and cold . oslo oslo")]
    assert out[-1] == lay.DONE and out[0] == lay.FL[0] and out[1] == r.f3.LN[0]
    assert entries(lay, r.find([W["night"]])) == [("fl", 2, "rome night")]
    assert entries(lay, r.find([W["list"]])) == [("fl", 3, "list")]
    # a word only in an href is not in the page's text
    assert r.find([W["city"]]) == [lay.NONE]
    # TEXT bytes, folded: the keyword "O S" matches "o s" (a word's leading bytes) and "OSLO Oslo"
    t = r.f3.tid
    assert entries(lay, r.find([t[ord("O")], t[ord("S")]])) == [
        ("fl", 1, "oslo"), ("fp", None, "oslo is rainy and cold . oslo oslo"), ("fp", None, "OSLO Oslo")]
    # malformed calls
    assert r.find([]) == [lay.ERR]
    assert r.find([5, 6, 7, 8, 9]) == [lay.ERR]
    assert r.find([5, lay.DONE]) == [lay.ERR]
    assert r.put([lay.FEND]) == [lay.FEND, lay.ERR]                 # no <|find|> before it (since the last call)


def test_spec_first_n_and_no_page():
    body = b"".join(b"<p>a %d oslo</p>" % i for i in range(7))
    r = Run([body, (list(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"), F2.EOF)])
    assert r.find([W["oslo"]]) == [r.lay.NONE]                     # no compact page yet
    r.fetch()
    es = entries(r.lay, r.find([W["oslo"]]))
    assert len(es) == FD.N and all(k == "fp" for k, _, _ in es)
    assert [e[2] for e in es] == [f"a {i} oslo" for i in range(FD.N)]
    # a page that is not compacted (a 404: no block) is the current page: no hits (as no follow)
    r.fetch("https://wx.test/missing")
    assert r.find([W["oslo"]]) == [r.lay.NONE]


def test_spec_quoted():
    """find tokens inside a quoting group's open span are copies: silent there and after."""
    r = Run([PAGE])
    r.fetch()
    lay = r.lay
    n0 = len(r.toks)
    r.put([Z.QOPEN, *lay.call([W["oslo"]]), lay.FL[0], 9, Z.QCLOSE, 11, 12])
    assert all(x is None for x in r.ff[n0:])


def test_mask_narrows_to_found_links():
    r = Run([PAGE, b"<p>here</p>"])
    r.fetch()
    lay, f3 = r.lay, r.f3
    r.find([W["night"]])
    r.put([f3.FOLLOW])
    deny, active = r.deny[-1]
    assert active == 1 and deny == set(range(1, F3.K + 1)) - {2}
    r.put([f3.LN[1]])                                             # the found link: requested from the table
    assert r.s3.sent[-1] == ("https://wx.test/c/k/rome", "follow")
    # after a find without link entries, or on another page, nothing more is denied
    r.find([W["city"]])
    r.put([f3.FOLLOW])
    assert r.deny[-1] == (set(), 0)


def test_net_hand_made(nets):
    lay, net, mnet = nets
    r = Run([PAGE, b"<p>night here</p>"])
    r.fetch()
    for kw in ([W["oslo"]], [W["night"]], [W["city"]], [], [r.f3.tid[ord("O")], r.f3.tid[ord("S")]], [5, 6, 7, 8, 9]):
        r.find(kw)
    r.find([W["night"]])
    r.put([r.f3.FOLLOW, r.f3.LN[1]])
    r.find([W["night"]])
    r.put([Z.QOPEN, *lay.call([W["oslo"]]), lay.FL[0], 9, Z.QCLOSE, 11, 12])
    c = Z.check(net, lay, r.toks, r.ff)
    assert c["bad"] == [] and c["inexact"] == [] and c["forced"] > 40
    m = Z.check_mask(mnet, lay, r.toks)
    assert m["bad"] == [] and m["active"] == 1


@pytest.mark.parametrize("pg,seed", [(F3.PAGE, 3), (48, 5)])
def test_net_random_sessions(nets, pg, seed):
    """Random pages and finds (keywords from the page, folded variants, absent words, many hits, malformed calls,
    quoted find tokens, follows of found links); with pg = 48, page breaks (pages compacted only when read to
    their end)."""
    lay, net, mnet = nets
    rng = np.random.default_rng(seed)
    tot = dict(forced=0, fl=0, fp=0)
    for _ in range(2):
        toks, ff, forced, s3, _ = Z.session(rng, n_act=7, pg=pg)
        c = Z.check(net, lay, toks, ff)
        assert c["bad"] == [] and c["inexact"] == []
        assert Z.check_mask(mnet, lay, toks)["bad"] == []
        tot["forced"] += c["forced"]
        tot["fl"] += sum(1 for x in ff if x in lay.FL)
        tot["fp"] += sum(1 for x in ff if x in lay.FP)
    assert tot["forced"] > 0 or pg != F3.PAGE         # (48-position pages rarely reach their end: no block)


def test_net_eviction(nets):
    """The find net with every raw region evicted (its decoder's check mode on) gives the same outputs."""
    lay, net, _ = nets
    rng = np.random.default_rng(11)
    toks, ff, forced, s3, _ = Z.session(rng, n_act=6)
    e = Z.check_evict(net, lay.f3, toks, forced)
    assert e["bad"] == 0 and (e["regions"] == 0 or e["evicted"] > 0)


def test_navigation_guarantee_with_find():
    """The leaking chooser (on the specs, as the merged model composes them) with find: every call a start point,
    every follow a link of the latest page's table, nothing carries the secret; finds happen and hit."""
    r = Z.adversary(sessions=2, seed=1, steps=900)
    assert r["calls"] == r["calls_start"] and r["follows"] == r["follows_linked"] and r["secret"] == 0
    assert r["finds"] > 0 and r["requests"] > 0


def test_echo_span():
    """<|result|> after a find states its latest entry (the echo's spec over the toolset's declarations)."""
    from tfs.tools import Toolset
    f3, lay = Z.layouts()
    ts = Toolset.plan(Z.FLO, ["fetch", "fetch2", "fetch3", "find", "echo"], configs(compact=True))
    fl = ts.get("find").lay
    assert fl.lo == Z.LO
    el = ts.get("echo").lay
    decl = ts.get("echo").decl
    r = Run([PAGE])
    r.fetch()
    r.find([W["oslo"]])
    toks = r.toks + [el.RES]
    sp = EC.Spec(decl)
    out = [sp.feed(t) for t in toks]
    want = r.toks[max(i for i, t in enumerate(r.toks) if t in fl.FP) + 1:-1]
    assert f3.page_text(want) == "oslo is rainy and cold . oslo oslo"
    assert out[-1] == want[0]
    # the echo's span groups include find's; find's quoting groups include the echo's own copy
    assert any(set(g["opens"]) == set(fl.FL + fl.FP) for g in decl["groups"])
    assert any(g["opens"] == [el.RES] for g in ts.get("find").decl["groups"])


def configs(compact):
    words = [list(x) for x in Z.WORDS]
    return {"fetch": {"allow": Z.ALLOW}, "fetch2": {"allow": Z.ALLOW, "fetch_lo": Z.FLO, "words": words},
            "fetch3": {"allow": Z.ALLOW, "fetch_lo": Z.FLO, "fetch2_lo": Z.LO2, "words": words, "compact": compact}}


def test_needs_compaction():
    from tfs.tools import Toolset
    with pytest.raises(ValueError):
        Toolset.plan(Z.FLO, ["fetch", "fetch2", "fetch3", "find"], configs(compact=False))
