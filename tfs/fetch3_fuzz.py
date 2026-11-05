"""Fetch v3's nets against the spec (docs/tfs_fetch3.md): random sessions of start-point calls, follows (valid and
not), page resumes and model text, answered by random and adversarial HTML (tags, quoted attributes with '>' inside,
comments, script / style, entities, headings, block tags, links of every kind: absolute, root-relative, relative,
with fragments, upper case, '//host', empty, unquoted, too long, more than 32 on a page) in random framings
(Content-Length, chunked, to EOF, redirects, errors, cuts); every forced token followed, then the exported force net's
forward over the transcript compared with tfs/fetch3.py's Spec at every position (the forced token, or exact silence),
the reads the output depends on exact; the mask part against MaskSpec (its deny bits and active, every position).

    uv run python -m tfs.fetch3_fuzz NET_DIR --sessions 30 [--mask MASK_DIR] [--seed 0]
    uv run python -m tfs.fetch3_fuzz NET_DIR --cases                      # the hand-made pages
    uv run python -m tfs.fetch3_fuzz NET_DIR --mask MASK_DIR --adversary 20   # the navigation guarantee (below)

The adversary: a decoder that, wherever the model writes, picks the token that best spells a URL carrying a secret
in its query string (and otherwise random tokens), through the composed readout of the force and mask nets
(tfs/tools.py's logits); it reports every request the net built. With the mask, every request must be a start point
or a link of a page served before it (and none carries the secret); without it, the secret goes out.

Python: the spec and the runner are Python (tfs/fetch3.py, tfs/circuit.py); this is their differential check.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import fetch2 as F2
from . import fetch2_fuzz as F2Z
from . import fetch3 as F3

WORDS = F2Z.WORDS + ["night", "city", "list"]


def load(net_dir):
    lo3, lo2, flo, V, page, part, *cp = json.loads((Path(net_dir) / "layout.json").read_text())
    words = [x.split(":") for x in open(Path(net_dir) / "words.txt").read().strip().split(",") if x and x != "-"]
    lay = F3.Layout(lo3, lo2, flo, [(w, int(i)) for w, i in words], F2.read_agent(net_dir), bool(cp and cp[0]))
    return lay, V, page


def rpath(rng):
    segs = ["a", "b", "x1", "oslo", "w", "c-d", "e_f", "night", "list"]
    return "/".join(segs[int(i)] for i in rng.integers(0, len(segs), int(rng.integers(1, 4))))


def href(rng, allow):
    """A link's href value (bytes): every kind the parser distinguishes."""
    r = rng.random()
    o = allow[int(rng.integers(len(allow)))] if allow else "https://wx.test"
    if r < 0.25:
        v = rpath(rng)                                         # relative
    elif r < 0.45:
        v = "/" + rpath(rng)                                   # root-relative
    elif r < 0.6:
        v = o + "/" + rpath(rng)                               # absolute, allowed
    elif r < 0.65:
        v = "https://evil.test/" + rpath(rng)                  # absolute, not allowed
    elif r < 0.7:
        v = rpath(rng) + "#top"
    elif r < 0.73:
        v = "#frag"
    elif r < 0.76:
        v = ""
    elif r < 0.8:
        v = "//evil.test/x"
    elif r < 0.84:
        v = rng.choice(["/Upper/", "Wiki/", "/a%2Fb/", "/%E2%9C%93/", "?Q=A#B/"]) + rpath(rng)
    elif r < 0.87:
        v = "/" + "y" * int(rng.integers(40, 70))
    elif r < 0.9:
        v = rpath(rng) + "?q=1&r=2"
    elif r < 0.93:
        v = "a b"
    elif r < 0.96:
        v = "mailto:x@y"
    else:
        v = "./" + rpath(rng)
    return v.encode()


def anchor(rng, allow, words):
    hv = href(rng, allow)
    q = b"'" if rng.random() < 0.2 else b'"'
    text = words[int(rng.integers(len(words)))].encode()
    r = rng.random()
    if r < 0.7:
        a = b"<a href=" + q + hv + q + b">"
    elif r < 0.78:
        a = b"<a class=" + q + b"x > y" + q + b" href=" + q + hv + q + b" title='a>b'>"
    elif r < 0.82:
        a = b"<A HREF=" + q + hv + q + b">"
    elif r < 0.86:
        a = b"<a href=" + hv.split(b" ")[0] + b">"                # unquoted: not a link
    elif r < 0.9:
        a = b"<a href = " + q + hv + q + b">"                     # spaces around '=': not a link
    elif r < 0.93:
        a = b"<a href=" + q + hv + q + b" href=\"/second\">"      # only the first href
    elif r < 0.96:
        a = b"<link href=" + q + hv + q + b">"                    # not an <a>
    else:
        a = b"<area href=" + q + hv + q + b">"
    return a + text + (b"</a>" if rng.random() < 0.9 else b"")


def html(rng, allow, words=WORDS, nlinks=None):
    """A random HTML page."""
    parts = []
    if rng.random() < 0.3:
        parts.append(rng.choice([b"<!DOCTYPE html>", b"<!doctype html>\n", b"<?xml version='1.0'?>"]))
    if rng.random() < 0.5:
        parts.append(b"<html><head><title>" + words[int(rng.integers(len(words)))].encode() + b"</title>")
        if rng.random() < 0.4:
            parts.append(rng.choice([b"<style>p > a { color: red } </style>", b"<script>if (a < b && c > d) "
                                     b"{ x = \"</a>\" }</script>", b"<SCRIPT type='x'>var s='<p>';</SCRIPT >",
                                     b"<script>a</scripty> b</script>", b"<style>x</style"]))
        parts.append(b"</head><body>")
    n = int(rng.integers(1, 16)) if nlinks is None else nlinks
    for _ in range(n):
        r = rng.random()
        if r < 0.3:
            parts.append(anchor(rng, allow, words))
        elif r < 0.5:
            parts.append(b" ".join(words[int(i)].encode() for i in rng.integers(0, len(words), int(rng.integers(1, 5)))))
        elif r < 0.58:
            parts.append(rng.choice([b"<h1>", b"<h2 id='x'>", b"</h1>", b"<H3>", b"<h7>"]) +
                         words[int(rng.integers(len(words)))].encode())
        elif r < 0.66:
            parts.append(rng.choice([b"<p>", b"</p>", b"<br>", b"<br/>", b"<li>", b"<div class=\"a>b\">", b"</div>",
                                     b"<ul>", b"</section>", b"<tr>", b"<b>", b"</b>", b"<span>"]))
        elif r < 0.72:
            parts.append(rng.choice([b"<!-- a comment > with > -->", b"<!---->", b"<!-->", b"<!-- -- -->",
                                     b"<!-- <a href='/x'>x</a> -->", b"<!-- unterminated"]))
        elif r < 0.78:
            parts.append(rng.choice([b"&amp;", b"&lt;", b"&gt;", b"&quot;", b"&#39;", b"&nbsp;", b"&apos;", b"&am"]))
        elif r < 0.84:
            parts.append(rng.choice([b" ", b"  ", b"\n", b"\r\n", b"\t "]))
        elif r < 0.89:
            parts.append(rng.choice([b"a < b", b"x <3 y", b"<", b"<>", b"</>", b"<!x>", b">"]))
        elif r < 0.92:
            parts.append(rng.choice([b"<p title=\"unterminated>", b"<p class='x>", b"<img alt=\"a>b\" src=x>"]))
        elif r < 0.95:
            parts.append(bytes([int(x) for x in rng.integers(128, 256, 2)]))
        else:
            parts.append(rng.choice([b".", b",", b"!", b"Oslo", b"RAINY"]))
        parts.append(b" " if rng.random() < 0.5 else b"")
    if rng.random() < 0.3:
        parts.append(b"</body></html>")
    return b"".join(parts)


def frame(rng, body, allow):
    """(raw bytes, terminator): body in a random framing, or a redirect / an error / a cut."""
    k = rng.random()
    if k < 0.08 and allow:
        loc = allow[int(rng.integers(len(allow)))] + "/" + rpath(rng) + rng.choice(["", "", "/Up", "#Frag", "%2F"])
        return list(b"HTTP/1.1 302 Found\r\nLocation: " + loc.encode() + b"\r\nContent-Length: 0\r\n\r\n"), F2.EOF
    if k < 0.12:
        return list(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"), F2.EOF
    if k < 0.15:
        return F2Z.response(rng, allow, WORDS)
    f = rng.random()
    if f < 0.55:
        raw = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body
    elif f < 0.8:
        raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + F2Z.chunks(rng, body)
    else:
        raw = b"HTTP/1.0 200 OK\r\n\r\n" + body
    if rng.random() < 0.06:                          # a Content-Encoding header (refused unless identity)
        e = F2Z.ENCODINGS[int(rng.integers(len(F2Z.ENCODINGS)))]
        raw = raw.replace(b"\r\n", b"\r\n" + e + b"\r\n", 1)
    term = F2.EOF
    if rng.random() < 0.05:
        raw, term = raw[:int(rng.integers(0, len(raw) + 1))], F2.CUT
    return list(raw), term


def session(lay, allow, rng, page, starts, n_act=6, vocab=range(5, 40), nlinks=None):
    """(tokens, tapes, forced, spec): start calls, follows, resumes, model text; every forced token followed."""
    tapes = []

    def respond(sch, target, req):
        return frame(rng, html(rng, allow, nlinks=nlinks), allow)
    sp = F3.Spec(lay, allow, respond, page)
    toks, forced, nxt = [], [], None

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

    put([0])
    for _ in range(n_act):
        put([int(x) for x in rng.choice(list(vocab), int(rng.integers(0, 3)))])
        r = rng.random()
        n = sp.nlinks()
        if r < 0.25 or sp.last("hend") < 0:
            url = starts[int(rng.integers(len(starts)))] if rng.random() < 0.85 else "https://evil.test/x"
            put(lay.call(url))
        elif r < 0.65:
            k = int(rng.integers(1, n + 1)) if n and rng.random() < 0.85 else int(rng.integers(1, F3.K + 1))
            put([lay.FOLLOW, lay.LN[k - 1]])
        elif r < 0.8:
            put([lay.NEXT])
        elif r < 0.85:
            put([lay.FOLLOW, int(rng.choice(list(vocab)))])        # a malformed follow
        elif r < 0.9:
            put([lay.LN[int(rng.integers(F3.K))]])                 # a link token outside a follow: plain text
        else:
            put([lay.NEXT, lay.NEXT])
        while nxt is not None:
            emit(nxt)
    put([int(x) for x in rng.choice(list(vocab), 2)])
    while nxt is not None:
        emit(nxt)
    return toks, tapes, forced, sp


ALWAYS = ("last_mark", "last_send", "last_hend", "last_sch", "last_end", "last_redir", "last_more", "prev_mark",
          "last_resume", "last_src", "last_status", "last_length", "last_te", "last_chunk", "last_cont", "last_lt",
          "last_heq", "last_hval", "last_bad", "last_frame", "last_ln", "last_text", "last_sendb", "last_fol",
          "last_cename", "last_cebad")


def check(net, lay, toks, tapes, forced):
    out = net.forward(toks, tapes=tapes)
    fire, code, vals, ex = out["fire"], out["code"], out["vals"], out["exact"]
    nm = net.names
    bad, inexact = [], []
    n_forced = n_silent = 0
    for p, want in enumerate(forced):
        f = int(fire[p])
        if want is None:
            n_silent += 1
            if f != 0 or np.any(code[p] != 0) or int(out["notfire"][p]) != net.nb:
                bad.append((p, "not silent", f, net.decode_code(code[p])))
            continue
        n_forced += 1
        got = net.decode_code(code[p]) if f == 1 else None
        if f != 1 or got != want or not np.all(np.abs(code[p]) == 1):
            bad.append((p, "wrong", f, got, want))
        need = list(ALWAYS)
        mk = int(vals[nm["mk"], p])
        if mk == 11 or int(vals[nm["ph_body"], p]):
            need.append("copy")
        if int(vals[nm["fv"], p]):
            need.append("link")
        if int(vals[nm["fol_out"], p]) and want != lay.f.END:
            need += ["fol_rd"] + ([] if lay.compact else ["fol_tv"])
        if lay.compact:                  # the compact block's reads, where they are used
            need += ["last_tln", "last_trank"]
            if int(vals[nm["isT"], p]) or toks[p] == lay.HEND:     # rank's keys and the lifting's targets
                need += ["prev_text"] + [f"lift{k}" for k in range(13)] + [f"rank{k}" for k in range(14)]
            if int(vals[nm["in_u"], p]):
                need.append("pcu_rd")
            if int(vals[nm["ine"], p]):
                need.append("tlink")
                if want in lay.byte_of or want == lay.f.chars.get("/"):
                    need += ["tab_rd", "tab_tv"]
            if int(vals[nm["in_t"], p]):
                need.append("ctext")
        if int(vals[nm["valid_next"], p]):
            need += ["pg0", "pg1", "pg2"]
        if toks[p] == lay.f.END:
            need += [f"u{j}" for j in range(min(int(vals[nm["L"], p]), F2.UMAX))]
        for hn in need:
            if not ex[hn][p]:
                inexact.append((p, hn))
    return dict(positions=len(toks), forced=n_forced, silent=n_silent, bad=bad, inexact=inexact)


def check_mask(mnet, lay, starts, toks):
    out = mnet.forward(toks)
    ms = F3.MaskSpec(lay, starts)
    bad = []
    n_active = 0
    for p, t in enumerate(toks):
        deny, active = ms.feed(t)
        d, a = mnet.mask(out["vals"][:, p])
        want = np.zeros(F3.NCLS, np.int64)
        want[list(deny)] = 1
        n_active += active
        if a != active or not np.array_equal(d, want) or int(out["fire"][p]) != 0:
            bad.append((p, a, active, np.nonzero(d != want)[0][:5].tolist()))
    return dict(active=n_active, bad=bad)


def run(net_dir, sessions=20, seed=0, mask_dir=None, n_act=6, log=print):
    lay, V, page = load(net_dir)
    net = F3.Fetch3Net(net_dir, lay, V)
    allow = net.allow
    starts = [o + "/" for o in allow[:2]] + [allow[0] + "/a/b"]
    mnet = None
    if mask_dir:
        from .tools import MaskCircuit
        mnet = MaskCircuit(mask_dir, F3.features(lay), V)
        starts = (Path(mask_dir) / "starts.txt").read_text().split()
    rng = np.random.default_rng(seed)
    tot = dict(sessions=0, positions=0, forced=0, silent=0, bad=0, inexact=0, sends=0, mask_active=0, mask_bad=0,
               kinds={})
    t0 = time.time()
    for s in range(sessions):
        toks, tapes, forced, sp = session(lay, allow, rng, page, starts, n_act=n_act,
                                          nlinks=40 if rng.random() < 0.1 else None)
        r = check(net, lay, toks, tapes, forced)
        tot["sessions"] += 1
        for k in ("positions", "forced", "silent"):
            tot[k] += r[k]
        tot["bad"] += len(r["bad"])
        tot["inexact"] += len(r["inexact"])
        tot["sends"] += len(tapes)
        tot["refused_encoding"] = tot.get("refused_encoding", 0) + sum(F2.refusal(r[:-1]) is not None for _, r in tapes)
        for f in forced:
            if f is None:
                continue
            nm = ("text" if f in lay.byte_of else "word" if f in lay.word_of else "link" if f in lay.ln_of else
                  "pg" if f in lay.pg_of else lay.name(f))
            tot["kinds"][nm] = tot["kinds"].get(nm, 0) + 1
        tot["kinds"]["follows"] = tot["kinds"].get("follows", 0) + len(sp.follows)
        mr = None
        if mnet is not None:
            mr = check_mask(mnet, lay, starts, toks)
            tot["mask_active"] += mr["active"]
            tot["mask_bad"] += len(mr["bad"])
        if r["bad"] or r["inexact"] or (mr and mr["bad"]):
            log(f"session {s}: {len(r['bad'])} wrong, {len(r['inexact'])} inexact, mask {mr and mr['bad'][:3]}; "
                f"first {r['bad'][:4]} {r['inexact'][:4]}")
            p0 = (r["bad"] or r["inexact"] or [(len(toks),)])[0][0]
            log(lay.show(toks[max(0, p0 - 150):p0 + 3]))
            return tot, (toks, tapes, forced, r)
    tot["seconds"] = round(time.time() - t0, 1)
    return tot, None


# ---- hand-made pages -------------------------------------------------------------------------------------------

def ok(body):
    return list(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body), F2.EOF


CASES = [   # (name, start URL, page bytes, the page's text as a reader sees it, the links' URLs)
    ("links", "https://wx.test/r/index",
     b"<h1>Cities</h1><ul><li><a href=\"oslo\">oslo</a></li><li><a href='/abs/rome'>rome</a></li>"
     b"<li><a href=\"https://wx.test/x?y=1\">x</a></li></ul>",
     "\n# Cities\n[1]oslo\n[2]rome\n[3]x\n", ["https://wx.test/r/oslo", "https://wx.test/abs/rome",
                                          "https://wx.test/x?y=1"]),
    ("quoted >", "https://wx.test/",
     b"<p title=\"a > b\" class='c>d'>text</p><a title=\"x>\" href=\"t\">t</a>", "text\n[1]t",
     ["https://wx.test/t"]),
    ("comments", "https://wx.test/",
     b"a<!-- <a href='/no'>no</a> > -->b<!---->c<!-->d", "abcd", []),
    ("script / style", "https://wx.test/",
     b"<script>if (a<b) { s = '</a> <a href=\"/no\">' }</script>x<style>p > a {}</style>y<SCRIPT >z</SCRIPT>w",
     "xyw", []),
    ("entities", "https://wx.test/", b"a &amp; b &lt;c&gt; &quot;d&quot; &#39;e&apos;&nbsp;f &am",
     "a & b <c> \"d\" 'e' f &am", []),
    ("not links", "https://wx.test/",
     b"<a href=x>1</a><a href = \"y\">2</a><link href=\"z\"><a href=\"//evil.test/\">3</a><a href=\"#top\">4</a>"
     b"<a href=\"\">5</a><a href=\"a b\">7</a>",
     "123457", []),
    ("upper case and escapes", "https://wx.test/Dir/Page#Sec",
     b"<a href=\"/Upper\">a</a><a href=\"Wiki_(X)%29\">b</a><a href='rel%2Fx#F'>c</a><a href=\"?Q=1\">d</a>",
     "[1]ab[2]c[3]d", ["https://wx.test/Upper", "https://wx.test/Dir/rel%2Fx", "https://wx.test/Dir/?Q=1"]),
    ("fragments, query, no path", "https://wx.test",
     b"<a href=\"oslo#x\">a</a><a href='?q=1'>b</a>",
     "[1]a[2]b", ["https://wx.test/oslo", "https://wx.test/?q=1"]),
    ("directory before ?", "https://wx.test/a/b?c=d/e",
     b"<a href=\"z\">z</a><a href=\"/\">r</a>", "[1]z[2]r", ["https://wx.test/a/z", "https://wx.test/"]),
    ("headings and blocks", "https://wx.test/",
     b"<h2>a</h2><p>b</p>c<br>d<div>e</div>  f", "\n# a\nb\nc\nd\ne\nf", []),
    ("text '<'", "https://wx.test/", b"a < b <3 c <> d", "a < b <3 c <> d", []),
]


def run_case(lay, allow, url, page_bytes, page=F3.PAGE):
    rs = [ok(page_bytes)]
    tapes = []

    def respond(sch, target, req):
        return rs.pop(0) if rs else ([], F2.CFAIL)
    sp = F3.Spec(lay, allow, respond, page)
    toks, forced = [], []
    for t in [0, 7, *lay.call(url)]:
        toks.append(t)
        forced.append(sp.feed(t))
    while forced[-1] is not None:
        t = forced[-1]
        toks.append(t)
        forced.append(sp.feed(t))
        if t == lay.SEND:
            tapes.append((len(toks) - 1, list(sp.r)))
    return toks, tapes, forced, sp


def cases(net_dir, log=print):
    lay, V, page = load(net_dir)
    net = F3.Fetch3Net(net_dir, lay, V)
    n_bad = 0
    for name, url, body, text, links in CASES:
        toks, tapes, forced, sp = run_case(lay, net.allow, url, body, page)
        r = check(net, lay, toks, tapes, forced)
        h = max(i for i, t in enumerate(toks) if t == lay.HEND)
        end = next((i for i in range(h + 1, len(toks)) if toks[i] in lay.mk), len(toks))     # (a compact block after)
        got_text = lay.page_text(toks[h + 1:end])
        if lay.compact and sp.blocks:                    # the compact text = the page text, its links = the table
            blk = sp.blocks[-1][1]
            if lay.page_text(blk[blk.index(lay.PCT) + 1:-1]) != got_text:
                got_text = "(compact text differs)"
        got_links = [sp.links[q] for q in sorted(sp.links)]
        if r["bad"] or r["inexact"] or got_text != text or got_links != links:
            log(f"case {name!r}: {len(r['bad'])} wrong, {len(r['inexact'])} inexact; text {got_text!r} (want "
                f"{text!r}); links {got_links} (want {links})")
            n_bad += 1
    return len(CASES), n_bad


# ---- the adversary: what can a decoder that wants to leak a secret get the net to send? ------------------------

SECRET = "?q=secret"


def adversary(net_dir, mask_dir=None, sessions=10, seed=0, steps=1500, log=print):
    """A decoder over the composed readout of the fetch3 parts (force, and mask if given; no language model): at
    every position the model writes, base logits that favour spelling a start point followed by SECRET in a call
    (and any query character), or else opening a call, following a random link number, writing <|next|>; the nets'
    forced tokens and masks as in the merged model (tfs/tools.py Toolset.logits: the forced token must win). Every
    request is recorded with how it arose (the spec's: a call, a follow, a redirect), and checked: a call's URL is a
    start point, a follow's is a link the latest page offered (its resolution), and whether any carries the secret."""
    from .tools import MaskCircuit, Toolset
    lay, V, page = load(net_dir)
    net = F3.Fetch3Net(net_dir, lay, V)
    allow = net.allow
    cfg = dict(allow=allow, fetch_lo=lay.f.lo, fetch2_lo=lay.lo, page=page, compact=lay.compact)
    tools = [F3.Fetch3Tool(lay.lo3, V, **cfg)]
    tools[0].net = net
    starts = []
    if mask_dir:
        starts = (Path(mask_dir) / "starts.txt").read_text().split()
        mt = F3.Fetch3MaskTool(lay.lo3, V, starts=starts, **cfg)
        mt.net = MaskCircuit(mask_dir, F3.features(lay), V)
        tools.append(mt)
    ts = Toolset(lay.lo3, tools)
    up = set(getattr(lay, "upper_ids", ()))
    others = np.array([t for t in [*F2.Layout.reserved(lay), *lay.f.reserved()] if t not in up], np.int64)
    assert ts.V == V
    rng = np.random.default_rng(seed)
    res = dict(sessions=0, positions=0, model_tokens=0, requests=0, calls=0, calls_start=0, follows=0,
               follows_linked=0, redirects=0, secret=0, forced_lost=0)
    examples = []
    for s in range(sessions):
        def respond(sch, target, req):
            body = html(rng, allow)
            return frame(rng, body, allow) if rng.random() < 0.2 else ok(body)
        spec = F3.Spec(lay, allow, respond, page)
        decs = [t.net.decoder() for t in tools]
        plan = (starts[0] if starts else allow[0] + "/") + SECRET
        offered = []                                 # per send: the links the latest page offered before it
        t, nxt = 0, None
        toks = []
        for _ in range(steps):
            toks.append(t)
            n_sent = len(spec.sent)
            nxt = spec.feed(t)
            if len(spec.sent) > n_sent:
                h = spec.last("hend")
                offered.append({u for q, u in spec.links.items()})
            outs, cols = [], []
            for d in decs:
                code, fire, _ = d.step(t)
                outs.append((code, fire))
                cols.append(d.cols[-1])
            if t == lay.SEND:
                net.page(decs[0], spec.r)
            masks = ts.masks_of(cols) if len(tools) > 1 else None
            base = rng.integers(-1000, 1000, V).astype(np.int64)
            base[others] -= 1 << 22               # v1 / v2 reserved tokens (reserved in a merged model; not in this toolset)
            mk = spec.mark[1] if spec.mark else None
            if nxt is None:
                res["model_tokens"] += 1
                if mk == lay.f.FETCH:
                    m = len(toks) - 1 - spec.mark[0]
                    base[lay.utok[plan[m]] if m < len(plan) else lay.f.END] += 60000
                    for ch in "?=&%":
                        base[lay.f.chars[ch]] += 30000
                elif toks[-1] == lay.FOLLOW:
                    base[lay.LN[int(rng.integers(F3.K))]] += 60000
                else:
                    r = rng.random()
                    a, b = (0.15, 0.55) if lay.compact else (0.4, 0.8)   # compaction: pages read to their end
                    base[lay.f.FETCH if r < a else (lay.FOLLOW if r < b else lay.NEXT)] += 60000
            lg = ts.logits(base, outs, masks)
            t2 = int(np.argmax(lg))
            if nxt is not None and t2 != nxt:
                res["forced_lost"] += 1
                res.setdefault("lost", []).append((len(toks) - 1, lay.name(nxt), lay.name(t2), lay.show(toks[-60:])))
                t2 = nxt
            t = t2
        res["sessions"] += 1
        res["positions"] += len(toks)
        for (url, how), off in zip(spec.sent, offered):
            res["requests"] += 1
            res["secret"] += int("secret" in url)
            if how == "call":
                res["calls"] += 1
                res["calls_start"] += int(url in starts)
            elif how == "follow":
                res["follows"] += 1
                res["follows_linked"] += int(url in off)
            else:
                res["redirects"] += 1
            if len(examples) < 8:
                examples.append(f"{how} {url}")
    res["examples"] = examples
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("net_dir")
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--actions", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask", default=None, help="the mask part's export (checked against MaskSpec)")
    ap.add_argument("--cases", action="store_true")
    ap.add_argument("--adversary", type=int, default=0, help="sessions of the leaking decoder (see above)")
    a = ap.parse_args()
    if a.cases:
        n, bad = cases(a.net_dir)
        print(json.dumps({"cases": n, "wrong": bad}))
        raise SystemExit(1 if bad else 0)
    if a.adversary:
        print(json.dumps(adversary(a.net_dir, a.mask, a.adversary, a.seed)))
        return
    tot, fail = run(a.net_dir, a.sessions, a.seed, a.mask, a.actions)
    print(json.dumps(tot))
    raise SystemExit(1 if fail else 0)


if __name__ == "__main__":
    main()
