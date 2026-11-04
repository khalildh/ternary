"""Fetch v2's net against its spec (docs/tfs_fetch2.md): random sessions of calls and random HTTP responses (good,
redirected, chunked, malformed, cut), every forced token followed, then the exported net's forward over the whole
transcript compared with the spec at every position: the forced token where the spec forces one, exact silence
elsewhere, and every read the output depends on exact.

    uv run python -m tfs.fetch2_fuzz NET_DIR --sessions 40 [--seed 0]       # NET_DIR: tfs.fetch2 export

Python: the spec and the net runner are Python (tfs/fetch2.py, tfs/circuit.py), this is their differential check.
"""

import argparse
import json
import time

import numpy as np

from . import fetch2 as F2

WORDS = ["oslo", "is", "rainy", "and", "cold", "paris", "sunny", "the", "weather", "in", "a", "x1"]


def html_text(rng, words):
    """A body: words, spaces, tags, entities, upper case, punctuation, a few non-ASCII bytes."""
    out = []
    for _ in range(int(rng.integers(1, 14))):
        r = rng.random()
        if r < 0.45:
            out.append(words[int(rng.integers(len(words)))].encode())
        elif r < 0.55:
            out.append(rng.choice([b"<p>", b"</p>", b"<b>", b"<a href=\"/x\">", b"</a>", b"<br/>", b"<!-- c -->"]))
        elif r < 0.65:
            out.append(rng.choice([b"&amp;", b"&lt;", b"&gt;", b"&quot;", b"&#39;", b"&nbsp;", b"&apos;", b"&am", b"&"]))
        elif r < 0.75:
            out.append(rng.choice([b" ", b"  ", b"\n", b"\r\n", b"\t ", b" \n "]))
        elif r < 0.82:
            out.append(rng.choice([b".", b",", b"!", b"?", b">", b"Oslo", b"RAINY", b"x2y"]))
        elif r < 0.86:
            out.append(bytes([int(x) for x in rng.integers(128, 256, int(rng.integers(1, 3)))]))
        elif r < 0.9:
            out.append(rng.choice([b"\x00", b"\x7f", b"\x01"]))
        out.append(b" " if rng.random() < 0.6 else b"")
    return b"".join(out)


def chunks(rng, body):
    """body in chunked encoding (lower / upper hex, sizes 1..)."""
    out, i = [], 0
    while i < len(body):
        n = int(rng.integers(1, 12))
        part = body[i:i + n]
        hx = format(len(part), "x")
        if rng.random() < 0.3:
            hx = hx.upper()
        if rng.random() < 0.1:
            hx = "0" + hx
        out.append(hx.encode() + b"\r\n" + part + b"\r\n")
        i += n
    out.append(b"0\r\n\r\n")
    return b"".join(out)


ENCODINGS = [b"Content-Encoding: gzip", b"content-encoding: deflate", b"Content-Encoding: br",
             b"Content-Encoding: identity", b"CONTENT-ENCODING: IDENTITY", b"Content-Encoding:gzip",
             b"Content-Encoding:  identity", b"Content-Encoding: identity, gzip", b"Content-Encoding: x-gzip",
             b"Content-Encoding: ", b"Content-Encoding: identityx", b"Content-Encoding: zstd",
             b"X-Content-Encoding: gzip", b"Content-Encodings: gzip"]


def compress(rng, body, enc):
    """body compressed as `enc` would be (gzip / deflate; br: random bytes, as brotli is not in the stdlib)."""
    import gzip
    import zlib
    if enc == b"gzip":
        return gzip.compress(body, mtime=0)
    if enc == b"deflate":
        return zlib.compress(body)
    return bytes([int(x) for x in rng.integers(0, 256, max(1, len(body) // 2))])


def response(rng, allow, words):
    """(raw bytes, terminator) of a random response."""
    body = html_text(rng, words)
    k = rng.random()
    st = b"HTTP/1.1 200 OK" if rng.random() < 0.8 else b"HTTP/1.0 200 OK"
    hdrs = [b"Server: t", b"Content-Type: text/html"]
    framing = rng.random()
    if framing < 0.4:
        cl = len(body) - int(rng.integers(-3, 2)) * (rng.random() < 0.15)
        hdrs.append(rng.choice([b"Content-Length: ", b"content-length: ", b"CONTENT-LENGTH: "]) + str(max(cl, 0)).encode())
        payload = body + (b"extra" if rng.random() < 0.2 else b"")
    elif framing < 0.75:
        hdrs.append(rng.choice([b"Transfer-Encoding: chunked", b"transfer-encoding: Chunked"]))
        payload = chunks(rng, body)
        r = rng.random()
        if r < 0.1:
            payload = payload.replace(b"\r\n", b"\n", 1)
        elif r < 0.2:
            payload = payload[:-2]
        elif r < 0.25:
            payload = b"zz\r\n" + payload
        elif r < 0.3:
            payload = payload.replace(b"0\r\n\r\n", b"0\r\nX-T: 1\r\n\r\n")
    else:
        payload = body
    if k < 0.3:                                      # a redirect
        code = int(rng.choice([301, 302, 303, 307, 308]))
        st = b"HTTP/1.1 %d Moved" % code
        r = rng.random()
        if r < 0.7 and allow:
            loc = allow[int(rng.integers(len(allow)))] + "/" + rng.choice(
                ["a", "b/c", "oslo", "r?x=1", "", "Wiki/Ternary", "a%2Fb", "c#Frag", "#", "A%3a"])
        elif r < 0.75:
            loc = "https://evil.test/x"
        elif r < 0.85:
            loc = "/relative"
        elif r < 0.92:
            loc = (allow[0] if allow else "https://a.b") + "/" + "y" * 70
        else:
            loc = (allow[0] if allow else "https://a.b") + rng.choice(["/UPPER", "/a b", "/a\"b", "/<x>"])
        hdrs.append(rng.choice([b"Location: ", b"location: ", b"LOCATION:  "]) + loc.encode())
        payload = b""
        hdrs.append(b"Content-Length: 0")
    elif k < 0.37:
        st = rng.choice([b"HTTP/1.1 404 Not Found", b"HTTP/1.1 500 X", b"HTTP/2 200 OK", b"HTTP/1.1 20 OK",
                         b"HTTP/1.1 200", b"http/1.1 200 OK", b"HTTP/1.1 3O2 X"])
    if rng.random() < 0.18:                          # Content-Encoding: refused unless exactly identity
        e = ENCODINGS[int(rng.integers(len(ENCODINGS)))]
        hdrs.append(e)
        v = e.split(b":", 1)[1].strip().lower()
        if v in (b"gzip", b"deflate", b"br") and rng.random() < 0.7 and payload:
            payload = compress(rng, payload, v)
    rng.shuffle(hdrs)
    head = st + b"\r\n" + b"".join(h + b"\r\n" for h in hdrs) + b"\r\n"
    if rng.random() < 0.05:
        head = head.replace(b"\r\n\r\n", b"\n\n")
    raw = head + payload
    t = rng.random()
    term = F2.EOF
    if t < 0.08:
        raw = raw[:int(rng.integers(0, len(raw) + 1))]
    elif t < 0.13:
        raw = raw[:int(rng.integers(0, len(raw) + 1))]
        term = F2.CUT
    elif t < 0.16:
        raw, term = b"", F2.CFAIL
    elif t < 0.19:
        raw = bytes([int(x) for x in rng.integers(0, 256, int(rng.integers(0, 40)))])
    return list(raw), term


def session(lay, allow, rng, n_calls=3, vocab=range(5, 40), words=WORDS):
    """(tokens, tapes [(d, tape)], spec-forced per position)."""
    from . import fetch as F
    tapes = []

    def respond(sch, target, req):
        r, t = response(rng, allow, words)
        return r, t

    sp = F2.Spec(lay, allow, respond)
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

    def word(n):
        return "".join(F.CHARS[int(i)] for i in rng.integers(0, 36, n))

    def path():
        """A path in v2's URL characters: lower and upper case, %XX escapes (either case), a fragment."""
        r = rng.random()
        w = word(int(rng.integers(1, 8)))
        if r < 0.2:
            return "/" + w.capitalize() + "/" + word(2).upper()
        if r < 0.3:
            return "/" + w + rng.choice(["%2F", "%2f", "%20", "%E2%9C%93", "%"]) + word(2)
        if r < 0.45:
            return "/" + w + "#" + rng.choice(["Frag", "x", "", "a#b", "/c?d=E"])
        return "/" + w

    put([0])
    for _ in range(n_calls):
        put([int(x) for x in rng.choice(list(vocab), int(rng.integers(0, 3)))])
        r = rng.random()
        if allow and r < 0.75:
            url = allow[int(rng.integers(len(allow)))] + rng.choice(["", path(), path(), "/a/b?q=1", "/x", "#top",
                                                                     "/A/b?Q=1#F"])
        elif r < 0.85:
            url = "https://evil.test/" + word(3)
        else:
            url = rng.choice(["ftp://x.y/", "https:/a", "", "https://" + word(70), "HTTPS://WX.TEST/a",
                              "https://WX.test/", "https://#x", "http://#", "https://wx.test" + "#" * 60])
        call = lay.call(url[:F2.UMAX + 2])
        if rng.random() < 0.05:
            call = [lay.f.END]
        put(call)
        while nxt is not None:
            emit(nxt)
    put([int(x) for x in rng.choice(list(vocab), 2)])
    while nxt is not None:
        emit(nxt)
    return toks, tapes, forced


# the heads every forced token depends on (with the copy head inside a response; the URL slot heads are exact where
# the URL is, the lookback heads at the positions they read)
USED = ("last_mark", "last_send", "last_hend", "last_sch", "last_end", "last_redir", "last_text", "last_src",
        "last_status", "last_length", "last_te", "last_tag", "last_chunk", "prev_mark", "last_cename", "last_cebad")


def check(net, lay, toks, tapes, forced):
    """Per position: the net's (fire, token) against the spec's forced token; exactness of the reads used.
    Returns a dict of counts and a list of mismatches."""
    out = net.forward(toks, tapes=tapes)
    fire, code = out["fire"], out["code"]
    bad = []
    n_forced = n_silent = 0
    for p, want in enumerate(forced):
        f = int(fire[p])
        if want is None:
            n_silent += 1
            if f != 0 or np.any(code[p] != 0) or int(out["notfire"][p]) != net.nb:
                bad.append((p, "not silent", f, None))
        else:
            n_forced += 1
            got = net.decode_code(code[p]) if f == 1 else None
            if f != 1 or got != want or not np.all(np.abs(code[p]) == 1):
                bad.append((p, "wrong", f, got, want))
    # exactness: the heads every forced position depends on
    inexact = []
    for p, want in enumerate(forced):
        if want is None:
            continue
        for hn in USED:
            if not out["exact"][hn][p]:
                inexact.append((p, hn))
        if tapes and p >= tapes[0][0]:
            mk = int(out["vals"][net.names["mk"], p])
            if mk in (11, 12, 13) and not out["exact"]["copy"][p]:
                inexact.append((p, "copy"))
    return dict(positions=len(toks), forced=n_forced, silent=n_silent, bad=bad, inexact=inexact)


def run(net_dir, sessions=20, seed=0, allow=None, n_calls=3, log=print):
    from .tools import Toolset   # noqa: F401  (the runner's imports)
    lo, flo, V = (int(x) for x in json.loads((__import__("pathlib").Path(net_dir) / "layout.json").read_text()))
    words = [(w, i) for w, i in (x.split(":") for x in open(f"{net_dir}/words.txt").read().strip().split(",")
                                  if x and x != "-")]
    lay = F2.Layout(lo, flo, [(w, int(i)) for w, i in words], F2.read_agent(net_dir))
    net = F2.Fetch2Net(net_dir, lay, V)
    allow = allow if allow is not None else net.allow
    rng = np.random.default_rng(seed)
    tot = dict(sessions=0, positions=0, forced=0, silent=0, bad=0, inexact=0, sends=0, kinds={})
    t0 = time.time()
    for s in range(sessions):
        toks, tapes, forced = session(lay, allow, rng, n_calls=n_calls)
        r = check(net, lay, toks, tapes, forced)
        tot["sessions"] += 1
        for k in ("positions", "forced", "silent"):
            tot[k] += r[k]
        tot["bad"] += len(r["bad"])
        tot["inexact"] += len(r["inexact"])
        tot["sends"] += len(tapes)
        tot["refused_encoding"] = tot.get("refused_encoding", 0) + sum(F2.refusal(r[:-1]) is not None for _, r in tapes)
        for f in forced:
            if f is not None:
                nm = "text" if f in lay.byte_of else ("word" if f in lay.word_of else lay.name(f))
                tot["kinds"][nm] = tot["kinds"].get(nm, 0) + 1
        if r["bad"] or r["inexact"]:
            log(f"session {s}: {len(r['bad'])} wrong, {len(r['inexact'])} inexact; first {r['bad'][:3]} "
                f"{r['inexact'][:3]}")
            log(lay.show(toks))
            return tot, (toks, tapes, forced, r)
    tot["seconds"] = round(time.time() - t0, 1)
    return tot, None


LIVE_ALLOW = ["https://wx.test", "http://127.0.0.1:8000", "http://dead.test"]


class Server:
    """A local HTTP server on a raw socket that answers each connection with the next queued response's bytes and
    closes (EOF); every request it read is kept."""

    def __init__(self):
        import socket
        import threading
        self.queue, self.requests = [], []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            with c:
                c.settimeout(5)
                data = b""
                try:
                    while b"\r\n\r\n" not in data and len(data) < 65536:
                        x = c.recv(4096)
                        if not x:
                            break
                        data += x
                    self.requests.append(data)
                    c.sendall(self.queue.pop(0) if self.queue else b"")
                except OSError:
                    pass

    def close(self):
        self.sock.close()


def live(net_dir, sessions=10, seed=0, n_calls=3, log=print):
    """The net's incremental decoder with the runtime: at each forced <|h_send|> the request block is read from the
    decoder's tokens and sent by tfs/fetch2_rt.py's Pipe to a local server (random responses, random byte caps, a dead
    origin), the bytes it got back paged in; at every step the decoder's output is compared with the spec's, fed the
    same bytes. Returns totals (and the failing session, if any)."""
    import socket
    from . import fetch2_rt as FR2
    lo, flo, V = (int(x) for x in json.loads((__import__("pathlib").Path(net_dir) / "layout.json").read_text()))
    words = [x.split(":") for x in open(f"{net_dir}/words.txt").read().strip().split(",") if x and x != "-"]
    lay = F2.Layout(lo, flo, [(w, int(i)) for w, i in words], F2.read_agent(net_dir))
    net = F2.Fetch2Net(net_dir, lay, V)
    assert net.allow == LIVE_ALLOW, f"the live fuzz needs a net built for {LIVE_ALLOW}"
    srv = Server()
    dead = socket.socket()
    dead.bind(("127.0.0.1", 0))
    dead_port = dead.getsockname()[1]
    dead.close()                                       # nothing listens there: the connection is refused
    rng = np.random.default_rng(seed)
    tot = dict(sessions=0, positions=0, forced=0, silent=0, bad=0, inexact=0, sends=0, cut=0, cfail=0, requests_exact=0,
               ends={})
    t0 = time.time()
    try:
        for s in range(sessions):
            pipe = FR2.Pipe(LIVE_ALLOW, allow_private=True, max_bytes=int(rng.choice([64, 200, 4096, 8192])),
                            resolve={"wx.test:443": ("127.0.0.1", srv.port), "127.0.0.1:8000": ("127.0.0.1", srv.port),
                                     "dead.test:80": ("127.0.0.1", dead_port)})
            got_resp = {}

            def respond(sch, target, req):
                return got_resp.pop("r")
            toks, tapes, forced = session(lay, LIVE_ALLOW, np.random.default_rng(int(rng.integers(1 << 30))),
                                          n_calls=n_calls)
            # the session's calls, replayed live: model-written tokens are the session's; forced ones the decoder's
            sp = F2.Spec(lay, LIVE_ALLOW, respond)
            dec = net.decoder()
            nreq0 = len(srv.requests)
            written = [t for t, f in zip(toks, [None] + forced[:-1]) if f is None]
            out, want, i = [], None, 0
            n_bad = n_inexact = n_forced = 0
            sent = []
            while True:
                if want is None:
                    if i >= len(written):
                        break
                    t = written[i]
                    i += 1
                else:
                    t = want
                n0 = len(dec.inexact)
                code, fire, _ = dec.step(t)
                out.append(t)
                mk = dec.wire("mk")
                got = net.decode_code(code) if fire == 1 else None
                if got == lay.SEND and fire == 1:            # the runtime: read the block, send it, page the tape in
                    blk = FR2.parse_block(lay, dec.tokens)
                    srv.queue.append(bytes(response(rng, LIVE_ALLOW, WORDS)[0]))
                    body, term, rec = pipe.send(*blk)
                    if term != F2.CFAIL:
                        sent.append(blk[2])
                    tot["cut"] += int(term == F2.CUT)
                    tot["cfail"] += int(term == F2.CFAIL)
                    if term == F2.CFAIL and srv.queue:
                        srv.queue.pop()
                    net.page(dec, body + [term])
                    got_resp["r"] = (body, term)
                want = sp.feed(t)
                if want is not None:
                    n_inexact += sum(1 for _, hn in dec.inexact[n0:] if hn in USED or (hn == "copy" and mk in (11, 12, 13)))
                    n_forced += 1
                    if got != want:
                        n_bad += 1
                elif fire != 0 or np.any(code != 0):
                    n_bad += 1
                if n_bad:
                    break
            tot["sessions"] += 1
            tot["positions"] += len(out)
            tot["forced"] += n_forced
            tot["silent"] += len(out) - n_forced
            tot["bad"] += n_bad
            tot["sends"] += len(sent)
            tot["requests_exact"] += int(srv.requests[nreq0:] == sent)
            for f in [x for x in sp.toks if x in (lay.f.DONE, lay.f.FAIL, lay.f.CUT, *lay.REDIR)]:
                nm = lay.name(f)
                tot["ends"][nm] = tot["ends"].get(nm, 0) + 1
            if n_bad:
                log(f"live session {s}: wrong at position {len(out) - 1}")
                log(lay.show(out))
                return tot, out
            tot["inexact"] += n_inexact
    finally:
        srv.close()
    tot["seconds"] = round(time.time() - t0, 1)
    return tot, None


def run_call(lay, url, responses, allow=None):
    """The transcript of one call with the given responses (one per send, as (bytes, terminator)), every forced token
    followed; returns (tokens, tapes, forced)."""
    allow = LIVE_ALLOW if allow is None else allow
    rs = list(responses)
    tapes = []

    def respond(sch, target, req):
        return rs.pop(0) if rs else ([], F2.CFAIL)
    sp = F2.Spec(lay, allow, respond)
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
    return toks, tapes, forced


def ok(body, extra=b""):
    return list(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body + extra), F2.EOF


def chunked(parts, tail=b"0\r\n\r\n"):
    enc = b"".join(format(len(p), "x").encode() + b"\r\n" + p + b"\r\n" for p in parts) + tail
    return list(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + enc), F2.EOF


def encoded(enc, body=b"oslo is rainy", last=False):
    """A 200 response with a Content-Encoding header (gzip / deflate bodies really compressed); last: the header is
    the head's last line."""
    import gzip
    import zlib
    v = enc.split(b":", 1)[1].strip().lower() if enc.lower().startswith(b"content-encoding:") else b""
    data = gzip.compress(body, mtime=0) if v == b"gzip" else zlib.compress(body) if v == b"deflate" else body
    hs = [b"Content-Length: %d" % len(data), enc]
    if not last:
        hs.reverse()
    return list(b"HTTP/1.1 200 OK\r\n" + b"".join(h + b"\r\n" for h in hs) + b"\r\n" + data), F2.EOF


def redirect(loc, code=302, name=b"Location: "):
    return list(b"HTTP/1.1 %d Found\r\n" % code + name + loc.encode() + b"\r\nContent-Length: 0\r\n\r\n"), F2.EOF


CASES = [   # (name, url, responses, the response's last forced token: done / fail / cut / deny / err, text)
    ("length", "https://wx.test/oslo", [ok(b"<p>oslo is rainy</p>")], "done", None),
    ("length extra bytes", "https://wx.test/a", [ok(b"hi", b"junk")], "done", None),
    ("length short", "https://wx.test/a", [(ok(b"hello")[0][:-2], F2.EOF)], "fail", None),
    ("length zero", "https://wx.test/a", [ok(b"")], "done", None),
    ("to eof", "http://127.0.0.1:8000/x", [(list(b"HTTP/1.0 200 OK\r\n\r\nplain text"), F2.EOF)], "done", None),
    ("chunked", "https://wx.test/c", [chunked([b"<b>os", b"lo</b> &amp; x"])], "done", None),
    ("chunked upper hex", "https://wx.test/c", [(list(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: Chunked\r\n\r\n"
                                                      b"1A\r\n" + b"y" * 26 + b"\r\n0\r\n\r\n"), F2.EOF)], "done", None),
    ("chunked trailer", "https://wx.test/c", [chunked([b"ab"], b"0\r\nX: 1\r\n\r\n")], "fail", None),
    ("chunked bad size", "https://wx.test/c", [(list(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                                                     b"zz\r\nab\r\n0\r\n\r\n"), F2.EOF)], "fail", None),
    ("chunked no crlf", "https://wx.test/c", [(list(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                                                    b"2\r\nabX\r\n0\r\n\r\n"), F2.EOF)], "fail", None),
    ("redirect", "https://wx.test/a", [redirect("https://wx.test/b"), ok(b"moved")], "done", None),
    ("redirect to http", "https://wx.test/a", [redirect("http://127.0.0.1:8000/z", 301), ok(b"z")], "done", None),
    ("three redirects", "https://wx.test/a", [redirect("https://wx.test/b")] * 3 + [ok(b"x")], "done", None),
    ("four redirects", "https://wx.test/a", [redirect("https://wx.test/b")] * 4 + [ok(b"x")], "fail", None),
    ("redirect off the list", "https://wx.test/a", [redirect("https://evil.test/b")], "fail", None),
    ("redirect relative", "https://wx.test/a", [redirect("/b")], "fail", None),
    ("redirect two spaces", "https://wx.test/a", [redirect("https://wx.test/b", 307, b"Location:  ")], "fail", None),
    ("redirect upper case", "https://wx.test/a", [redirect("https://wx.test/B", 308), ok(b"b")], "done", None),
    ("redirect like wikipedia's", "https://wx.test/wiki/ternary", [redirect("https://wx.test/wiki/Ternary", 301),
                                                                   ok(b"ternary")], "done", None),
    ("redirect with a fragment", "https://wx.test/a", [redirect("https://wx.test/b#Sec"), ok(b"b")], "done", None),
    ("redirect escapes", "https://wx.test/a", [redirect("https://wx.test/%E2%9C%93?q=%2F%2f"), ok(b"c")], "done",
     None),
    ("redirect upper host", "https://wx.test/a", [redirect("https://WX.TEST/b")], "fail", None),
    ("redirect a space", "https://wx.test/a", [redirect("https://wx.test/a b")], "fail", None),
    ("call upper case", "https://wx.test/Oslo/NOW", [ok(b"x")], "done", None),
    ("call fragment", "https://wx.test/a#Top", [ok(b"x")], "done", None),
    ("call fragment only", "https://wx.test#x", [ok(b"x")], "done", None),
    ("call escapes", "https://wx.test/a%2Fb%2fc%20d", [ok(b"x")], "done", None),
    ("call upper scheme", "HTTPS://wx.test/a", [], "err", None),
    ("call upper host", "https://WX.test/a", [], "deny", None),
    ("redirect no location", "https://wx.test/a", [(list(b"HTTP/1.1 302 Found\r\n\r\n"), F2.EOF)], "fail", None),
    ("404", "https://wx.test/a", [(list(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"), F2.EOF)], "fail", None),
    ("http/2", "https://wx.test/a", [(list(b"HTTP/2 200 OK\r\n\r\nx"), F2.EOF)], "fail", None),
    ("short head", "https://wx.test/a", [(list(b"HTTP/1.1 200\r\n\r\nx"), F2.EOF)], "done", None),
    ("no head end", "https://wx.test/a", [(list(b"HTTP/1.1 200 OK\r\nX: y\r\n"), F2.EOF)], "fail", None),
    ("lf only", "https://wx.test/a", [(list(b"HTTP/1.1 200 OK\n\nx"), F2.EOF)], "fail", None),
    ("cut in head", "https://wx.test/a", [(list(b"HTTP/1.1 200 OK\r\nCon"), F2.CUT)], "fail", None),
    ("cut in body", "https://wx.test/a", [(ok(b"abcdef")[0][:-3], F2.CUT)], "cut", None),
    ("gzip", "https://wx.test/g", [encoded(b"Content-Encoding: gzip")], "fail", None),
    ("deflate", "https://wx.test/g", [encoded(b"content-encoding: deflate")], "fail", None),
    ("br, the head's last line", "https://wx.test/g", [encoded(b"Content-Encoding: br", last=True)], "fail", None),
    ("gzip, no space", "https://wx.test/g", [encoded(b"Content-Encoding:gzip", last=True)], "fail", None),
    ("identity, gzip", "https://wx.test/g", [encoded(b"Content-Encoding: identity, gzip")], "fail", None),
    ("encoding empty", "https://wx.test/g", [encoded(b"Content-Encoding: ", last=True)], "fail", None),
    ("identity", "https://wx.test/g", [encoded(b"Content-Encoding: identity")], "done", "oslo is rainy"),
    ("IDENTITY", "https://wx.test/g", [encoded(b"CONTENT-ENCODING: IDENTITY", last=True)], "done", "oslo is rainy"),
    ("x-content-encoding", "https://wx.test/g", [encoded(b"X-Content-Encoding: gzip")], "done", "oslo is rainy"),
    ("gzip on a redirect", "https://wx.test/a", [(list(b"HTTP/1.1 302 Found\r\nContent-Encoding: gzip\r\n"
                                                       b"Location: https://wx.test/b\r\n\r\n"), F2.EOF)], "fail", None),
    ("refused", "http://dead.test/a", [([], F2.CFAIL)], "fail", None),
    ("denied", "https://evil.test/a", [], "deny", None),
    ("malformed", "ftp://wx.test/a", [], "err", None),
    ("text", "https://wx.test/t", [ok(b"<html><b>Oslo</b>  is\n&lt;rainy&gt; &amp;&nbsp;cold.&am <i a='>'>x1</i>"
                                      b"\xc3\xa9!</html>")], "done", "Oslo is <rainy> & cold.&am '>x1!"),
]


def last_kind(lay, forced):
    f = [x for x in forced if x is not None][-1]
    return {lay.f.DONE: "done", lay.f.FAIL: "fail", lay.f.CUT: "cut", lay.f.DENY: "deny", lay.f.ERR: "err"}.get(f)


def text_of(lay, toks):
    """The body text a transcript's last response shows: TEXT bytes, and words as their spelling's last character
    (the word token stands on it)."""
    h = max(i for i, t in enumerate(toks) if t == lay.HEND)
    out = ""
    for t in toks[h + 1:]:
        if t in lay.byte_of:
            out += chr(lay.byte_of[t])
        elif t in lay.word_of:
            out += lay.word_of[t][-1]
    return out


def cases(net_dir, log=print):
    """The hand-made responses (CASES) through the spec and the net: (cases, wrong, inexact)."""
    lo, flo, V = (int(x) for x in json.loads((__import__("pathlib").Path(net_dir) / "layout.json").read_text()))
    words = [x.split(":") for x in open(f"{net_dir}/words.txt").read().strip().split(",") if x and x != "-"]
    lay = F2.Layout(lo, flo, [(w, int(i)) for w, i in words], F2.read_agent(net_dir))
    net = F2.Fetch2Net(net_dir, lay, V)
    n_bad = n_inexact = 0
    for name, url, rs, want, text in CASES:
        toks, tapes, forced = run_call(lay, url, rs)
        r = check(net, lay, toks, tapes, forced)
        got = last_kind(lay, forced)
        if r["bad"] or r["inexact"] or got != want or (text is not None and text_of(lay, toks) != text):
            log(f"case {name!r}: {got} (want {want}), {len(r['bad'])} wrong, {len(r['inexact'])} inexact")
            log(lay.show(toks))
            n_bad += len(r["bad"]) + int(got != want)
            n_inexact += len(r["inexact"])
    return len(CASES), n_bad, n_inexact


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("net_dir")
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--live", action="store_true", help="the decoder with the runtime against a local server")
    ap.add_argument("--cases", action="store_true", help="the hand-made responses (CASES)")
    a = ap.parse_args()
    if a.cases:
        n, bad, inexact = cases(a.net_dir)
        print(json.dumps({"cases": n, "wrong": bad, "inexact": inexact}))
        raise SystemExit(1 if bad or inexact else 0)
    if a.live:
        tot, fail = live(a.net_dir, a.sessions, a.seed, n_calls=a.calls)
        print(json.dumps(tot))
        raise SystemExit(1 if fail else 0)
    tot, fail = run(a.net_dir, a.sessions, a.seed, n_calls=a.calls)
    print(json.dumps(tot))
    raise SystemExit(1 if fail else 0)


if __name__ == "__main__":
    main()
