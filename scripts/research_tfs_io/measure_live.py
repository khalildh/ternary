"""Fetch v2's network op against the real internet (docs/tfs_io_ops.md "Real network").

    uv run python scripts/research_tfs_io/measure_live.py [--out build/tfs_io_live2] [--only N,...] [--negative]
        [--agent "my-bot/1.0 (+https://example.org/bot; ops@example.org)"]
    uv run python scripts/research_tfs_io/measure_live.py --dns --out build/tfs_dns_live [--resolver HOST[:PORT]]
        [--dns-step RUN/step_N]       DNS in the net (docs/tfs_dns.md) against a real resolver: UDP, TCP, a redirect

Since the first run (results in build/tfs_io_live, docs/tfs_io_ops.md "Real network") the nets ask for
Accept-Encoding: identity and refuse other encodings, read upper case / %XX / fragments in URLs, send a configurable
User-Agent, the pipe caps the head apart from the body, and failures have real statuses. The new checks (each URL's
"checks" in its result.json, and NEW_URLS): httpbin.org/gzip refused right after its head (and the reason the
runtime names); Wikipedia's /wiki/ternary -> /wiki/Ternary redirect followed (an upper-case Location; needs a
User-Agent Wikipedia accepts: pass --agent with a working contact, the default is a placeholder); an escaped path
and a fragment that is not sent; GitHub's 5.7 KB head with a full 8,192-byte body (the head cap); every I/O log
exported hash-only and verified; the negative checks' statuses (refused, not ok).

measure.py's `fetch2_level` drives the fetch v2 net (examples/wire/fetch2_net.tern) against a local server through the
tests' loopback mapping. This does the same with no mapping, against real sites (the approved list below), for each
URL in four modes:

  (a) token-level: tfs/fetch2_rt.py Pipe(ALLOW) (no allow_private, no resolve), the response paged into the copy head;
  (b) in-forward: IO.IO(IO.NetPipe(ALLOW), log=...): the exchange inside the forward pass, every op in the log;
  (c) replay: IO.IO(replay=log): must open no socket at all;
  (d) no capability: IO.IO(tools=("fetch2",)): must end in <|fetch_fail|>.

and checks: (b) = (c) token for token; (a) vs (b) (two live fetches: the raw responses compared, their differences
listed, and each run's tokens = the spec tfs/fetch2.py on its own bytes, so token differences come only from the
bytes); the request bytes the net wrote = the bytes sent on the socket (for https the plaintext into TLS); the status,
framing and redirects against an independent parser (http.client); the net's text = the spec on curl's raw response
(same caps); IO.verify(log), and a one-byte tamper failing it; ms per step; resolved addresses, TLS certificates, no
proxy. Then the negative checks: a URL off the allowlist (<|fetch_deny|>, no connection), private addresses (a
separate net that allows http://localhost and http://127.0.0.1: NetPipe and Pipe refuse both), and the training guard.

Instrumentation, not changes: socket.connect / sendall / recv, socket.getaddrinfo and SSLContext.wrap_socket are
wrapped at the class / module level to count connections and record what crossed the wire. Every outbound connection
and every curl run is appended to OUT/requests.jsonl; the script refuses to go past BUDGET in total (across reruns: a
URL whose result exists is skipped).

Python: sockets, ssl, subprocess (curl) and the Python decoders (tfs/net.py); the net itself is tern's.
"""

import argparse
import http.client
import io as _io
import ipaddress
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tfs import fetch2 as F2  # noqa: E402
from tfs import fetch2_fuzz as FZ  # noqa: E402
from tfs import fetch2_rt as FR2  # noqa: E402
from tfs import io_ops as IO  # noqa: E402
from ternary.paths import ROOT  # noqa: E402

ALLOW = ["https://example.com", "http://example.com", "https://www.iana.org", "https://en.wikipedia.org",
         "https://news.ycombinator.com", "https://www.gnu.org", "https://github.com", "https://httpbin.org"]
URLS = ["https://example.com", "http://example.com", "https://www.iana.org", "https://en.wikipedia.org/wiki/ternary",
        "https://news.ycombinator.com", "https://www.gnu.org", "https://github.com", "https://httpbin.org/get",
        "https://httpbin.org/redirect-to?url=https://example.com", "https://httpbin.org/stream/3",
        "https://httpbin.org/gzip"]
NEW_URLS = ["https://en.wikipedia.org/wiki/Ternary_%28disambiguation%29", "https://example.com/#Section-2"]
PRIVATE = ["http://localhost", "http://127.0.0.1"]
DENY_URL = "https://notallowed.invalid/x"          # never contacted: the net denies it at the call
BUDGET = 80
TIMEOUT = 10.0                                    # the pipe's default (<= 20 s): connect, each send / recv, the whole
MAXTOK = 40000


AGENT = F2.AGENT                                  # --agent sets it (baked into the nets)


def layout():
    return F2.Layout(449, 395, [(w, 100 + i) for i, w in enumerate(FZ.WORDS)], AGENT)    # measure.py's


# ---- the wire: what crossed it --------------------------------------------------------------------------------------

def loopback(addr):
    try:
        return ipaddress.ip_address(str(addr).split("%")[0]).is_loopback
    except ValueError:
        return False


class Wire:
    def __init__(self, ledger):
        self.ledger = Path(ledger)
        self.phase = None
        self.ev = []

    def used(self):
        return sum(1 for s in self.ledger.read_text().splitlines() if s.strip()) if self.ledger.exists() else 0

    def spend(self, what):
        n = self.used()
        if n >= BUDGET:
            raise RuntimeError(f"outbound request budget ({BUDGET}) spent: refusing {what}")
        with open(self.ledger, "a") as f:
            f.write(json.dumps({"n": n + 1, "time": time.time(), "phase": self.phase, "what": what}) + "\n")

    def of(self, kind, phase=None):
        ph = self.phase if phase is None else phase
        return [e for e in self.ev if e["kind"] == kind and e["phase"] == ph]

    def install(self):
        w = self
        s_connect, s_sendall, s_recv = socket.socket.connect, socket.socket.sendall, socket.socket.recv
        t_sendall, t_recv, wrap = ssl.SSLSocket.sendall, ssl.SSLSocket.recv, ssl.SSLContext.wrap_socket
        gai = socket.getaddrinfo

        def note(kind, **k):
            e = {"t": time.perf_counter(), "kind": kind, "phase": w.phase, **k}
            w.ev.append(e)
            return e

        def connect(self, address):
            note("connect", addr=list(address)[:2])
            if not loopback(address[0]):
                w.spend(f"connect {address[0]}:{address[1]}")
            return s_connect(self, address)

        def sendall(self, data, *a):
            if not isinstance(self, ssl.SSLSocket):
                note("sent", tls=False, bytes=bytes(data))
            return s_sendall(self, data, *a)

        def recv(self, n, *a):
            x = s_recv(self, n, *a)
            if not isinstance(self, ssl.SSLSocket):
                note("recv", tls=False, bytes=bytes(x))
            return x

        def tsendall(self, data, *a):
            note("sent", tls=True, bytes=bytes(data))
            return t_sendall(self, data, *a)

        def trecv(self, n=1024, *a):
            x = t_recv(self, n, *a)
            note("recv", tls=True, bytes=bytes(x))
            return x

        def wrap_socket(self, sock, *a, **k):
            rec = note("tls", server_hostname=k.get("server_hostname"), verify_mode=self.verify_mode.name,
                       check_hostname=self.check_hostname)
            try:
                s = wrap(self, sock, *a, **k)
            except Exception as e:
                rec["error"] = str(e)[:300]
                raise
            c = s.getpeercert()
            rec.update(version=s.version(), cipher=s.cipher()[0],
                       subject=dict(x[0] for x in c.get("subject", ())), issuer=dict(x[0] for x in c.get("issuer", ())),
                       notAfter=c.get("notAfter"), san=[v for _, v in c.get("subjectAltName", ())][:6])
            return s

        def getaddrinfo(host, port, *a, **k):
            r = gai(host, port, *a, **k)
            note("dns", host=host, addrs=sorted({i[4][0] for i in r}))
            return r

        socket.socket.connect, socket.socket.sendall, socket.socket.recv = connect, sendall, recv
        ssl.SSLSocket.sendall, ssl.SSLSocket.recv, ssl.SSLContext.wrap_socket = tsendall, trecv, wrap_socket
        socket.getaddrinfo = getaddrinfo


# ---- driving the net and the spec -----------------------------------------------------------------------------------

def drive(net, url, pipe=None, io=None):
    """measure.py's drive: BOS, a token, the call; every forced token followed. (tokens, s/step, decoder, tapes)."""
    lay = net.lay
    dec = net.decoder()
    if io is not None:
        dec.ports["copy"] = IO.fetch2_port(net, io)
    q, toks, tapes = [0, 7, *lay.call(url)], [], []
    t0 = time.perf_counter()
    while q and len(toks) < MAXTOK:
        t = q.pop(0)
        code, fire, _ = dec.step(t)
        toks.append(t)
        if fire == 1:
            f = net.decode_code(code)
            if f == lay.SEND and pipe is not None:
                body, term, _ = pipe.send(*FR2.parse_block(lay, dec.tokens))
                tapes.append((bytes(body), term))
                net.page(dec, body[:F2.PMAX] + [term])
            q.insert(0, f)
    return toks, (time.perf_counter() - t0) / len(toks), dec, tapes


def spec_run(lay, allow, url, tapes):
    """The spec tfs/fetch2.py on given responses (consumed in order, one per send): the same loop as the net's."""
    tapes = list(tapes)
    sent = []

    def respond(sch, target, req):
        sent.append((sch, target, req))
        if not tapes:
            return [], F2.CFAIL
        b, term = tapes.pop(0)
        return list(b), term
    sp = F2.Spec(lay, allow, respond)
    q, toks = [0, 7, *lay.call(url)], []
    while q and len(toks) < MAXTOK:
        t = q.pop(0)
        toks.append(t)
        f = sp.feed(t)
        if f is not None:
            q.insert(0, f)
    return toks, sent


def sends(lay, toks):
    """(scheme, target, request bytes, position of <|h_send|>) of every request block in a transcript."""
    return [(*FR2.parse_block(lay, toks[:p]), p) for p, t in enumerate(toks) if t == lay.SEND]


def ending(lay, toks):
    names = {lay.f.DONE: "done", lay.f.FAIL: "fail", lay.f.CUT: "cut", lay.f.DENY: "deny", lay.f.ERR: "err"}
    return next((names[t] for t in reversed(toks) if t in names), None)


def text_of(lay, toks):
    """The text the net gave the model: the tokens after the last <|h_hend|> up to the final marker, skips dropped."""
    h = max((p for p, t in enumerate(toks) if t == lay.HEND), default=None)
    if h is None:
        return ""
    body = [t for t in toks[h + 1:] if t != lay.SKIP and t not in (lay.CHUNK, lay.f.DONE, lay.f.FAIL, lay.f.CUT)]
    return lay.show(body)


def capped(raw):
    """curl's whole response as the pipe would page it (the head cap and the body cap, fetch2_rt.caps)."""
    return FR2.caps(raw)


# ---- an independent reading of a raw response (http.client) -----------------------------------------------------

class _Sock:
    def __init__(self, b):
        self.b = b

    def makefile(self, *_a, **_k):
        return _io.BytesIO(self.b)


def oracle(raw, term):
    """What http.client makes of the raw bytes: status, framing, headers of interest, and whether the body is complete
    within the tape."""
    out = {"bytes": len(raw), "term": {F2.EOF: "eof", F2.CUT: "cut", F2.CFAIL: "cfail"}.get(term, term)}
    if not raw:
        return out
    r = http.client.HTTPResponse(_Sock(raw))
    try:
        r.begin()
    except Exception as e:
        out["error"] = f"head: {type(e).__name__} {str(e)[:100]}"
        return out
    hs = r.getheaders()
    get = lambda n: [v for k, v in hs if k.lower() == n]  # noqa: E731
    out.update(status=r.status, version=r.version, content_length=get("content-length"),
               transfer_encoding=get("transfer-encoding"), content_encoding=get("content-encoding"),
               location=get("location"), connection=get("connection"), keep_alive=get("keep-alive"),
               set_cookie_names=[v.split("=", 1)[0] for v in get("set-cookie")],
               framing="chunked" if r.chunked else ("length" if r.length is not None else "eof"),
               head_bytes=raw.index(b"\r\n\r\n") + 4 if b"\r\n\r\n" in raw else None,
               header_names=[k for k, _ in hs])
    try:
        body = r.read()
        out["body_complete"] = True if out["framing"] != "eof" else term == F2.EOF
        out["body_bytes"] = len(body)
    except http.client.IncompleteRead as e:
        out["body_complete"] = False
        out["body_bytes"] = len(e.partial)
    except Exception as e:
        out["body_complete"] = False
        out["body_error"] = f"{type(e).__name__} {str(e)[:100]}"
        body = b""
    if out.get("body_complete"):
        out["body_non_ascii"] = sum(1 for c in body if c >= 128)
        out["body_control"] = sum(1 for c in body if c < 32 and c not in (9, 10, 13))
    return out


def expected_end(o, allow):
    """The ending an HTTP reading predicts for the net (its documented rules), from the oracle's reading."""
    if "status" not in o:
        return "fail"
    st = o["status"]
    if any(e.strip().lower() != "identity" for e in o.get("content_encoding") or []):
        return "fail"                                 # refused at the head's end, whatever the status
    if st in F2.REDIRS:
        loc = o["location"][-1] if o["location"] else None
        ok = loc and F2.verdict(loc, allow) == "ok" and F2.location(f"\nlocation: {loc}\r".encode())
        return "redirect" if ok else "fail"
    if st != 200 or o.get("version") != 11 and o.get("version") != 10:
        return "fail"
    if o["framing"] == "chunked" and o["transfer_encoding"] and o["transfer_encoding"][-1].lower() != "chunked":
        return "fail"
    if o.get("body_complete"):
        return "done"
    return "cut" if o["term"] == "cut" else "fail"


def header_diff(x, y):
    """The header lines that differ between two raw responses, and whether / where the bodies differ."""
    def split(r):
        i = r.find(b"\r\n\r\n")
        return (r, b"") if i < 0 else (r[:i], r[i + 4:])
    hx, bx = split(x)
    hy, by = split(y)
    lx, ly = hx.split(b"\r\n"), hy.split(b"\r\n")
    only_x = [s.decode("latin-1") for s in lx if s not in ly]
    only_y = [s.decode("latin-1") for s in ly if s not in lx]
    first = next((i for i in range(min(len(bx), len(by))) if bx[i] != by[i]), None)
    if first is None and len(bx) != len(by):
        first = min(len(bx), len(by))
    return {"headers_only_first": only_x, "headers_only_second": only_y, "head_bytes": [len(hx) + 4, len(hy) + 4],
            "body_bytes": [len(bx), len(by)], "body_equal": bx == by, "body_first_diff": first}


def tok_diff(lay, ta, tb):
    """Positions where two transcripts differ; with each response byte offset they fall on (the send before)."""
    n = max(len(ta), len(tb))
    diff = [p for p in range(n) if (ta[p] if p < len(ta) else None) != (tb[p] if p < len(tb) else None)]
    sa = [p for p, t in enumerate(ta) if t == lay.SEND]
    out = []
    for p in diff[:2000]:
        d = max((s for s in sa if s < p), default=None)
        out.append((p, None if d is None else p - d - 1))
    return {"positions": len(diff), "len": [len(ta), len(tb)], "first": out[:5],
            "byte_ranges": ranges([b for _, b in out if b is not None])}


def ranges(xs):
    out = []
    for x in sorted(set(xs)):
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return out[:40]


# ---- curl --------------------------------------------------------------------------------------------------------

def curl(wire, scheme, target, req, path_out):
    """curl's raw response (headers and the undecoded body) for the same request: --http1.1 --raw, the net's headers
    (User-Agent: AGENT, Accept-Encoding: identity, Connection: close, no Accept), no redirects followed, no cookies,
    no proxy."""
    host, _, port = target.rpartition(":")
    line = req.split(b"\r\n", 1)[0].decode()
    path = line.split(" ")[1]
    url = f"{scheme}://{host}{'' if port == ('443' if scheme == 'https' else '80') else ':' + port}{path}"
    wire.spend(f"curl {url}")
    cmd = ["curl", "-sS", "-i", "--max-time", "20", "--http1.1", "--raw", "--noproxy", "*", "--proto", "=http,https",
           "-H", f"User-Agent: {AGENT}", "-H", "Accept-Encoding: identity", "-H", "Connection: close", "-H", "Accept:",
           "-v", url]
    r = subprocess.run(cmd, capture_output=True, timeout=30)
    Path(path_out).write_bytes(r.stdout)
    sent = [s.rstrip("\r")[2:] for s in r.stderr.decode("latin-1").splitlines() if s.startswith(">")]
    while sent and not sent[-1]:
        sent.pop()
    sent_req = ("\r\n".join(sent) + "\r\n\r\n").encode() if sent else b""
    return r.stdout, {"url": url, "rc": r.returncode, "request_equal": sent_req == req,
                      "request_lines": sent, "stderr_tail": r.stderr.decode("latin-1")[-300:] if r.returncode else ""}


# ---- one URL -------------------------------------------------------------------------------------------------------

def one(net, wire, url, d):
    lay = net.lay
    d.mkdir(parents=True, exist_ok=True)
    res = {"url": url}
    wire.ev = []                                  # this URL's events only

    # (a) token-level
    wire.phase = "a"
    pipe = FR2.Pipe(ALLOW, timeout=TIMEOUT)
    ta, sa, da, tapes_a = drive(net, url, pipe=pipe)
    for k, (b, _) in enumerate(tapes_a):
        (d / f"a_{k}.bin").write_bytes(b)
    # (b) in-forward
    wire.phase = "b"
    log = d / "io.jsonl"
    io = IO.IO(IO.NetPipe(ALLOW, timeout=TIMEOUT), log=log)
    tb, sb, db, _ = drive(net, url, io=io)
    tapes_b = [(bytes.fromhex(e["result"]["body"]), int(e["result"]["term"])) for e in io.entries
               if e["status"] == "ok"]
    for k, (b, _) in enumerate(tapes_b):
        (d / f"b_{k}.bin").write_bytes(b)
    # (c) replay
    wire.phase = "c"
    rp = IO.IO(replay=log)
    tc, sc, _, _ = drive(net, url, io=rp)
    # (d) no capability
    wire.phase = "d"
    iod = IO.IO(tools=("fetch2",))
    td, sd, _, _ = drive(net, url, io=iod)

    # the checks
    res["tokens_b_eq_c"] = tb == tc
    res["replay"] = {"done": rp.replay_done(), "chain_head_equal": rp.head == io.head,
                     "connects": len(wire.of("connect", "c")), "dns": len(wire.of("dns", "c")),
                     "sent": len(wire.of("sent", "c"))}
    sd_ = sends(lay, td)
    res["no_capability"] = {"ending": ending(lay, td), "fail_right_after_send": bool(sd_) and
                            td[sd_[0][3] + 1] == lay.f.FAIL, "connects": len(wire.of("connect", "d")),
                            "dns": len(wire.of("dns", "d")),
                            "denied_ops": [e.get("why") for e in iod.entries if e["status"] == "denied"]}
    res["positions"] = {"a": len(ta), "b": len(tb), "c": len(tc), "d": len(td)}
    res["ms_per_step"] = {"a": round(1000 * sa, 2), "b": round(1000 * sb, 2), "c": round(1000 * sc, 2),
                          "d": round(1000 * sd, 2)}
    res["inexact_reads"] = {"a": len(da.inexact), "b": len(db.inexact)}
    res["exchanges"] = {"a": pipe.records, "b": io.caps["net.send"].pipe.records}
    for m in ("a", "b"):
        for r in res["exchanges"][m]:
            r.pop("time", None)

    # request bytes: the net's blocks vs the socket's bytes
    for m, toks in (("a", ta), ("b", tb)):
        blocks = sends(lay, toks)
        on_wire = b"".join(e["bytes"] for e in wire.of("sent", m))
        res[f"request_{m}"] = {"sends": len(blocks), "net_bytes_equal_wire": b"".join(b[2] for b in blocks) == on_wire,
                               "tls_plaintext": [e["tls"] for e in wire.of("sent", m)],
                               "targets": [f"{b[0]}://{b[1]}" for b in blocks]}
        # the bytes received on the socket vs the tape
        got = b"".join(e["bytes"] for e in wire.of("recv", m))
        tp = tapes_a if m == "a" else tapes_b
        res[f"request_{m}"]["tape_is_prefix_of_wire"] = got.startswith(b"".join(b for b, _ in tp)) if len(tp) == 1 \
            else None
    res["request_blocks_a_eq_b"] = [b[:3] for b in sends(lay, ta)] == [b[:3] for b in sends(lay, tb)]
    res["io_span_s"] = {}
    for m in ("a", "b"):
        ev = [e for e in wire.ev if e["phase"] == m and e["kind"] in ("connect", "recv")]
        res["io_span_s"][m] = round(ev[-1]["t"] - ev[0]["t"], 3) if ev else None
    res["dns"] = {m: [{k: e[k] for k in ("host", "addrs")} for e in wire.of("dns", m)] for m in ("a", "b")}
    res["connects"] = {m: [e["addr"] for e in wire.of("connect", m)] for m in ("a", "b")}
    res["tls"] = {m: [{k: v for k, v in e.items() if k not in ("kind", "phase", "t")} for e in wire.of("tls", m)]
                  for m in ("a", "b")}

    # each run's tokens = the spec on its own bytes; (a) vs (b)
    spa, _ = spec_run(lay, ALLOW, url, tapes_a)
    spb, _ = spec_run(lay, ALLOW, url, tapes_b)
    res["a_eq_spec_on_a_bytes"] = spa == ta
    res["b_eq_spec_on_b_bytes"] = spb == tb
    raw_same = [x[0] == y[0] and x[1] == y[1] for x, y in zip(tapes_a, tapes_b)] + [False] * abs(len(tapes_a) -
                                                                                                 len(tapes_b))
    res["a_vs_b"] = {"tokens_identical": ta == tb, "raw_identical": raw_same,
                     "hops": [header_diff(x[0], y[0]) for x, y in zip(tapes_a, tapes_b)]}
    if ta != tb:
        res["a_vs_b"]["token_diff"] = tok_diff(lay, ta, tb)

    # status / framing / redirects: the net's reading vs http.client's
    hops = []
    for k, (b, term) in enumerate(tapes_b):
        o = oracle(b, term)
        st, mode, cl, loc = F2.head_info(list(b), b.find(b"\r\n\r\n") + 3) if b"\r\n\r\n" in b else (None,) * 4
        o["spec_reading"] = {"status": st, "framing": mode, "content_length": cl, "location_as_net_reads": loc}
        o["expected_end"] = expected_end(o, ALLOW)
        hops.append(o)
    nred = sum(1 for t in tb if t in lay.REDIR)
    res["hops"] = hops
    res["net"] = {"ending": ending(lay, tb), "redirects_followed": nred, "sends": len(sends(lay, tb))}
    want = [h["expected_end"] for h in hops]
    got = ["redirect"] * nred + [ending(lay, tb)]
    res["parse_agrees_with_http_client"] = want == got[:len(want)] and len(want) == len(got)
    res["parse_expected_vs_net"] = {"expected": want, "net": got}

    # text vs curl (the spec on curl's raw bytes, the same caps)
    wire.phase = "curl"
    curls, cinfo = [], []
    for k, (sch, target, req, _) in enumerate(sends(lay, tb)):
        raw, info = curl(wire, sch, target, req, d / f"curl_{k}.bin")
        curls.append(capped(raw))
        info["raw_equal_b"] = k < len(tapes_b) and capped(raw)[0] == tapes_b[k][0]
        if not info["raw_equal_b"] and k < len(tapes_b):
            info["diff_vs_b"] = header_diff(capped(raw)[0], tapes_b[k][0])
        cinfo.append(info)
    spc, _ = spec_run(lay, ALLOW, url, curls)
    tn, tcu = text_of(lay, tb), text_of(lay, spc)
    res["curl"] = cinfo
    res["text"] = {"net_chars": len(tn), "curl_spec_chars": len(tcu), "equal": tn == tcu,
                   "tokens_equal": spc == tb, "net_text_head": tn[:300]}
    if tn != tcu:
        i = next((j for j in range(min(len(tn), len(tcu))) if tn[j] != tcu[j]), min(len(tn), len(tcu)))
        res["text"]["first_diff"] = {"at": i, "net": tn[max(0, i - 40):i + 60], "curl_spec": tcu[max(0, i - 40):i + 60]}
    (d / "net_text.txt").write_text(tn)
    (d / "tokens.json").write_text(json.dumps({"a": ta, "b": tb, "c": tc, "d": td, "spec_on_curl": spc}) + "\n")
    (d / "curl_spec_text.txt").write_text(tcu)

    # the log
    n = IO.verify(log)
    lines = log.read_text().splitlines()
    k = lines[0].index('"body":"') + len('"body":"') + 40 if '"body":"' in lines[0] else lines[0].index('"pos":') + 6
    c = lines[0][k]
    bad = lines[0][:k] + ("1" if c != "1" else "2") + lines[0][k + 1:]
    tam = d / "io_tampered.jsonl"
    tam.write_text("\n".join([bad] + lines[1:]) + "\n")
    try:
        IO.verify(tam)
        tamper = "verified (BAD)"
    except ValueError as e:
        tamper = f"refused: {e}"
    res["log"] = {"entries": n, "verify": n == len(io.entries), "tamper": tamper, "bytes": log.stat().st_size}
    hl = d / "io.hashes.jsonl"
    IO.export_hashes(log, hl)
    he = IO.read_log(hl)
    res["log"]["hash_only"] = {"verify": IO.verify(hl) == n, "chain_head_equal": he[-1]["sha256"] == io.head if he
                               else True, "raw_dropped": all("result" not in e and "args" not in e for e in he),
                               "bytes": hl.stat().st_size, "statuses": sorted({e["status"] for e in he})}
    res["checks"] = new_checks(lay, url, tb, tapes_b, hops, io)
    return res


def new_checks(lay, url, toks, tapes, hops, io):
    """The checks of the fixes since the first run: encodings, upper-case / escaped / fragment URLs, the head cap,
    the statuses."""
    out = {}
    h = [p for p, t in enumerate(toks) if t == lay.HEND]
    refusals = [F2.refusal(b) for b, _ in tapes]
    out["refusal_reasons"] = refusals
    if any(refusals):
        out["encoding_refused_right_after_head"] = bool(h) and toks[h[-1] + 1] == lay.f.FAIL and \
            ending(lay, toks) == "fail"
    sent = sends(lay, toks)
    out["request_paths"] = [r[2].split(b" ", 2)[1].decode("latin-1") for r in sent]
    if "#" in url:
        out["fragment_not_sent"] = all("#" not in p for p in out["request_paths"])
    if "%" in url or any(c.isupper() for c in url):
        out["path_sent_as_written"] = bool(out["request_paths"]) and \
            out["request_paths"][0] == F2.url_parts(url)[2]
    locs = [o.get("location", [None])[-1] if o.get("location") else None for o in hops]
    out["locations"] = locs
    if any(loc and any(c.isupper() for c in loc) for loc in locs):
        out["upper_case_redirect_followed"] = sum(1 for t in toks if t in lay.REDIR) >= 1 and \
            len(sent) == len(tapes) and ending(lay, toks) in ("done", "cut")
    caps = []
    for (b, term), o in zip(tapes, hops):
        hb = o.get("head_bytes")
        if hb:
            caps.append({"head_bytes": hb, "body_bytes_in_tape": len(b) - hb, "term": term,
                         "body_cap_reached": len(b) - hb >= min(8192, F2.PMAX - hb)})
    out["head_and_body"] = caps
    out["io_statuses"] = [e["status"] for e in io.entries]
    out["pipe_statuses"] = [r.get("status") for r in io.caps["net.send"].pipe.records]
    return out


def wire_only(net, wire, url, d):
    """(b) and (c) again, alone: the request bytes the net wrote vs the bytes on the socket (one live fetch)."""
    lay = net.lay
    wire.ev = []
    wire.phase = "b2"
    log = d / "io_wire.jsonl"
    io = IO.IO(IO.NetPipe(ALLOW, timeout=TIMEOUT), log=log)
    tb, sb, _, _ = drive(net, url, io=io)
    wire.phase = "c2"
    tc, *_ = drive(net, url, io=IO.IO(replay=log))
    blocks = sends(lay, tb)
    on_wire = [e["bytes"] for e in wire.of("sent", "b2")]
    tapes = [bytes.fromhex(e["result"]["body"]) for e in io.entries if e["status"] == "ok"]
    got = b"".join(e["bytes"] for e in wire.of("recv", "b2"))
    return {"url": url, "sends": len(blocks), "sendall_calls": len(on_wire),
            "net_bytes_equal_wire": [b[2] for b in blocks] == on_wire,
            "tls_plaintext": [e["tls"] for e in wire.of("sent", "b2")],
            "connects": [e["addr"] for e in wire.of("connect", "b2")],
            "tapes_prefix_of_wire": got.startswith(tapes[0]) if len(tapes) == 1 else None,
            "replay_equal": tb == tc, "replay_connects": len(wire.of("connect", "c2")),
            "replay_dns": len(wire.of("dns", "c2")), "ending": ending(lay, tb), "positions": len(tb),
            "terms": [e["result"]["term"] for e in io.entries], "verify": IO.verify(log),
            "ms_per_step": round(1000 * sb, 2)}


# ---- the negative checks ----------------------------------------------------------------------------------------

def negative(net, pnet, wire):
    lay = net.lay
    out = {}
    # off the allowlist: the net denies at the call; no DNS, no connection
    wire.phase = "deny"
    r = {}
    for m in ("a", "b"):
        if m == "a":
            t, *_ = drive(net, DENY_URL, pipe=FR2.Pipe(ALLOW, timeout=TIMEOUT))
        else:
            io = IO.IO(IO.NetPipe(ALLOW, timeout=TIMEOUT))
            t, *_ = drive(net, DENY_URL, io=io)
        r[m] = {"ending": ending(lay, t), "sends": len(sends(lay, t))}
    r["connects"], r["dns"] = len(wire.of("connect")), len(wire.of("dns"))
    r["io_ops"] = len(io.entries)
    out["off_allowlist"] = r
    # private addresses: a net that allows them; the pipe must refuse
    for u in PRIVATE:
        wire.phase = "private " + u
        r = {}
        pipe = FR2.Pipe(pnet.allow, timeout=TIMEOUT)
        t, *_ = drive(pnet, u, pipe=pipe)
        r["a"] = {"ending": ending(lay, t), "sends": len(sends(lay, t)), "error": pipe.records[-1].get("error")
                  if pipe.records else None}
        io = IO.IO(IO.NetPipe(pnet.allow, timeout=TIMEOUT))
        t, *_ = drive(pnet, u, io=io)
        e = io.entries[-1] if io.entries else {}
        r["b"] = {"ending": ending(lay, t), "sends": len(sends(lay, t)), "status": e.get("status"),
                  "error": e.get("why") or (e.get("result") or {}).get("error"),
                  "pipe_status": pipe.records[-1].get("status") if pipe.records else None}
        r["status_is_refused"] = e.get("status") == "refused" and r["b"]["pipe_status"] == "refused"
        r["connects"] = len(wire.of("connect"))
        r["dns"] = [{k: x[k] for k in ("host", "addrs")} for x in wire.of("dns")]
        err = (r["a"]["error"] or "") + " " + (r["b"]["error"] or "")
        r["refused_by"] = ("the resolved address (getaddrinfo, then the public-address check)"
                           if "non-public address" in err else "other: " + err)
        out[u] = r
    # the training guard
    wire.phase = "guard"
    r = {}
    with IO.training():
        try:
            drive(net, "https://example.com", io=IO.IO(IO.NetPipe(ALLOW, timeout=TIMEOUT)))
            r["drive"] = "ran (BAD)"
        except IO.IOGuardError as e:
            r["drive"] = f"IOGuardError: {e}"
        try:
            IO.IO(IO.NetPipe(ALLOW)).check_guard()
            r["check_guard"] = "passed (BAD)"
        except IO.IOGuardError as e:
            r["check_guard"] = f"IOGuardError: {e}"
    r["connects"], r["dns"] = len(wire.of("connect")), len(wire.of("dns"))
    out["training_guard"] = r
    return out


# ---- DNS in the net against a real resolver (docs/tfs_dns.md "Real DNS") -------------------------------------------

DNS_ALLOW = ["https://example.com", "https://www.iana.org", "https://en.wikipedia.org", "https://github.com",
             "https://news.ycombinator.com", "https://www.gnu.org", "https://httpbin.org"]
REDIRECT_URL = "https://httpbin.org/redirect-to?url=https://example.com"     # a 302 to another allowed host


def dns_drive(net, url, udp, tcp, force_tc=False):
    """The DNS net's decoder on one call, every forced token followed; at <|d_send|> the query is exchanged with the
    real resolver (UDP; TCP after <|d_t4|> / <|d_t6|>). force_tc: the UDP answer is replaced by a truncated one (TC,
    no records), so the net's TCP retry reaches the real resolver over TCP. (tokens, exchanges [(query, bytes, term,
    tcp, record)], s/step)."""
    from tfs import dns as D
    from tfs import dns_fuzz as DZ
    lay = net.lay
    dec = net.decoder()
    q, toks, ex = [0, 7, *lay.call(url)], [], []
    t0 = time.perf_counter()
    while q and len(toks) < MAXTOK:
        t = q.pop(0)
        code, fire, _ = dec.step(t)
        toks.append(t)
        if fire == 1:
            f = net.decode_code(code)
            if f == lay.SEND:
                qq = D.query_of(lay, toks)
                is_tcp = D.is_tcp(lay, toks[qq[2]])
                if force_tc and not is_tcp:
                    body, term, rec = list(DZ.answer(qq[1], [], flags=(0x83, 0x80))), D.EOF, {"forced_tc": True}
                else:
                    body, term, rec = (tcp if is_tcp else udp).exchange(qq[1])
                ex.append((qq[1], bytes(body), term, is_tcp, rec))
                net.page(dec, list(body)[:D.PMAXT if is_tcp else D.PMAX] + [term])
            q.insert(0, f)
    return toks, ex, (time.perf_counter() - t0) / len(toks)


def dns_spec(lay, allow, url, ex):
    """The spec (tfs/dns.py) on the same bytes: what it forces after each token of the net's transcript."""
    from tfs import dns as D
    it = {(bytes(qb), tcp): (list(b), term) for qb, b, term, tcp, _ in ex}
    sp = D.Spec(lay, allow, lambda qb: it[(bytes(qb), False)], lambda qb: it[(bytes(qb), True)])
    return sp


def dns_checks(out, wire, resolver, step=None):
    """For every host of DNS_ALLOW: the call resolved by the net against `resolver` (UDP, then TCP if truncated),
    and again with the UDP answer replaced by a truncated one (the TCP path, live); the decoder's tokens against the
    spec on the same bytes; each answer's outcome against ref_resolve, dnspython and getaddrinfo's addresses; the
    queries' bytes = the net's. With `step` (a model merged with --tools dns, e.g. the fetch v3 toy): REDIRECT_URL
    through the merged decoder, DnsUdp / DnsTcp and DnsPipe on the real internet: the redirect's host resolved in the
    net (a second query) and its request connected to the address the net forced for it. Then the training guard."""
    from tfs import dns as D
    from tfs import dns_fuzz as DZ
    from tfs import dns_rt as DR
    res = {"resolver": list(resolver), "hosts": {}}
    nd = out / "dns_net"
    lay = D.Layout(592, 395, 449)
    V = 592 + D.S
    if not (nd / "meta.npy").exists():
        D.export(nd, lay, V, DNS_ALLOW)
    net = D.DnsNet(nd, lay, V)
    udp = DR.DnsUdp(resolver, allow=DNS_ALLOW, log=out / "dns.jsonl")
    tcp = DR.DnsTcp.like(udp)
    for o in DNS_ALLOW:
        host = D.host_of(o)
        r = {}
        for mode in ("udp", "tcp"):
            wire.phase = f"dns {mode} {host}"
            toks, ex, sps = dns_drive(net, o + "/", udp, tcp, force_tc=(mode == "tcp"))
            sp = dns_spec(lay, DNS_ALLOW, o + "/", ex)
            want = [sp.feed(t) for t in toks]
            forced = [t for t, w in zip(toks[1:], want) if w is not None]
            same = all(w is None or w == t for w, t in zip(want, toks[1:]))
            outs = []
            for qb, b, term, is_tcp, rec in ex:
                if rec.get("forced_tc"):
                    outs.append({"transport": "udp", "forced_tc": True})
                    continue
                ref = D.ref_resolve(b, qb, qb[-3]) if term == D.EOF else ("bad", "cut")
                dpy = DZ.dnspython_resolve(b, qb, qb[-3]) if term == D.EOF else None
                outs.append({"transport": "tcp" if is_tcp else "udp", "status": rec.get("status"), "bytes": len(b),
                             "ref": [x.hex() if isinstance(x, bytes) else x for x in ref],
                             "dnspython": None if dpy is None else [x.hex() if isinstance(x, bytes) else x for x in dpy]})
            a = D.address_of(lay, toks)
            ends = [lay.name(t) for t in toks if t in (lay.NX, lay.PRIV, lay.BAD, lay.NONE, lay.TC)]
            try:
                gai = sorted({i[4][0] for i in socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)})
            except OSError as e:
                gai = [f"error: {e}"]
            chosen = None if a is None else str(ipaddress.ip_address(a[1]))
            r[mode] = {"net_eq_spec": same, "forced": len(forced), "positions": len(toks), "ms_per_step": 1000 * sps,
                       "chosen": chosen, "reasons": ends, "exchanges": outs, "getaddrinfo": gai,
                       "chosen_in_getaddrinfo": chosen in gai if chosen else None,
                       "queries": [D.qname_host(qb) for qb, *_ in ex], "dns_connects": len(wire.of("connect"))}
        res["hosts"][host] = r
        print(json.dumps({host: {m: {k: r[m][k] for k in ("net_eq_spec", "chosen", "reasons",
                                                              "chosen_in_getaddrinfo")} for m in r}}), flush=True)
    if step is not None:
        res["redirect"] = dns_redirect(out, wire, resolver, step)
    wire.phase = "dns guard"
    g = {}
    for cap in (udp, tcp):
        with IO.training():
            try:
                cap.exchange(D.query("example.com", 1, 5))
                g[type(cap).__name__] = "ran (BAD)"
            except IO.IOGuardError as e:
                g[type(cap).__name__] = f"IOGuardError: {e}"
    g["connects"] = len(wire.of("connect"))
    res["training_guard"] = g
    return res


def dns_redirect(out, wire, resolver, step):
    """REDIRECT_URL through a merged model (fetch v3 / v2 and dns): every forced token followed, the real resolver and
    the real sites; which hosts were resolved, which addresses the requests went to."""
    import numpy as np
    from tfs import dns as D
    from tfs import dns_rt as DR
    from tfs.model import ToolModel
    wire.phase = "dns redirect"
    m = ToolModel(Path(step))
    allow = DNS_ALLOW
    udp = DR.DnsUdp(resolver, allow=allow, log=out / "dns_redirect.jsonl")
    pipe = DR.DnsPipe(allow, log=out / "fetch_redirect.jsonl", timeout=TIMEOUT)
    pager = DR.enable(m, allow, udp, pipe, net_dir=out / "dns_redirect_nets")
    d = m.decoder(tmax=6000)
    d.fetch = pager
    dlay = m.tools.get("dns").lay
    f = dlay.f
    lg = d.feed([0, 9, *dlay.call(REDIRECT_URL)])
    for _ in range(5000):
        t = int(np.argmax(lg))
        lg = d.step(t)
        if t in (f.DONE, f.FAIL, f.CUT, f.ERR, f.DENY):
            break
    toks = d.decs[0].tokens
    blocks = [i for i, t in enumerate(toks) if t in (dlay.IP4, dlay.IP6)]
    chosen = []
    for i in blocks:
        a = D.address_of(dlay, toks[:i + 18])
        qq = D.query_of_before(dlay, toks, i)
        chosen.append({"host": D.qname_host(qq[1]), "address": str(ipaddress.ip_address(a[1]))})
    return {"chosen": chosen, "requests": [{k: r.get(k) for k in ("target", "address", "status", "term", "bytes")}
                                           for r in pipe.records],
            "dns": [{k: r.get(k) for k in ("transport", "host", "status", "answer_bytes")} for r in udp.records],
            "ending": f.name(toks[-1]) if toks[-1] in (f.DONE, f.FAIL, f.CUT, f.ERR, f.DENY) else toks[-1],
            "connects": [e["addr"] for e in wire.of("connect")],
            "tls": [{k: e.get(k) for k in ("server_hostname", "subject", "error")} for e in wire.of("tls")]}


def env_report():
    keys = [k for k in os.environ if k.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")]
    return {"proxy_env": {k: os.environ[k] for k in keys}, "urllib_getproxies": urllib.request.getproxies(),
            "ssl": ssl.OPENSSL_VERSION, "cafile": ssl.get_default_verify_paths().cafile,
            "ssl_cert_file_env": os.environ.get("SSL_CERT_FILE"), "python": sys.version.split()[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "build" / "tfs_io_live2"))
    ap.add_argument("--agent", default=None, help="the User-Agent baked into the nets (default tfs/fetch2.py AGENT, a "
                    "placeholder; Wikipedia wants a working contact)")
    ap.add_argument("--new", action="store_true", help="also the NEW_URLS (an escaped path, a fragment)")
    ap.add_argument("--only", default="", help="indices into URLS, comma-separated (default: all; none: no site)")
    ap.add_argument("--negative", action="store_true", help="the negative checks (no outbound request)")
    ap.add_argument("--wire", action="store_true", help="only (b) and (c) again for --only: the request on the wire")
    ap.add_argument("--dns", action="store_true", help="only DNS in the net against --resolver (docs/tfs_dns.md)")
    ap.add_argument("--resolver", default="system", help="HOST[:PORT] or 'system' (/etc/resolv.conf's first)")
    ap.add_argument("--dns-step", default=None, help="a step merged with --tools dns: the cross-host redirect too")
    a = ap.parse_args()
    global AGENT
    if a.agent:
        AGENT = F2.check_agent(a.agent)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = env_report()
    assert not env["proxy_env"] and not env["urllib_getproxies"], f"a proxy is configured: {env}"
    if a.dns:
        from tfs import dns_rt as DR
        res = DR.system_resolver() if a.resolver == "system" else \
            (a.resolver.rsplit(":", 1)[0], int(a.resolver.rsplit(":", 1)[1])) if a.resolver.count(":") == 1 else \
            (a.resolver, 53)
        wire = Wire(out / "requests.jsonl")
        wire.install()
        r = dns_checks(out, wire, res, a.dns_step)
        r["env"] = env
        (out / "dns.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
        print(f"outbound requests (ledger): {wire.used()}", flush=True)
        return
    lay = layout()
    nd, pd = out / "net", out / "net_private"
    if not (nd / "meta.npy").exists() or not F2.current(nd, AGENT):
        F2.export(nd, lay, 511, ALLOW)
    if not (pd / "meta.npy").exists() or not F2.current(pd, AGENT):
        F2.export(pd, lay, 511, ALLOW + PRIVATE)
    net, pnet = F2.Fetch2Net(nd, lay, 511), F2.Fetch2Net(pd, lay, 511)
    assert net.allow == ALLOW and pnet.allow == ALLOW + PRIVATE
    urls = URLS + (NEW_URLS if a.new else [])
    for u in urls:
        assert F2.verdict(u, ALLOW) == "ok", u
    wire = Wire(out / "requests.jsonl")
    wire.install()
    idx = [] if a.only == "none" else [int(x) for x in a.only.split(",")] if a.only else range(len(urls))
    for i in idx:
        u = urls[i]
        slug = re.sub(r"[^a-z0-9]+", "_", u.split("://", 1)[1] + "_" + u.split(":")[0]).strip("_")
        rf = out / "sites" / slug / "result.json"
        if a.wire:
            wf = rf.parent / "wire.json"
            if wf.exists():
                print(f"skip {u} (wire done)", flush=True)
                continue
            r = wire_only(net, wire, u, rf.parent)
            wf.write_text(json.dumps(r, indent=1, default=str) + "\n")
            print(json.dumps(r, default=str), f"outbound so far: {wire.used()}", flush=True)
            continue
        if rf.exists():
            print(f"skip {u} (done)", flush=True)
            continue
        t0 = time.time()
        r = one(net, wire, u, rf.parent)
        r["env"] = env
        r["wall_s"] = round(time.time() - t0, 1)
        rf.write_text(json.dumps(r, indent=1, default=str) + "\n")
        print(json.dumps({k: r[k] for k in ("url", "tokens_b_eq_c", "a_eq_spec_on_a_bytes", "b_eq_spec_on_b_bytes",
                                            "net", "parse_agrees_with_http_client", "text", "log", "ms_per_step",
                                            "checks")},
                         default=str)[:1500], flush=True)
        print(f"  outbound so far: {wire.used()}", flush=True)
    if a.negative:
        r = negative(net, pnet, wire)
        (out / "negative.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
        print(json.dumps(r, indent=1, default=str), flush=True)
    print(f"outbound requests (ledger): {wire.used()}", flush=True)


if __name__ == "__main__":
    main()
