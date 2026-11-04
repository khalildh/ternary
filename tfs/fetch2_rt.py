"""Fetch v2's runtime (docs/tfs_fetch2.md): a dumb pipe. After the compiled net (examples/wire/fetch2_net.tern,
tfs/fetch2.py) has forced a request block

    <|h_tcp|> / <|h_tls|>  HOST:PORT  <|h_req|>  REQUEST BYTES  (then <|h_send|>)

the runtime reads it from the context, opens a TCP connection (or a TLS tunnel for <|h_tls|>) to HOST:PORT, sends the
request bytes exactly as the net wrote them, and pages back exactly the bytes it receives (the net parses them: status,
headers, redirects, framing, text). It parses nothing of HTTP. What it still does, because weights cannot:

- the connection itself: DNS, TCP, TLS (certificates checked by Python's ssl defaults; through the environment's
  HTTPS proxy with CONNECT when one is set), and the terminator it pages after the bytes: EOF (the server closed),
  CUT (max_bytes or the time cap hit), CFAIL (refused below, or no connection);
- defense in depth: the target's origin (scheme from the marker, HOST:PORT) must be on the allowlist again (the net
  allowed it already), and every address HOST resolves to must be public (no loopback, private, link-local,
  multicast or reserved addresses), the connection going to the address that was checked. Only tests turn the address
  check off (allow_private=True) and map a target to a local server (resolve={"wx.test:443": ("127.0.0.1", PORT)},
  plain TCP: the tests' stand-in for the web);
- caps: max_head bytes of head (until CRLF CRLF; 8192 by default) and max_bytes of body after it (8192), each its own
  limit, both within the tape's 16,381 bytes (then CUT; a cut in the head makes the net fail), timeout seconds per
  connect / send / receive and for the whole exchange;
- the log (one JSON line per exchange: target, the SHA-256 of the request and of the response bytes, sizes, the
  terminator, cached, error, and a status: ok (ended by the server), cut (a cap), refused (a check said no: the
  allowlist, a non-public address, not a target), timeout (the time cap before any byte), error (the network
  failed: DNS, a refused or reset connection, TLS)) and the cache:
  complete (EOF) responses kept in a TFS1 image (tfs/fetch_rt.py PageCache,
  keyed by scheme, target and the request's SHA-256), so a page persists, is deleted exactly and is shared as in v1.

    pipe = Pipe(allow, cache="pages.tfs", log="fetch2.jsonl")
    pager = enable(model, allow, pipe)          # the model's fetch2 net rebuilt for allow
    dec = model.decoder(); dec.fetch = pager

Python here is glue: sockets, ssl, the proxy, file locks.
"""

import hashlib
import json
import os
import socket
import ssl
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

from . import fetch as F
from . import fetch2 as F2
from . import fetch_rt as FR


class Refused(Exception):
    """The exchange did not happen: status "refused" (the pipe's checks), "timeout" or "error" (the network)."""

    def __init__(self, msg, status="refused"):
        super().__init__(msg)
        self.status = status


def status_of(e):
    """refused / timeout / error for an exception before the first byte."""
    if isinstance(e, Refused):
        return e.status
    if isinstance(e, TimeoutError):
        return "timeout"
    if isinstance(e, FR.Refused):            # the public-address check refuses; a failed lookup is the network's
        return "error" if str(e).startswith(("cannot resolve", "no address")) else "refused"
    return "error"


def sha(b):
    return hashlib.sha256(bytes(b)).hexdigest()


def origins_of(scheme, target):
    """The allowlist forms of a connect target: scheme://host:port, and scheme://host for the default port."""
    host, _, port = target.rpartition(":")
    out = [f"{scheme}://{target}"]
    if port == ("443" if scheme == "https" else "80"):
        out.append(f"{scheme}://{host}")
    return out


MAX_HEAD = 8192


def cut_at(buf, max_head=MAX_HEAD, max_bytes=8192):
    """Where the pipe cuts a response whose first len(buf) bytes it has (None: not yet). The head (through its CRLF
    CRLF) has its own cap, max_head, apart from the body's, max_bytes: a site with a large head (GitHub's 5.7 KB of
    cookies and CSP) still delivers max_bytes of body. Both within the tape (F2.PMAX)."""
    k = buf[:max_head].find(b"\r\n\r\n")
    lim = max_head if k < 0 else min(k + 4 + max_bytes, F2.PMAX)
    return lim if len(buf) >= lim else None


def caps(raw, max_head=MAX_HEAD, max_bytes=8192):
    """A whole response (bytes, ended by the server) as the pipe would page it: (bytes, EOF) or (cut bytes, CUT)."""
    lim = cut_at(bytes(raw), max_head, max_bytes)
    return (bytes(raw), F2.EOF) if lim is None else (bytes(raw[:lim]), F2.CUT)


def parse_block(lay, toks):
    """(scheme, target, request bytes) of the request block at the end of toks (after its latest scheme marker), or
    None if toks do not end in one."""
    k = max((i for i, t in enumerate(toks) if t in (lay.TCP, lay.TLS)), default=None)
    if k is None:
        return None
    b = toks[k + 1:]
    if lay.REQ not in b or any(t not in lay.byte_of for t in b if t != lay.REQ):
        return None
    ri = b.index(lay.REQ)
    target = "".join(chr(lay.byte_of[t]) for t in b[:ri])
    req = bytes(lay.byte_of[t] for t in b[ri + 1:])
    return ("http" if toks[k] == lay.TCP else "https"), target, req


class Pipe:
    """send(scheme, target, request) -> (response bytes, terminator, record). Never raises."""

    def __init__(self, allow, cache=None, log=None, max_bytes=8192, timeout=10.0, allow_private=False, resolve=None,
                 v0=256, max_head=MAX_HEAD):
        self.allow = F.parse_allow(allow)
        self.max_bytes = min(int(max_bytes), F2.PMAX)        # the body's cap (bytes after the head)
        self.max_head = min(int(max_head), F2.PMAX)          # the head's cap (through CRLF CRLF)
        self.timeout = float(timeout)
        self.allow_private = bool(allow_private)
        self.resolve = dict(resolve or {})
        if self.resolve and not self.allow_private:
            raise ValueError("fetch2: resolve= maps targets to other addresses: tests only (allow_private=True)")
        self.cache = FR.PageCache(cache, max(v0, 256)) if isinstance(cache, (str, Path)) else cache
        self.log = Path(log) if log else None
        self.records = []

    def _connect(self, scheme, host, port, deadline):
        test = self.resolve.get(f"{host}:{port}")
        if test is not None:                              # the tests' local server: plain TCP
            return socket.create_connection(test, timeout=self.timeout), "->".join(map(str, test))
        proxy = urllib.request.getproxies().get("https") if scheme == "https" else None
        if proxy:
            # through the proxy's CONNECT tunnel; the proxy resolves (the address check is then the proxy's)
            pu = urllib.parse.urlsplit(proxy)
            s = socket.create_connection((pu.hostname, pu.port or 80), timeout=self.timeout)
            s.sendall(f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode())
            head = b""
            while b"\r\n\r\n" not in head:
                if time.time() > deadline or len(head) > 65536:
                    raise Refused("proxy: no answer", "timeout")
                x = s.recv(4096)
                if not x:
                    raise Refused("proxy closed", "error")
                head += x
            line = head.split(b"\r\n", 1)[0]
            if b" 200" not in line:
                raise Refused(f"proxy: {line[:120].decode(errors='replace')}")
            addr = f"proxy {pu.hostname}"
        else:
            addr = FR.public_address(host, port, self.allow_private)
            s = socket.create_connection((addr, port), timeout=self.timeout)
        if scheme == "https":
            ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or None)
            s = ctx.wrap_socket(s, server_hostname=host)
        return s, addr

    def exchange(self, scheme, target, req):
        host, _, port = target.rpartition(":")
        if not host or not port.isdigit():
            raise Refused(f"not a target: {target[:80]}")
        if not any(o in self.allow for o in origins_of(scheme, target)):
            raise Refused("not on the allowlist")
        deadline = time.time() + self.timeout
        try:
            s, addr = self._connect(scheme, host, int(port), deadline)
        except (OSError, ssl.SSLError, FR.Refused) as e:
            raise Refused(str(e)[:300] or type(e).__name__, status_of(e)) from e
        out, term = bytearray(), F2.EOF
        with s:
            try:
                s.settimeout(self.timeout)
                s.sendall(req)
                while True:
                    if time.time() > deadline:
                        term = F2.CUT
                        break
                    x = s.recv(65536)
                    if not x:
                        break
                    out += x
                    lim = cut_at(out, self.max_head, self.max_bytes)
                    if lim is not None:
                        out, term = out[:lim], F2.CUT
                        break
            except TimeoutError as e:
                if not out:                      # no byte before the time cap: no response at all
                    raise Refused("timeout: no response", "timeout") from e
                term = F2.CUT
            except (OSError, ssl.SSLError) as e:
                if not out:
                    raise Refused(str(e)[:300] or type(e).__name__, "error") from e
                term = F2.CUT
        return bytes(out), term, addr

    def send(self, scheme, target, req):
        rec = {"time": time.time(), "scheme": scheme, "target": target, "request_sha256": sha(req),
               "request_bytes": len(req), "cached": False}
        key = f"{scheme} {target} {sha(req)}"
        try:
            if self.cache is not None:
                hit = self.cache.get(key)
                if hit is not None:
                    rec.update(cached=True, term="eof", bytes=len(hit), sha256=sha(hit), status="ok")
                    return self._done(list(hit), F2.EOF, rec)
            body, term, addr = self.exchange(scheme, target, req)
            rec.update(address=addr, bytes=len(body), sha256=sha(body), term={F2.EOF: "eof", F2.CUT: "cut"}[term],
                       status="ok" if term == F2.EOF else "cut")
            if self.cache is not None and term == F2.EOF:
                self.cache.put(key, list(body), target)
            return self._done(list(body), term, rec)
        except Refused as e:
            rec.update(error=str(e), term="cfail", bytes=0, sha256=sha(b""), status=e.status)
            return self._done([], F2.CFAIL, rec)

    def _done(self, body, term, rec):
        self.records.append(rec)
        if self.log is not None:
            with open(self.log, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return body, term, rec


class Pager:
    """The runtime beside a merged decoder (tfs/model.py FSDecoder.fetch): after a step at which the fetch2 net's
    <|h_send|> survived the arbiter, read the request block from the context, send it, and page the response's tape
    into the net's copy head (one tape at a time: the next send replaces it)."""

    def __init__(self, tools, pipe):
        self.tools, self.pipe = tools, pipe
        self.i = next(i for i, t in enumerate(tools.tools) if t.kind == "fetch2")
        self.tool = tools.tools[self.i]

    def after(self, fdec, outs):
        code, fire = self.tools.arbitrate(outs)[self.i]
        net, lay = self.tool.net, self.tool.lay
        if fire != 1 or net.decode_code(code) != lay.SEND:
            return None
        d = fdec.decs[self.i]
        blk = parse_block(lay, d.tokens)
        if blk is None:
            body, term, rec = [], F2.CFAIL, {"error": "no request block"}
        else:
            body, term, rec = self.pipe.send(*blk)
            why = F2.refusal(body)
            if why is not None:                       # the net forces <|fetch_fail|> at the head's end
                rec = {**rec, "refused": why}
        net.page(d, body[:F2.PMAX] + [term])
        e = max(i for i, t in enumerate(d.tokens) if t == lay.f.END)
        c = max(i for i, t in enumerate(d.tokens[:e]) if t == lay.f.FETCH)
        fdec.fetched.append({"pos": d.pos, "url": lay.url_text(d.tokens[c + 1:e]), **rec})
        return rec


def enable(model, allow, pipe=None, net_dir=None, agent=None):
    """Give a merged model's fetch2 tool the allowlist `allow` (its net built again) and return the Pager for `pipe`
    (None: no runtime; with an empty allowlist every call is denied and nothing is sent). agent: the request's
    User-Agent (None: the tool's, tfs/fetch2.py AGENT unless the merge set one), baked into the net."""
    t = model.tools.get("fetch2")
    if t is None:
        raise ValueError("the model has no fetch2 tool (tfs.merge --tools fetch2)")
    allow = F.parse_allow(allow)
    if agent is not None and F2.check_agent(agent) != t.lay.agent:
        t.lay.agent = agent
        t.net = None
    if allow != t.allow or t.net is None:
        d = Path(net_dir or tempfile.mkdtemp(prefix="tfs_fetch2_net_"))
        t.allow = allow
        t.export(d)
        t.load(d)
    return Pager(model.tools, pipe) if pipe is not None else None


def for_chat(model, tok, allow=None, cache=None, log=None, agent=None, **caps):
    """The chat backend's runtime for a model with fetch2 (tfs/fetch_rt.py for_chat hands over): (Pager or None, the
    allowed origins). Off unless origins are given: the net then denies every call. Never the tests' exceptions."""
    allow = F.parse_allow(allow)
    if not allow:
        enable(model, [], agent=agent)
        return None, []
    pipe = Pipe(allow, cache=cache, log=log, v0=model.tools.v0, **caps)
    return enable(model, allow, pipe, agent=agent), allow
