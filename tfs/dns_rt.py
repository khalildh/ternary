"""The runtime of DNS in the net (docs/tfs_dns.md): the UDP exchange, and the connect to the address the net chose.

The DNS net (examples/wire/dns_net.tern, tfs/dns.py) builds the query, parses the answer, applies the public-address
check and chooses the address, all in its weights. What stays outside, because weights cannot do I/O:

- `DnsUdp(resolver)`: a capability on tfs/io_ops.py's pattern (ops "dns.udp"): one datagram to the one configured
  resolver (a random source port, the socket connected to the resolver so only its datagrams are read), one datagram
  back, or nothing within `timeout` (CFAIL: the net forces <|d_none|>). Defense in depth: the query must be a single
  standard question for a host on the allowlist (the net only builds those). It refuses under the training guard
  (io_ops.training(), TFS_IO_TRAINING=1): no training forward ever reaches the network. Every exchange is logged (one
  JSON line: resolver, the query's and the answer's size and SHA-256, the terminator).
- `DnsPipe`: fetch v2's pipe (tfs/fetch2_rt.py Pipe: allowlist again, caps, cache, log) whose connection goes to the
  address in the transcript's latest <|d_ip4|> / <|d_ip6|> block, for the host its query asked for; it never resolves.
  A request for another host (a redirect to another name) has no address the net chose: refused (CFAIL). The address
  is checked public again (Python's ipaddress, v1's rule) before connecting. With an HTTPS proxy in the environment
  the tunnel is CONNECT ADDRESS:PORT, so the proxy does not resolve either. Tests only: `loopback={address: port}`
  maps a chosen (public) address to a local server on 127.0.0.1 (plain TCP), as fetch v2's `resolve` does.
- `Pager`: beside the merged decoder (FSDecoder.fetch): after a step at which the DNS net's <|d_send|> survived the
  arbiter, the query is read from the context, exchanged, and the answer's tape paged into the DNS net's copy head;
  then fetch v3's (or v2's) pager runs with the DnsPipe.

    udp = DnsUdp(("127.0.0.53", 53), allow=allow, log="dns.jsonl")
    pager = enable(model, allow, udp, pipe=DnsPipe(allow, log="fetch.jsonl"))
    dec = model.decoder(); dec.fetch = pager

DNS in the net is an option: a model merged with `--tools dns` resolves in the net only when a resolver is given;
`enable(model, allow, None)` (and the chat without TFS_DNS_RESOLVER) rebuilds the DNS net with no origins, so it never
fires, and the fetch runtime resolves as before (runtime DNS stays the default). DNS over TCP for TC answers is not
built (the net forces <|d_tc|>). Python here is glue: sockets.
"""

import hashlib
import ipaddress
import json
import os
import random
import socket
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

from . import dns as D
from . import fetch as F
from . import fetch2_rt as FR2
from . import io_ops as IO


def sha(b):
    return hashlib.sha256(bytes(b)).hexdigest()


class DnsUdp(IO.Capability):
    """exchange(query) -> (answer bytes, terminator EOF / CUT / CFAIL, record). Never raises (but IOGuardError)."""
    ops = ("dns.udp",)

    def __init__(self, resolver, allow=None, timeout=3.0, max_bytes=D.PMAX, log=None, loopback=False):
        host, port = resolver
        self.resolver = (str(ipaddress.ip_address(host)), int(port))
        self.allow = F.parse_allow(allow) if allow is not None else None
        self.hosts = None if self.allow is None else {D.host_of(o) for o in self.allow}
        self.timeout = float(timeout)
        self.max_bytes = min(int(max_bytes), D.PMAX)
        self.log = Path(log) if log else None
        self.loopback = bool(loopback)          # the tests' marker (a stub resolver on 127.0.0.1): logged only
        self.records = []

    def check(self, q):
        if len(q) < 17 or q[2] & 0xf8 or q[4:6] != b"\x00\x01" or q[6:12] != bytes(6):
            return "not a standard query with one question"
        host = D.qname_host(q)
        if host is None or len(D.qname(host)) + 16 != len(q) or q[-4:] not in (b"\x00\x01\x00\x01",
                                                                                b"\x00\x1c\x00\x01"):
            return "not a query for one name, A or AAAA, IN"
        if self.hosts is not None and host not in self.hosts:
            return f"not on the allowlist: {host}"
        return None

    def exchange(self, q):
        q = bytes(q)
        if IO.in_training():
            raise IO.IOGuardError("tfs dns: a UDP exchange in a training forward")
        rec = {"time": time.time(), "transport": "udp", "resolver": f"{self.resolver[0]}:{self.resolver[1]}",
               "query_bytes": len(q), "query_sha256": sha(q), "host": D.qname_host(q),
               "qtype": q[-3] if len(q) > 3 else None}
        why = self.check(q)
        body, term = b"", D.CFAIL
        if why is not None:
            rec.update(error=why, status="refused")
        else:
            fam = socket.AF_INET6 if ":" in self.resolver[0] else socket.AF_INET
            s = socket.socket(fam, socket.SOCK_DGRAM)
            try:
                s.bind(("::" if fam == socket.AF_INET6 else "0.0.0.0", random.SystemRandom().randrange(20000, 60000)))
            except OSError:
                s.bind(("::" if fam == socket.AF_INET6 else "0.0.0.0", 0))
            try:
                s.settimeout(self.timeout)
                s.connect(self.resolver)
                s.send(q)
                x = s.recv(65535)
                body, term = x[:self.max_bytes], (D.CUT if len(x) > self.max_bytes else D.EOF)
            except TimeoutError:
                rec.update(error="timeout", status="timeout")
            except OSError as e:
                rec.update(error=str(e)[:200], status="error")
            finally:
                s.close()
        rec.setdefault("status", "ok" if term == D.EOF else "cut")     # real statuses: ok / cut / refused /
        rec.update(answer_bytes=len(body), answer_sha256=sha(body),       # timeout / error (not "ok" for a refusal)
                   term={D.EOF: "eof", D.CUT: "cut", D.CFAIL: "cfail"}[term], loopback=self.loopback)
        self._log(rec)
        return list(body), term, rec

    def run(self, op, args):
        """Through tfs/io_ops.py's IO: a refused / timed-out / failed exchange is an entry with that status (IO.Failed:
        refused / timeout / error, the reason in `why`), an answer an "ok" entry."""
        body, term, rec = self.exchange(bytes.fromhex(args[0]))
        if rec["status"] not in ("ok", "cut"):
            raise IO.Failed(rec["status"], f"{rec['status']}: {rec.get('error')}")
        return {"body": bytes(body).hex(), "term": int(term), "status": rec["status"]}

    def describe(self):
        return {"kind": "DnsUdp", "resolver": list(self.resolver), "allow": self.allow, "timeout": self.timeout}

    def _log(self, rec):
        self.records.append(rec)
        if self.log is not None:
            with open(self.log, "a") as f:
                f.write(json.dumps(rec) + "\n")


def _recv_exact(s, n, deadline):
    out = b""
    while len(out) < n:
        if time.time() > deadline:
            raise TimeoutError
        x = s.recv(min(65536, n - len(out)))
        if not x:
            break
        out += x
    return out


class DnsTcp(DnsUdp):
    """DNS over TCP (RFC 1035 4.2.2, RFC 7766) for the retry of a truncated answer: the net forces the same query again
    (<|d_t4|> / <|d_t6|>, a new ID) and <|d_send|>; this sends it with its 2-byte length to the same configured resolver
    and pages back the message after the answer's 2-byte length. exchange(query) -> (answer bytes, terminator, record),
    as DnsUdp's: the same checks (one standard question, A or AAAA, IN, for a host on the allowlist), the training
    guard (IOGuardError), one JSON line per exchange. Bounds: at most `max_bytes` (<= D.PMAXT = 4096) bytes paged, the
    rest cut (CUT: the net answers <|d_bad|>); one connection per query, closed after its answer; `timeout` for the
    whole exchange. Statuses: ok, cut, short (closed before the whole message: its bytes paged, EOF, the net finds it
    truncated), refused, timeout, error."""
    ops = ("dns.tcp",)

    def __init__(self, resolver, allow=None, timeout=5.0, max_bytes=D.PMAXT, log=None, loopback=False):
        super().__init__(resolver, allow=allow, timeout=timeout, log=log, loopback=loopback)
        self.max_bytes = min(int(max_bytes), D.PMAXT)

    @classmethod
    def like(cls, udp):
        """The TCP capability for the resolver, allowlist, log and marker of a DnsUdp."""
        return cls(udp.resolver, allow=udp.allow, timeout=max(udp.timeout, 5.0), log=udp.log, loopback=udp.loopback)

    def exchange(self, q):
        q = bytes(q)
        if IO.in_training():
            raise IO.IOGuardError("tfs dns: a TCP exchange in a training forward")
        rec = {"time": time.time(), "transport": "tcp", "resolver": f"{self.resolver[0]}:{self.resolver[1]}",
               "query_bytes": len(q), "query_sha256": sha(q), "host": D.qname_host(q),
               "qtype": q[-3] if len(q) > 3 else None}
        why = self.check(q)
        body, term = b"", D.CFAIL
        if why is not None:
            rec.update(error=why, status="refused")
        else:
            fam = socket.AF_INET6 if ":" in self.resolver[0] else socket.AF_INET
            s = socket.socket(fam, socket.SOCK_STREAM)
            deadline = time.time() + self.timeout
            try:
                s.settimeout(self.timeout)
                s.connect(self.resolver)
                s.sendall(len(q).to_bytes(2, "big") + q)
                n = _recv_exact(s, 2, deadline)
                if len(n) < 2:
                    rec.update(error="closed before the answer's length", status="error")
                else:
                    n = int.from_bytes(n, "big")
                    want = min(n, self.max_bytes)
                    body = _recv_exact(s, want, deadline)
                    rec["message_bytes"] = n
                    if len(body) < want:
                        term = D.EOF
                        rec.update(error=f"closed after {len(body)} of {n} bytes", status="short")
                    else:
                        term = D.CUT if n > self.max_bytes else D.EOF
            except TimeoutError:
                body, term = b"", D.CFAIL
                rec.update(error="timeout", status="timeout")
            except OSError as e:
                body, term = b"", D.CFAIL
                rec.update(error=str(e)[:200], status="error")
            finally:
                s.close()
        rec.setdefault("status", "ok" if term == D.EOF else "cut")
        rec.update(answer_bytes=len(body), answer_sha256=sha(body),
                   term={D.EOF: "eof", D.CUT: "cut", D.CFAIL: "cfail"}[term], loopback=self.loopback)
        self._log(rec)
        return list(body), term, rec

    def run(self, op, args):
        """Through tfs/io_ops.py's IO, as DnsUdp's (a short answer is an answer: the net refuses it)."""
        body, term, rec = self.exchange(bytes.fromhex(args[0]))
        if rec["status"] not in ("ok", "cut", "short"):
            raise IO.Failed(rec["status"], f"{rec['status']}: {rec.get('error')}")
        return {"body": bytes(body).hex(), "term": int(term), "status": rec["status"]}

    def describe(self):
        return {"kind": "DnsTcp", "resolver": list(self.resolver), "allow": self.allow, "timeout": self.timeout,
                "max_bytes": self.max_bytes}


def public_ip(a):
    ip = ipaddress.ip_address(a)
    return ip.is_global and not ip.is_multicast


class DnsPipe(FR2.Pipe):
    """fetch v2's pipe, connecting to the address the DNS net chose (`chosen`: (host, address string), set by the
    Pager before each send). Tests: loopback={address: port} (a chosen address -> 127.0.0.1:port, plain TCP)."""

    def __init__(self, allow, loopback=None, **kw):
        super().__init__(allow, **kw)
        self.loopback = {str(ipaddress.ip_address(a)): int(p) for a, p in (loopback or {}).items()}
        self.chosen = None

    def _connect(self, scheme, host, port, deadline):
        if self.chosen is None or self.chosen[0] != host:
            raise FR2.Refused(f"no address the DNS net chose for {host}")
        addr = self.chosen[1]
        if addr in self.loopback:                       # the tests' local server: plain TCP
            return socket.create_connection(("127.0.0.1", self.loopback[addr]), timeout=self.timeout), \
                f"{addr} -> 127.0.0.1:{self.loopback[addr]}"
        if not public_ip(addr):
            raise FR2.Refused(f"the chosen address {addr} is not public")
        proxy = urllib.request.getproxies().get("https") if scheme == "https" else None
        tgt = f"[{addr}]" if ":" in addr else addr
        if proxy:
            pu = urllib.parse.urlsplit(proxy)
            s = socket.create_connection((pu.hostname, pu.port or 80), timeout=self.timeout)
            s.sendall(f"CONNECT {tgt}:{port} HTTP/1.1\r\nHost: {tgt}:{port}\r\n\r\n".encode())
            head = b""
            while b"\r\n\r\n" not in head:
                if time.time() > deadline or len(head) > 65536:
                    raise FR2.Refused("proxy: no answer")
                x = s.recv(4096)
                if not x:
                    raise FR2.Refused("proxy closed")
                head += x
            if b" 200" not in head.split(b"\r\n", 1)[0]:
                raise FR2.Refused("proxy refused the tunnel")
        else:
            s = socket.create_connection((addr, port), timeout=self.timeout)
        if scheme == "https":
            import ssl
            ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or None)
            s = ctx.wrap_socket(s, server_hostname=host)
        return s, addr


class Pager:
    """The DNS net's runtime step, then the fetch pager's (fetch v3's, else v2's) with a DnsPipe."""

    def __init__(self, tools, udp, inner, tcp=None):
        self.tools, self.udp, self.inner = tools, udp, inner
        self.tcp = tcp if tcp is not None or udp is None else DnsTcp.like(udp)
        self.i = next(i for i, t in enumerate(tools.tools) if t.kind == "dns")
        self.tool = tools.tools[self.i]
        self.resolved = []

    def after(self, fdec, outs):
        g = self.tools.arbitrate(outs)
        code, fire = g[self.i]
        net, lay = self.tool.net, self.tool.lay
        d = fdec.decs[self.i]
        if fire == 1 and net.decode_code(code) == lay.SEND:
            qq = D.query_of(lay, d.tokens)
            tcp = qq is not None and D.is_tcp(lay, d.tokens[qq[2]])
            cap = self.tcp if tcp else self.udp
            if qq is None or cap is None:
                body, term, rec = [], D.CFAIL, {"error": "no query" if qq is None else "no resolver"}
            else:
                body, term, rec = cap.exchange(qq[1])
            net.page(d, list(body)[:D.PMAXT if tcp else D.PMAX] + [term])
            self.resolved.append({"pos": d.pos, **rec})
            fdec.__dict__.setdefault("resolved", []).append(self.resolved[-1])
        if self.inner is None:
            return None
        ic, ifire = g[self.inner.i]
        ilay = self.inner.tool.lay
        if ifire == 1 and self.inner.tool.net.decode_code(ic) == ilay.SEND:
            pipe = self.inner.pipe
            if isinstance(pipe, DnsPipe):
                a = D.address_of(lay, d.tokens)
                qq = D.query_of_before(lay, d.tokens, a[2]) if a else None
                pipe.chosen = None if a is None or qq is None else (D.qname_host(qq[1]), str(ipaddress.ip_address(a[1])))
        return self.inner.after(fdec, outs)


def enable(model, allow, udp, pipe=None, starts=None, net_dir=None, dns=True, agent=None, tcp=None):
    """A merged model with the dns tool: the DNS net rebuilt for `allow` (or for none, dns=False: it never fires and
    the fetch runtime resolves, as without the tool), the fetch nets via fetch3_rt / fetch2_rt, and the Pager (pipe:
    a DnsPipe, or any fetch v2 Pipe with dns=False; None: no fetch runtime)."""
    t = model.tools.get("dns")
    if t is None:
        raise ValueError("the model has no dns tool (tfs.merge --tools dns)")
    allow = F.parse_allow(allow)
    base = Path(net_dir or tempfile.mkdtemp(prefix="tfs_dns_net_"))
    want = allow if dns else []
    if want != t.allow or t.net is None:
        t.allow = D.check_allow(want)
        t.export(base / "dns")
        t.load(base / "dns")
    if model.tools.get("fetch3") is not None:
        from . import fetch3_rt
        inner = fetch3_rt.enable(model, allow, pipe, starts, net_dir=base, agent=agent)
    else:
        inner = FR2.enable(model, allow, pipe, net_dir=base / "fetch2", agent=agent)
    if not dns:
        return inner
    return Pager(model.tools, udp, inner, tcp)


def system_resolver():
    """The first nameserver of /etc/resolv.conf, or None."""
    try:
        for line in Path("/etc/resolv.conf").read_text().splitlines():
            p = line.split()
            if len(p) >= 2 and p[0] == "nameserver":
                return (p[1].split("%")[0], 53)
    except OSError:
        pass
    return None


def for_chat(model, tok, allow=None, cache=None, log=None, starts=None, resolver=None, agent=None, **caps):
    """The chat backend's runtime for a model with the dns tool (tfs/fetch_rt.py for_chat hands over): DNS in the net
    when a resolver is configured (resolver=, or TFS_DNS_RESOLVER=HOST[:PORT]; 'system': /etc/resolv.conf), else the
    DNS net is off and the fetch runtime resolves. Never the tests' loopback mapping."""
    allow = F.parse_allow(allow)
    res = resolver or os.environ.get("TFS_DNS_RESOLVER")
    if res == "system":
        res = system_resolver()
    elif isinstance(res, str):
        h, _, p = res.rpartition(":") if res.count(":") == 1 else (res, "", "53")
        res = (h or res, int(p or 53))
    if not allow:
        enable(model, [], None, None, dns=False, agent=agent)
        return None, []
    if not res:
        pipe = FR2.Pipe(allow, cache=cache, log=log, v0=model.tools.v0, **caps)
        return enable(model, allow, None, pipe, starts, dns=False, agent=agent), allow
    udp = DnsUdp(res, allow=allow, log=(str(log) + ".dns") if log else None)
    pipe = DnsPipe(allow, cache=cache, log=log, v0=model.tools.v0, **caps)
    return enable(model, allow, udp, pipe, starts, agent=agent), allow
