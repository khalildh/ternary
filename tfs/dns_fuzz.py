"""The DNS net against its spec and two oracles (docs/tfs_dns.md).

- `run`: random sessions of fetch calls (allowed, denied, malformed) whose DNS answers are random and adversarial:
  good answers (A / AAAA, CNAME chains, several addresses, compressed or not), NXDOMAIN, SERVFAIL, NODATA, TC, wrong
  IDs, mismatched questions, QR / opcode wrong, pointer loops, forward and out-of-range pointers, pointers into the
  header or into a label, truncated packets, CNAME loops and over-long chains, too many records, records of other
  types and classes, private addresses mixed with public ones, random bytes, no answer at all. Every forced token
  followed; then the exported net's forward over the transcript compared with tfs/dns.py's Spec at every position
  (the forced token, or exact silence), the reads it depends on exact. Each answer's outcome (the address chosen,
  or the reason) is also compared with `ref_resolve` (an independent resolver with real name decompression) and, if
  it is installed, with dnspython (`dns.message.from_wire`): agreement and the classified differences are reported.
- `cases`: hand-made answers, one per rule.
- `live`: a local stub DNS server on 127.0.0.1 (UDP), the runtime's DnsUdp, the net's incremental decoder and the
  paging (tfs/dns_rt.py), checked against the spec.

    uv run python -m tfs.dns_fuzz NET_DIR --sessions 40 [--seed 0]
    uv run python -m tfs.dns_fuzz NET_DIR --cases
    uv run python -m tfs.dns_fuzz NET_DIR --live --sessions 10

Python: the spec and the runner are Python (tfs/dns.py, tfs/circuit.py); this is their differential check, and the
stub server is a socket.
"""

import argparse
import json
import socket
import threading
import time
from pathlib import Path

import numpy as np

from . import dns as D
from . import fetch as F

# ---- an answer encoder (independent of the spec: names written with a compression table) --------------------------

def labels(name):
    return [x.encode() for x in name.split(".") if x]


class Writer:
    """A DNS message writer. A name is written in one of these encodings (`mode`, per name):
    "c" compressed as servers do (every suffix written before becomes a pointer to its first occurrence), "u" in full
    (uncompressed), "p" partly: its first k labels in full whatever came before, then a pointer to a random earlier
    occurrence of the rest (the first one, or a later copy), "r" one of those at random. `case`: the probability that
    a name's letters are written in random case (DNS compares them case-insensitively; resolvers echo 0x20 case)."""

    def __init__(self, compress=True, rng=None, case=0.0, mode=None):
        self.b = bytearray()
        self.table = {}                      # suffix (lower case) -> every offset it was written at, in order
        self.compress = compress
        self.rng = rng
        self.case = case
        self.mode = mode

    def _case(self, lab):
        r = self.rng
        return bytes(c - 32 if 97 <= c <= 122 and r.random() < 0.5 else c for c in lab)

    def name(self, name, compress=None, mode=None, keep_case=False):
        labs = labels(name) if isinstance(name, str) else list(name)
        comp = self.compress if compress is None else compress
        mode = mode or (self.mode if compress is None and self.mode else ("c" if comp else "u"))
        r = self.rng
        if mode == "r":
            mode = str(r.choice(["c", "u", "p"]))
        k0 = int(r.integers(0, len(labs) + 1)) if mode == "p" else 0
        upper = not keep_case and r is not None and self.case > 0 and r.random() < self.case
        for k in range(len(labs)):
            key = b".".join(labs[k:]).lower()
            if mode != "u" and k >= k0 and key in self.table:
                offs = self.table[key]
                off = offs[0] if mode == "c" else offs[int(r.integers(len(offs)))]
                self.b += bytes([192 | off >> 8, off & 255])
                return
            if len(self.b) < 16384:
                self.table.setdefault(key, []).append(len(self.b))
            lab = self._case(labs[k]) if upper else labs[k]
            self.b += bytes([len(lab)]) + lab
        self.b += b"\x00"

    def raw(self, x):
        self.b += bytes(x)


def answer(q, records, rcode=0, flags=None, ident=None, qd=1, an=None, compress=True, question=None, rng=None,
           case=0.0, mode=None):
    """An answer to query q: records [(owner, type, class, ttl, rdata)] where rdata is bytes, or ("name", n[, mode])
    for a CNAME target written through the compression table (mode as Writer's; True / False: "c" / "u")."""
    w = Writer(compress, rng, case, mode)
    idb = q[0:2] if ident is None else bytes([ident >> 8 & 255, ident & 255])
    f = (0x81, 0x80 | rcode) if flags is None else flags
    w.raw(idb + bytes(f) + bytes([0, qd]) + bytes([0, len(records) if an is None else an]) + bytes(4))
    qq = q[12:] if question is None else question
    # the question as sent: its name enters the table at 12
    host = D.qname_host(q) or ""
    if question is None:
        w.name(host, mode="u", keep_case=True)
        w.raw(qq[len(D.qname(host)):])
    else:
        w.raw(qq)
    for owner, typ, cls, ttl, rd in records:
        if isinstance(owner, (bytes, bytearray)):
            w.raw(owner)
        elif isinstance(owner, tuple):                 # (name, mode): this owner in its own encoding
            w.name(owner[0], mode=owner[1])
        else:
            w.name(owner)
        w.raw(bytes([typ >> 8, typ & 255, cls >> 8, cls & 255]) + int(ttl).to_bytes(4, "big"))
        if isinstance(rd, tuple):
            at = len(w.b)
            w.raw(b"\x00\x00")
            m = None if len(rd) < 3 else ({True: "c", False: "u"}.get(rd[2], rd[2]))
            w.name(rd[1], mode=m)
            n = len(w.b) - at - 2
            w.b[at:at + 2] = bytes([n >> 8, n & 255])
        else:
            w.raw(bytes([len(rd) >> 8, len(rd) & 255]) + bytes(rd))
    return bytes(w.b)


def tc_answer(q, rng, records=None):
    """A truncated UDP answer (TC set): the question and none, or some, of the records."""
    return answer(q, records or [], flags=(0x83, 0x80), an=len(records or []))


PUB4 = [(93, 184, 216, 34), (8, 8, 8, 8), (1, 1, 1, 1), (151, 101, 1, 69), (203, 0, 114, 1), (100, 128, 0, 1),
        (172, 32, 0, 1), (192, 169, 0, 1), (198, 20, 0, 1), (223, 255, 255, 255)]
PRIV4 = [(127, 0, 0, 1), (10, 1, 2, 3), (192, 168, 1, 1), (172, 16, 0, 5), (172, 31, 255, 255), (169, 254, 169, 254),
         (0, 0, 0, 0), (100, 64, 0, 1), (100, 127, 255, 255), (224, 0, 0, 251), (239, 1, 1, 1), (240, 0, 0, 1),
         (255, 255, 255, 255), (192, 0, 2, 1), (198, 51, 100, 7), (203, 0, 113, 9), (198, 18, 0, 1), (198, 19, 1, 1),
         (192, 0, 0, 9)]
PUB6 = [bytes.fromhex("2606470000000000000000000000" + "1111"), bytes.fromhex("2001486048600000000000000000" + "8888"),
        bytes.fromhex("2a00145040010800000000000000" + "200e"), bytes.fromhex("3ffe" + "00" * 13 + "01")]
PRIV6 = [bytes(15) + b"\x01", bytes(16), bytes.fromhex("fe80" + "00" * 12 + "0001"), bytes.fromhex("fd00" + "00" * 13 + "01"),
         bytes.fromhex("ff02" + "00" * 13 + "01"), bytes.fromhex("20010db8" + "00" * 11 + "01"),
         bytes.fromhex("2002" + "00" * 13 + "01"), bytes.fromhex("00000000000000000000ffff7f000001"),
         bytes.fromhex("20010000" + "00" * 11 + "01"), bytes.fromhex("3fff0000" + "00" * 11 + "01"),
         bytes.fromhex("0100" + "00" * 13 + "01")]


def rand_answer(rng, q, tcp=False):
    """(bytes, terminator) of a random or adversarial answer to query q (over UDP, or over TCP: the retry of a
    truncated answer, larger answers)."""
    host = D.qname_host(q)
    qt = q[-3]
    A = 1 if qt == 1 else 28
    pub = PUB4 if qt == 1 else PUB6
    priv = PRIV4 if qt == 1 else PRIV6

    def addr(p_priv=0.0):
        lst = priv if rng.random() < p_priv else pub
        return bytes(lst[int(rng.integers(len(lst)))])

    def other():
        return [(host, 15, 1, 300, b"\x00\x0a\xc0\x0c"), (host, 16, 1, 60, b"\x05hello"),
                ("other.test", A, 1, 30, addr(0.1)), (host, A, 3, 30, addr()), (host, 2, 1, 30, ("name", "ns.wx.test"))][
            int(rng.integers(5))]

    def enc():
        """The names' encoding: mostly as servers write them, else in full, partly, mixed per name, in mixed case."""
        r = rng.random()
        mode = "c" if r < 0.55 else ("u" if r < 0.7 else ("p" if r < 0.8 else "r"))
        return dict(rng=rng, mode=mode, case=0.0 if rng.random() < 0.6 else 0.7)

    if tcp:
        return rand_tcp_answer(rng, q, host, A, addr, enc)
    r = rng.random()
    if r < 0.07:                                   # truncated: the TCP query follows
        recs = [(host, A, 1, 60, addr())] * int(rng.integers(0, 3))
        return tc_answer(q, rng, recs), D.EOF
    if r < 0.32:                                   # good: some addresses, maybe other records
        recs = [(host, A, 1, int(rng.integers(0, 1 << 31)), addr(0.15)) for _ in range(int(rng.integers(1, 4)))]
        for _ in range(int(rng.integers(0, 3))):
            recs.insert(int(rng.integers(len(recs) + 1)), other())
        return answer(q, recs, **enc()), D.EOF
    if r < 0.47:                                   # a CNAME chain
        n = int(rng.integers(1, 6))
        names = [host] + [f"c{j}.cdn{int(rng.integers(3))}.test" if rng.random() < 0.7 else
                          f"x{j}." + host for j in range(n)]
        recs = [(names[j], 5, 1, 60, ("name", names[j + 1])) for j in range(n)]
        recs += [(names[-1], A, 1, 60, addr(0.15)) for _ in range(int(rng.integers(0, 3)))]
        if rng.random() < 0.2:
            recs.append((host, A, 1, 60, addr(0.3)))        # an address for the old name after the chain
        if rng.random() < 0.15:
            recs.insert(int(rng.integers(len(recs) + 1)), (names[-1], 5, 1, 60, ("name", host)))   # a loop
        rng.shuffle(recs) if rng.random() < 0.1 else None
        return answer(q, recs[:D.RMAX + 1], **enc()), D.EOF
    if r < 0.51:                                   # NXDOMAIN, SERVFAIL, REFUSED, NODATA
        rc = int(rng.choice([3, 2, 5, 0]))
        return answer(q, [], rcode=rc), D.EOF
    if r < 0.55:                                   # QR 0, opcode, wrong id, qd 2, too many
        k = int(rng.integers(5))
        if k == 0:
            return answer(q, [(host, A, 1, 1, addr())], flags=(0x01, 0x80)), D.EOF
        if k == 1:
            return answer(q, [(host, A, 1, 1, addr())], flags=(0x89, 0x80)), D.EOF
        if k == 2:
            return answer(q, [(host, A, 1, 1, addr())], ident=(q[0] << 8 | q[1]) ^ int(rng.integers(1, 65536))), D.EOF
        if k == 3:
            return answer(q, [(host, A, 1, 1, addr())], qd=2), D.EOF
        return answer(q, [(host, A, 1, 1, addr())] * (D.RMAX + 1)), D.EOF
    if r < 0.61:                                   # a mismatched question
        qq = bytearray(q[12:])
        j = int(rng.integers(len(qq)))
        qq[j] ^= int(rng.integers(1, 256))
        return answer(q, [(host, A, 1, 1, addr())], question=bytes(qq)), D.EOF
    if r < 0.74:                                   # pointers: loops, forward, out of range, into the header / a label
        return bad_pointers(rng, q, host, A, addr), D.EOF
    if r < 0.81:                                   # truncated / cut / too long rdata / short rdata
        pk = answer(q, [(host, A, 1, 1, addr()), (host, A, 1, 1, addr())])
        k = int(rng.integers(4))
        if k == 0:
            return pk[:int(rng.integers(1, len(pk)))], D.EOF
        if k == 1:
            return pk[:int(rng.integers(1, len(pk)))], D.CUT
        if k == 2:
            return answer(q, [(host, A, 1, 1, addr() + b"\x01")]), D.EOF
        return answer(q, [(host, 5, 1, 1, b"\x03abc\x00\x01")]), D.EOF
    if r < 0.84:                                   # no answer at all
        return b"", D.CFAIL
    if r < 0.87:                                   # random bytes (some with the right id)
        b = bytes(rng.integers(0, 256, int(rng.integers(1, 80))).tolist())
        return (q[:2] + b if rng.random() < 0.5 else b), D.EOF
    # the same name in other encodings: in full, partly compressed, in mixed case, a private address among them
    recs = [(host, A, 1, 1, addr(0.25)) for _ in range(int(rng.integers(1, 4)))]
    if rng.random() < 0.3:
        recs.insert(0, (host, 5, 1, 1, ("name", "e." + host)))
        recs[1:] = [("e." + host, A, 1, 1, a[4]) for a in recs[1:]]
    return answer(q, recs, rng=rng, mode=str(rng.choice(["u", "p", "r"])), case=0.8), D.EOF


def bad_pointers(rng, q, host, A, addr):
    L = len(q)
    bad = [bytes([0xc0, L]), bytes([0xc0, L + 1]), bytes([0xc0, 2]), bytes([0xc0, 13]), bytes([0xff, 0xff]),
           bytes([0xc0, 0x0c - 1]), bytes([0x40]), bytes([0x80, 0x0c])]
    recs = [(host, A, 1, 1, addr())]
    pick = int(rng.integers(6))
    if pick == 0:
        recs[0] = (bad[int(rng.integers(len(bad)))], A, 1, 1, addr())
    elif pick == 1:
        recs = [(host, 5, 1, 1, bad[int(rng.integers(len(bad)))])] + recs
    elif pick == 2:                            # a chain of pure pointers, some too deep
        pk = answer(q, [(host, 5, 1, 1, ("name", "a.test"))])
        pre = bytearray(pk)
        chain = [bytes([0xc0, 12])]
        depth = int(rng.integers(1, 7))
        # owner names that point at the previous pure pointer, depth deep
        for _ in range(depth):
            at = len(pre)
            pre += chain[-1] + bytes([0, 5, 0, 1, 0, 0, 0, 1, 0, 2, 0xc0, 12])
            chain.append(bytes([0xc0, at]))
        pre[7] = 1 + depth + 1
        pre += chain[-1] + bytes([0, A, 0, 1, 0, 0, 0, 1, 0, 4 if A == 1 else 16]) + addr()
        return bytes(pre)
    elif pick == 3:                            # labels, then a pointer back into the same name (a loop)
        pk = bytearray(answer(q, []))
        at = len(pk)
        pk += b"\x01a" + bytes([0xc0 | at >> 8, at & 255]) + bytes([0, A, 0, 1, 0, 0, 0, 1, 0, 4 if A == 1 else 16])
        pk += addr()
        pk[7] = 1
        return bytes(pk)
    elif pick == 4:                            # labels, then a pointer into the question's middle / a label's middle
        pk = bytearray(answer(q, []))
        lab = host.split(".")[0].encode()
        tgt = int(rng.choice([12 + 1 + len(lab), 13, 12 + len(lab)]))
        pk += bytes([len(lab)]) + lab.upper() + bytes([0xc0, tgt]) + \
            bytes([0, A, 0, 1, 0, 0, 0, 1, 0, 4 if A == 1 else 16]) + addr(0.3)
        pk[7] = 1
        return bytes(pk)
    else:                                      # a pointer into the middle of the question's label
        recs = [(bytes([0xc0, 13]), A, 1, 1, addr())]
    return answer(q, recs)


def rand_tcp_answer(rng, q, host, A, addr, enc):
    """Over TCP: larger answers (up to RMAX records and past it), CNAME chains, TC again (refused), cut (past PMAXT),
    no answer, the usual faults."""
    r = rng.random()
    if r < 0.45:                                   # many addresses (the reason it was truncated), maybe a private one
        n = int(rng.integers(8, D.RMAX + 1))
        recs = [(host, A, 1, 60, addr(0.03)) for _ in range(n)]
        if rng.random() < 0.3:
            recs[0] = (host, 5, 1, 60, ("name", "big.cdn.test"))
            recs[1:] = [("big.cdn.test", A, 1, 60, a[4]) for a in recs[1:]]
        return answer(q, recs, **enc()), D.EOF
    if r < 0.55:                                   # a long TXT, then the address
        recs = [(host, 16, 1, 60, bytes([255]) + bytes(rng.integers(97, 123, 255).tolist()))
                for _ in range(int(rng.integers(1, 6)))] + [(host, A, 1, 60, addr(0.1))]
        return answer(q, recs, **enc()), D.EOF
    if r < 0.62:                                   # RMAX + 1 records
        return answer(q, [(host, A, 1, 60, addr())] * (D.RMAX + 1)), D.EOF
    if r < 0.7:                                    # TC again: TCP answers are never truncated
        return answer(q, [(host, A, 1, 60, addr())], flags=(0x83, 0x80)), D.EOF
    if r < 0.78:                                   # past PMAXT: the runtime cuts it
        recs = [(host, 16, 1, 60, bytes([255]) + bytes(255)) for _ in range(20)] + [(host, A, 1, 60, addr())]
        return answer(q, recs[:D.RMAX], compress=False)[:D.PMAXT], D.CUT
    if r < 0.84:
        return b"", D.CFAIL
    return rand_answer(rng, q)


# ---- oracles ------------------------------------------------------------------------------------------------------

def dnspython_resolve(pkt, q, qtype):
    """dnspython's reading of the same answer, with the same chain rule (None if dnspython is not installed)."""
    try:
        import dns.exception
        import dns.message
        import dns.name
        import dns.rdatatype
    except ImportError:
        return None
    try:
        m = dns.message.from_wire(pkt, ignore_trailing=True)
    except dns.message.Truncated:
        return ("tc",)
    except Exception as e:                                   # noqa: BLE001 (any parse error is 'bad')
        return ("bad", type(e).__name__)
    if m.id != (q[0] << 8 | q[1]) or not m.flags & 0x8000 or m.opcode() != 0:
        return ("bad", "id")
    if m.flags & 0x0200:
        return ("tc",)
    if m.rcode() == 3:
        return ("nx",)
    if m.rcode() != 0:
        return ("none",)
    if len(m.question) != 1:
        return ("bad", "qd")
    host = D.qname_host(q)
    cur = dns.name.from_text(host)
    if m.question[0].name != cur or m.question[0].rdtype != qtype or m.question[0].rdclass != 1:
        return ("bad", "question")
    chain, addrs = 0, []
    for rr in m.answer:
        for rd in rr:
            if rr.name == cur and rr.rdclass == 1 and rr.rdtype == 5:
                chain += 1
                if chain > D.CMAX:
                    return ("bad", "cname")
                cur = rd.target
            elif rr.name == cur and rr.rdclass == 1 and rr.rdtype == qtype:
                import ipaddress
                addrs.append(ipaddress.ip_address(rd.address).packed)
    bad = [a for a in addrs if not D.public(a)]
    if bad:
        return ("priv", bad[0])
    if addrs:
        return ("ip", addrs[0])
    return ("next",) if qtype == 1 else ("none",)


# ---- sessions -----------------------------------------------------------------------------------------------------

def session(lay, allow, rng, n_calls=3, vocab=range(5, 40), answers=None):
    """(tokens, tapes [(d, tape)], spec-forced per position, the spec, [(query, answer, term, tcp)])."""
    tapes, exch = [], []

    def respond(q, tcp=False):
        b, t = (answers or rand_answer)(rng, q, tcp=tcp)
        if tcp and len(b) > D.PMAXT:              # the runtime's cap
            b, t = b[:D.PMAXT], D.CUT
        exch.append((q, b, t, tcp))
        return b, t

    sp = D.Spec(lay, allow, respond, lambda q: respond(q, tcp=True))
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
        if lay.fetch2_lo is None or rng.random() < 0.6:
            return "/" + word(int(rng.integers(1, 8)))
        return str(rng.choice(["/Wiki/Ternary", "/a%2Fb", "#Top", "/x#y", "/A?B=C#D", "/%E2%9C%93"]))

    put([0])
    for _ in range(n_calls):
        put([int(x) for x in rng.choice(list(vocab), int(rng.integers(0, 3)))])
        r = rng.random()
        if allow and r < 0.8:
            url = allow[int(rng.integers(len(allow)))] + str(rng.choice(["", path(), path(), "/a/b?q=1", "/x"]))
        elif r < 0.9:
            url = "https://evil.test/" + word(3)
        else:
            url = str(rng.choice(["ftp://x.y/", "https:/a", "", "https://" + word(70), "https://WX.test/a",
                                  "HTTPS://wx.test/", "https://wx.test.evil#x"]))
        call = lay.call([c for c in url[:D.UMAX + 2] if c in lay.utok])
        if rng.random() < 0.05:
            call = [lay.f.END]
        put(call)
        while nxt is not None:
            emit(nxt)
        if lay.fetch2_lo is not None and rng.random() < 0.7:
            redirects(lay, allow, rng, put, emit, lambda: nxt)
        # after the copy, fetch v2 / v3 would answer: stand in a few model tokens
    put([int(x) for x in rng.choice(list(vocab), 2)])
    while nxt is not None:
        emit(nxt)
    return toks, tapes, forced, sp, exch


def redirects(lay, allow, rng, put, emit, nxt):
    """Stand in fetch v2's tokens after a call: its request block (the DNS net silent at its <|h_req|>), then a chain of
    1..3 redirects, each <|h_redirN|> and the next request's scheme marker, connect line and <|h_req|>: to an allowed
    origin on another host or the same one (the DNS net resolves it, then copies the marker, the line and <|h_req|>),
    to a host off the allowlist, a wrong port or scheme, a malformed line (silent)."""
    from . import fetch2 as F2

    def line():
        r = rng.random()
        o = allow[int(rng.integers(len(allow)))] if allow else "https://x.test"
        if r < 0.65:
            return (lay.H_TLS if o.startswith("https://") else lay.H_TCP), F2.connect_line(o)
        if r < 0.75:
            return lay.H_TLS, "evil.test:443"
        if r < 0.82:                                          # the right host, the wrong scheme or port
            return (lay.H_TCP if o.startswith("https://") else lay.H_TLS), F2.connect_line(o)
        if r < 0.88:
            return lay.H_TLS, F2.connect_line(o).split(":")[0] + ":8443"
        return lay.H_TLS, str(rng.choice(["", ":443", "wx.test", "a" * 70 + ":443", "wx.test:443:1"]))

    def drain():
        while nxt() is not None:
            emit(nxt())

    def req():                                                # a few request bytes, as fetch writes them
        put([lay.utok[c] for c in "GET/"])

    m, ln = line()
    put([m, *[lay.utok[c] for c in ln[:D.UMAX + 2] if c in lay.utok], lay.H_REQ])
    drain()
    req()
    for k in range(int(rng.integers(1, 4))):
        m, ln = line()
        put([lay.H_REDIR[k], m, *[lay.utok[c] for c in ln[:D.UMAX + 2] if c in lay.utok], lay.H_REQ])
        drain()
        req()
        if rng.random() < 0.2:
            break


USED = ("last_mark", "last_send", "last_q", "last_src", "last_fetch", "last_lab", "last_qz", "last_rr", "last_rd",
        "last_rc", "last_ap", "last_av", "last_hend", "last_nst", "last_cend", "prev_go", "last_nt", "last_mis")


def check(net, toks, tapes, forced):
    out = net.forward(toks, tapes=tapes)
    fire, code = out["fire"], out["code"]
    bad, inexact = [], []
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
            for hn in USED:
                if hn in out["exact"] and not out["exact"][hn][p]:
                    inexact.append((p, hn))
    return dict(positions=len(toks), forced=n_forced, silent=n_silent, bad=bad, inexact=inexact)


def load(net_dir):
    lo, flo, V, *lo2 = json.loads((Path(net_dir) / "layout.json").read_text())
    lay = D.Layout(lo, flo, lo2[0] if lo2 else None)
    return lay, D.DnsNet(net_dir, lay, V)


def outcomes(lay, toks, forced, exch, sp):
    """Per exchange: (spec outcome, ref outcome, dnspython outcome, packet, query, over TCP)."""
    res = []
    ends = [p for p, f in enumerate(forced) if f in (lay.IP4, lay.IP6, lay.Q6, lay.NX, lay.PRIV, lay.BAD, lay.NONE,
                                                     lay.TC) and any(toks[j] == lay.SEND for j in range(p + 1))]
    sends = [p for p, t in enumerate(toks) if t == lay.SEND]
    for j, (q, b, term, _tcp) in enumerate(exch):
        d = sends[j]
        e = next((p for p in ends if p >= d), None)
        if e is None:
            continue
        o = D.outcome(lay, forced[e])
        if o == "ip":
            k = forced[e]
            n = 4 if k == lay.IP4 else 16
            got = ("ip", bytes(lay.byte_of[forced[e + 1 + i]] for i in range(n)))
        elif o == "priv":
            got = ("priv",)
        else:
            got = (o,)
        qtype = q[-3]
        pk = bytes(b)
        if term == D.CFAIL:
            ref = dpy = ("none",)
        elif term != D.EOF:
            ref = dpy = ("bad", "cut")
        else:
            ref = D.ref_resolve(pk, q, qtype)
            dpy = dnspython_resolve(pk, q, qtype)
        res.append((got, ref, dpy, pk, q, _tcp))
    return res


def same(a, b):
    if a is None or b is None:
        return None
    if a[0] != b[0]:
        return False
    return a[0] != "ip" or a[1] == b[1]


def run(net_dir, sessions=20, seed=0, n_calls=3, log=print):
    lay, net = load(net_dir)
    allow = net.allow
    rng = np.random.default_rng(seed)
    tot = dict(sessions=0, positions=0, forced=0, silent=0, bad=0, inexact=0, sends=0, tcp_sends=0, kinds={},
               ref_agree=0, ref_differ=0, dnspython_agree=0, dnspython_differ=0, dnspython_absent=0, outcomes={},
               tcp_outcomes={}, differ=[])
    t0 = time.time()
    for s in range(sessions):
        toks, tapes, forced, sp, exch = session(lay, allow, rng, n_calls=n_calls)
        r = check(net, toks, tapes, forced)
        tot["sessions"] += 1
        for k in ("positions", "forced", "silent"):
            tot[k] += r[k]
        tot["bad"] += len(r["bad"])
        tot["inexact"] += len(r["inexact"])
        tot["sends"] += len(tapes)
        tot["tcp_sends"] += sum(1 for e in exch if e[3])
        for f in forced:
            if f is not None:
                nm = "byte" if f in lay.byte_of else lay.name(f)
                tot["kinds"][nm] = tot["kinds"].get(nm, 0) + 1
        for got, ref, dpy, pk, q, tcp in outcomes(lay, toks, forced, exch, sp):
            tot["outcomes"][got[0]] = tot["outcomes"].get(got[0], 0) + 1
            if tcp:
                tot["tcp_outcomes"][got[0]] = tot["tcp_outcomes"].get(got[0], 0) + 1
            a = same(got, ref)
            tot["ref_agree" if a else "ref_differ"] += 1
            b = same(got, dpy)
            if b is None:
                tot["dnspython_absent"] += 1
            else:
                tot["dnspython_agree" if b else "dnspython_differ"] += 1
            if not a or b is False:
                tot["differ"].append({"net": [got[0], got[1].hex() if len(got) > 1 else None],
                                      "ref": [str(x) if not isinstance(x, bytes) else x.hex() for x in ref],
                                      "dnspython": None if dpy is None else
                                      [str(x) if not isinstance(x, bytes) else x.hex() for x in dpy],
                                      "packet": pk.hex(), "query": q.hex(), "tcp": bool(tcp)})
        if r["bad"] or r["inexact"]:
            log(f"session {s}: {len(r['bad'])} wrong, {len(r['inexact'])} inexact; first {r['bad'][:3]} "
                f"{r['inexact'][:3]}")
            log(lay.show(toks))
            return tot, (toks, tapes, forced, r)
    tot["seconds"] = round(time.time() - t0, 1)
    return tot, None


def classify(diffs):
    """The kinds of disagreement between the net and the oracles."""
    kinds = {}
    for e in diffs:
        k = f"net {e['net'][0]} / ref {e['ref'][0]} / dnspython {e['dnspython'][0] if e['dnspython'] else '-'}"
        kinds[k] = kinds.get(k, 0) + 1
    return kinds


# ---- hand-made cases ----------------------------------------------------------------------------------------------

def run_answers(lay, net, url, pkts):
    """One call answered by pkts in order (one per query): the net vs the spec at every position, and the outcome."""
    it = iter(pkts)

    def ans(rng, q):
        b = next(it)
        return (b, D.EOF) if not isinstance(b, tuple) else b

    allow = net.allow
    sp = D.Spec(lay, allow, lambda q: ans(None, q))
    toks, forced, tapes, nxt = [0], [None], [], sp.feed(0)
    forced[0] = nxt
    call = [lay.f.FETCH, *lay.f.url(url), lay.f.END]
    for t in call:
        while nxt is not None:
            toks.append(nxt)
            nxt = sp.feed(nxt)
            forced.append(nxt)
            if toks[-1] == lay.SEND:
                tapes.append((len(toks) - 1, list(sp.r)))
        toks.append(t)
        nxt = sp.feed(t)
        forced.append(nxt)
    while nxt is not None:
        toks.append(nxt)
        nxt = sp.feed(nxt)
        forced.append(nxt)
        if toks[-1] == lay.SEND:
            tapes.append((len(toks) - 1, list(sp.r)))
    r = check(net, toks, tapes, forced)
    return toks, r, sp


def case_list(host):
    """(name, [answer to A, answer to AAAA, ...] as functions of the query, the expected end)."""
    A, AAAA = 1, 28
    pub, pub2, priv = bytes([93, 184, 216, 34]), bytes([1, 1, 1, 1]), bytes([10, 0, 0, 5])
    v6 = D.PUB6 if False else bytes.fromhex("26064700000000000000000000001111")

    def one(*recs, **kw):
        return lambda q: answer(q, list(recs), **kw)

    return [
        ("A, compressed", [one((host, A, 1, 60, pub))], "ip"),
        ("A x2, first public chosen", [one((host, A, 1, 60, pub), (host, A, 1, 60, pub2))], "ip"),
        ("A private", [one((host, A, 1, 60, priv))], "priv"),
        ("A public + private (mixed: refused)", [one((host, A, 1, 60, pub), (host, A, 1, 60, priv))], "priv"),
        ("A 127.0.0.1", [one((host, A, 1, 60, bytes([127, 0, 0, 1])))], "priv"),
        ("A 169.254.169.254", [one((host, A, 1, 60, bytes([169, 254, 169, 254])))], "priv"),
        ("A 0.0.0.0", [one((host, A, 1, 60, bytes(4)))], "priv"),
        ("A multicast", [one((host, A, 1, 60, bytes([224, 0, 0, 1])))], "priv"),
        ("CNAME -> A", [one((host, 5, 1, 60, ("name", "edge.cdn.test")), ("edge.cdn.test", A, 1, 60, pub))], "ip"),
        ("CNAME x2 -> A", [one((host, 5, 1, 60, ("name", "a.cdn.test")), ("a.cdn.test", 5, 1, 60, ("name", "b.cdn.test")),
                                ("b.cdn.test", A, 1, 60, pub))], "ip"),
        ("CNAME to a suffix of the name", [one((host, 5, 1, 60, ("name", host.split(".", 1)[-1])),
                                               (host.split(".", 1)[-1], A, 1, 60, pub))], "ip"),
        ("CNAME loop", [one(*[(n, 5, 1, 1, ("name", m)) for n, m in [(host, "l.test"), ("l.test", host)] * 3])], "bad"),
        ("A for another name only", [one(("other.test", A, 1, 60, pub)), one()], "none"),
        ("NODATA A, then AAAA", [one(), one((host, AAAA, 1, 60, v6))], "ip"),
        ("NODATA both", [one(), one()], "none"),
        ("NXDOMAIN", [lambda q: answer(q, [], rcode=3)], "nx"),
        ("SERVFAIL", [lambda q: answer(q, [], rcode=2)], "none"),
        ("TC set, then over TCP", [lambda q: answer(q, [(host, A, 1, 1, pub)], flags=(0x83, 0x80)),
                                   one((host, A, 1, 1, pub2))], "ip"),
        ("TC, then TC over TCP (refused)", [lambda q: answer(q, [], flags=(0x83, 0x80)),
                                            lambda q: answer(q, [(host, A, 1, 1, pub)], flags=(0x83, 0x80))], "tc"),
        ("TC, then 32 records over TCP", [lambda q: answer(q, [], flags=(0x83, 0x80)),
                                          one(*[(host, A, 1, 1, bytes([1, 2, 3, k])) for k in range(32)])], "ip"),
        ("TC, then a private address over TCP", [lambda q: answer(q, [], flags=(0x83, 0x80)),
                                                 one(*[(host, A, 1, 1, pub)] * 20, (host, A, 1, 1, priv))], "priv"),
        ("TC, then no TCP answer", [lambda q: answer(q, [], flags=(0x83, 0x80)), lambda q: (b"", D.CFAIL)], "none"),
        ("TC, then a TCP answer cut", [lambda q: answer(q, [], flags=(0x83, 0x80)),
                                       lambda q: (answer(q, [(host, A, 1, 1, pub)])[:-3], D.CUT)], "bad"),
        ("NODATA A, TC for AAAA, AAAA over TCP", [one(), lambda q: answer(q, [], flags=(0x83, 0x80)),
                                                  one((host, AAAA, 1, 60, v6))], "ip"),
        ("wrong ID", [lambda q: answer(q, [(host, A, 1, 1, pub)], ident=(q[0] << 8 | q[1]) ^ 1)], "bad"),
        ("not a response (QR 0)", [lambda q: answer(q, [(host, A, 1, 1, pub)], flags=(0x01, 0x00))], "bad"),
        ("mismatched question", [lambda q: answer(q, [(host, A, 1, 1, pub)],
                                                  question=bytes([2]) + b"zz" + q[12 + 3:])], "bad"),
        ("pointer to itself", [lambda q: answer(q, [(bytes([0xc0, len(q)]), A, 1, 1, pub)])], "bad"),
        ("forward pointer", [lambda q: answer(q, [(bytes([0xc0, len(q) + 2]), A, 1, 1, pub)])], "bad"),
        ("pointer into the header", [lambda q: answer(q, [(bytes([0xc0, 4]), A, 1, 1, pub)])], "bad"),
        ("pointer into a label", [lambda q: answer(q, [(bytes([0xc0, 13]), A, 1, 1, pub)])], "bad"),
        ("pointer out of range", [lambda q: answer(q, [(bytes([0xff, 0xff]), A, 1, 1, pub)])], "bad"),
        ("truncated packet", [lambda q: (answer(q, [(host, A, 1, 1, pub)])[:-2], D.EOF)], "bad"),
        ("A rdlength 5", [lambda q: answer(q, [(host, A, 1, 1, pub + b"\x00")])], "bad"),
        ("33 records", [one(*[(host, A, 1, 1, pub)] * 33)], "bad"),
        ("32 records", [one(*[(host, 16, 1, 1, b"\x01x")] * 31, (host, A, 1, 1, pub))], "ip"),
        ("MX and TXT before A", [one((host, 15, 1, 1, b"\x00\x0a\xc0\x0c"), (host, 16, 1, 1, b"\x02hi"),
                                     (host, A, 1, 1, pub))], "ip"),
        ("class CH ignored", [one((host, A, 3, 1, priv), (host, A, 1, 1, pub))], "ip"),
        ("owner written in full", [one((host, A, 1, 60, pub), compress=False)], "ip"),
        ("owner in upper case, in full", [lambda q: answer(q, [(host.upper(), A, 1, 60, pub)], compress=False)], "ip"),
        ("owner: a label, then a pointer into the question",
         [lambda q: answer(q, [(bytes([len(host.split(".")[0])]) + host.split(".")[0].upper().encode() +
                                bytes([0xc0, 13 + len(host.split(".")[0])]), A, 1, 60, pub)])], "ip"),
        ("CNAME target in full, owner a pointer to it",
         [one((host, 5, 1, 60, ("name", "edge.cdn.test", "u")), ("edge.cdn.test", A, 1, 60, pub))], "ip"),
        ("CNAME target compressed, owner written in full",
         [one((host, 5, 1, 60, ("name", "e." + host)), (("e." + host, "u"), A, 1, 60, pub))], "ip"),
        ("all in full, CNAME chain, mixed case",
         [lambda q: answer(q, [(host, 5, 1, 60, ("name", "A.CDN.test")), ("a.cdn.TEST", 5, 1, 60, ("name", "b.cdn.test")),
                               ("B.cdn.test", A, 1, 60, pub)], compress=False)], "ip"),
        ("a private A in full beside a public one compressed",
         [one((host, A, 1, 60, pub), ((host, "u"), A, 1, 60, priv))], "priv"),
        ("a private A of another name (refused too)", [one(("other.test", A, 1, 60, priv), (host, A, 1, 60, pub))],
         "priv"),
        ("owner pointing at a later copy of the name (not matched)",
         [one(((host, "u"), 16, 1, 1, b"\x01x"), (bytes([0xc0, len(q_len(host))]), A, 1, 60, pub)), one()], "none"),
        ("labels, then a pointer back into the same name", [lambda q: answer(q, [(b"\x01a" + bytes([0xc0, len(q)]),
                                                                                 A, 1, 60, pub)])], "bad"),
        ("five pointers in a row", [lambda q: chain5(q, pub)], "bad"),
        ("four pointers in a row", [lambda q: chain5(q, pub, 4)], "ip"),
        ("no answer", [lambda q: (b"", D.CFAIL)], "none"),
    ]


def q_len(host):
    """A query's length for host (the answer's question ends there): offsets after it start the records."""
    return D.query(host, 1, 0)


def chain5(q, pub, n=5):
    """An answer whose A record's owner is the end of a chain of n pure pointers (each a TXT owner), the first to 12."""
    pk = bytearray(answer(q, []))
    prev = 12
    for _ in range(n - 1):
        at = len(pk)
        pk += bytes([0xc0, prev]) + bytes([0, 16, 0, 1, 0, 0, 0, 1, 0, 2, 1, 120])
        prev = at
    pk += bytes([0xc0, prev]) + bytes([0, 1, 0, 1, 0, 0, 0, 1, 0, 4]) + pub
    pk[7] = n
    return bytes(pk)


def cases(net_dir, log=print):
    lay, net = load(net_dir)
    url = net.allow[0] + "/oslo"
    host = D.host_of(url)
    res = []
    for name, ans, want in case_list(host):
        pk = []
        it = iter(ans)

        class Q:
            pass

        def gen(q, it=it):
            f = next(it)
            b = f(q)
            return b if isinstance(b, tuple) else (b, D.EOF)

        sp = D.Spec(lay, net.allow, gen)
        toks, forced, tapes = [], [], []
        nxt = None
        for t in [0, lay.f.FETCH, *lay.f.url(url), lay.f.END]:
            toks.append(t)
            nxt = sp.feed(t)
            forced.append(nxt)
        while nxt is not None:
            toks.append(nxt)
            if nxt == lay.SEND:
                tapes.append((len(toks) - 1, None))
            nxt = sp.feed(nxt)
            forced.append(nxt)
            if toks[-1] == lay.SEND:
                tapes[-1] = (tapes[-1][0], list(sp.r))
        del pk
        r = check(net, toks, tapes, forced)
        ends = [f for f in forced if f in (lay.IP4, lay.IP6, lay.NX, lay.PRIV, lay.BAD, lay.NONE, lay.TC)]
        got = D.outcome(lay, ends[-1]) if ends else None
        ok = got == want and not r["bad"] and not r["inexact"]
        res.append((name, ok, got, want, r["forced"], len(r["bad"]), len(r["inexact"])))
        log(f"{'ok ' if ok else 'BAD'} {name}: {got} (want {want}), {r['forced']} forced, {len(r['bad'])} wrong, "
            f"{len(r['inexact'])} inexact")
        if not ok and r["bad"]:
            log("  ", r["bad"][:4])
            log("  ", lay.show(toks)[:3000])
    return res


# ---- a stub DNS server and the live check ------------------------------------------------------------------------

class StubDNS:
    """A DNS server on 127.0.0.1, over UDP and TCP on the same port (as a resolver is): answers each query with
    zone[(host, qtype)] -> records (an answer() list; over UDP an answer longer than 512 bytes is sent truncated: TC
    set, the question only, as servers do), or with a function of the query (fn for UDP, fn_tcp for TCP: bytes, or
    (bytes, "cut"): sent with a longer length than the bytes, or None: closed without an answer); keeps every query it
    received (got: UDP, got_tcp: TCP)."""

    def __init__(self, zone=None, fn=None, fn_tcp=None):
        self.zone, self.fn, self.fn_tcp = dict(zone or {}), fn, fn_tcp
        for _ in range(50):                       # a port free for both
            self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.s.bind(("127.0.0.1", 0))
            self.port = self.s.getsockname()[1]
            self.ts = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.ts.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                self.ts.bind(("127.0.0.1", self.port))
                break
            except OSError:
                self.s.close()
                self.ts.close()
        self.ts.listen(8)
        self.s.settimeout(0.2)
        self.ts.settimeout(0.2)
        self.got, self.got_tcp = [], []
        self.stop = False
        self.t = threading.Thread(target=self.loop, daemon=True)
        self.t.start()
        self.tt = threading.Thread(target=self.loop_tcp, daemon=True)
        self.tt.start()

    def zone_answer(self, q):
        recs = self.zone.get((D.qname_host(q), q[-3]))
        return answer(q, recs) if recs is not None else answer(q, [], rcode=3)

    def loop(self):
        while not self.stop:
            try:
                q, peer = self.s.recvfrom(4096)
            except TimeoutError:
                continue
            except OSError:
                return
            self.got.append(q)
            if self.fn is not None:
                b = self.fn(q)
            else:
                b = self.zone_answer(q)
                if len(b) > 512:
                    b = answer(q, [], flags=(0x83, 0x80))
            if b:
                self.s.sendto(b, peer)

    def loop_tcp(self):
        while not self.stop:
            try:
                c, _ = self.ts.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            try:
                c.settimeout(2.0)
                n = b""
                while len(n) < 2:
                    x = c.recv(2 - len(n))
                    if not x:
                        break
                    n += x
                q = b""
                while len(n) == 2 and len(q) < int.from_bytes(n, "big"):
                    x = c.recv(int.from_bytes(n, "big") - len(q))
                    if not x:
                        break
                    q += x
                self.got_tcp.append(q)
                b = self.fn_tcp(q) if self.fn_tcp is not None else self.zone_answer(q)
                if isinstance(b, tuple):                   # (bytes, "cut"): a longer message than the cap
                    b = b[0] + bytes(600)
                if b is not None:
                    c.sendall(len(b).to_bytes(2, "big") + b)
            except OSError:
                pass
            finally:
                c.close()

    def close(self):
        self.stop = True
        self.t.join(1)
        self.tt.join(1)
        self.s.close()
        self.ts.close()


def live(net_dir, sessions=10, seed=0, n_calls=3, log=print):
    """The net's incremental decoder with the runtime's DnsUdp and DnsTcp (tfs/dns_rt.py) against the stub server,
    which answers with random and adversarial answers (truncated ones too: the TCP retry): every decoder token the
    spec's, the queries the server received (over UDP and TCP) byte-identical to the net's."""
    from . import dns_rt as DR
    lay, net = load(net_dir)
    rng = np.random.default_rng(seed)

    def fn(q):
        if rng.random() < 0.3:                    # truncated more often than rand_answer: the TCP path, live
            return tc_answer(q, rng)
        b, t = rand_answer(rng, q)
        return b if t != D.CFAIL else b""

    def fn_tcp(q):
        b, t = rand_answer(rng, q, tcp=True)
        if t == D.CFAIL:
            return None
        return (b, "cut") if t == D.CUT else b

    srv = StubDNS(fn=fn, fn_tcp=fn_tcp)
    udp = DR.DnsUdp(("127.0.0.1", srv.port), timeout=0.5, loopback=True)
    tcp = DR.DnsTcp.like(udp)
    tot = dict(sessions=0, positions=0, forced=0, wrong=0, sends=0, tcp_sends=0, queries_equal=0, inexact=0,
               statuses={})
    try:
        for s in range(sessions):
            sp_answers = {}
            sp = D.Spec(lay, net.allow, lambda q: sp_answers[(q, False)], lambda q: sp_answers[(q, True)])
            dec = net.decoder()
            toks, nxt = [], None
            sent, sent_tcp = [], []

            forced_at = set()

            def emit(t):
                """One decoder step; the runtime's step after it: a <|d_send|> forced by the net -> the query read
                from the context, exchanged with the stub (over TCP after <|d_t4|> / <|d_t6|>), the tape paged in."""
                nonlocal nxt
                code, fire, _ = dec.step(t)
                got = net.decode_code(code) if fire == 1 else None
                toks.append(t)
                want = sp.feed(t)
                tot["positions"] += 1
                if want is not None:
                    tot["forced"] += 1
                    forced_at.add(len(toks) - 1)
                if got != want:
                    tot["wrong"] += 1
                nxt = got
                if got == lay.SEND:
                    qq = D.query_of(lay, toks)
                    is_tcp = D.is_tcp(lay, toks[qq[2]])
                    body, term, rec = (tcp if is_tcp else udp).exchange(qq[1])
                    (sent_tcp if is_tcp else sent).append(qq[1])
                    sp_answers[(qq[1], is_tcp)] = (body, term)
                    net.page(dec, body[:D.PMAXT if is_tcp else D.PMAX] + [term])
                    tot["tcp_sends" if is_tcp else "sends"] += 1
                    k = f"{rec['transport']} {rec['status']}"
                    tot["statuses"][k] = tot["statuses"].get(k, 0) + 1

            def put(ts):
                for t in ts:
                    while nxt is not None:
                        emit(nxt)
                    emit(t)

            put([0])
            for _ in range(n_calls):
                url = net.allow[0] + "/" + "".join(F.CHARS[int(i)] for i in rng.integers(0, 26, 4))
                if lay.fetch2_lo is not None and rng.random() < 0.5:     # v2's URL characters: case, a fragment
                    url = url[:-4] + url[-4:].capitalize() + "%2F#Top"
                put(lay.call(url))
                while nxt is not None:
                    emit(nxt)
                if lay.fetch2_lo is not None and rng.random() < 0.5:     # redirects: their hosts resolved too
                    redirects(lay, net.allow, rng, put, emit, lambda: nxt)
            # the reads the forced tokens depend on (abs heads aimed past the position are unused there)
            tot["inexact"] += sum(1 for p, h in dec.inexact if p in forced_at and h in USED)
            ok_u = srv.got[-len(sent):] == sent if sent else True
            ok_t = srv.got_tcp[-len(sent_tcp):] == sent_tcp if sent_tcp else True
            tot["queries_equal"] += int(ok_u and ok_t)
            tot["sessions"] += 1
    finally:
        srv.close()
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("net_dir")
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cases", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--out", default=None, help="write the totals (and the oracle differences) as JSON")
    a = ap.parse_args()
    if a.cases:
        res = cases(a.net_dir)
        print(f"{sum(r[1] for r in res)} / {len(res)} cases ok")
        out = {"cases": res}
    elif a.live:
        out = live(a.net_dir, a.sessions, a.seed, a.calls)
        print(json.dumps(out))
    else:
        tot, fail = run(a.net_dir, a.sessions, a.seed, a.calls)
        tot["differ_kinds"] = classify(tot["differ"])
        print(json.dumps({k: v for k, v in tot.items() if k != "differ"}, indent=1))
        out = tot
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
