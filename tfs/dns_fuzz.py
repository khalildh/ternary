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
    """A DNS message writer: names compressed against every suffix written before (compress=True), as servers do."""

    def __init__(self, compress=True):
        self.b = bytearray()
        self.table = {}
        self.compress = compress

    def name(self, name, compress=None):
        labs = labels(name) if isinstance(name, str) else list(name)
        comp = self.compress if compress is None else compress
        for k in range(len(labs)):
            key = b".".join(labs[k:]).lower()
            if comp and key in self.table:
                off = self.table[key]
                self.b += bytes([192 | off >> 8, off & 255])
                return
            if len(self.b) < 16384:
                self.table.setdefault(key, len(self.b))
            self.b += bytes([len(labs[k])]) + labs[k]
        self.b += b"\x00"

    def raw(self, x):
        self.b += bytes(x)


def answer(q, records, rcode=0, flags=None, ident=None, qd=1, an=None, compress=True, question=None):
    """An answer to query q: records [(owner, type, class, ttl, rdata)] where rdata is bytes, or ("name", n) for a
    CNAME target written through the compression table."""
    w = Writer(compress)
    idb = q[0:2] if ident is None else bytes([ident >> 8 & 255, ident & 255])
    f = (0x81, 0x80 | rcode) if flags is None else flags
    w.raw(idb + bytes(f) + bytes([0, qd]) + bytes([0, len(records) if an is None else an]) + bytes(4))
    qq = q[12:] if question is None else question
    # the question as sent: its name enters the table at 12
    host = D.qname_host(q) or ""
    if question is None:
        w.name(host, compress=False)
        w.raw(qq[len(D.qname(host)):])
    else:
        w.raw(qq)
    for owner, typ, cls, ttl, rd in records:
        if isinstance(owner, (bytes, bytearray)):
            w.raw(owner)
        else:
            w.name(owner)
        w.raw(bytes([typ >> 8, typ & 255, cls >> 8, cls & 255]) + int(ttl).to_bytes(4, "big"))
        if isinstance(rd, tuple):
            at = len(w.b)
            w.raw(b"\x00\x00")
            w.name(rd[1], compress=None if len(rd) < 3 else rd[2])
            n = len(w.b) - at - 2
            w.b[at:at + 2] = bytes([n >> 8, n & 255])
        else:
            w.raw(bytes([len(rd) >> 8, len(rd) & 255]) + bytes(rd))
    return bytes(w.b)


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


def rand_answer(rng, q):
    """(bytes, terminator) of a random or adversarial answer to query q."""
    host = D.qname_host(q)
    qt = q[-3]
    r = rng.random()
    A = 1 if qt == 1 else 28
    pub = PUB4 if qt == 1 else PUB6
    priv = PRIV4 if qt == 1 else PRIV6

    def addr(p_priv=0.0):
        lst = priv if rng.random() < p_priv else pub
        return bytes(lst[int(rng.integers(len(lst)))])

    def other():
        return [(host, 15, 1, 300, b"\x00\x0a\xc0\x0c"), (host, 16, 1, 60, b"\x05hello"),
                ("other.test", A, 1, 30, addr()), (host, A, 3, 30, addr()), (host, 2, 1, 30, ("name", "ns.wx.test"))][
            int(rng.integers(5))]

    if r < 0.30:                                   # good: some addresses, maybe other records
        recs = [(host, A, 1, int(rng.integers(0, 1 << 31)), addr(0.15)) for _ in range(int(rng.integers(1, 4)))]
        for _ in range(int(rng.integers(0, 3))):
            recs.insert(int(rng.integers(len(recs) + 1)), other())
        return answer(q, recs, compress=rng.random() < 0.9), D.EOF
    if r < 0.45:                                   # a CNAME chain
        n = int(rng.integers(1, 6))
        names = [host] + [f"c{j}.cdn{int(rng.integers(3))}.test" if rng.random() < 0.7 else
                          f"x{j}." + host for j in range(n)]
        recs = [(names[j], 5, 1, 60, ("name", names[j + 1])) for j in range(n)]
        recs += [(names[-1], A, 1, 60, addr(0.15)) for _ in range(int(rng.integers(0, 3)))]
        if rng.random() < 0.2:
            recs.append((host, A, 1, 60, addr()))           # an address for the old name after the chain
        if rng.random() < 0.15:
            recs.insert(int(rng.integers(len(recs) + 1)), (names[-1], 5, 1, 60, ("name", host)))   # a loop
        rng.shuffle(recs) if rng.random() < 0.1 else None
        return answer(q, recs[:D.RMAX + 1]), D.EOF
    if r < 0.50:                                   # NXDOMAIN, SERVFAIL, REFUSED, NODATA
        rc = int(rng.choice([3, 2, 5, 0]))
        return answer(q, [], rcode=rc), D.EOF
    if r < 0.55:                                   # TC, QR 0, opcode, wrong id, qd 2, too many
        k = int(rng.integers(6))
        if k == 0:
            return answer(q, [(host, A, 1, 1, addr())], flags=(0x83, 0x80)), D.EOF
        if k == 1:
            return answer(q, [(host, A, 1, 1, addr())], flags=(0x01, 0x80)), D.EOF
        if k == 2:
            return answer(q, [(host, A, 1, 1, addr())], flags=(0x89, 0x80)), D.EOF
        if k == 3:
            return answer(q, [(host, A, 1, 1, addr())], ident=(q[0] << 8 | q[1]) ^ int(rng.integers(1, 65536))), D.EOF
        if k == 4:
            return answer(q, [(host, A, 1, 1, addr())], qd=2), D.EOF
        return answer(q, [(host, A, 1, 1, addr())] * (D.RMAX + 1)), D.EOF
    if r < 0.62:                                   # a mismatched question
        qq = bytearray(q[12:])
        j = int(rng.integers(len(qq)))
        qq[j] ^= int(rng.integers(1, 256))
        return answer(q, [(host, A, 1, 1, addr())], question=bytes(qq)), D.EOF
    if r < 0.74:                                   # pointers: loops, forward, out of range, into the header / a label
        L = len(q)
        bad = [bytes([0xc0, L]), bytes([0xc0, L + 1]), bytes([0xc0, 2]), bytes([0xc0, 13]), bytes([0xff, 0xff]),
               bytes([0xc0, 0x0c - 1]), bytes([0x40]), bytes([0x80, 0x0c])]
        recs = [(host, A, 1, 1, addr())]
        pick = int(rng.integers(4))
        if pick == 0:
            recs[0] = (bad[int(rng.integers(len(bad)))], A, 1, 1, addr())
        elif pick == 1:
            recs = [(host, 5, 1, 1, bad[int(rng.integers(len(bad)))])] + recs
        elif pick == 2:                            # a chain of pure pointers, some too deep
            pk = answer(q, [(host, 5, 1, 1, ("name", "a.test"))])
            off = len(pk) - 8
            pre = bytearray(pk)
            chain = [bytes([0xc0, 12])]
            depth = int(rng.integers(1, 7))
            # owner names that point at the previous pure pointer, depth deep
            for j in range(depth):
                at = len(pre)
                pre += chain[-1] + bytes([0, 5, 0, 1, 0, 0, 0, 1, 0, 2, 0xc0, 12])
                chain.append(bytes([0xc0, at]))
            pre[7] = 1 + depth + 1
            pre += chain[-1] + bytes([0, A, 0, 1, 0, 0, 0, 1, 0, 4 if A == 1 else 16]) + addr()
            del off
            return bytes(pre), D.EOF
        else:                                      # a pointer into the middle of the question's label
            recs = [(bytes([0xc0, 13]), A, 1, 1, addr())]
        return answer(q, recs), D.EOF
    if r < 0.82:                                   # truncated / cut / too long rdata / short rdata
        pk = answer(q, [(host, A, 1, 1, addr()), (host, A, 1, 1, addr())])
        k = int(rng.integers(4))
        if k == 0:
            return pk[:int(rng.integers(1, len(pk)))], D.EOF
        if k == 1:
            return pk[:int(rng.integers(1, len(pk)))], D.CUT
        if k == 2:
            return answer(q, [(host, A, 1, 1, addr() + b"\x01")]), D.EOF
        return answer(q, [(host, 5, 1, 1, b"\x03abc\x00\x01")]), D.EOF
    if r < 0.86:                                   # no answer at all
        return b"", D.CFAIL
    if r < 0.90:                                   # random bytes (some with the right id)
        b = bytes(rng.integers(0, 256, int(rng.integers(1, 80))).tolist())
        return (q[:2] + b if rng.random() < 0.5 else b), D.EOF
    # uncompressed repeats and partial compression: the same name, other encodings (fail-closed in the net)
    w = answer(q, [(host, A, 1, 1, addr())], compress=False)
    return w, D.EOF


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
    """(tokens, tapes [(d, tape)], spec-forced per position, the spec, [(query, answer, term)])."""
    tapes, exch = [], []

    def respond(q):
        b, t = (answers or rand_answer)(rng, q)
        exch.append((q, b, t))
        return b, t

    sp = D.Spec(lay, allow, respond)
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
        # after the copy, fetch v2 / v3 would answer: stand in a few model tokens
    put([int(x) for x in rng.choice(list(vocab), 2)])
    while nxt is not None:
        emit(nxt)
    return toks, tapes, forced, sp, exch


USED = ("last_mark", "last_send", "last_q", "last_src", "last_fetch", "last_lab", "last_qz", "last_rr", "last_rd",
        "last_rc", "last_ap", "last_av", "last_hend", "last_nst", "last_cend", "prev_go")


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
    """Per exchange: (spec outcome, ref outcome, dnspython outcome)."""
    res = []
    ends = [p for p, f in enumerate(forced) if f in (lay.IP4, lay.IP6, lay.Q6, lay.NX, lay.PRIV, lay.BAD, lay.NONE,
                                                     lay.TC) and any(toks[j] == lay.SEND for j in range(p + 1))]
    sends = [p for p, t in enumerate(toks) if t == lay.SEND]
    for j, (q, b, term) in enumerate(exch):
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
        res.append((got, ref, dpy, pk, q))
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
    tot = dict(sessions=0, positions=0, forced=0, silent=0, bad=0, inexact=0, sends=0, kinds={}, ref_agree=0,
               ref_differ=0, dnspython_agree=0, dnspython_differ=0, dnspython_absent=0, outcomes={}, differ=[])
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
        for f in forced:
            if f is not None:
                nm = "byte" if f in lay.byte_of else lay.name(f)
                tot["kinds"][nm] = tot["kinds"].get(nm, 0) + 1
        for got, ref, dpy, pk, q in outcomes(lay, toks, forced, exch, sp):
            tot["outcomes"][got[0]] = tot["outcomes"].get(got[0], 0) + 1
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
                                      "packet": pk.hex(), "query": q.hex()})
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
        ("TC set", [lambda q: answer(q, [(host, A, 1, 1, pub)], flags=(0x83, 0x80))], "tc"),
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
        ("17 records", [one(*[(host, A, 1, 1, pub)] * 17)], "bad"),
        ("16 records", [one(*[(host, 16, 1, 1, b"\x01x")] * 15, (host, A, 1, 1, pub))], "ip"),
        ("MX and TXT before A", [one((host, 15, 1, 1, b"\x00\x0a\xc0\x0c"), (host, 16, 1, 1, b"\x02hi"),
                                     (host, A, 1, 1, pub))], "ip"),
        ("class CH ignored", [one((host, A, 3, 1, priv), (host, A, 1, 1, pub))], "ip"),
        ("uncompressed owner (fail-closed)", [one((host, A, 1, 60, pub), compress=False), one()], "none"),
        ("no answer", [lambda q: (b"", D.CFAIL)], "none"),
    ]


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
    """A UDP DNS server on 127.0.0.1: answers each query with zone[(host, qtype)] -> records (an answer() list), or
    with a function of the query; counts and keeps every query it received."""

    def __init__(self, zone=None, fn=None):
        self.zone, self.fn = dict(zone or {}), fn
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.bind(("127.0.0.1", 0))
        self.s.settimeout(0.2)
        self.port = self.s.getsockname()[1]
        self.got = []
        self.stop = False
        self.t = threading.Thread(target=self.loop, daemon=True)
        self.t.start()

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
                recs = self.zone.get((D.qname_host(q), q[-3]))
                b = answer(q, recs) if recs is not None else answer(q, [], rcode=3)
            if b:
                self.s.sendto(b, peer)

    def close(self):
        self.stop = True
        self.t.join(1)
        self.s.close()


def live(net_dir, sessions=10, seed=0, n_calls=3, log=print):
    """The net's incremental decoder with the runtime's DnsUdp (tfs/dns_rt.py) against the stub server, which
    answers with random and adversarial answers: every decoder token the spec's, the queries the server received
    byte-identical to the net's."""
    from . import dns_rt as DR
    lay, net = load(net_dir)
    rng = np.random.default_rng(seed)
    pending = {}

    def fn(q):
        b, t = rand_answer(rng, q)
        pending[q] = (b, t)
        return b if t == D.EOF else (b if t == D.CUT else b"")

    srv = StubDNS(fn=fn)
    udp = DR.DnsUdp(("127.0.0.1", srv.port), timeout=0.5, loopback=True)
    tot = dict(sessions=0, positions=0, forced=0, wrong=0, sends=0, queries_equal=0, inexact=0)
    try:
        for s in range(sessions):
            sp_answers = {}

            def respond(q):
                return sp_answers[q]

            sp = D.Spec(lay, net.allow, respond)
            dec = net.decoder()
            toks, nxt = [], None
            sent = []

            forced_at = set()

            def emit(t):
                """One decoder step; the runtime's step after it: a <|d_send|> forced by the net -> the query read
                from the context, exchanged with the stub, the tape paged in."""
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
                    body, term, rec = udp.exchange(qq[1])
                    sent.append(qq[1])
                    sp_answers[qq[1]] = (body, term)
                    net.page(dec, body[:D.PMAX] + [term])
                    tot["sends"] += 1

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
            # the reads the forced tokens depend on (abs heads aimed past the position are unused there)
            tot["inexact"] += sum(1 for p, h in dec.inexact if p in forced_at and h in USED)
            tot["queries_equal"] += int(srv.got[-len(sent):] == sent if sent else True)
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
