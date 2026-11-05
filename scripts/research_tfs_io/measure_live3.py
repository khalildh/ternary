"""Fetch v3 (the text-mode browser in the weights) and DNS in the net against real sites (docs/tfs_fetch3.md and
docs/tfs_dns.md, "Real network").

    uv run python scripts/research_tfs_io/measure_live3.py [--out build/tfs_fetch3_live] [--only N,...]   live sessions
    uv run python scripts/research_tfs_io/measure_live3.py --offline [--only N,...]   replay, reference, gaps (no I/O)
    uv run python scripts/research_tfs_io/measure_live3.py --analyse [--only N,...]   the reference comparison only
    uv run python scripts/research_tfs_io/measure_live3.py --repro CASES.json         snippets: spec, net, reference
    uv run python scripts/research_tfs_io/measure_live3.py --dns                      DNS in the net, live and replayed

The fetch v2 live harness (measure_live.py) drove one call per URL. Here each URL is a **session**, as a reader of the
page would drive it: the call, every page segment (<|next|> after each <|h_more|>), then 1 or 2 follows by link
number (the harness picks the link, not a model), a follow of a link off the allowlist (where a page has one), a
follow of a link number the page does not have, and a model-written call that is not a start point. The nets:

- fetch3_net.tern's force part for the 8 origins of the v2 run (V = 592, the toy's words, page 1024), and its mask
  part with the 12 URLs as start points (so the mask's deny bits are measured on real pages: MaskSpec at every
  position);
- dns_net.tern for the same 8 origins (v2's URL characters).

The runtime: fetch v3 has no in-forward port (tfs/io_ops.py has fetch2_port, whose window is v2's: none for v3), so
v3 runs as its runtime does (tfs/fetch3_rt.py: the response paged into the copy head at <|h_send|>), with the
exchange made through the IO capability (io_ops.IO(NetPipe(ALLOW)).call at the send): every exchange is in a
hash-chained IO log, and the session can be **replayed** from it (IO(replay=log): the same tokens, no socket).

Per session, checks: every position of the net's incremental decoder against the spec tfs/fetch3.py fed the same
tokens and the same bytes (forced token or exact silence); every read the forced token used exact (fetch3_fuzz's
rule); the mask part's deny bits and active = MaskSpec; each follow's forced URL = the spec's resolution, and against
RFC 3986 (urllib.parse.urljoin); a follow off the allowlist ends in <|fetch_deny|> with no connection; replay
identical with 0 connections and 0 DNS lookups; IO.verify, and one changed hex digit fails it; no capability:
<|fetch_fail|> right after <|h_send|>. Offline, per page: the text and the numbered links the net renders against a
reference rendering of the same bytes (html.parser: text without script / style, entities decoded, <a href> resolved
against the page URL or <base>), every difference classified, and a minimal reproducer cut from the real page, run
through the spec and the net (fetch3_fuzz.check) with the reference's reading beside it.

DNS: for every allowed host, the net's query to the system resolver (/etc/resolv.conf's first nameserver) over UDP;
again with the UDP answer replaced by a truncated one (the net's TCP retry, to the real resolver over TCP); for two
hosts with the A answer replaced by NODATA (the net's AAAA query, live). Each against the spec on the same bytes, the
reference resolver (tfs/dns.py ref_resolve) and socket.getaddrinfo; the answer dissected (CNAMEs, records, TTLs, TC).
Every exchange through IO(DnsUdp, DnsTcp) and replayed with 0 packets. Negative: real answers with an address
patched to a private one (no packet: the bytes of the live answer, edited) end in <|d_priv|>; a name off the
allowlist gets no query (the net is silent, DnsUdp refuses one built by hand, 0 packets).

Request accounting (OUT/requests.jsonl, at most BUDGET = 80 in total across reruns): every non-loopback
socket.connect (TCP to a site, UDP / TCP to the resolver) and every getaddrinfo of a name (the system resolver may
answer from its cache: counted anyway). Plain GETs only, no cookies sent, no credentials, no forms. Raw logs (they hold
what servers echo, httpbin's the machine's public IP) stay in OUT, under build/: never commit them.

Python: sockets, the HTML reference (html.parser), the Python decoders (tfs/net.py); the nets are tern's.
"""

import argparse
import difflib
import html
import html.parser
import ipaddress
import json
import os
import re
import socket
import sys
import time
import urllib.parse
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import measure_live as ML  # noqa: E402
from tfs import dns as D  # noqa: E402
from tfs import dns_fuzz as DZ  # noqa: E402
from tfs import dns_rt as DR  # noqa: E402
from tfs import fetch2 as F2  # noqa: E402
from tfs import fetch2_rt as FR2  # noqa: E402
from tfs import fetch3 as F3  # noqa: E402
from tfs import fetch3_fuzz as FZ  # noqa: E402
from tfs import io_ops as IO  # noqa: E402
from tfs.tools import MaskCircuit  # noqa: E402
from ternary.paths import ROOT  # noqa: E402

ALLOW = ML.ALLOW
URLS = ML.URLS + ["https://httpbin.org/html"]
STARTS = list(URLS)                                 # the mask part's start points: every session's first URL
FOLLOWS = {"https://www.iana.org": 1, "https://en.wikipedia.org/wiki/ternary": 1, "https://news.ycombinator.com": 1,
           "https://www.gnu.org": 1, "https://github.com": 1}          # follows by link number (default 0): a second
# hop does not fit: two 8 KB pages fill the net's 16,384 context positions (TREAL; found on www.iana.org)
NEG_URL = "https://www.gnu.org"                     # the session that also tries a missing link and a non-start call
DENY_CALL = "https://notallowed.invalid/x"
LO3, LO2, FLO, V = 511, 449, 395, 592
WORDS = [(w, 100 + i) for i, w in enumerate(FZ.WORDS)]
PAGE = 1024
TIMEOUT = 20.0
MAXSEG = 24                                         # page segments read per page at most
ML.BUDGET = BUDGET = 80
MAXTOK = 60000


def layout():
    return F3.Layout(LO3, LO2, FLO, WORDS)


def slug(u):
    return re.sub(r"[^a-z0-9]+", "_", u.split("://", 1)[1] + "_" + u.split(":")[0]).strip("_")


# ---- the wire: ML.Wire, and every name lookup counted ----------------------------------------------------------

def literal(h):
    try:
        ipaddress.ip_address(str(h).split("%")[0])
        return True
    except ValueError:
        return False


class Wire(ML.Wire):
    def install(self):
        super().install()
        w, gai = self, socket.getaddrinfo

        def getaddrinfo(host, port, *a, **k):
            if host and not literal(host) and host not in ("localhost",):
                w.spend(f"getaddrinfo {host}")
            return gai(host, port, *a, **k)
        socket.getaddrinfo = getaddrinfo


# ---- a session -------------------------------------------------------------------------------------------------

class Cap(Exception):
    """The net's context is full (TREAL positions: the tape's virtual addresses start at VB = 16384)."""


class Session:
    """The fetch3 net's decoder (and the mask part's), the spec fed the same tokens and bytes, the runtime's exchange
    through `io` at every <|h_send|>, the response paged into the copy head (tfs/fetch3_rt.py's way)."""

    def __init__(self, net, mnet, lay, io):
        self.net, self.mnet, self.lay, self.io = net, mnet, lay, io
        self.dec = net.decoder()
        self.mdec = mnet.decoder() if mnet is not None else None
        self.ms = F3.MaskSpec(lay, STARTS)
        self.toks, self.fired = [], []
        self.silent_bad, self.spec_bad, self.mask_bad = [], [], []
        self.mask_active = 0
        self.deny_at = {}                            # position -> the mask's denied classes there (kept where asked)
        self.q = []                                  # responses for the spec, in order
        self.spec = F3.Spec(lay, ALLOW, lambda *a: self.q.pop(0) if self.q else ([], F2.CFAIL), PAGE)
        self.sends = []                              # per send: position, scheme, target, request, status, tape
        self.pages = []                              # per response: send, hend, end positions, url, how, segments
        self.t_dec = self.t_io = 0.0
        self.log = []                                # what the harness did
        self.doing = (None, 0)

    def step(self, t):
        lay, net = self.lay, self.net
        p = len(self.toks)
        if p >= net.TREAL:
            raise Cap(p)
        t0 = time.perf_counter()
        code, fire, nf = self.dec.step(t)
        if self.mdec is not None:
            self.mdec.step(t)
        self.t_dec += time.perf_counter() - t0
        f = net.decode_code(code) if fire == 1 else None
        if fire != 1 and (fire != 0 or np.any(code != 0) or nf != net.nb):
            self.silent_bad.append(p)
        if fire == 1 and not np.all(np.abs(code) == 1):
            self.silent_bad.append(p)
        self.toks.append(t)
        self.fired.append(f)
        want = self.spec.feed(t)
        if want != f:
            self.spec_bad.append((p, want, f))
        if self.mdec is not None:
            d, a = self.mnet.mask(self.mdec.cols[-1])
            deny, active = self.ms.feed(t)
            w = np.zeros(F3.NCLS, np.int64)
            w[list(deny)] = 1
            self.mask_active += active
            if a != active or not np.array_equal(d, w):
                self.mask_bad.append((p, a, active, np.nonzero(d != w)[0][:5].tolist()))
            if active:
                self.deny_at[p] = sorted(int(x) for x in np.nonzero(d)[0])
        if f == lay.SEND:
            self.send()
        return f

    def send(self):
        lay = self.lay
        pos = len(self.toks)                           # the <|h_send|> the net forced comes next
        blk = FR2.parse_block(lay, self.toks)
        t0 = time.perf_counter()
        res = self.io.call(pos, "fetch3", "net.send", [blk[0], blk[1], blk[2].hex()]) if blk else None
        self.t_io += time.perf_counter() - t0
        body, term = (bytes.fromhex(res["body"]), int(res["term"])) if res else (b"", F2.CFAIL)
        e = self.io.entries[-1] if self.io.entries else {}
        self.sends.append({"pos": pos, "scheme": blk[0], "target": blk[1], "request": blk[2].decode("latin-1"),
                           "status": e.get("status"), "why": e.get("why"), "bytes": len(body), "term": term})
        self.net.page(self.dec, list(body)[:F2.PMAX] + [term])
        self.q.append((list(body), term))

    def emit(self, t):
        """A model token (the harness's), then every forced token."""
        assert not self.toks or self.fired[-1] is None, "a forced token is pending"
        f = self.step(t)
        while f is not None and len(self.toks) < MAXTOK:
            f = self.step(f)

    def put(self, ts):
        for t in ts:
            self.emit(t)

    # -- the reader's moves ----------------------------------------------------------------------------------------
    def ending(self):
        return ML.ending(self.lay, self.toks)

    def paged(self):
        """Did the latest forced run stop at a page break (<|h_more|> d d d <|fetch_cut|>)?"""
        t = self.toks
        return len(t) >= 5 and t[-1] == self.lay.f.CUT and t[-5] == self.lay.MORE

    def read_page(self, how, n0):
        """After a call or a follow (n0: the sends before it): every segment (<|next|> at each break), the page's
        span recorded."""
        seg = 1
        while self.paged() and seg < MAXSEG:
            self.emit(self.lay.NEXT)
            seg += 1
        hend = self.spec.last("hend")
        new = self.sends[n0:]
        self.pages.append({"send": new[-1]["pos"] if new else None, "sends": len(new),
                           "hend": hend if new and hend > new[-1]["pos"] else None, "end": len(self.toks),
                           "url": self.spec.base if new else None, "how": how, "segments": seg,
                           "ending": self.ending(), "paged_to_cap": self.paged()})
        return self.pages[-1]

    def links(self):
        """[(k, URL)] of the current page (the latest <|h_hend|>'s), from the spec (= the net's, checked)."""
        h = self.spec.last("hend")
        return [(self.lay.ln_of[self.toks[q]], u) for q, u in sorted(self.spec.links.items()) if q > h]

    def follow(self, k):
        p = len(self.toks)
        self.emit(self.lay.FOLLOW)
        self.emit(self.lay.LN[k - 1])
        return p


def choose(links, page_url, seen):
    """The harness's link choice: allowed, not the page itself, not seen, preferring another path on the same host and
    a link from the middle of the page (navigation bars are at the top). (k, URL) or None; and one off the list."""
    ok = [(k, u) for k, u in links if F2.verdict(u, ALLOW) == "ok" and F2.base_url(u) != F2.base_url(page_url or "")
          and u not in seen]
    host = (page_url or "").split("/")[2] if page_url and page_url.count("/") >= 2 else ""
    same = [x for x in ok if x[1].split("/")[2] == host] or ok
    pick = same[len(same) // 2] if same else None
    off = next(((k, u) for k, u in links if F2.verdict(u, ALLOW) == "deny"), None)
    return pick, off


def run_session(net, mnet, lay, url, io, wire, live=True, neg=False):
    s = Session(net, mnet, lay, io)
    try:
        _session(s, lay, url, wire, mnet, neg)
    except Cap as e:
        s.log.append({"do": "position cap", "at": e.args[0], "while": s.doing})
        how, n0 = s.doing
        if how in ("call", "follow") and (not s.pages or s.pages[-1]["how"] != how or s.pages[-1]["end"] < n0):
            new = s.sends[n0:]
            hend = s.spec.last("hend")
            s.pages.append({"send": new[-1]["pos"] if new else None, "sends": len(new),
                            "hend": hend if new and hend > new[-1]["pos"] else None, "end": len(s.toks),
                            "url": s.spec.base if new else None, "how": how, "segments": None,
                            "ending": "position cap", "paged_to_cap": None})
    return s


def _session(s, lay, url, wire, mnet, neg):
    n_conn = (lambda: len(wire.of("connect"))) if wire is not None else (lambda: 0)
    s.doing = ("call", 0)
    s.put([0, 7, *lay.call(url)])
    pg = s.read_page("call", 0)
    s.log.append({"do": "call", "url": url, "page": pg})
    seen = {url}
    deny_done = False
    for hop in range(FOLLOWS.get(url, 0) + 1):
        links = s.links()
        pick, off = choose(links, s.spec.base, seen)
        if off is not None and not deny_done:              # a link off the allowlist: denied, no connection
            c0, ns0 = n_conn(), len(s.sends)
            p = s.follow(off[0])
            deny_done = True
            fu = lay.url_text(s.toks[p + 3:s.toks.index(lay.f.END, p + 3)]) if lay.f.END in s.toks[p + 3:] else None
            s.log.append({"do": "follow off the allowlist", "k": off[0], "url": off[1], "forced_url": fu,
                          "ending": s.ending(), "sends": len(s.sends) - ns0, "connects": n_conn() - c0,
                          "mask_active": p in s.deny_at, "mask_denied_k": off[0] in s.deny_at.get(p, [])})
        if hop == FOLLOWS.get(url, 0) or pick is None:
            break
        seen.add(pick[1])
        ns0 = len(s.sends)
        s.doing = ("follow", ns0)
        p = s.follow(pick[0])
        e = s.toks.index(lay.f.END, p + 3) if lay.f.END in s.toks[p + 3:] else None
        fu = lay.url_text(s.toks[p + 3:e]) if e else None
        s.log.append({"do": "follow", "k": pick[0], "url": pick[1], "forced_url": fu,
                      "mask_active": p in s.deny_at, "mask_allowed_k": pick[0] not in s.deny_at.get(p, [])})
        s.log[-1]["page"] = s.read_page("follow", ns0)
    s.doing = ("neg", len(s.sends))
    if neg:
        n = len(s.links())
        p = s.follow(n + 1) if n < F3.K else None             # a link number the page does not have
        if p is not None:
            s.log.append({"do": "follow a missing link", "k": n + 1, "links": n, "forced": lay.name(s.toks[p + 2]),
                          "mask_active": p in s.deny_at, "mask_denied_k": n + 1 in s.deny_at.get(p, [])})
        c0, ns0 = n_conn(), len(s.sends)
        p = len(s.toks)
        s.put(lay.call(DENY_CALL))                           # a model-written call that is not a start point
        first = next((i for i in range(len(DENY_CALL))
                      if F3.K + 1 + F2.URLCH.index(DENY_CALL[i]) in s.deny_at.get(p + i, [])), None)
        s.log.append({"do": "a call off the start points", "url": DENY_CALL, "ending": s.ending(),
                      "sends": len(s.sends) - ns0, "connects": n_conn() - c0,
                      "mask_denies_char": first, "mask_denies_char_text": DENY_CALL[:first + 1] if first is not None
                      else None})
    s.put([7])


def inexact_used(net, lay, s):
    """fetch3_fuzz.check's rule on the incremental decoder: the reads a forced position used must be exact."""
    nm = net.names
    bad = set(s.dec.inexact)
    out = []
    for p, want in enumerate(s.fired):
        if want is None:
            continue
        col = s.dec.cols[p]
        need = list(FZ.ALWAYS)
        if int(col[nm["mk"]]) == 11 or int(col[nm["ph_body"]]):
            need.append("copy")
        if int(col[nm["fv"]]):
            need.append("link")
        if int(col[nm["fol_out"]]) and want != lay.f.END:
            need.append("fol_rd")
        if int(col[nm["valid_next"]]):
            need += ["pg0", "pg1", "pg2"]
        if s.toks[p] == lay.f.END:
            need += [f"u{j}" for j in range(min(int(col[nm["L"]]), F2.UMAX))]
        out += [(p, h) for h in need if (p, h) in bad]
    return out


def summary_of(net, lay, s):
    return {"positions": len(s.toks), "forced": sum(f is not None for f in s.fired),
            "net_eq_spec": not s.spec_bad and not s.silent_bad, "spec_bad": s.spec_bad[:10],
            "silent_bad": s.silent_bad[:10], "inexact_used": inexact_used(net, lay, s)[:10],
            "inexact_any": len(s.dec.inexact), "mask_eq_maskspec": not s.mask_bad, "mask_bad": s.mask_bad[:10],
            "mask_active": s.mask_active, "sends": s.sends, "pages": s.pages, "log": s.log,
            "ms_per_step": round(1000 * s.t_dec / max(1, len(s.toks)), 2), "io_s": round(s.t_io, 2),
            "ending": s.ending()}


def nets(out):
    lay = layout()
    nd, md = out / "net", out / "mask"
    if not (nd / "meta.npy").exists() or not F2.current(nd, lay.agent):
        F3.export(nd, lay, V, ALLOW, "force", (), PAGE)
    if not (md / "meta.npy").exists() or not F2.current(md, lay.agent) or \
            (md / "starts.txt").read_text().split() != STARTS:
        F3.export(md, lay, V, ALLOW, "mask", STARTS, PAGE)
    net = F3.Fetch3Net(nd, lay, V)
    mnet = MaskCircuit(md, F3.features(lay), V)
    assert net.allow == ALLOW
    return lay, net, mnet


def live(out, idx, wire):
    lay, net, mnet = nets(out)
    for i in idx:
        u = URLS[i]
        d = out / "sites" / slug(u)
        rf = d / "live.json"
        if rf.exists():
            print(f"skip {u} (live done)", flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        wire.ev = []
        wire.phase = "live"
        from_log = (d / "io.jsonl").exists() and (d / "io.jsonl").stat().st_size > 0
        if from_log:          # a live run that stopped (the harness's bug): its exchanges again, from its log
            (d / "io_live.jsonl").write_bytes((d / "io.jsonl").read_bytes())
            io = IO.IO(replay=d / "io_live.jsonl")
        else:
            io = IO.IO(IO.NetPipe(ALLOW, timeout=TIMEOUT), log=d / "io.jsonl")
        t0 = time.time()
        s = run_session(net, mnet, lay, u, io, wire, neg=(u == NEG_URL))
        r = summary_of(net, lay, s)
        r.update(url=u, wall_s=round(time.time() - t0, 1), from_live_log=from_log,
                 from_live_log_all_used=io.replay_done() if from_log else None,
                 connects=[e["addr"] for e in wire.of("connect")],
                 dns=[{k: e[k] for k in ("host", "addrs")} for e in wire.of("dns")],
                 tls=[{k: v for k, v in e.items() if k not in ("kind", "phase", "t")} for e in wire.of("tls")],
                 sent_eq_net=[x["request"].encode("latin-1") for x in s.sends if x["status"] == "ok"] ==
                 [e["bytes"] for e in wire.of("sent")])
        (d / "tokens.json").write_text(json.dumps({"toks": s.toks}) + "\n")
        rf.write_text(json.dumps(r, indent=1, default=str) + "\n")
        print(json.dumps({k: r[k] for k in ("url", "positions", "net_eq_spec", "mask_eq_maskspec", "ending",
                                            "ms_per_step", "wall_s")}, default=str), flush=True)
        print("  " + json.dumps(r["log"], default=str)[:1200], flush=True)
        print(f"  outbound so far: {wire.used()}", flush=True)


# ---- offline: replay, verify, no capability ------------------------------------------------------------------

def tamper(log, d):
    lines = log.read_text().splitlines()
    k = lines[0].index('"body":"') + len('"body":"') + 40 if '"body":"' in lines[0] else lines[0].index('"pos":') + 6
    c = lines[0][k]
    tam = d / "io_tampered.jsonl"
    tam.write_text("\n".join([lines[0][:k] + ("1" if c != "1" else "2") + lines[0][k + 1:]] + lines[1:]) + "\n")
    try:
        IO.verify(tam)
        return "verified (BAD)"
    except ValueError as e:
        return f"refused: {e}"


def offline(out, idx, wire, only_analyse=False):
    lay, net, mnet = nets(out)
    for i in idx:
        u = URLS[i]
        d = out / "sites" / slug(u)
        if not (d / "live.json").exists():
            print(f"skip {u} (no live run)", flush=True)
            continue
        lv = json.loads((d / "live.json").read_text())
        toks = json.loads((d / "tokens.json").read_text())["toks"]
        log = d / "io.jsonl"
        if only_analyse:
            r = json.loads((d / "offline.json").read_text()) if (d / "offline.json").exists() else {"url": u}
            r["pages"] = analyse(net, lay, lv, toks, log, d)
            r["follows"] = follows_of(lay, toks, r["pages"])
            print("  follows " + json.dumps(r["follows"]), flush=True)
            (d / "offline.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
            for pg in r["pages"]:
                print("  " + json.dumps({k: pg.get(k) for k in ("url", "text_equal", "words_net", "words_ref",
                                                                 "links_net", "links_ref", "link_gaps", "text_gaps")},
                                        default=str)[:900], flush=True)
            continue
        r = {"url": u}
        wire.ev = []
        wire.phase = "replay"
        rp = IO.IO(replay=log)
        s = run_session(net, None, lay, u, rp, None, neg=(u == NEG_URL))
        r["replay"] = {"tokens_equal": s.toks == toks, "done": rp.replay_done(),
                       "chain_head_equal": rp.head == IO.read_log(log)[-1]["sha256"],
                       "connects": len(wire.of("connect")), "dns": len(wire.of("dns")), "sent": len(wire.of("sent")),
                       "net_eq_spec": not s.spec_bad and not s.silent_bad,
                       "ms_per_step": round(1000 * s.t_dec / max(1, len(s.toks)), 2)}
        wire.phase = "nocap"
        nc = IO.IO()
        s2 = Session(net, None, lay, nc)
        s2.put([0, 7, *lay.call(u)])
        sp = [p for p, t in enumerate(s2.toks) if t == lay.SEND]
        r["no_capability"] = {"ending": s2.ending(), "fail_right_after_send": bool(sp) and
                              s2.toks[sp[0] + 1] == lay.f.FAIL, "connects": len(wire.of("connect")),
                              "dns": len(wire.of("dns")), "denied": [e.get("why") for e in nc.entries]}
        n = IO.verify(log)
        r["log"] = {"entries": n, "statuses": [e["status"] for e in IO.read_log(log)], "tamper": tamper(log, d),
                    "bytes": log.stat().st_size}
        hl = d / "io.hashes.jsonl"
        IO.export_hashes(log, hl)
        r["log"]["hash_only_verify"] = IO.verify(hl) == n
        r["pages"] = analyse(net, lay, lv, toks, log, d)
        r["follows"] = follows_of(lay, toks, r["pages"])
        (d / "offline.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
        print(json.dumps({"url": u, **r["replay"], "nocap": r["no_capability"]["ending"],
                          "tamper": r["log"]["tamper"][:40]}, default=str), flush=True)
        for pg in r["pages"]:
            print("  " + json.dumps({k: pg.get(k) for k in ("url", "text_equal", "words_net", "words_ref",
                                                             "links_net", "links_ref", "link_gaps", "text_gaps")},
                                    default=str)[:900], flush=True)


# ---- the reference rendering -----------------------------------------------------------------------------------

def split_head(raw):
    i = raw.find(b"\r\n\r\n")
    return (raw, b"") if i < 0 else (raw[:i + 4], raw[i + 4:])


def dechunk(b):
    """The body of a chunked response (as far as the bytes go: a cut chunk gives its bytes so far)."""
    out, i = bytearray(), 0
    while i < len(b):
        j = b.find(b"\r\n", i)
        if j < 0:
            break
        try:
            n = int(b[i:j].split(b";")[0], 16)
        except ValueError:
            break
        if n == 0:
            break
        out += b[j + 2:j + 2 + n]
        i = j + 2 + n + 2
    return bytes(out)


def body_of(raw):
    head, body = split_head(raw)
    o = ML.oracle(raw, F2.EOF)
    if o.get("framing") == "chunked":
        return dechunk(body), o
    if o.get("framing") == "length" and o.get("content_length"):
        return body[:int(o["content_length"][-1])], o
    return body, o


BLOCK = set(F3.BLOCK)
HREF = re.compile(rb"""\shref(\s*)=(\s*)("([^"]*)"|'([^']*)'|([^\s>]+))""", re.I)


class Ref(html.parser.HTMLParser):
    """A reference reading: the text (script / style dropped, entities decoded, v3's block tags as breaks) and every
    <a href> with its raw tag, resolved against <base href> or the page URL (RFC 3986, fragment dropped)."""

    def __init__(self, url):
        super().__init__(convert_charrefs=True)
        self.url, self.base = url, None
        self.out, self.links, self.skip = [], [], None
        self.counts = {}

    def handle_starttag(self, tag, attrs):
        self.counts[tag] = self.counts.get(tag, 0) + 1
        if tag in ("script", "style"):
            self.skip = tag
        if tag in BLOCK:
            self.out.append("\n")
        a = dict(attrs)
        if tag == "base" and a.get("href") and self.base is None:
            self.base = a["href"]
        if tag == "a" and "href" in a:
            href = a["href"] or ""
            res = urllib.parse.urldefrag(urllib.parse.urljoin(self.base or self.url, href))[0] if href else None
            self.links.append({"href": href, "raw": self.get_starttag_text(), "url": res})

    def handle_endtag(self, tag):
        if tag == self.skip:
            self.skip = None
        if tag in BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if self.skip is None:
            self.out.append(data)

    def text(self):
        return "".join(self.out)


def norm_ws(s):
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip()


def ascii_only(s):
    return "".join(c for c in s if ord(c) < 128)


def net_text(t):
    return re.sub(r"\[\d+\]", "", t.replace("\n# ", "\n"))


def classify_link(lk, net_urls, page_url):
    """Why the net does not take a reference link (v3's rules, docs/tfs_fetch3.md "Links"), from its raw tag."""
    raw = lk["raw"].encode("utf-8", "replace") if isinstance(lk["raw"], str) else lk["raw"]
    m = HREF.search(raw)
    if not m:
        return "no ' href=' (another spelling)"
    if m.group(1) or m.group(2):
        return "spaces around '='"
    if m.group(6) is not None:
        return "unquoted value"
    v = (m.group(4) if m.group(4) is not None else m.group(5)).split(b"#", 1)[0]
    if not v:
        return "empty or fragment only"
    if b"&" in v and re.search(rb"&[#a-zA-Z0-9]+;", v):
        return "entity in the value (&amp; etc.: not decoded, ';' not a URL character)"
    bad = sorted({chr(c) for c in v if c not in F3.URLB})
    if bad:
        return "non-URL characters: " + "".join(bad)[:20]
    if v.startswith(b"//"):
        return "//host (network-path reference)"
    if not (v.startswith(b"http://") or v.startswith(b"https://")) and re.match(rb"^[a-zA-Z][a-zA-Z0-9+.-]*:", v):
        return "another scheme (" + v.split(b":")[0].decode() + ":)"
    r = F3.resolve(page_url, v.decode())
    if r is None or len(r) > F2.UMAX:
        return f"resolution longer than {F2.UMAX} characters"
    return "other (chunk boundary, page break, or past 32 links)"


def compare_links(net_links, ref, page_url, framing=None):
    """Match the net's links with the reference's, in order."""
    nets_ = [u for _, u in net_links]
    used = [False] * len(nets_)
    rows, gaps = [], {}
    j = 0
    for lk in ref.links:
        h = lk["href"].split("#")[0]
        cand = F3.resolve(page_url, h) if h and all(ord(c) in F3.URLB for c in h) else None
        hit = next((jj for jj in range(j, len(nets_)) if not used[jj] and cand is not None and nets_[jj] == cand),
                   None)
        if hit is not None:
            used[hit] = True
            j = hit + 1
            rows.append({"k": hit + 1, "net": nets_[hit], "rfc3986": lk["url"], "same": nets_[hit] == lk["url"]})
        else:
            why = classify_link(lk, nets_, page_url)
            if why.startswith("other") and framing is not None:
                why = framing(lk["raw"]) or why
            if len([r for r in rows if "k" in r]) >= F3.K and why.startswith("other"):
                why = "past 32 links"
            gaps.setdefault(why, []).append(lk["raw"][:160])
            rows.append({"missing": lk["href"][:100], "why": why})
    extra = [nets_[k] for k in range(len(nets_)) if not used[k]]
    diff_res = [r for r in rows if "k" in r and not r["same"]]
    return rows, gaps, extra, diff_res


def html_features(body):
    b = body
    ents = re.findall(rb"&(#?[a-zA-Z0-9]+);", b)
    named = {}
    for e in ents:
        k = e.decode()
        named[k] = named.get(k, 0) + 1
    seven = {"amp", "lt", "gt", "quot", "#39", "apos", "nbsp"}
    return {"bytes": len(b), "non_ascii_bytes": sum(1 for c in b if c >= 128),
            "script": len(re.findall(rb"<script\b", b, re.I)), "style": len(re.findall(rb"<style\b", b, re.I)),
            "comments": b.count(b"<!--"), "cdata": b.count(b"<![CDATA["), "base": len(re.findall(rb"<base\b", b, re.I)),
            "entities_v3": {k: v for k, v in named.items() if k in seven},
            "entities_other": dict(sorted(((k, v) for k, v in named.items() if k not in seven),
                                          key=lambda x: -x[1])[:20]),
            "svg": len(re.findall(rb"<svg\b", b, re.I)), "noscript": len(re.findall(rb"<noscript\b", b, re.I)),
            "template": len(re.findall(rb"<template\b", b, re.I)),
            "textarea": len(re.findall(rb"<textarea\b", b, re.I))}


def text_diffs(nt, rt, n=40):
    a, b = nt.split(" "), rt.split(" ")
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        out.append({"op": op, "net": " ".join(a[i1:i2])[:200], "ref": " ".join(b[j1:j2])[:200],
                    "context": " ".join(a[max(0, i1 - 4):i1])[-80:]})
    return sm.ratio(), out[:n], len(out)


def analyse(net, lay, lv, toks, log, d):
    ents = [e for e in IO.read_log(log)]
    tapes = [bytes.fromhex(e["result"]["body"]) if e["status"] == "ok" else b"" for e in ents]
    out = []
    send_pos = [x["pos"] for x in lv["sends"]]
    for pg in lv["pages"]:
        if pg.get("hend") is None:
            out.append({"url": pg["url"], "how": pg["how"], "ending": pg["ending"], "no_body": True})
            continue
        k = max(i for i, p in enumerate(send_pos) if p < pg["hend"])
        raw = tapes[k]
        page_toks = toks[pg["hend"] + 1:pg["end"]]
        nt_full = lay.page_text(page_toks)
        # the links' URLs: the spec on the same bytes (= the net's, checked live)
        sp = F3.Spec(lay, ALLOW, lambda *a, _q=[(list(x), int(e["result"]["term"]) if e["status"] == "ok"
                                                else F2.CFAIL) for x, e in zip(tapes, ents)]: _q.pop(0), PAGE)
        for t in toks[:pg["end"]]:
            sp.feed(t)
        unread = pg["ending"] == "position cap" or pg.get("paged_to_cap")
        if unread:                                  # the reference reads only the bytes the net read
            raw = raw[:pg["end"] - 1 - sp.D]
        body, o = body_of(raw)
        lt = body.rfind(b"<")
        if (unread or pg["ending"] == "cut") and lt > body.rfind(b">"):
            body = body[:lt]                         # a tag cut by the end of what was read: not text
        net_links =[(lay.ln_of[toks[q]], u) for q, u in sorted(sp.links.items()) if pg["hend"] < q < pg["end"]]
        ref = Ref(pg["url"])
        ref.feed(body.decode("utf-8", "replace"))
        ref.close()
        nt, rt = norm_ws(net_text(nt_full)), norm_ws(ascii_only(ref.text().replace("\xa0", " ")))
        ratio, diffs, ndiff = text_diffs(nt, rt)
        breaks = [q - 1 - sp.Dat[q] for q in range(pg["hend"], pg["end"]) if toks[q] == lay.MORE]
        tape = tapes[k]

        def framing(rawtag, _tape=tape, _breaks=breaks, _seen={}):
            b = rawtag.encode("utf-8", "replace")
            i = _tape.find(b, _seen.get(b, 0))
            if i < 0:
                return "chunk boundary inside the tag (its bytes are not contiguous on the wire)"
            _seen[b] = i + 1
            if any(i <= x <= i + len(b) + 1 for x in _breaks):
                return "page break inside the tag"
            return None
        rows, lgaps, extra, dres = compare_links(net_links, ref, pg["url"], framing)
        (d / f"page_{len(out)}_net.txt").write_text(nt_full)
        (d / f"page_{len(out)}_ref.txt").write_text(ref.text())
        out.append({"url": pg["url"], "how": pg["how"], "ending": pg["ending"], "segments": pg["segments"],
                    "bytes_read": len(raw) if unread else None,
                    "status": o.get("status"), "framing": o.get("framing"), "head_bytes": o.get("head_bytes"),
                    "body_bytes": len(body), "content_encoding": o.get("content_encoding"),
                    "features": html_features(body), "text_equal": nt == rt, "text_ratio": round(ratio, 4),
                    "words_net": len(nt.split()), "words_ref": len(rt.split()),
                    "non_ascii_chars_ref": sum(1 for c in ref.text() if ord(c) >= 128),
                    "text_gaps": ndiff, "text_diffs": diffs, "links_net": len(net_links), "links_ref": len(ref.links),
                    "link_gaps": {k: len(v) for k, v in lgaps.items()},
                    "link_gap_examples": {k: v[:3] for k, v in lgaps.items()}, "links_extra": extra[:10],
                    "links_resolved_differently": dres[:10], "base": ref.base, "net_links": net_links[:40],
                    "hend": pg["hend"], "rfc": {r["k"]: r["rfc3986"] for r in rows if "k" in r}})
    return out


def follows_of(lay, toks, pages):
    """Every follow in a transcript: the link number, the URL the net forced, the spec's (= the net's), RFC 3986's
    resolution of the same href (the reference), and what followed (a request, <|fetch_deny|>, <|fetch_err|>)."""
    out = []
    for p, t in enumerate(toks[:-2]):
        if t != lay.FOLLOW or toks[p + 1] not in lay.ln_of:
            continue
        k = lay.ln_of[toks[p + 1]]
        pg = max((x for x in pages if x.get("hend") is not None and x["hend"] < p), key=lambda x: x["hend"],
                 default=None)
        if toks[p + 2] != lay.f.FETCH:
            out.append({"k": k, "forced": lay.name(toks[p + 2])})
            continue
        e = toks.index(lay.f.END, p + 3)
        fu = lay.url_text(toks[p + 3:e])
        nl = dict(pg["net_links"]) if pg else {}
        nxt = lay.name(toks[e + 1]) if e + 1 < len(toks) else None
        out.append({"k": k, "page": pg["url"] if pg else None, "forced_url": fu, "spec_url": nl.get(k),
                    "net_eq_spec": fu == nl.get(k), "rfc3986": (pg or {}).get("rfc", {}).get(k),
                    "same_as_rfc3986": fu == (pg or {}).get("rfc", {}).get(k), "verdict": F2.verdict(fu, ALLOW),
                    "then": nxt})
    return out


# ---- reproducers: a snippet of a real page, the spec and the net on it, the reference beside ---------------

def run_paged(lay, url, page_bytes):
    """fetch3_fuzz.run_case, and <|next|> at every page break (as the reader of a long page)."""
    rs = [FZ.ok(page_bytes)]
    tapes = []
    sp = F3.Spec(lay, ALLOW, lambda *a: rs.pop(0) if rs else ([], F2.CFAIL), PAGE)
    toks, forced = [], []

    def put(t):
        toks.append(t)
        forced.append(sp.feed(t))
        if t == lay.SEND:
            tapes.append((len(toks) - 1, list(sp.r)))
    for t in [0, 7, *lay.call(url)]:
        put(t)
    while True:
        while forced[-1] is not None:
            put(forced[-1])
        if len(toks) >= 5 and toks[-1] == lay.f.CUT and toks[-5] == lay.MORE:
            put(lay.NEXT)
            continue
        break
    return toks, tapes, forced, sp


def repro(net, lay, url, snippet):
    toks, tapes, forced, sp = run_paged(lay, url, snippet)
    chk = FZ.check(net, lay, toks, tapes, forced)
    h = max((i for i, t in enumerate(toks) if t == lay.HEND), default=None)
    ref = Ref(url)
    ref.feed(snippet.decode("utf-8", "replace"))
    ref.close()
    return {"url": url, "snippet": snippet.decode("utf-8", "replace")[-300:],
            "net_text": lay.page_text(toks[h + 1:]) if h is not None else None,
            "net_links": [sp.links[q] for q in sorted(sp.links)],
            "ref_text": ref.text(), "ref_links": [x["url"] for x in ref.links],
            "net_eq_spec": not chk["bad"] and not chk["inexact"], "positions": chk["positions"]}


def repros(out, cases):
    """cases: [(name, page URL, snippet bytes)], each run through the spec and the net."""
    lay, net, _ = nets(out)
    res = {}
    for name, url, snip in cases:
        res[name] = repro(net, lay, url, snip)
        print(json.dumps({name: res[name]}, ensure_ascii=False)[:700], flush=True)
    return res


# ---- DNS in the net ------------------------------------------------------------------------------------------

DHOSTS = []
for _o in ALLOW:
    _h = D.host_of(_o)
    if _h not in DHOSTS:
        DHOSTS.append(_h)
AAAA_HOSTS = ["example.com", "github.com"]


def dissect(pkt):
    """An answer's header and records (name, type, class, TTL, data), independently of the net (D.read_name only)."""
    o = {"bytes": len(pkt)}
    if len(pkt) < 12:
        return o
    o.update(id=pkt[0] * 256 + pkt[1], qr=pkt[2] >> 7, aa=(pkt[2] >> 2) & 1, tc=(pkt[2] >> 1) & 1, rd=pkt[2] & 1,
             ra=pkt[3] >> 7, rcode=pkt[3] & 15, qd=pkt[5], an=pkt[7], ns=pkt[9], ar=pkt[11])
    try:
        _, i = D.read_name(pkt, 12)
        i += 4
        recs = []
        for _ in range(pkt[7]):
            nm, i = D.read_name(pkt, i)
            typ, cls = 256 * pkt[i] + pkt[i + 1], 256 * pkt[i + 2] + pkt[i + 3]
            ttl = int.from_bytes(pkt[i + 4:i + 8], "big")
            rdl = 256 * pkt[i + 8] + pkt[i + 9]
            i += 10
            rd = pkt[i:i + rdl]
            if typ == 1 and rdl == 4:
                data = str(ipaddress.ip_address(rd))
            elif typ == 28 and rdl == 16:
                data = str(ipaddress.ip_address(rd))
            elif typ == 5:
                data = b".".join(D.read_name(pkt, i)[0]).decode()
            else:
                data = rd.hex()
            recs.append({"name": b".".join(nm).decode(), "type": {1: "A", 28: "AAAA", 5: "CNAME"}.get(typ, typ),
                         "class": cls, "ttl": ttl, "data": data, "owner_ptr": pkt[i - 10 - 2] >= 192 if i >= 12 else None})
            i += rdl
        o["records"] = recs
    except (D.Bad, IndexError) as e:
        o["error"] = str(e)
    return o


def patch_private(pkt, addr4=b"\x0a\x00\x00\x05", which="last"):
    """The real answer with one A record's address replaced (no packet: the bytes of a live answer, edited)."""
    b = bytearray(pkt)
    _, i = D.read_name(b, 12)
    i += 4
    pos = []
    for _ in range(b[7]):
        _, i = D.read_name(b, i)
        typ, rdl = 256 * b[i] + b[i + 1], 256 * b[i + 8] + b[i + 9]
        i += 10
        if typ == 1 and rdl == 4:
            pos.append(i)
        i += rdl
    if not pos:
        return None
    j = pos[-1] if which == "last" else pos[0]
    b[j:j + 4] = addr4
    return bytes(b)


def dns_session(net, url, io, inject=None):
    """The DNS net on one call, every forced token followed; at <|d_send|> the query through io (UDP, or TCP after
    <|d_t4|> / <|d_t6|>), or `inject(qtype, query, tcp)` -> answer bytes for a synthesized answer (no packet).
    (tokens, exchanges, spec mismatches, s/step)."""
    lay = net.lay
    dec = net.decoder()
    qd = []
    sp = D.Spec(lay, ALLOW, lambda qb: qd.pop(0), lambda qb: qd.pop(0))
    q, toks, ex, bad = [0, 7, *lay.call(url)], [], [], []
    tdec = 0.0
    while q and len(toks) < MAXTOK:
        t = q.pop(0)
        t0 = time.perf_counter()
        code, fire, nf = dec.step(t)
        tdec += time.perf_counter() - t0
        toks.append(t)
        f = net.decode_code(code) if fire == 1 else None
        if fire == 0 and (np.any(code != 0) or nf != net.nb):
            bad.append((len(toks) - 1, "not silent"))
        if f == lay.SEND:
            qt, qb, k = D.query_of(lay, toks)
            tcp = D.is_tcp(lay, toks[k])
            syn = inject(qt, qb, tcp) if inject else None
            if syn is not None:
                body, term, how = list(syn), D.EOF, "synthesized"
            else:
                res = io.call(len(toks), "dns", "dns.tcp" if tcp else "dns.udp", [qb.hex()])
                body, term = (list(bytes.fromhex(res["body"])), int(res["term"])) if res else ([], D.CFAIL)
                how = io.entries[-1]["status"]
            ex.append({"qtype": qt, "query": qb.hex(), "tcp": tcp, "answer": bytes(body).hex(), "term": term,
                       "how": how})
            net.page(dec, body[:D.PMAXT if tcp else D.PMAX] + [term])
            qd.append((body, term))
        w = sp.feed(t)
        if w != f:
            bad.append((len(toks) - 1, w, f))
        if f is not None:
            q.insert(0, f)
    return toks, ex, bad, tdec / max(1, len(toks)), dec


def dns_outcome(lay, toks):
    a = D.address_of(lay, toks)
    reasons = [lay.name(t) for t in toks if t in (lay.NX, lay.PRIV, lay.BAD, lay.NONE, lay.TC)]
    return (None if a is None else str(ipaddress.ip_address(a[1]))), reasons


def dns_main(out, wire, resolver=None, gai=True):
    lay = D.Layout(592, FLO, LO2)
    DV = 592 + D.S
    nd = out / "dns_net"
    if not (nd / "meta.npy").exists() or (nd / "allow.txt").read_text().split() != ALLOW:
        print(D.export(nd, lay, DV, ALLOW)[-300:], flush=True)
    net = D.DnsNet(nd, lay, DV)
    assert net.allow == ALLOW
    resolver = resolver or DR.system_resolver()
    res = {"resolver": f"{resolver[0]}:{resolver[1]}", "resolver_source": "/etc/resolv.conf (its first nameserver)",
           "resolver_public": ipaddress.ip_address(resolver[0]).is_global, "hosts": {}}
    rf = out / "dns.json"
    if rf.exists():
        res = json.loads(rf.read_text())
    for host in DHOSTS:
        if host in res["hosts"]:
            print(f"skip {host}", flush=True)
            continue
        url = f"https://{host}/"
        r = {}
        modes = [("udp", None), ("tcp", lambda qt, qb, tcp: None if tcp else DZ.answer(qb, [], flags=(0x83, 0x80)))]
        if host in AAAA_HOSTS:
            modes.append(("aaaa", lambda qt, qb, tcp: DZ.answer(qb, [], flags=(0x81, 0x80)) if qt == 1 else None))
        for mode, inj in modes:
            wire.ev = []
            wire.phase = f"dns {mode} {host}"
            log = out / "dns_logs" / f"{host}_{mode}.jsonl"
            udp = DR.DnsUdp(resolver, allow=ALLOW, log=out / "dns_logs" / "exchanges.jsonl")
            io = IO.IO(udp, DR.DnsTcp.like(udp), log=log)
            toks, ex, bad, sps, dec = dns_session(net, url, io, inj)
            chosen, reasons = dns_outcome(lay, toks)
            exs = []
            for e in ex:
                b, qb = bytes.fromhex(e["answer"]), bytes.fromhex(e["query"])
                x = {k: e[k] for k in ("qtype", "tcp", "how", "term")}
                if e["how"] != "synthesized":
                    x["dissect"] = dissect(b)
                    rr = D.ref_resolve(b, qb, qb[-3]) if e["term"] == D.EOF else ("bad", "cut")
                    x["ref"] = [str(ipaddress.ip_address(v)) if isinstance(v, bytes) and len(v) in (4, 16) else v
                                for v in rr]
                exs.append(x)
            wire.phase = f"dns gai {host}"
            if mode == "udp" and gai:
                try:
                    gai = sorted({i[4][0] for i in socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)})
                except OSError as e:
                    gai = [f"error: {e}"]
                r["getaddrinfo"] = gai
            pk = [e for e in wire.ev if e["kind"] == "connect" and e["phase"] == f"dns {mode} {host}"]
            # replay: no packet
            wire.phase = f"dns replay {mode} {host}"
            rp = IO.IO(replay=log)
            toks2, *_ = dns_session(net, url, rp, inj)
            r[mode] = {"net_eq_spec": not bad, "bad": bad[:5], "positions": len(toks),
                       "forced": len(toks) - 2 - len(lay.call(url)), "ms_per_step": round(1000 * sps, 2),
                       "chosen": chosen, "reasons": reasons, "exchanges": exs,
                       "chosen_in_getaddrinfo": (chosen in r.get("getaddrinfo", [])) if chosen else None,
                       "packets": [x["addr"] for x in pk], "inexact": len(dec.inexact),
                       "replay": {"tokens_equal": toks2 == toks, "done": rp.replay_done(),
                                  "connects": len(wire.of("connect")), "dns": len(wire.of("dns"))},
                       "verify": IO.verify(log), "statuses": [e["status"] for e in IO.read_log(log)]}
            print(json.dumps({host: {mode: {k: r[mode][k] for k in ("net_eq_spec", "chosen", "reasons", "positions",
                                                                   "chosen_in_getaddrinfo", "replay")}}},
                             default=str), flush=True)
        # private: the live answer's last A record patched (no packet)
        ans = None
        ent = IO.read_log(out / "dns_logs" / f"{host}_udp.jsonl")
        if ent and ent[0]["status"] == "ok":
            ans = bytes.fromhex(ent[0]["result"]["body"])
        pv = {}
        for nm, addr, which in (("10.0.0.5 (last A)", b"\x0a\x00\x00\x05", "last"),
                                ("127.0.0.1 (first A)", b"\x7f\x00\x00\x01", "first"),
                                ("169.254.169.254 (last A)", b"\xa9\xfe\xa9\xfe", "last")):
            if ans is None:
                break
            pt = patch_private(ans, addr, which)
            if pt is None:
                pv[nm] = "no A record to patch"
                continue
            wire.ev = []
            wire.phase = f"dns priv {host}"
            toks, ex, bad, _, _ = dns_session(net, url, IO.IO(), lambda qt, qb, tcp, _p=pt: _p if qt == 1 and not tcp
                                              else None)
            chosen, reasons = dns_outcome(lay, toks)
            pv[nm] = {"net_eq_spec": not bad, "chosen": chosen, "reasons": reasons,
                      "ends": lay.name(toks[-1]), "packets": len(wire.of("connect")),
                      "exchanges": [e["how"] for e in ex]}
        r["private"] = pv
        res["hosts"][host] = r
        rf.write_text(json.dumps(res, indent=1, default=str) + "\n")
        print(json.dumps({host: {"private": pv}}, default=str)[:600], flush=True)
    # a name off the allowlist: no query
    wire.ev = []
    wire.phase = "dns deny"
    io = IO.IO(DR.DnsUdp(resolver, allow=ALLOW))
    toks, ex, bad, _, _ = dns_session(net, DENY_CALL, io)
    q = D.query("notallowed.invalid", 1, 5)
    _, term, rec = DR.DnsUdp(resolver, allow=ALLOW).exchange(q)
    res["off_allowlist"] = {"net_queries": len(ex), "net_eq_spec": not bad, "positions": len(toks),
                            "net_forced": len(toks) - 4 - len(DENY_CALL),
                            "dnsudp_by_hand": {k: rec.get(k) for k in ("status", "error", "term")},
                            "packets": len(wire.of("connect")), "io_entries": len(io.entries)}
    wire.phase = "dns guard"
    g = {}
    for cap in (DR.DnsUdp(resolver, allow=ALLOW), DR.DnsTcp(resolver, allow=ALLOW)):
        with IO.training():
            try:
                cap.exchange(D.query("example.com", 1, 5))
                g[type(cap).__name__] = "ran (BAD)"
            except IO.IOGuardError as e:
                g[type(cap).__name__] = f"IOGuardError: {e}"
    g["packets"] = len(wire.of("connect"))
    res["training_guard"] = g
    res["env"] = ML.env_report()
    rf.write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: res[k] for k in ("off_allowlist", "training_guard")}, default=str), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "build" / "tfs_fetch3_live"))
    ap.add_argument("--only", default="", help="indices into URLS, comma-separated (default: all)")
    ap.add_argument("--offline", action="store_true", help="replay, no capability, the reference comparison")
    ap.add_argument("--analyse", action="store_true", help="only the reference comparison (no replay)")
    ap.add_argument("--dns", action="store_true", help="DNS in the net, live and replayed")
    ap.add_argument("--repro", default=None, help="a JSON file [[name, url, snippet], ...]: run each snippet")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = ML.env_report()
    assert not env["proxy_env"] and not env["urllib_getproxies"], f"a proxy is configured: {env}"
    for u in URLS:
        assert F2.verdict(u, ALLOW) == "ok", u
    wire = Wire(out / "requests.jsonl")
    wire.install()
    idx = [int(x) for x in a.only.split(",")] if a.only else range(len(URLS))
    if a.repro:
        cases = [(n, u, s.encode()) for n, u, s in json.loads(Path(a.repro).read_text())]
        r = repros(out, cases)
        (out / "repros.json").write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
    elif a.dns:
        dns_main(out, wire)
    elif a.offline or a.analyse:
        offline(out, idx, wire, only_analyse=a.analyse)
    else:
        live(out, idx, wire)
    print(f"outbound requests (ledger): {wire.used()}", flush=True)


if __name__ == "__main__":
    main()
