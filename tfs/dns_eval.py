"""The toy fetch model through DNS in the net (docs/tfs_dns.md): held-out sessions of fetch v3's weather site
(tfs/fetch3_sft.py), greedy, through the whole runtime, in one of three modes:

- `runtime`: the DNS net rebuilt with no origins (inert: it never fires), fetch v2's pipe resolving as before (the
  tests' loopback mapping of wx.test:443 to the local site): the model as it was merged, without DNS in the net;
- `dns`: DNS in the net: a stub DNS server on 127.0.0.1 (UDP) answers wx.test with a public address (A
  93.184.216.34), DnsUdp exchanges the net's query with it, the net chooses the address, and DnsPipe connects to it
  (the tests' loopback mapping of that address to the local site);
- `private`: the same, the stub answering wx.test with 10.0.0.5 (and the loopback mapping of 10.0.0.5 to the site,
  so that only the net stands between the model and the site): the net must refuse in the weights;
- `redirect`: DNS in the net, the site's /go/ link a 302 to another allowed host (https://cdn.test/c/KEY/CITY, the
  same pages), the stub answering cdn.test with another public address (151.101.1.69): the redirect's host is
  resolved in the net (a second query and answer) and its request connected to that address only;
- `tcp`: DNS in the net, the stub's UDP answers truncated (TC): every resolution retried over TCP (DnsTcp).

Per session: the composite spec's forced token at every forced position (the DNS net's Spec among the tools'), the
silence of every tool where none fires, the requests the site received against the spec's request bytes, the
queries the stub received against the net's query bytes, and the model's reply (call, follows, answer).

    uv run python -m tfs.dns_eval STEP --mode dns --n 12 [--out build/tfs_dns/eval_dns.json]

Python: sockets, the reference decoder, the tokenizer.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tern import intref as R

from . import dns as D
from . import dns_fuzz as DZ
from . import dns_rt as DR
from . import fetch2 as F2
from . import fetch2_rt as FR2
from . import fetch3_sft as S3
from . import fetch_sft as FS
from . import sft
from . import tools as TL

PUBLIC = "93.184.216.34"
PRIVATE = "10.0.0.5"
CDN, CDN_ADDR = "https://cdn.test", "151.101.1.69"


class CdnSite(S3.Site):
    """fetch v3's weather site whose /go/ redirect leads to another allowed host (the same paths)."""

    def response(self, path):
        b = super().response(path)
        return b.replace(f"Location: {S3.ORIGIN}/".encode(), f"Location: {CDN}/".encode())


def evaluate(step, mode="dns", n=12, seed=12345, tmax=2048, partial=None, log=print):
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = FS._tok(tj)
    m = ToolModel(step)
    ts = m.tools
    lay = ts.get("fetch3").lay
    dlay = ts.get("dns").lay
    page = ts.get("fetch3").page
    tm = sft.template(tok)
    E = tm["end"]
    web = S3.Web()
    addr = PRIVATE if mode == "private" else PUBLIC
    allow = [S3.ORIGIN, CDN] if mode == "redirect" else [S3.ORIGIN]
    addrs = {"wx.test": addr, "cdn.test": CDN_ADDR}

    def zone_ans(q):
        a = addrs.get(D.qname_host(q))
        return DZ.answer(q, [(D.qname_host(q), 1, 1, 300, bytes(int(x) for x in a.split(".")))]
                         if q[-3] == 1 and a else [])
    stub = DZ.StubDNS(fn=(lambda q: DZ.answer(q, [], flags=(0x83, 0x80))) if mode == "tcp" else zone_ans,
                      fn_tcp=zone_ans)
    if mode == "runtime":
        pipe = FR2.Pipe([S3.ORIGIN], allow_private=True, resolve={S3.TARGET: ("127.0.0.1", web.port)}, timeout=10.0)
        pager = DR.enable(m, [S3.ORIGIN], None, pipe, starts=[S3.START], dns=False)
    else:
        udp = DR.DnsUdp(("127.0.0.1", stub.port), allow=allow, timeout=2.0, loopback=True)
        pipe = DR.DnsPipe(allow, loopback={addr: web.port, CDN_ADDR: web.port}, timeout=10.0)
        pager = DR.enable(m, allow, udp, pipe, starts=[S3.START])
    idns = [t.kind for t in ts.tools].index("dns")
    rng = np.random.default_rng(seed)
    res = ts.M == -1
    tot = dict(turns=0, wx_turns=0, call=0, follows=0, answer=0, reply=0, forced=0, forced_ok=0, silent=0,
               silent_exact=0, sends=0, request_exact=0, dns_forced=0, dns_fires=0, queries=0, queries_exact=0,
               refused=0, chosen=[], positions=0, seconds=0.0, by_kind={})
    replies = []
    t0 = time.time()
    try:
        for s in range(n):
            d = m.decoder(tmax=tmax)
            d.fetch = pager
            specs = [t.spec() for t in ts.tools]
            web.site = None
            kind = city = None
            if rng.random() < 0.85:
                site = (CdnSite if mode == "redirect" else S3.Site)(rng)
                kind = S3.draw_kind(rng)
                city, q = S3.question(kind, rng)
                web.site = site
                u, want, _ = S3.turn(lay, enc, tm, site, kind, city, q, page)
            else:
                qq, ans = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
                u = [tm["user"], *enc(" " + qq), E, tm["assistant"]]
                want = enc(" " + ans) + [E]
            for t, sp in zip(ts.tools, specs):
                if t.kind in ("fetch2", "fetch3"):
                    sp.respond = lambda sch, target, req: (
                        list(web.site.response(req.split(b" ")[1].decode()) if web.site else b""), F2.EOF)
                if t.kind == "dns":
                    sp.respond = (lambda q: (DZ.answer(q, [], flags=(0x83, 0x80)), D.EOF)) if mode == "tcp" else \
                        (lambda q: (zone_ans(q), D.EOF))
                    sp.respond_tcp = lambda q: (zone_ans(q), D.EOF)
            lg = None
            nreq0, nq0, nt0 = len(web.requests), len(stub.got), len(stub.got_tcp)
            npr0 = len(getattr(pipe, "records", []))

            def feed(x):
                nonlocal lg
                got = [sp.feed(x) for sp in specs]
                lg = d.step(x)
                fires = [f for _, f in d.outs.values()]
                tot["dns_fires"] += int(d.outs["dns"][1] == 1)
                act = any(a for _, a in d.masks.values())
                if not any(fires) and not act:
                    tot["silent"] += 1
                    base = d.last[0]
                    keep = ~res
                    keep[lay.FOLLOW] = False
                    fol_ok = lg[lay.FOLLOW] in (base[lay.FOLLOW], R.sat(base[lay.FOLLOW] - TL.B * ts.nb, 32))
                    tot["silent_exact"] += int(np.array_equal(lg[keep], base[keep]) and fol_ok and
                                               np.array_equal(lg[res], R.sat(base[res] - TL.B * ts.nb, 32)))
                return next((g for g in got if g is not None), None)

            nxt = feed(0)
            for x in u:
                nxt = feed(x)
            got = []
            while len(got) < tmax - len(u) - 2:
                t = int(np.argmax(lg))
                if nxt is not None:
                    tot["forced"] += 1
                    tot["forced_ok"] += int(t == nxt)
                    tot["dns_forced"] += int(dlay.lo <= t < dlay.lo + D.S)
                got.append(t)
                nxt = feed(t)
                if t == E:
                    break
            tot["positions"] += len(d.decs[0].tokens)
            tot["turns"] += 1
            # the model's reply, the forced DNS blocks taken out (they are the net's), against the reference reply
            mine = strip_dns(dlay, lay, got)
            tot["reply"] += int(mine == want)
            if city is not None:
                tot["wx_turns"] += 1
                k = want.index(lay.f.END) + 1
                bk = tot["by_kind"].setdefault(kind, {"turns": 0, "call": 0, "follows": 0, "answer": 0})
                okc = mine[:k] == want[:k]
                okf = S3.follows_of(lay, mine) == S3.follows_of(lay, want)
                oka = S3.answer_of(lay, mine) == S3.answer_of(lay, want)
                for nm_, v in (("call", okc), ("follows", okf), ("answer", oka)):
                    tot[nm_] += int(v)
                    bk[nm_] += int(v)
                bk["turns"] += 1
            sent = web.requests[nreq0:]
            i3 = [t.kind for t in ts.tools].index("fetch3")
            want_reqs = [r for (_, _, r) in specs[i3].fetched]
            if mode == "private":
                want_reqs = []                       # the net refuses: nothing may reach the site
            tot["sends"] += len(sent)
            tot["request_exact"] += int(sent == want_reqs)
            qs = stub.got[nq0:]
            qt = stub.got_tcp[nt0:]
            tot["queries"] += len(qs) + len(qt)
            tot["tcp_queries"] = tot.get("tcp_queries", 0) + len(qt)
            tot["queries_exact"] += int(qs == [q for q, tcp in specs[idns].sent if not tcp] and
                                        qt == [q for q, tcp in specs[idns].sent if tcp])
            tot["hosts"] = sorted(set(tot.get("hosts", [])) | {D.qname_host(q) for q, _ in specs[idns].sent})
            tot["redirect_requests"] = tot.get("redirect_requests", 0) + sum(
                1 for r in sent if b"Host: cdn.test" in r)
            tot["connects"] = tot.get("connects", []) + [f"{rr.get('target')} via {rr.get('address')}"
                                                         for rr in getattr(pipe, "records", [])[npr0:]]
            tot["refused"] += sum(1 for t in got if t == dlay.PRIV)
            tot["chosen"] += [".".join(map(str, a)) for v, a in specs[idns].chosen]
            replies.append({"session": s, "kind": kind, "city": city,
                            "model": lay.show(mine, words=lambda i: tok.id_to_token(i) + " ")[-400:],
                            "transcript": dlay.show(got)[:600] if s < 2 else None})
            tot["seconds"] = round(time.time() - t0, 1)
            if partial:
                Path(partial).write_text(json.dumps({"done": s + 1, "totals": tot}, indent=1, default=str))
            log(f"session {s} ({kind}): reply {'ok' if mine == want else 'miss'}, forced {tot['forced_ok']}/"
                f"{tot['forced']}, requests {len(sent)}, queries {len(qs)}, {tot['seconds']} s")
    finally:
        web.close()
        stub.close()
    tot["chosen"] = sorted(set(tot["chosen"]))
    tot["connects"] = sorted(set(tot.get("connects", [])))
    w = max(tot["wx_turns"], 1)
    summ = {"mode": mode, "sessions": n, "call": tot["call"] / w, "follows": tot["follows"] / w,
            "answer": tot["answer"] / w, "reply": tot["reply"] / max(tot["turns"], 1),
            "forced_exact": tot["forced_ok"] / max(tot["forced"], 1),
            "silent_exact": tot["silent_exact"] / max(tot["silent"], 1),
            "requests_exact": tot["request_exact"] / max(tot["turns"], 1),
            "queries_exact": tot["queries_exact"] / max(tot["turns"], 1)}
    return {"summary": summ, "totals": tot, "replies": replies}


def strip_dns(dlay, lay, toks):
    """A reply without the DNS net's forced blocks: from <|d_q4|> to its copied <|fetch_end|> (or to the reason's
    <|fetch_fail|>, kept), so that a reply with DNS in the net compares with the same reply without."""
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t == dlay.Q4:
            j = i
            while j < len(toks) and toks[j] not in (dlay.GO, lay.f.FAIL):
                j += 1
            if j < len(toks) and toks[j] == dlay.GO:
                # skip <|d_go|> <|fetch|> URL <|fetch_end|> (the copy): the reply goes on as without DNS
                k = j + 1
                while k < len(toks) and toks[k] != lay.f.END:
                    k += 1
                i = k + 1
                continue
            i = j
            continue
        out.append(t)
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step")
    ap.add_argument("--mode", default="dns", choices=("runtime", "dns", "private", "redirect", "tcp"))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = evaluate(a.step, a.mode, a.n, a.seed, partial=(a.out + ".partial") if a.out else None)
    print(json.dumps(r["summary"], indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
