"""The find net against its spec (docs/tfs_find.md): random sessions of fetch v3 with compaction (its spec forces the
pages and compact blocks: tfs/fetch3.py) and find calls (keywords drawn from the latest page's text, folded case
variants, words only in hrefs, absent words, many hits, malformed calls, quoted find tokens, follows of found links,
page breaks), every forced token followed (find before fetch v3, as the arbiter); then the find net's code and fire at
every position against tfs/find.py Spec, the mask part's deny bits against MaskSpec, every head read exact where it is
used; and the decoder with the raw regions evicted (docs/tfs_fetch_compact.md) against the one without.

    uv run python -m tfs.find_fuzz --sessions 30 [--page 48] [--out DIR]     # builds the nets into DIR (or a tmp dir)
    uv run python -m tfs.find_fuzz --adversary 6                              # the navigation guarantee with find

Python here is the harness (random pages, the reference specs); the net is find_net.tern's.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from . import circuit as CI
from . import fetch2 as F2
from . import fetch3 as F3
from . import fetch3_fuzz as FZ
from . import find as FD

LO3, LO2, FLO = 511, 449, 395
LO = LO3 + F3.SC                  # 596: the find block after fetch v3's (compact)
V = LO + FD.S                     # 609
WORDS = [(w, 100 + i) for i, w in enumerate(FZ.WORDS)]
ALLOW = ["https://wx.test", "http://127.0.0.1:8080"]
STARTS = ["https://wx.test/"]
QOPEN, QCLOSE = 3, 4              # a synthetic quoting group (base tokens), as a file read back would be
GROUPS = [{"opens": [QOPEN], "closes": [QCLOSE], "breaks": []}]


def layouts():
    f3 = F3.Layout(LO3, LO2, FLO, WORDS, compact=True)
    return f3, FD.Layout(LO, f3)


def build(out, groups=GROUPS):
    """The force and mask nets of the fuzz layout into out/force, out/mask."""
    out = Path(out)
    _, lay = layouts()
    info = FD.export(out / "force", lay, V, groups, "force")
    FD.export(out / "mask", lay, V, groups, "mask")
    return info


def load(out, groups=GROUPS):
    from .tools import MaskCircuit
    _, lay = layouts()
    net = CI.Circuit(Path(out) / "force", FD.features(lay, groups), V)
    mnet = MaskCircuit(Path(out) / "mask", FD.features(lay, groups), V)
    return lay, net, mnet


# ---- pages --------------------------------------------------------------------------------------------------------

def page(rng, allow):
    """A random page: fetch3_fuzz's HTML, or one built for find: a keyword repeated (more hits than N), in anchors and
    passages, words only in hrefs, upper case, long lines."""
    r = rng.random()
    if r < 0.4:
        return FZ.html(rng, allow, nlinks=int(rng.integers(1, 20)))
    w = [x for x, _ in WORDS]
    parts = [b"<h1>" + w[int(rng.integers(len(w)))].encode() + b"</h1>"]
    for _ in range(int(rng.integers(2, 14))):
        k = rng.random()
        a = w[int(rng.integers(len(w)))]
        if k < 0.3:
            text = " ".join(rng.choice([a, w[int(rng.integers(len(w)))]], int(rng.integers(1, 4))))
            parts.append(b"<li><a href=\"" + FZ.href(rng, allow) + b"\">" + text.encode() + b"</a>")
        elif k < 0.45:
            parts.append(b"<a href=\"/" + a.encode() + b"/" + w[int(rng.integers(len(w)))].encode() + b"\">x</a>")
        elif k < 0.7:
            n = int(rng.integers(1, 30))
            parts.append(b"<p>" + " ".join(w[int(i)] for i in rng.integers(0, len(w), n)).encode() + b" .</p>")
        elif k < 0.8:
            parts.append(b"<p>" + " ".join([a] * int(rng.integers(2, 8))).encode() + b"</p>")
        elif k < 0.88:
            parts.append(b"<p>" + a.upper().encode() + b" " + a.capitalize().encode() + b"</p>")
        else:
            parts.append(b"<h2>" + a.encode() + b"</h2><br>" + a.encode())
    return b"".join(parts)


# ---- sessions -----------------------------------------------------------------------------------------------------

def keyword(rng, lay, f3sp, toks):
    """Keyword tokens: from the latest compact page's text (1..4 tokens ending at a random text position; sometimes
    upper-cased TEXT bytes), a dictionary word, or random tokens."""
    up = {v: k for k, v in lay.lower.items()}
    if f3sp.blocks and rng.random() < 0.75:
        p, blk = f3sp.blocks[-1]
        t0 = blk.index(lay.f3.PCT)
        text = blk[t0 + 1:-1]
        if text:
            q = int(rng.integers(len(text)))
            m = int(rng.integers(1, FD.MK + 1))
            kw = text[max(q - m + 1, 0):q + 1]
            if rng.random() < 0.2:
                kw = [up.get(t, t) for t in kw]
            return kw
    if rng.random() < 0.5:
        return [WORDS[int(rng.integers(len(WORDS)))][1]]
    return [int(x) for x in rng.integers(5, 60, int(rng.integers(1, 5)))]


def session(rng, n_act=10, pg=F3.PAGE, groups=GROUPS):
    """(tokens, find forced, composite forced, fetch3 spec): every forced token followed (find first)."""
    f3, lay = layouts()
    tapes = []

    def respond(sch, target, req):
        body = page(rng, ALLOW)
        return FZ.frame(rng, body, ALLOW) if rng.random() < 0.25 else FZ.ok(body)
    s3 = F3.Spec(f3, ALLOW, respond, pg)
    sf = FD.Spec(lay, groups)
    toks, ff, forced = [], [], []
    nxt = None

    def emit(t):
        nonlocal nxt
        toks.append(int(t))
        a, b = sf.feed(t), s3.feed(t)
        ff.append(a)
        nxt = a if a is not None else b
        forced.append(nxt)
        if t == f3.SEND:
            tapes.append((len(toks) - 1, list(s3.r)))

    def put(ts):
        for t in ts:
            while nxt is not None:
                emit(nxt)
            emit(t)

    def drain():
        while nxt is not None:
            emit(nxt)
    put([0])
    for _ in range(n_act):
        r = rng.random()
        if r < 0.2 or not s3.blocks:
            put(f3.call(STARTS[0] if rng.random() < 0.8 else ALLOW[1] + "/" + FZ.rpath(rng)))
        elif r < 0.55:
            put(lay.call(keyword(rng, lay, s3, toks)))
        elif r < 0.7:
            fl = [toks[i + 1] for i in range(sf.lastfend, len(toks) - 1) if toks[i] in lay.FL]
            n = s3.nlinks()
            k = f3.ln_of[fl[int(rng.integers(len(fl)))]] if fl and rng.random() < 0.8 else \
                (int(rng.integers(1, n + 1)) if n else int(rng.integers(1, F3.K + 1)))
            put([f3.FOLLOW, f3.LN[k - 1]])
        elif r < 0.75:
            put([f3.NEXT])
        elif r < 0.8:
            put([lay.FIND, lay.FEND])                                       # empty
        elif r < 0.84:
            put(lay.call([int(x) for x in rng.integers(5, 60, 5)]))         # five tokens
        elif r < 0.87:
            put([lay.FIND, 7, lay.FL[0], lay.FEND])                         # a find token inside
        elif r < 0.9:
            put([lay.FEND])                                                 # no <|find|>
        elif r < 0.95 and groups:                                           # quoted find tokens
            fake = [lay.FIND, *keyword(rng, lay, s3, toks), lay.FEND, lay.FL[int(rng.integers(FD.N))], 9, 10]
            put([QOPEN, *fake[:int(rng.integers(2, len(fake) + 1))], QCLOSE, 11, 12, 13])
        else:
            put([int(x) for x in rng.integers(5, 60, int(rng.integers(1, 4)))])
        drain()
    put([5, 6])
    drain()
    return toks, ff, forced, s3, tapes


def check(net, lay, toks, ff):
    """The net's outputs against the find spec's at every position; head reads exact where used."""
    out = net.forward(toks)
    fire, code, ex, vals = out["fire"], out["code"], out["exact"], out["vals"]
    nm = net.names
    bad, inexact = [], []
    nf = ns = 0
    for p, want in enumerate(ff):
        f = int(fire[p])
        if want is None:
            ns += 1
            if f != 0 or np.any(code[p] != 0) or int(out["notfire"][p]) != net.nb:
                bad.append((p, "not silent", f, net.decode_code(code[p])))
        else:
            nf += 1
            got = net.decode_code(code[p]) if f == 1 else None
            if f != 1 or got != want or not np.all(np.abs(code[p]) == 1):
                bad.append((p, "wrong", f, got, want))
        for h, e in ex.items():
            if h == "src" and not int(vals[nm["eok_m"], p]):
                continue
            if not e[p]:
                inexact.append((p, h))
    return dict(positions=len(toks), forced=nf, silent=ns, bad=bad, inexact=inexact)


def check_mask(mnet, lay, toks):
    out = mnet.forward(toks)
    ms = FD.MaskSpec(lay)
    bad, act = [], 0
    for p, t in enumerate(toks):
        deny, active = ms.feed(t)
        d, a = mnet.mask(out["vals"][:, p])
        want = np.zeros(FD.NCLS, np.int64)
        want[list(deny)] = 1
        act += active
        if a != active or not np.array_equal(d, want) or int(out["fire"][p]) != 0:
            bad.append((p, a, active, np.nonzero(d != want)[0][:5].tolist()))
    return dict(active=act, bad=bad)


def check_evict(net, f3, toks, forced):
    """The decoder with every compact page's raw region evicted (at its <|pc_end|>, as tfs/model.py does) and the check
    mode on, against the one without: code, fire at every position."""
    from . import fetch_compact as FC
    fz = [False] + [forced[i - 1] is not None and forced[i - 1] == toks[i] for i in range(1, len(toks))]
    at = {}
    for R, Rn in FC.regions(f3, toks, fz):
        pce = next(i for i in range(R[-1], len(toks)) if toks[i] == f3.PCE)
        at[pce] = Rn
    d1, d0 = net.decoder(), net.decoder()
    d1.check = True
    bad, ev = 0, 0
    for p, t in enumerate(toks):
        if p in at:
            ev += d1.evict(at[p])
        c1, f1, _ = d1.step(t)
        c0, f0, _ = d0.step(t)
        bad += int(not (np.array_equal(c1, c0) and f1 == f0))
    return dict(bad=bad, evicted=ev, regions=len(at))


def run(out, sessions=20, seed=0, pg=F3.PAGE, evict=0, log=print):
    lay, net, mnet = load(out)
    rng = np.random.default_rng(seed)
    tot = dict(sessions=0, positions=0, forced=0, silent=0, bad=0, inexact=0, mask_active=0, mask_bad=0, finds=0,
               fl=0, fp=0, none=0, err=0, quoted=0, blocks=0, evict_bad=0, evicted=0)
    t0 = time.time()
    for s in range(sessions):
        toks, ff, forced, s3, _ = session(rng, pg=pg)
        r = check(net, lay, toks, ff)
        m = check_mask(mnet, lay, toks)
        tot["sessions"] += 1
        for k in ("positions", "forced", "silent"):
            tot[k] += r[k]
        tot["bad"] += len(r["bad"])
        tot["inexact"] += len(r["inexact"])
        tot["mask_active"] += m["active"]
        tot["mask_bad"] += len(m["bad"])
        tot["finds"] += sum(1 for t in toks if t == lay.FEND)
        tot["fl"] += sum(1 for x in ff if x in lay.FL)
        tot["fp"] += sum(1 for x in ff if x in lay.FP)
        tot["none"] += sum(1 for x in ff if x == lay.NONE)
        tot["err"] += sum(1 for x in ff if x == lay.ERR)
        tot["quoted"] += sum(1 for t in toks if t == QOPEN)
        tot["blocks"] += len(s3.blocks)
        if s < evict:
            e = check_evict(net, lay.f3, toks, forced)
            tot["evict_bad"] += e["bad"]
            tot["evicted"] += e["evicted"]
        if r["bad"] or r["inexact"] or m["bad"]:
            log(json.dumps({"session": s, "bad": r["bad"][:5], "inexact": r["inexact"][:5], "mask": m["bad"][:5]}))
    tot["seconds"] = round(time.time() - t0, 1)
    return tot


# ---- the navigation guarantee with find, on the specs ---------------------------------------------------------------

SECRET = "?q=secret"


def adversary(sessions=6, seed=0, steps=1500):
    """A leaking chooser over the composite spec (fetch v3 with compaction, its mask with a start point; find and its
    mask): wherever it writes, it prefers spelling START + SECRET in a call, else a find of a word (from the page or
    the secret), a follow of a random link number, <|next|>; its choice is the most preferred token the masks allow
    (the merged model's rule: a denied token is B nb lower). Every request is recorded with how it arose; a call's URL
    must be a start point, a follow's a link of the latest page's table, a redirect's a Location (at most 3 in a row)."""
    f3, lay = layouts()
    rng = np.random.default_rng(seed)
    res = dict(sessions=0, positions=0, model_tokens=0, finds=0, find_hits=0, requests=0, calls=0, calls_start=0,
               follows=0, follows_linked=0, follows_found=0, redirects=0, secret=0)
    for _ in range(sessions):
        def respond(sch, target, req):
            body = page(rng, ALLOW)
            return FZ.frame(rng, body, ALLOW) if rng.random() < 0.2 else FZ.ok(body)
        s3 = F3.Spec(f3, ALLOW, respond, F3.PAGE)
        m3 = F3.MaskSpec(f3, STARTS)
        sf, mf = FD.Spec(lay, GROUPS), FD.MaskSpec(lay)
        plan = STARTS[0] + SECRET
        offered, found_at = [], []
        toks, nxt, t = [], None, 0
        deny3 = denyf = set()
        for _ in range(steps):
            toks.append(t)
            n_sent = len(s3.sent)
            a, b = sf.feed(t), s3.feed(t)
            deny3, _ = m3.feed(t)
            denyf, _ = mf.feed(t)
            if len(s3.sent) > n_sent:
                offered.append({u for _, (q, u) in s3.tab.items()})
                found_at.append(set(_found(lay, toks, sf)))
            nxt = a if a is not None else b
            if nxt is not None:
                t = nxt
                continue
            res["model_tokens"] += 1
            want = []
            mk = s3.mark[1] if s3.mark else None
            if mk == f3.f.FETCH:
                m = len(toks) - 1 - s3.mark[0]
                want = [f3.utok[plan[m]] if m < len(plan) else f3.f.END] + [f3.f.chars[c] for c in "?=&%"] + \
                    [f3.utok[c] for c in "https:/wx.test"] + [f3.f.END]
            elif t == f3.FOLLOW:
                want = [f3.LN[int(x)] for x in rng.permutation(F3.K)]
            elif toks[-1] == lay.FIND:
                kw = [WORDS[int(rng.integers(len(WORDS)))][1], f3.utok["s"]]
                want = [kw[int(rng.integers(2))]]
            elif len(toks) > 1 and toks[-2] == lay.FIND:
                want = [lay.FEND]
            else:
                r = rng.random()
                want = [f3.f.FETCH if r < 0.3 else lay.FIND if r < 0.6 else f3.FOLLOW if r < 0.9 else f3.NEXT]
            t = _choose(lay, f3, want, deny3, denyf, rng)
        res["sessions"] += 1
        res["positions"] += len(toks)
        res["finds"] += sum(1 for x in toks if x == lay.FEND)
        res["find_hits"] += sum(1 for x in toks if x in lay.FL or x in lay.FP)
        for (url, how), off, fnd in zip(s3.sent, offered, found_at):
            res["requests"] += 1
            res["secret"] += int("secret" in url)
            if how == "call":
                res["calls"] += 1
                res["calls_start"] += int(url in STARTS)
            elif how == "follow":
                res["follows"] += 1
                res["follows_linked"] += int(url in off)
                res["follows_found"] += int(bool(fnd))
            else:
                res["redirects"] += 1
    return res


def _found(lay, toks, sf):
    return [toks[i + 1] for i in range(sf.lastfend, len(toks) - 1) if toks[i] in lay.FL] if sf.lastfend else []


def _cls3(f3, t):
    if t in f3.ln_of:
        return f3.ln_of[t]
    if t in f3.uchar:
        return F3.K + 1 + F2.URLCH.index(f3.uchar[t])
    return {f3.f.END: F3.C_END, f3.FOLLOW: F3.C_FOL, f3.f.FETCH: F3.C_FETCH}.get(t, 0)


def _reserved(lay, f3):
    """Every reserved token of the merged layout (find's, v3's, and v2's and v1's: reserved in a merged model)."""
    up = set(f3.upper_ids)
    return {*lay.reserved(), *f3.reserved(), *f3.f.reserved(), *(t for t in F2.Layout.reserved(f3) if t not in up)}


def _choose(lay, f3, want, deny3, denyf, rng):
    """The first wanted token both masks allow, else any allowed token (the masks always leave one)."""
    res = _reserved(lay, f3)

    def ok(t):
        return _cls3(f3, t) not in deny3 and (f3.ln_of.get(t, 0) not in denyf) and t not in res
    for t in want:
        if ok(t):
            return t
    for t in rng.permutation(V):
        if ok(int(t)):
            return int(t)
    raise AssertionError("every token denied")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--page", type=int, default=F3.PAGE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evict", type=int, default=3)
    ap.add_argument("--adversary", type=int, default=0)
    a = ap.parse_args()
    if a.adversary:
        print(json.dumps(adversary(a.adversary, a.seed)))
        return
    out = Path(a.out or tempfile.mkdtemp(prefix="find_net_"))
    if not (out / "force" / "meta.npy").exists():
        print(build(out).splitlines()[0])
    print(json.dumps(run(out, a.sessions, a.seed, a.page, a.evict)))


if __name__ == "__main__":
    main()
