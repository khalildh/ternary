"""Teaching the toy model to browse with fetch v3 (docs/tfs_fetch3.md "The toy run"): a small weather site served on
loopback, SFT data in which the assistant answers by fetching the site's start point and following one or two links,
and the evaluation through the real runtime (tfs/fetch3_rt.py: v2's pipe to a local HTTP/1.1 server, the paging).

The site (one per session: its paths and its weather are random, so neither can be remembered):

    https://wx.test/              the start point: <h1>weather</h1>, the first six cities (relative links
                                  c/KEY/CITY, one of them through /go/KEY/CITY, a 302 to the city), and "list"
                                  (root-relative /more/KEY2): the index's second page
    /more/KEY2                    the other six cities, absolute links https://wx.test/c/KEY/CITY
    /c/KEY/CITY                   "<h1>CITY</h1><p>CITY is SKY and TEMP .</p>", for the first six a link "night"
                                  (relative CITY/night)
    /c/KEY/CITY/night             "<p>CITY is SKY and TEMP .</p>" (the night's weather)

    <|user|> what is the weather in rome ? <|end|>
    <|assistant|> <|fetch|> https://wx.test/ <|fetch_end|> [request, head, the index: .. [2]rome ..]
        <|follow|> <|ln_2|> [<|fetch|> https://wx.test/c/q4/rome <|fetch_end|> request, head, page]
        the web says rome is rainy and cold . <|end|>

Questions: a city of the first page (one follow), of the second (two: "list", then the city), a city's night (two:
the city, then "night"). Bracketed tokens are forced by the net (mask 0).

    uv run python -m tfs.fetch3_sft data --step MERGED_STEP --out DATA --sessions 6000 [--fs FS_DATA]
    uv run python -m tfs.fetch3_sft score STEP --n 150 [--no-tools] [--no-mask]

Python: Hugging Face tokenizers, sockets for the local server, and the reference decoder.
"""

import argparse
import json
import shutil
import socket
import threading
from pathlib import Path

import numpy as np

from tern import intref as R

from . import fetch as F
from . import fetch2 as F2
from . import fetch3 as F3
from . import fetch_sft as FS
from . import sft
from . import tools as TL

ORIGIN = "https://wx.test"
START = ORIGIN + "/"
TARGET = "wx.test:443"
CITIES = FS.CITIES
PAGE1, PAGE2 = CITIES[:6], CITIES[6:]
KINDS = (("day1", 0.45), ("day2", 0.3), ("night", 0.25))
KEYCH = "abcdefghijklmnopqrstuvwxyz0123456789"


def key(rng):
    return "".join(KEYCH[int(i)] for i in rng.integers(0, len(KEYCH), 2))


class Site:
    """One session's site: paths and weather drawn from rng."""

    def __init__(self, rng):
        self.k, self.k2 = key(rng), key(rng)
        self.day = {c: FS.weather(rng) for c in CITIES}
        self.night = {c: FS.weather(rng) for c in PAGE1}
        self.redir = PAGE1[int(rng.integers(len(PAGE1)))]

    def index(self):
        li = []
        for c in PAGE1:
            h = f"/go/{self.k}/{c}" if c == self.redir else f"c/{self.k}/{c}"
            li.append(f'<li><a href="{h}">{c}</a>')
        return ("<!doctype html><title>weather</title><h1>weather</h1><ul>" + "".join(li) +
                f"<li><a href='/more/{self.k2}'>list</a></ul>")

    def more(self):
        return "<h1>weather</h1><ul>" + "".join(f'<li><a href="{ORIGIN}/c/{self.k}/{c}">{c}</a>' for c in PAGE2) + \
            "</ul>"

    def city(self, c):
        s = f"<h1>{c}</h1><p>{FS.page_text(c, self.day[c])}</p>"
        return s + (f'<a href="{c}/night">night</a>' if c in PAGE1 else "")

    def night_page(self, c):
        return f"<p>{FS.page_text(c, self.night[c])}</p>"

    def response(self, path):
        body = None
        if path == "/":
            body = self.index()
        elif path == f"/more/{self.k2}":
            body = self.more()
        else:
            parts = path.strip("/").split("/")
            if len(parts) == 3 and parts[0] == "go" and parts[1] == self.k and parts[2] in CITIES:
                return (f"HTTP/1.1 302 Found\r\nLocation: {ORIGIN}/c/{self.k}/{parts[2]}\r\n"
                        "Content-Length: 0\r\n\r\n").encode()
            if len(parts) >= 3 and parts[0] == "c" and parts[1] == self.k and parts[2] in CITIES:
                if len(parts) == 3:
                    body = self.city(parts[2])
                elif len(parts) == 4 and parts[3] == "night" and parts[2] in PAGE1:
                    body = self.night_page(parts[2])
        if body is None:
            return b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"
        b = body.encode()
        return b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(b) + b


def draw_kind(rng):
    r, acc = rng.random(), 0.0
    for k, p in KINDS:
        acc += p
        if r < acc:
            return k
    return KINDS[-1][0]


def question(kind, rng):
    city = (PAGE1 if kind in ("day1", "night") else PAGE2)[int(rng.integers(6))]
    q = f" what is the night weather in {city} ?" if kind == "night" else f" what is the weather in {city} ?"
    return city, q


def link_of(sp, text):
    """The number of the link whose text (the next word on the page) is `text`, on the spec's current page."""
    lay = sp.lay
    h = sp.last("hend")
    for q in range(h + 1, len(sp.toks)):
        t = sp.toks[q]
        if t in lay.ln_of:
            j = q + 1
            while j < len(sp.toks) and sp.toks[j] not in lay.word_of and j < q + 40:
                j += 1
            if j < len(sp.toks) and lay.word_of[sp.toks[j]] == text:
                return lay.ln_of[t]
    raise KeyError(text)


def turn(lay, enc, tm, site, kind, city, q, page=F3.PAGE):
    """(user ids, reply ids, reply mask): the spec forces every response from the site's bytes."""
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    user = [U, *enc(q), E, A]
    sp = F3.Spec(lay, [ORIGIN], lambda sch, target, req: (list(site.response(req.split(b" ")[1].decode())), F2.EOF),
                 page)
    for t in [0, *user]:
        sp.feed(t)
    reply, mask = [], []

    def model(ts):
        for t in ts:
            nxt = sp.feed(t)
            reply.append(t)
            mask.append(1)
            while nxt is not None:
                reply.append(nxt)
                mask.append(0)
                nxt = sp.feed(nxt)
    model(lay.f.call(START))
    hops = {"day1": [city], "day2": ["list", city], "night": [city, "night"]}[kind]
    for text in hops:
        model([lay.FOLLOW, lay.LN[link_of(sp, text) - 1]])
    if reply[-1] != lay.f.DONE:
        tail = enc(f" i could not get the weather in {city} .")
    else:
        w = site.night[city] if kind == "night" else site.day[city]
        tail = enc(" the web says " + FS.page_text(city, w))
    model(tail + [E])
    return user, reply, mask


def session(rng, lay, enc, tm, page=F3.PAGE):
    if rng.random() < 0.85:
        site = Site(rng)
        kind = draw_kind(rng)
        city, q = question(kind, rng)
        u, r, m = turn(lay, enc, tm, site, kind, city, q, page)
    else:
        qq, a = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
        u = [tm["user"], *enc(" " + qq), tm["end"], tm["assistant"]]
        r = enc(" " + a) + [tm["end"]]
        m = [1] * len(r)
    return [0] + u + r, [0] + [0] * len(u) + m


def layout_of(step):
    m = json.loads((Path(step) / "tools.json").read_text())
    e = next(t for t in m["tools"] if t["kind"] == "fetch3")
    return F3.Layout(e["lo"], e["fetch2_lo"], e["fetch_lo"], [tuple(x) for x in e["words"]]), e.get("page", F3.PAGE)


def build(step, out, sessions, valid, fs=None, fs_share=0.2, T=1536, B=3, steps=600, seed=0):
    """DATA/train.bin (+ .mask.bin) = the fetch3 sessions then the filesystem's SFT sessions (fs: its data dir, the
    same ids), DATA/starts.npy: steps x B window starts, each at a session's start (a share fs_share of them in the
    filesystem's data), so that every window holds a whole session (T >= the longest)."""
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = FS._tok(tj)
    lay, page = layout_of(step)
    tm = sft.template(tok)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    stats = {}
    for split, n in (("train", sessions), ("valid", valid)):
        ids, mask, starts, lens = [], [], [], []
        for _ in range(n):
            a, m = session(rng, lay, enc, tm, page)
            starts.append(len(ids))
            lens.append(len(a))
            ids += a
            mask += m
        n3 = len(ids)
        fs_starts = []
        if fs is not None:
            fb = np.fromfile(Path(fs) / f"{split}.bin", np.uint16)
            fm = np.fromfile(Path(fs) / f"{split}.mask.bin", np.uint8)
            fs_starts = [n3 + int(i) for i in np.nonzero(fb == 0)[0]]
            ids += fb.tolist()
            mask += fm.tolist()
        np.asarray(ids, np.uint16).tofile(out / f"{split}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        stats[split] = {"sessions": n, "tokens": n3, "trained": int(np.sum(mask[:n3])), "max_len": max(lens),
                        "mean_len": round(float(np.mean(lens)), 1), "fs_tokens": len(ids) - n3}
        if split == "train":
            ok3 = [s for s in starts if s + T + 1 <= len(ids)]
            okf = [s for s in fs_starts if s + T + 1 <= len(ids)]
            picks = []
            for _ in range(steps * B):
                src = okf if (okf and rng.random() < fs_share) else ok3
                picks.append(src[int(rng.integers(len(src)))])
            np.save(out / "starts.npy", np.asarray(picks, np.int64))
            stats["starts"] = {"windows": len(picks), "T": T, "B": B, "steps": steps, "fs_share": fs_share}
    shutil.copyfile(tj, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps({"kind": "fetch3-sft", "lo": lay.lo3, **stats}, indent=1))
    return stats


class Web:
    """The site on a raw socket: reads a request head, answers with the current session's Site, closes. Every
    request's bytes are kept (`requests`)."""

    def __init__(self):
        self.site, self.requests = None, []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        self.stop = False
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while not self.stop:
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
                    parts = data.split(b" ")
                    path = parts[1].decode() if len(parts) > 1 else "/"
                    c.sendall(self.site.response(path) if self.site else b"")
                except OSError:
                    pass

    def close(self):
        self.stop = True
        self.sock.close()


def evaluate(step, n=100, use_tools=True, mask=True, seed=12345, tmax=2048, partial=None):
    """Held-out sessions, greedy, through the runtime (v2's Pipe with the tests' loopback mapping of wx.test:443 to
    the local server). mask: the navigation mask on (start point https://wx.test/). partial: a path where the
    totals so far are written after every session (a long run that is stopped keeps them)."""
    from . import fetch2_rt as FR2
    from . import fetch3_rt as FR3
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = FS._tok(tj)
    m = ToolModel(step)
    ts = m.tools
    lay = ts.get("fetch3").lay
    page = ts.get("fetch3").page
    tm = sft.template(tok)
    E = tm["end"]
    web = Web()
    pipe = FR2.Pipe([ORIGIN], allow_private=True, resolve={TARGET: ("127.0.0.1", web.port)}, timeout=10.0)
    pager = FR3.enable(m, [ORIGIN], pipe, starts=[START] if mask else []) if use_tools else None
    i3 = [t.kind for t in ts.tools].index("fetch3")
    others = [i for i, t in enumerate(ts.tools) if t.kind in ("fetch", "fetch2")]
    rng = np.random.default_rng(seed)
    res = ts.M == -1
    samples, misses = [], []
    tot = dict(turns=0, wx_turns=0, call=0, follows=0, answer=0, reply=0, forced=0, forced_ok=0, silent=0,
               silent_exact=0, sends=0, request_exact=0, v2_only=0, masked=0, masked_ok=0, by_kind={})
    try:
        for s in range(n):
            d = m.decoder(tmax=tmax)
            d.fetch = pager
            specs = [t.spec() for t in ts.tools]
            web.site = None
            kind = city = None
            if rng.random() < 0.85:
                site = Site(rng)
                kind = draw_kind(rng)
                city, q = question(kind, rng)
                web.site = site
                u, want, _ = turn(lay, enc, tm, site, kind, city, q, page)
            else:
                qq, ans = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
                u = [tm["user"], *enc(" " + qq), E, tm["assistant"]]
                want = enc(" " + ans) + [E]
            for t, sp in zip(ts.tools, specs):
                if t.kind in ("fetch2", "fetch3"):
                    sp.respond = lambda sch, target, req: (
                        list(web.site.response(req.split(b" ")[1].decode()) if web.site else b""), F2.EOF)
            lg = None
            nreq0 = len(web.requests)

            def feed(x):
                nonlocal lg
                got = [sp.feed(x) for sp in specs]
                lg = d.step(x)
                fires = [f for _, f in d.outs.values()]
                if use_tools:
                    act = any(a for _, a in d.masks.values())
                    if not any(fires) and not act:
                        # no tool fires, the mask inactive: every base and model-written token keeps the base logit
                        # (the mask may deny <|follow|> while the page has no link), the reserved ones B nb lower
                        tot["silent"] += 1
                        base = d.last[0]
                        keep = ~res
                        keep[lay.FOLLOW] = False
                        fol_ok = lg[lay.FOLLOW] in (base[lay.FOLLOW], R.sat(base[lay.FOLLOW] - TL.B * ts.nb, 32))
                        tot["silent_exact"] += int(np.array_equal(lg[keep], base[keep]) and fol_ok and
                                                   np.array_equal(lg[res], R.sat(base[res] - TL.B * ts.nb, 32)))
                    raw = list(d.outs.values())
                    tot["v2_only"] += int(any(raw[i][1] for i in others) and not raw[i3][1])
                return next((g for g in got if g is not None), None)

            nxt = feed(0)
            for x in u:
                nxt = feed(x)
            got = []
            while len(got) < tmax - len(u) - 2:
                logits = lg if use_tools else d.last[0]
                t = int(np.argmax(logits))
                if nxt is not None and use_tools:
                    tot["forced"] += 1
                    tot["forced_ok"] += int(t == nxt)
                elif use_tools and d.masks:
                    al = ts.allowed([d.masks.get(tt.kind) for tt in ts.tools])
                    if al is not None:
                        tot["masked"] += 1
                        tot["masked_ok"] += int(al[t])
                got.append(t)
                nxt = feed(t)
                if t == E:
                    break
            tot["turns"] += 1
            tot["reply"] += int(got == want)
            show = lambda ids: lay.show(ids, words=lambda i: tok.id_to_token(i) + " ")  # noqa: E731
            if got != want and len(misses) < 10:
                misses.append({"kind": kind, "got": show(model_part(lay, got)), "want": show(model_part(lay, want))})
            if city is not None:
                tot["wx_turns"] += 1
                k = want.index(lay.f.END) + 1
                bk = tot["by_kind"].setdefault(kind, {"turns": 0, "call": 0, "follows": 0, "answer": 0})
                okc = got[:k] == want[:k]
                okf = follows_of(lay, got) == follows_of(lay, want)
                oka = answer_of(lay, got) == answer_of(lay, want)
                for nm_, v in (("call", okc), ("follows", okf), ("answer", oka)):
                    tot[nm_] += int(v)
                    bk[nm_] += int(v)
                bk["turns"] += 1
            sent = web.requests[nreq0:]
            want_reqs = [r for (_, _, r) in specs[i3].fetched]
            tot["sends"] += len(sent)
            tot["request_exact"] += int(sent == want_reqs)
            if partial:
                Path(partial).write_text(json.dumps({"done": s + 1, "totals": tot, "misses": misses}, indent=1))
            if len(samples) < 2 and city is not None:
                samples.append(show(d.decs[0].tokens))
    finally:
        web.close()
    w = max(tot["wx_turns"], 1)
    summ = {"call": tot["call"] / w, "follows": tot["follows"] / w, "answer": tot["answer"] / w,
            "reply": tot["reply"] / max(tot["turns"], 1),
            "forced_exact": tot["forced_ok"] / max(tot["forced"], 1) if use_tools else None,
            "silent_exact": tot["silent_exact"] / max(tot["silent"], 1) if use_tools else None,
            "masked_allowed": tot["masked_ok"] / max(tot["masked"], 1) if use_tools and mask else None,
            "sessions": n, "tools": use_tools, "mask": mask}
    return {"summary": summ, "totals": tot, "samples": samples, "misses": misses}


def model_part(lay, reply):
    """The tokens the model wrote: the call, the follows and the answer (forced blocks dropped)."""
    out, skip = [], False
    for t in reply:
        if t in (lay.f.FETCH,) and out and out[-1] in lay.ln_of:
            skip = True
        if not skip:
            out.append(t)
        if t in (lay.f.END,) and not skip:
            skip = True
        if t in (lay.f.DONE, lay.f.FAIL, lay.f.CUT, lay.f.ERR, lay.f.DENY):
            skip = False
    return out


def follows_of(lay, reply):
    return [lay.ln_of.get(reply[i + 1]) for i, t in enumerate(reply[:-1]) if t == lay.FOLLOW]


def answer_of(lay, reply):
    ends = {lay.f.DONE, lay.f.FAIL, lay.f.CUT, lay.f.ERR, lay.f.DENY}
    i = max((j for j, t in enumerate(reply) if t in ends), default=-1)
    return tuple(reply[i + 1:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("data")
    a1.add_argument("--step", required=True, help="the merged step (tools.json: fetch3's layout; its tokenizer)")
    a1.add_argument("--out", required=True)
    a1.add_argument("--sessions", type=int, default=6000)
    a1.add_argument("--valid", type=int, default=200)
    a1.add_argument("--fs", default=None, help="the filesystem's SFT data dir (mixed in, windows by starts.npy)")
    a1.add_argument("--fs-share", type=float, default=0.2)
    a1.add_argument("--T", type=int, default=1536)
    a1.add_argument("--B", type=int, default=3)
    a1.add_argument("--steps", type=int, default=600)
    a2 = sub.add_parser("score")
    a2.add_argument("step")
    a2.add_argument("--n", type=int, default=100)
    a2.add_argument("--no-tools", action="store_true")
    a2.add_argument("--no-mask", action="store_true")
    a2.add_argument("--seed", type=int, default=12345)
    a2.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "data":
        print(json.dumps(build(a.step, a.out, a.sessions, a.valid, a.fs, a.fs_share, a.T, a.B, a.steps)))
    else:
        r = evaluate(a.step, a.n, not a.no_tools, not a.no_mask, seed=a.seed,
                     partial=a.out + ".partial" if a.out else None)
        print(json.dumps(r, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
