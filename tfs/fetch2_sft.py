"""Teaching the toy model to read fetch v2's responses (docs/tfs_fetch2.md "The toy run"): SFT data in which the
assistant answers a weather question by calling the fetch tool (v1's call, unchanged), the v2 net forces the HTTP
request and parses the server's response, and the assistant restates the page; and the evaluation through the real
runtime: a local server speaking HTTP/1.1 over a socket (the same response bytes as in the data), tfs/fetch2_rt.py's
pipe, the paging.

    <|user|> what is the weather in oslo ? <|end|>
    <|assistant|> <|fetch|> https://wx.test/oslo <|fetch_end|>
        [<|h_tls|> wx.test:443 <|h_req|> GET /oslo HTTP/1.1 ... <|h_send|> ·····<|h_hend|> ··· o s l [oslo] ...
         <|fetch_done|>]  the web says oslo is rainy and cold . <|end|>

Bracketed: forced by the net (mask 0). The page's words come out of the net as the model's own tokens (the net's
dictionary), so the restatement copies them. Responses: Content-Length (most), chunked, a 302 redirect first, or a 404
(the call fails: "i could not get the weather in oslo .").

    uv run python -m tfs.fetch2_sft data --tokenizer RUN/tokenizer.json --out DATA --sessions 6000
    uv run python -m tfs.fetch2_sft score STEP --n 100 [--no-tools]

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

from . import fetch2 as F2
from . import fetch_sft as FS
from . import sft
from . import tools as TL

ORIGIN = FS.ORIGIN
TARGET = "wx.test:443"
KINDS = (("length", 0.55), ("chunked", 0.12), ("redirect", 0.08), ("missing", 0.25))


def page_html(text):
    return f"<p>{text}</p>".encode()


def response(path, pages, kind):
    """The server's bytes for GET path. pages: city -> text; kind: how the page is served."""
    city = path.strip("/").split("/")[-1]
    if kind == "redirect" and not path.startswith("/w/"):
        return f"HTTP/1.1 302 Found\r\nLocation: {ORIGIN}/w/{city}\r\nContent-Length: 0\r\n\r\n".encode()
    if city not in pages or kind == "missing":
        return b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"
    body = page_html(pages[city])
    if kind == "chunked":
        n = body.find(b" ", len(body) // 2) + 1 or len(body) // 2      # split at a space (the toy's server)
        parts = [body[:n], body[n:]]
        enc = b"".join(format(len(p), "x").encode() + b"\r\n" + p + b"\r\n" for p in parts) + b"0\r\n\r\n"
        return b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + enc
    return b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body


def draw_kind(rng):
    r, acc = rng.random(), 0.0
    for k, p in KINDS:
        acc += p
        if r < acc:
            return k
    return KINDS[0][0]


def turn(lay, enc, tm, city, text, kind):
    """(user ids, reply ids, reply mask) of a weather question: the spec forces the block, the server's bytes from
    `response`."""
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    user = [U, *enc(f" what is the weather in {city} ?"), E, A]
    call = lay.f.call(f"{ORIGIN}/{city}")
    pages = {} if text is None else {city: text}

    def respond(sch, target, req):
        path = req.split(b" ")[1].decode()
        return list(response(path, pages, kind)), F2.EOF
    sp = F2.Spec(lay, [ORIGIN], respond)
    for t in [0, *call[:-1]]:
        sp.feed(t)
    resp, nxt = [], sp.feed(call[-1])
    while nxt is not None:
        resp.append(nxt)
        nxt = sp.feed(nxt)
    if resp[-1] != lay.f.DONE:
        tail = enc(f" i could not get the weather in {city} .")
    else:
        tail = enc(" the web says " + text)
    reply = call + resp + tail + [E]
    return user, reply, [1] * len(call) + [0] * len(resp) + [1] * (len(tail) + 1)


def session(rng, lay, enc, tm):
    ids, mask = [0], [0]
    if rng.random() < 0.85:
        city = FS.CITIES[int(rng.integers(len(FS.CITIES)))]
        kind = draw_kind(rng)
        u, r, m = turn(lay, enc, tm, city, FS.page_text(city, FS.weather(rng)), kind)
    else:
        q, a = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
        u = [tm["user"], *enc(" " + q), tm["end"], tm["assistant"]]
        r = enc(" " + a) + [tm["end"]]
        m = [1] * len(r)
    return ids + u + r, mask + [0] * len(u) + m


def layout_of(tok, step):
    m = json.loads((Path(step) / "tools.json").read_text())
    e = next(t for t in m["tools"] if t["kind"] == "fetch2")
    return F2.Layout(e["lo"], e["fetch_lo"], [tuple(x) for x in e["words"]])


def build(tokenizer_path, step, out, sessions, valid, seed=0):
    tok, enc = FS._tok(tokenizer_path)
    lay, tm = layout_of(tok, step), sft.template(tok)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    stats = {}
    for split, n in (("train", sessions), ("valid", valid)):
        ids, mask = [], []
        for _ in range(n):
            a, m = session(rng, lay, enc, tm)
            ids += a
            mask += m
        np.asarray(ids, np.uint16).tofile(out / f"{split}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        stats[split] = {"sessions": n, "tokens": len(ids), "trained": int(np.sum(mask))}
    shutil.copyfile(tokenizer_path, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps({"kind": "fetch2-sft", "lo": lay.lo, **stats}, indent=1))
    return stats


class Web:
    """A local HTTP/1.1 server on a raw socket: reads a request head, answers with `response` (pages and kind are the
    current session's), closes. Every request's bytes are kept (`requests`)."""

    def __init__(self):
        self.pages, self.kind, self.requests = {}, "length", []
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
                    c.sendall(response(path, self.pages, self.kind))
                except OSError:
                    pass

    def close(self):
        self.stop = True
        self.sock.close()


def evaluate(step, n=100, use_tools=True, seed=12345):
    """Held-out one-turn sessions, greedy, through the runtime (tfs/fetch2_rt.py Pipe, the tests' loopback mapping of
    wx.test:443 to the local server)."""
    from . import fetch2_rt as FR2
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = FS._tok(tj)
    m = ToolModel(step)
    ts = m.tools
    lay = ts.get("fetch2").lay
    tm = sft.template(tok)
    E = tm["end"]
    web = Web()
    pipe = FR2.Pipe([ORIGIN], allow_private=True, resolve={TARGET: ("127.0.0.1", web.port)}, timeout=10.0)
    pager = FR2.enable(m, [ORIGIN], pipe) if use_tools else None
    rng = np.random.default_rng(seed)
    res = ts.M == -1
    samples, misses = [], []
    tot = dict(turns=0, wx_turns=0, ok_turns=0, call=0, reply=0, answer=0, forced=0, forced_ok=0, silent=0,
               silent_exact=0, sends=0, request_exact=0, by_kind={})
    try:
        for s in range(n):
            d = m.decoder(tmax=2048)
            d.fetch = pager
            specs = [t.spec() for t in ts.tools]
            web.pages = {}
            city, text, kind = None, None, None
            if rng.random() < 0.85:
                city = FS.CITIES[int(rng.integers(len(FS.CITIES)))]
                kind = draw_kind(rng)
                text = FS.page_text(city, FS.weather(rng))
                web.pages[city] = text
                web.kind = kind
                u, want, _ = turn(lay, enc, tm, city, text, kind)
            else:
                q, ans = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
                u = [tm["user"], *enc(" " + q), E, tm["assistant"]]
                want = enc(" " + ans) + [E]
            for t, sp in zip(ts.tools, specs):
                if t.kind == "fetch2":
                    sp.respond = lambda sch, target, req: (list(response(req.split(b" ")[1].decode(), web.pages,
                                                                         web.kind)), F2.EOF)
            lg = None
            nreq0 = len(web.requests)

            def feed(x):
                nonlocal lg
                got = [sp.feed(x) for sp in specs]
                lg = d.step(x)
                if use_tools and not any(f for _, f in d.outs.values()):
                    tot["silent"] += 1
                    base = d.last[0]
                    tot["silent_exact"] += int(np.array_equal(lg[~res], base[~res]) and
                                               np.array_equal(lg[res], R.sat(base[res] - TL.B * ts.nb, 32)))
                return next((g for g in got if g is not None), None)

            nxt = feed(0)
            for x in u:
                nxt = feed(x)
            got = []
            while len(got) < 600:
                logits = lg if use_tools else d.last[0]
                t = int(np.argmax(logits))
                if nxt is not None and use_tools:
                    tot["forced"] += 1
                    tot["forced_ok"] += int(t == nxt)
                got.append(t)
                nxt = feed(t)
                if t == E:
                    break
            tot["turns"] += 1
            tot["reply"] += int(got == want)
            if got != want and len(misses) < 8:
                show = lambda ids: lay.show(ids, words=lambda i: tok.id_to_token(i) + " ")  # noqa: E731
                k0 = (got.index(lay.f.DONE) + 1) if lay.f.DONE in got else \
                    ((got.index(lay.f.FAIL) + 1) if lay.f.FAIL in got else 0)
                misses.append({"kind": kind, "got": show(got[k0:]), "want": show(want[k0:]), "len": len(d.decs[0].tokens)})
            if city is not None:
                tot["wx_turns"] += 1
                k = want.index(lay.f.END) + 1
                ok_call = got[:k] == want[:k]
                tot["call"] += int(ok_call)
                bk = tot["by_kind"].setdefault(kind, {"turns": 0, "call": 0, "reply": 0})
                bk["turns"] += 1
                bk["call"] += int(ok_call)
                bk["reply"] += int(got == want)
                if kind not in ("missing",):
                    tot["ok_turns"] += 1
                    tot["answer"] += int(answer_of(lay, got) == answer_of(lay, want))
            # the requests the server got are the ones the net wrote (the spec's)
            sent = web.requests[nreq0:]
            want_reqs = [r for (_, _, r) in specs[[t.kind for t in ts.tools].index("fetch2")].fetched]
            tot["sends"] += len(sent)
            tot["request_exact"] += int(sent == want_reqs)
            if len(samples) < 3 and city is not None:
                samples.append(lay.show(d.decs[0].tokens, words=lambda i: tok.id_to_token(i) + " "))
    finally:
        web.close()
    summ = {"call": tot["call"] / max(tot["wx_turns"], 1), "answer": tot["answer"] / max(tot["ok_turns"], 1),
            "reply": tot["reply"] / max(tot["turns"], 1)}
    summ.update(forced_exact=tot["forced_ok"] / max(tot["forced"], 1),
                silent_exact=tot["silent_exact"] / max(tot["silent"], 1) if use_tools else None,
                sessions=n, tools=use_tools, server_requests=len(web.requests))
    return {"summary": summ, "totals": tot, "samples": samples, "misses": misses}


def answer_of(lay, reply):
    """The restatement: the reply after the forced response (after <|fetch_done|>)."""
    D = lay.f.DONE
    return tuple(reply[len(reply) - 1 - reply[::-1].index(D) + 1:] if D in reply else reply)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("data")
    a1.add_argument("--tokenizer", required=True)
    a1.add_argument("--step", required=True, help="the merged step (its tools.json: fetch2's layout and words)")
    a1.add_argument("--out", required=True)
    a1.add_argument("--sessions", type=int, default=6000)
    a1.add_argument("--valid", type=int, default=200)
    a2 = sub.add_parser("score")
    a2.add_argument("step")
    a2.add_argument("--n", type=int, default=100)
    a2.add_argument("--no-tools", action="store_true")
    a2.add_argument("--seed", type=int, default=12345)
    a2.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "data":
        print(json.dumps(build(a.tokenizer, a.step, a.out, a.sessions, a.valid)))
    else:
        r = evaluate(a.step, a.n, not a.no_tools, seed=a.seed)
        print(json.dumps(r, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
