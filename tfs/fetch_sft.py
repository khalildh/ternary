"""Teaching the toy model to fetch (docs/tfs_fetch.md "A toy run"): SFT data in which the assistant answers weather
questions by fetching a page and restating it, and the evaluation through the real runtime (a local HTTP server
standing in for the web, the fetcher, the paging), with and without the nets.

    <|user|> what is the weather in oslo ? <|end|>
    <|assistant|> <|fetch|> https://wx.test/oslo <|fetch_end|> [<|fetch_data|> oslo is rainy and cold . <|fetch_done|>]
                  the web says oslo is rainy and cold . <|end|>
    (a failed fetch: [<|fetch_data|> <|fetch_fail|> <|fetch_done|>] i could not get the weather in oslo . <|end|>)

The bracketed tokens are forced by the net (tfs/fetch.py Spec run over the session): mask 0. Each session has its own
weather, so the answer can only come from the page. The URL is written in the tool's character tokens; the toy
tokenizer (word-level, tfs/toy.py) gets the words it lacks in its unused slots (`tokenizer`).

    uv run python -m tfs.fetch_sft tokenizer --src RUN/tokenizer.json --out RUN2/tokenizer.json
    uv run python -m tfs.fetch_sft data --tokenizer RUN2/tokenizer.json --out DATA --sessions 12000
    uv run python -m tfs.fetch_sft score STEP --n 200 [--no-tools]

Python: Hugging Face tokenizers, an HTTP server for the evaluation, and the reference decoder.
"""

import argparse
import http.server
import json
import shutil
import threading
from pathlib import Path

import numpy as np

from tern import intref as R

from . import fetch as F
from . import sft
from . import tools as TL

ORIGIN = "https://wx.test"
CITIES = ["paris", "rome", "tokyo", "lima", "oslo", "cairo", "london", "berlin", "madrid", "seoul", "delhi", "miami"]
SKY = ["sunny", "rainy", "windy", "cloudy", "snowy", "foggy"]
TEMP = ["hot", "cold", "warm", "mild"]
NEW_WORDS = ["weather", "in", "web", "could", "get"] + SKY + TEMP + CITIES


def grow_tokenizer(src, out):
    """A word-level tokenizer.json with the words it lacks put into its [unusedN] slots (ids unchanged)."""
    tj = json.loads(Path(src).read_text())
    vocab = tj["model"]["vocab"]
    free = sorted((i, w) for w, i in vocab.items() if w.startswith("[unused"))
    need = [w for w in NEW_WORDS if w not in vocab]
    assert len(need) <= len(free), f"{len(need)} words, {len(free)} unused slots"
    for (i, old), w in zip(free, need):
        del vocab[old]
        vocab[w] = i
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(tj, ensure_ascii=False))
    return need


def _tok(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    return tok, (lambda s: tok.encode(s, add_special_tokens=False).ids)


def layout_of(tok):
    lo = tok.token_to_id("<|fetch|>")
    assert lo is not None, "a tokenizer grown by tfs/merge.py --tools fetch"
    return F.Layout(lo)


def weather(rng):
    return SKY[int(rng.integers(len(SKY)))], TEMP[int(rng.integers(len(TEMP)))]


def page_text(city, w):
    return f"{city} is {w[0]} and {w[1]} ."


def turn(lay, enc, tm, city, page):
    """(user ids, reply ids, reply mask) for a weather question; page: the page's ids (or [FAIL])."""
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    user = [U, *enc(f" what is the weather in {city} ?"), E, A]
    call = lay.call(f"{ORIGIN}/{city}")
    sp = F.Spec(lay, [ORIGIN], lambda url: page)
    for t in [0, *call[:-1]]:
        sp.feed(t)
    resp, nxt = [], sp.feed(call[-1])
    while nxt is not None:
        resp.append(nxt)
        nxt = sp.feed(nxt)
    if page == [lay.FAIL]:
        tail = enc(f" i could not get the weather in {city} .")
    else:
        tail = enc(" the web says") + list(page)
    reply = call + resp + tail + [E]
    return user, reply, [1] * len(call) + [0] * len(resp) + [1] * (len(tail) + 1)


def session(rng, lay, enc, tm, fail=0.1):
    ids, mask = [0], [0]
    for _ in range(int(rng.integers(1, 4))):
        if rng.random() < 0.85:
            city = CITIES[int(rng.integers(len(CITIES)))]
            page = [lay.FAIL] if rng.random() < fail else enc(" " + page_text(city, weather(rng)))
            u, r, m = turn(lay, enc, tm, city, page)
        else:
            q, a = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
            u = [tm["user"], *enc(" " + q), tm["end"], tm["assistant"]]
            r = enc(" " + a) + [tm["end"]]
            m = [1] * len(r)
        ids += u + r
        mask += [0] * len(u) + m
    return ids, mask


def build(tokenizer_path, out, sessions, valid, seed=0):
    tok, enc = _tok(tokenizer_path)
    lay, tm = layout_of(tok), sft.template(tok)
    for w in NEW_WORDS:
        assert tok.token_to_id(w) is not None, f"the tokenizer has no {w!r} (fetch_sft tokenizer)"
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
    (out / "meta.json").write_text(json.dumps({"kind": "fetch-sft", "lo": lay.lo, **stats}, indent=1))
    return stats


class Web:
    """A local HTTP server standing in for the web: GET /CITY serves the current session's weather page."""

    def __init__(self):
        self.pages, self.hits = {}, 0
        web = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                web.hits += 1
                body = web.pages.get(self.path.strip("/"))
                if body is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                b = f"<html><body><p>{body}</p></body></html>".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.origin = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self):
        self.srv.shutdown()


def evaluate(step, n=200, use_tools=True, seed=12345, fail=0.1):
    """Held-out sessions, greedy, through the runtime: the fetcher (examples/fetch_page.tern) against a local server
    (https://wx.test mapped to it: the tests' loopback exception), the page paged into the net. A failed fetch is
    made by serving no page for that city (404)."""
    from . import fetch_rt as FR
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = _tok(tj)
    m = ToolModel(step)
    ts = m.tools
    lay = ts.get("fetch").lay
    tm = sft.template(tok)
    E = tm["end"]
    web = Web()
    special = [i for i in tok.get_added_tokens_decoder()]
    fetcher = FR.Fetcher([ORIGIN], enc, ts.v0, lay=lay, special=special, allow_private=True,
                         resolve={ORIGIN: web.origin}, timeout=10.0)
    pager = FR.enable(m, [ORIGIN], fetcher=fetcher) if use_tools else None
    rng = np.random.default_rng(seed)
    res = ts.M == -1
    samples = []
    tot = dict(turns=0, wx_turns=0, ok_turns=0, call=0, reply=0, answer=0, forced=0, forced_ok=0, silent=0,
               silent_exact=0, fetches=0)
    try:
        for s in range(n):
            d = m.decoder(tmax=2048)
            d.fetch = pager
            specs = [t.spec() for t in ts.tools]
            web.pages = {}
            truth = {}
            for t, sp in zip(ts.tools, specs):
                if t.kind == "fetch":
                    sp.pages = lambda url: truth.get(url.rsplit("/", 1)[1], [lay.FAIL])   # unasked: 404
            lg = None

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
            for _ in range(int(rng.integers(1, 4))):
                city = None
                if rng.random() < 0.85:
                    city = CITIES[int(rng.integers(len(CITIES)))]
                    if rng.random() < fail:
                        web.pages.pop(city, None)
                        truth[city] = [lay.FAIL]
                    else:
                        txt = page_text(city, weather(rng))
                        web.pages[city] = txt
                        truth[city] = enc(" " + txt)
                    u, want, _ = turn(lay, enc, tm, city, truth[city])
                else:
                    q, ans = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
                    u = [tm["user"], *enc(" " + q), E, tm["assistant"]]
                    want = enc(" " + ans) + [E]
                for x in u:
                    nxt = feed(x)
                got = []
                while len(got) < 64:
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
                if city is not None:
                    tot["wx_turns"] += 1
                    k = want.index(lay.END) + 1
                    tot["call"] += int(got[:k] == want[:k])
                    if truth[city] != [lay.FAIL]:
                        tot["ok_turns"] += 1
                        tot["answer"] += int(answer_of(lay, got) == answer_of(lay, want))
            tot["fetches"] += len(d.fetched)
            if len(samples) < 3:
                samples.append(tok.decode(d.decs[0].tokens, skip_special_tokens=False))
    finally:
        web.close()
    summ = {"call": tot["call"] / max(tot["wx_turns"], 1), "answer": tot["answer"] / max(tot["ok_turns"], 1),
            "reply": tot["reply"] / max(tot["turns"], 1)}
    summ.update(forced_exact=tot["forced_ok"] / max(tot["forced"], 1),
                silent_exact=tot["silent_exact"] / max(tot["silent"], 1) if use_tools else None,
                sessions=n, tools=use_tools, server_hits=web.hits)
    return {"summary": summ, "totals": tot, "samples": samples}


def answer_of(lay, reply):
    """The restatement: the reply's tokens after the forced response (after <|fetch_done|>; the whole reply if none)."""
    return tuple(reply[reply.index(lay.DONE) + 1:] if lay.DONE in reply else reply)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a0 = sub.add_parser("tokenizer")
    a0.add_argument("--src", required=True)
    a0.add_argument("--out", required=True)
    a1 = sub.add_parser("data")
    a1.add_argument("--tokenizer", required=True)
    a1.add_argument("--out", required=True)
    a1.add_argument("--sessions", type=int, default=12000)
    a1.add_argument("--valid", type=int, default=300)
    a2 = sub.add_parser("score")
    a2.add_argument("step")
    a2.add_argument("--n", type=int, default=200)
    a2.add_argument("--no-tools", action="store_true")
    a2.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "tokenizer":
        print("added:", " ".join(grow_tokenizer(a.src, a.out)))
    elif a.cmd == "data":
        print(json.dumps(build(a.tokenizer, a.out, a.sessions, a.valid)))
    else:
        r = evaluate(a.step, a.n, not a.no_tools)
        print(json.dumps(r, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
