"""The chat harness's HTTP server: the browser client (chat/static/index.html) and a JSON API.

    GET  /                       the client
    GET  /api/info               model, backend, tokenizer, default settings
    POST /api/generate           {messages: [{role, content}], mode: chat | complete, system, params: {...}}
                                 -> server-sent events, one JSON object each:
                                    {"type": "start", "prompt_tokens", "seed"}, {"type": "prefill", "tokens", "ms"},
                                    {"type": "delta", "text"}, {"type": "done", "reason", "tokens", "ms", "tok_s"},
                                    {"type": "error", "message"}
    POST /api/tokenize           {text} -> {ids, pieces}
    GET  /v1/models, POST /v1/chat/completions   a minimal OpenAI-style API (stream or not), for other tools

One reply is generated at a time (a lock); a client that disconnects stops its generation.
"""

import json
import secrets
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .engine import TextStream
from .prompts import build_prompt
from .sampling import Params

STATIC = Path(__file__).resolve().parent / "static"
DEFAULTS = {"max_new": 128, "temp": 0.8, "top_k": 40, "top_p": 0.95, "penalty": 0.3, "penalty_window": 64}


def params_of(d, vocab):
    """Settings from a request, clamped to sane ranges; a missing seed is drawn here so the reply can be repeated."""
    g = {**DEFAULTS, **{k: v for k, v in (d or {}).items() if v is not None}}
    seed = g.get("seed")
    return Params(max_new=max(1, min(int(g["max_new"]), 4096)), temp=max(0.0, float(g["temp"])),
                  top_k=max(0, min(int(g["top_k"]), vocab)), top_p=min(1.0, max(0.01, float(g["top_p"]))),
                  penalty=float(g["penalty"]), penalty_window=max(0, int(g["penalty_window"])),
                  seed=int(seed) if seed not in (None, "") else secrets.randbelow(1 << 31))


class Chat:
    """A backend and a tokenizer: requests -> events."""

    def __init__(self, backend, tok):
        if tok.vocab > backend.info["vocab"]:
            raise ValueError(f"the tokenizer has {tok.vocab} tokens, the model {backend.info['vocab']}")
        self.backend, self.tok = backend, tok
        self.lock = threading.Lock()

    def info(self):
        return {**self.backend.info, "backend": self.backend.name, "tokenizer": self.tok.path, "defaults": DEFAULTS}

    def events(self, req):
        p = params_of(req.get("params"), self.backend.info["vocab"])
        max_len = self.backend.info["max_len"]
        p.max_new = min(p.max_new, max_len - 1)
        ids, stops, strip = build_prompt(self.tok, req.get("messages", []), req.get("mode", "chat"),
                                         req.get("system", ""), budget=max_len - p.max_new)
        yield {"type": "start", "prompt_tokens": len(ids), "seed": p.seed}
        stream = TextStream(self.tok.decode, stops, strip)
        with self.lock:
            gen = self.backend.generate(ids, p)
            t_gen = time.perf_counter()
            try:
                for ev in gen:
                    if ev["type"] == "token":
                        delta = stream.push(ev["id"])
                        if delta:
                            yield {"type": "delta", "text": delta}
                        if stream.stopped:
                            yield self._done("stop", len(stream.ids), t_gen)
                            return
                    elif ev["type"] == "prefill":
                        t_gen = time.perf_counter()
                        yield ev
                    elif ev["type"] == "end":
                        tail = stream.flush()
                        if tail:
                            yield {"type": "delta", "text": tail}
                        yield self._done(ev["reason"], ev["tokens"], t_gen, ev["ms"])
            finally:
                gen.close()

    @staticmethod
    def _done(reason, n, t_gen, ms=None):
        ms = ms if ms is not None else int((time.perf_counter() - t_gen) * 1000)
        return {"type": "done", "reason": reason, "tokens": n, "ms": ms,
                "tok_s": round(n / (ms / 1000), 1) if ms and n else None}

    def complete(self, req):
        """The whole reply: (text, finish event, start event)."""
        text, start, done = [], None, None
        for ev in self.events(req):
            if ev["type"] == "delta":
                text.append(ev["text"])
            elif ev["type"] == "start":
                start = ev
            elif ev["type"] == "done":
                done = ev
        return "".join(text), done, start


def openai_request(body):
    """/v1/chat/completions -> an /api/generate request (system messages become the system text)."""
    msgs = body.get("messages", [])
    return {"mode": "chat", "system": "\n".join(m["content"] for m in msgs if m.get("role") == "system"),
            "messages": [m for m in msgs if m.get("role") in ("user", "assistant")],
            "params": {"max_new": body.get("max_tokens") or body.get("max_completion_tokens"),
                       "temp": body.get("temperature"), "top_p": body.get("top_p"), "seed": body.get("seed"),
                       "top_k": body.get("top_k"), "penalty": body.get("presence_penalty")}}


def make_handler(chat: Chat):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _json(self, obj, status=200):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def _sse_start(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def _sse(self, obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                data = (STATIC / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/api/info":
                self._json(chat.info())
            elif path == "/v1/models":
                self._json({"object": "list", "data": [{"id": chat.info()["model"], "object": "model",
                                                        "owned_by": "ternary"}]})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            path = self.path.split("?")[0]
            try:
                body = self._body()
            except ValueError:
                return self._json({"error": "invalid JSON"}, 400)
            try:
                if path == "/api/generate":
                    self._sse_start()
                    try:
                        for ev in chat.events(body):
                            self._sse(ev)
                    except (BrokenPipeError, ConnectionResetError):
                        pass                                 # the client went away: generation stopped above
                    except Exception as e:                   # noqa: BLE001 - reported to the client
                        traceback.print_exc()
                        self._sse({"type": "error", "message": str(e)})
                elif path == "/api/tokenize":
                    ids = chat.tok.encode(body.get("text", ""))
                    self._json({"ids": ids, "pieces": chat.tok.pieces(ids)})
                elif path == "/v1/chat/completions":
                    self._openai(body)
                else:
                    self._json({"error": "not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:                           # noqa: BLE001
                traceback.print_exc()
                self._json({"error": str(e)}, 500)

        def _openai(self, body):
            req = openai_request(body)
            model, created = chat.info()["model"], int(time.time())
            cid = "chatcmpl-" + secrets.token_hex(8)
            finish = {"stop": "stop", "max": "length", "length": "length"}
            if not body.get("stream"):
                text, done, start = chat.complete(req)
                return self._json({"id": cid, "object": "chat.completion", "created": created, "model": model,
                                   "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                                "finish_reason": finish.get(done["reason"], "stop")}],
                                   "usage": {"prompt_tokens": start["prompt_tokens"],
                                             "completion_tokens": done["tokens"],
                                             "total_tokens": start["prompt_tokens"] + done["tokens"]}})
            self._sse_start()

            def chunk(delta, reason=None):
                self._sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                           "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]})

            chunk({"role": "assistant", "content": ""})
            for ev in chat.events(req):
                if ev["type"] == "delta":
                    chunk({"content": ev["text"]})
                elif ev["type"] == "done":
                    chunk({}, finish.get(ev["reason"], "stop"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def serve(chat: Chat, host="127.0.0.1", port=8000):
    httpd = ThreadingHTTPServer((host, port), make_handler(chat))
    httpd.daemon_threads = True
    return httpd
