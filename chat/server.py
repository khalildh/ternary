"""The chat harness's HTTP server: the browser client (chat/static/index.html) and a JSON API.

    GET  /                       the client
    GET  /api/info[?model=NAME]  model, backend, tokenizer, default settings, the models to choose from (`models`),
                                 the model's latest evaluations (`evals`, chat/evals.py)
    POST /api/generate           {messages: [{role, content}], mode: chat | complete, system, params: {...},
                                  model: NAME (optional; default the first)}
                                 -> server-sent events, one JSON object each:
                                    {"type": "start", "prompt_tokens", "seed"}, {"type": "prefill", "tokens", "ms"},
                                    {"type": "delta", "text"}, {"type": "done", "reason", "tokens", "ms", "tok_s"},
                                    {"type": "error", "message"}
                                    (done also carries `context`: the token ids of the prompt and the reply)
    POST /api/tokenize           {text} -> {ids, pieces}
    GET  /inspect                the inspector (chat/static/inspect.html): architecture and activations
    GET  /api/arch?model=NAME    the model's blocks and tensors with their statistics (chat/inspector.py)
    GET  /api/weights?model=NAME&name=T   one tensor, strided to at most 256 x 256, int8-scaled
    POST /api/inspect            {model, ids | text | (messages, mode, system, reply)} -> the activations' summary
                                 and a `trace` id for the details:
    GET  /api/inspect/attn?trace=ID&layer=L   that layer's attention probabilities (H, T, T)
    GET  /api/inspect/pos?trace=ID&pos=P      that position's vectors across the layers and its logit lens
    GET  /api/inspect/tokens?trace=ID         the trace's token ids and pieces (for chat/mcp_server.py)
    POST /api/claude             {question, context, session?} -> Claude Code's answer as server-sent events (only with
                                 --claude; chat/claude.py)
    GET  /v1/models, POST /v1/chat/completions   a minimal OpenAI-style API (stream or not), for other tools

One reply is generated at a time (a lock); a client that disconnects stops its generation. Each model is opened on
first use and kept open.
"""

import json
import re
from collections import OrderedDict
from dataclasses import replace
import secrets
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from . import claude as claude_mod
from . import evals, inspector
from .engine import TextStream
from .prompts import BOS, build_prompt
from .sampling import Params

STATIC = Path(__file__).resolve().parent / "static"
DEFAULTS = {"max_new": 128, "temp": 0.8, "top_k": 40, "top_p": 0.95, "penalty": 0.3, "penalty_window": 64,
            "calc": False}
EQUATION = re.compile(r"(\d+) ?([-+x×*/]) ?(\d+) ?=$")


def calculate(text):
    """The calculator: when a reply's text ends with "a op b =" (whole numbers; + - x × * /), the result as text
    (division only when exact), else None."""
    m = EQUATION.search(text)
    if not m:
        return None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    if op == "/":
        return str(a // b) if b and a % b == 0 else None
    return str({"+": a + b, "-": a - b}.get(op, a * b))
DEFAULTS_FILE = "chat_defaults.json"   # in a run directory: that model's own default settings (over DEFAULTS)


def model_defaults(path):
    """DEFAULTS, with the settings of RUN/chat_defaults.json for a model in (or at) run directory RUN."""
    p = Path(path) if path else None
    f = (p if p.is_dir() else p.parent) / DEFAULTS_FILE if p else None
    try:
        own = json.loads(f.read_text()) if f else {}
    except (OSError, ValueError):
        own = {}
    return {**DEFAULTS, **{k: v for k, v in own.items() if k in DEFAULTS}}


def params_of(d, vocab, defaults=DEFAULTS):
    """Settings from a request, clamped to sane ranges; a missing seed is drawn here so the reply can be repeated."""
    g = {**defaults, **{k: v for k, v in (d or {}).items() if v is not None}}
    seed = g.get("seed")
    p = Params(max_new=max(1, min(int(g["max_new"]), 4096)), temp=max(0.0, float(g["temp"])),
                  top_k=max(0, min(int(g["top_k"]), vocab)), top_p=min(1.0, max(0.01, float(g["top_p"]))),
                  penalty=float(g["penalty"]), penalty_window=max(0, int(g["penalty_window"])),
                  seed=int(seed) if seed not in (None, "") else secrets.randbelow(1 << 31))
    p.calc = bool(g.get("calc"))          # the calculator (Chat._generate); not a sampler setting
    return p


class Chat:
    """Backends and a tokenizer: requests -> events. `backend` is the default model; `models` maps the names of
    others the client can choose to functions that open them (called once, on first use). `bench_files`: modelbench
    result files searched for each model's evaluations."""

    def __init__(self, backend, tok, models=None, name=None, bench_files=()):
        self.tok, self.bench_files = tok, list(bench_files)
        self.default = name or model_name(backend.info.get("path") or backend.info["model"])
        self.openers = {self.default: lambda: backend, **(models or {})}
        self.backends = {}
        self.lock, self.open_lock = threading.Lock(), threading.Lock()
        self.traces, self.trace_lock = OrderedDict(), threading.Lock()   # the latest inspections (TRACES of them)
        self.backend = self.get(self.default)

    def get(self, name=None):
        """The backend of the model `name` (default: the first), opened on first use."""
        name = name or self.default
        if name not in self.openers:
            raise ValueError(f"no model {name!r} (have {', '.join(self.openers)})")
        with self.open_lock:
            if name not in self.backends:
                b = self.openers[name]()
                if self.tok.vocab > b.info["vocab"]:
                    raise ValueError(f"the tokenizer has {self.tok.vocab} tokens, the model {b.info['vocab']}")
                self.backends[name] = b
            return self.backends[name]

    def info(self, name=None):
        name = name or self.default
        b = self.get(name)
        path = b.info.get("path")
        return {**b.info, "backend": b.name, "tokenizer": self.tok.path, "defaults": model_defaults(path), "id": name,
                "models": list(self.openers), "evals": evals.latest(path, self.bench_files) if path else [],
                "claude": self.claude is not None}

    TRACES = 4
    claude = None          # a chat.claude.Claude when the server runs with --claude (POST /api/claude)

    def inspect(self, req):
        """The activations of a context (chat/inspector.py): `ids`, or `text` (after BOS), or a conversation
        (`messages`, `mode`, `system` as for /api/generate) with the `reply` that followed it."""
        name = req.get("model") or self.default
        backend = self.get(name)
        if req.get("ids"):
            ids = [int(t) for t in req["ids"]]
        elif req.get("messages") is not None:
            ids, _, _ = build_prompt(self.tok, req["messages"], req.get("mode", "chat"), req.get("system", ""),
                                     budget=backend.info["max_len"])
            ids += self.tok.encode(req.get("reply", ""))
        else:
            ids = [BOS] + self.tok.encode(req.get("text", ""))
        if any(not 0 <= t < backend.info["vocab"] for t in ids):
            raise ValueError("a token id is out of the vocabulary")
        tr = inspector.trace(backend, ids)
        tid = secrets.token_hex(6)
        with self.trace_lock:
            self.traces[tid] = tr
            while len(self.traces) > self.TRACES:
                self.traces.popitem(last=False)
        return {"trace": tid, "model": name, "truncated": len(ids) - len(tr.ids), **tr.summary(self.tok.pieces)}

    def trace(self, tid):
        with self.trace_lock:
            if tid not in self.traces:
                raise KeyError("this inspection is gone (the server keeps the latest few): run it again")
            return self.traces[tid]

    def events(self, req):
        backend = self.get(req.get("model"))
        p = params_of(req.get("params"), backend.info["vocab"], model_defaults(backend.info.get("path")))
        max_len = backend.info["max_len"]
        p.max_new = min(p.max_new, max_len - 1)
        ids, stops, strip = build_prompt(self.tok, req.get("messages", []), req.get("mode", "chat"),
                                         req.get("system", ""), budget=max_len - p.max_new)
        yield {"type": "start", "prompt_tokens": len(ids), "seed": p.seed}
        stream = TextStream(self.tok.decode, stops, strip)
        with self.lock:
            yield from self._generate(backend, ids, p, stream, max_len)

    def _generate(self, backend, ids, p, stream, max_len):
        """Generation, with the calculator (p.calc): when the reply's text ends with an equation "a op b =", the
        backend's generation stops, the result is written into the reply (a `tool` event, then its text) and
        generation starts again on the longer context (each restart a new prefill, seed p.seed + restart)."""
        ctx, n, part, t_gen = list(ids), 0, 0, time.perf_counter()
        while True:
            q = replace(p, max_new=min(p.max_new - n, max_len - 1 - len(ctx)),
                        seed=None if p.seed is None else p.seed + part)
            if q.max_new <= 0:
                yield self._done("max" if n >= p.max_new else "length", n, t_gen, ctx=ctx)
                return
            gen, forced = backend.generate(ctx, q), None
            try:
                for ev in gen:
                    if ev["type"] == "token":
                        ctx.append(ev["id"])
                        n += 1
                        delta = stream.push(ev["id"])
                        if delta:
                            yield {"type": "delta", "text": delta}
                        if stream.stopped:
                            yield self._done("stop", n, t_gen, ctx=ctx)
                            return
                        if p.calc and (result := calculate(self.tok.decode(stream.ids).rstrip())):
                            forced = result
                            break
                    elif ev["type"] == "prefill" and part == 0:
                        t_gen = time.perf_counter()
                        yield ev
                    elif ev["type"] == "end":
                        tail = stream.flush()
                        if tail:
                            yield {"type": "delta", "text": tail}
                        yield self._done(ev["reason"], n, t_gen, ev["ms"] if part == 0 else None, ctx)
                        return
            finally:
                gen.close()
            if forced is None:
                return
            text = " " + forced
            yield {"type": "tool", "name": "calc", "result": forced, "text": text}
            for t in self.tok.encode(text):
                ctx.append(t)
                n += 1
                delta = stream.push(t)
                if delta:
                    yield {"type": "delta", "text": delta}
            part += 1

    @staticmethod
    def _done(reason, n, t_gen, ms=None, ctx=None):
        ms = ms if ms is not None else int((time.perf_counter() - t_gen) * 1000)
        return {"type": "done", "reason": reason, "tokens": n, "ms": ms,
                "tok_s": round(n / (ms / 1000), 1) if ms and n else None, "context": list(ctx or [])}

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


def model_name(path):
    """A model's name in the client: its run directory's name, or parent/file for a file."""
    p = Path(path)
    return p.name if (p.is_dir() or not p.suffix) and not p.name.startswith("step_") else f"{p.parent.name}/{p.name}"


def openai_request(body, chat=None):
    """/v1/chat/completions -> an /api/generate request (system messages become the system text)."""
    msgs = body.get("messages", [])
    model = body.get("model") if chat is not None and body.get("model") in chat.openers else None
    return {"mode": "chat", "model": model, "system": "\n".join(m["content"] for m in msgs if m.get("role") == "system"),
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
            path, _, query = self.path.partition("?")
            q = dict(kv.split("=", 1) for kv in query.split("&") if "=" in kv)
            if path in ("/", "/index.html", "/inspect"):
                data = (STATIC / ("inspect.html" if path == "/inspect" else "index.html")).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/api/info":
                try:
                    self._json(chat.info(unquote(q.get("model", "")) or None))
                except Exception as e:                       # noqa: BLE001 - an unknown model, or one that failed to open
                    traceback.print_exc()
                    self._json({"error": str(e)}, 400)
            elif path in ("/api/arch", "/api/weights", "/api/inspect/attn", "/api/inspect/pos"):
                try:
                    self._json(self._inspect_get(path, {k: unquote(v) for k, v in q.items()}))
                except (KeyError, IndexError, ValueError) as e:
                    self._json({"error": str(e).strip("'\"")}, 400)
                except Exception as e:                       # noqa: BLE001
                    traceback.print_exc()
                    self._json({"error": str(e)}, 500)
            elif path == "/api/inspect/tokens":                # ---- claude: the trace's tokens (chat/mcp_server.py)
                try:
                    tr = chat.trace(unquote(q.get("trace", "")))
                    self._json({"tokens": tr.ids, "pieces": chat.tok.pieces(tr.ids)})
                except KeyError as e:
                    self._json({"error": str(e).strip("'\"")}, 400)
            elif path == "/v1/models":
                self._json({"object": "list", "data": [{"id": m, "object": "model", "owned_by": "ternary"}
                                                       for m in chat.openers]})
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
                elif path == "/api/inspect":
                    try:
                        self._json(chat.inspect(body))
                    except ValueError as e:
                        self._json({"error": str(e)}, 400)
                elif path == "/api/tokenize":
                    ids = chat.tok.encode(body.get("text", ""))
                    self._json({"ids": ids, "pieces": chat.tok.pieces(ids)})
                elif path == "/v1/chat/completions":
                    self._openai(body)
                elif path == "/api/claude":                    # ---- claude: Ask Claude (chat/claude.py)
                    self._claude(body)
                else:
                    self._json({"error": "not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:                           # noqa: BLE001
                traceback.print_exc()
                self._json({"error": str(e)}, 500)

        def _inspect_get(self, path, q):
            if path == "/api/arch":
                return inspector.architecture(chat.get(q.get("model") or None))
            if path == "/api/weights":
                return inspector.weights(chat.get(q.get("model") or None), q["name"])
            tr = chat.trace(q.get("trace", ""))
            if path == "/api/inspect/attn":
                return tr.attention(int(q.get("layer", 0)))
            return tr.position(int(q.get("pos", 0)), chat.tok.pieces)

        def _claude(self, body):
            """Claude Code's answer to a question about the inspector's selection, relayed as server-sent events."""
            if chat.claude is None:
                return self._json({"error": "Ask Claude is off: start the server with --claude"}, 403)
            try:
                run = chat.claude.start(body)
            except claude_mod.Busy as e:
                return self._json({"error": str(e)}, 409)
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            try:
                self._sse_start()
                for ev in run.events(lambda: claude_mod.client_gone(self.connection)):
                    if ev is None:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                    else:
                        self._sse(ev)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                run.close()

        def _openai(self, body):
            req = openai_request(body, chat)
            model, created = req["model"] or chat.default, int(time.time())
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
