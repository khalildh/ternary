"""Ask Claude from the browser: POST /api/claude runs Claude Code headless with the inspector's MCP server
(chat/mcp_server.py) attached and relays its stream to the client as server-sent events (docs/chat.md, Ask Claude).

Off unless the server starts with --claude. Claude gets the inspector's tools only: no built-in tools (`--tools ""`),
`--allowedTools mcp__ternary-inspector__*`, the shell / file / web tools denied by name as well, only the MCP servers of
the generated config (`--strict-mcp-config`), and `--permission-mode dontAsk` (anything not allowed is refused, never
prompted). One run at a time, a timeout, and a client that disconnects kills the run's process group. The browser's
text reaches the process as one argv element (no shell); a session id to resume must look like a UUID.
"""

import json
import os
import queue
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = "ternary-inspector"
ALLOWED = f"mcp__{SERVER}__*"
DENIED = ("Bash", "Edit", "Write", "NotebookEdit", "WebFetch", "WebSearch")
SESSION = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
PARENT_SESSION_ENV = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_REMOTE_SESSION_ID", "CLAUDE_CODE_CHILD_SESSION", "CLAUDECODE")
SHORT = 600                                          # characters of a tool's arguments / result sent to the browser
SYSTEM = (
    "You are answering questions in the Ternary Inspector, a browser tool for looking inside small integer-only "
    "ternary transformers served by a local chat server. You can use only the ternary-inspector tools: they read "
    "the served models, their weights and the activations of traces (inspect -> a trace id; attention and position on "
    "a trace). Ground every claim in tool results; say so when the data does not settle a question. Be concise. When "
    "you refer to a cell of the trace the user is looking at, write it as 'layer L, position P' (or 'position P') "
    "with the numbers, so the inspector can link it; layers and positions count from 0. Use short markdown: "
    "paragraphs, lists, `code`.")
SYSTEM += (                                          # ---- explain: the explanation protocol (docs/explanations.md)
    " To explain or audit a unit (mlp.L.U, codes.L.xI, dict:SITE:F; pole + or -) use the explain_* tools and the "
    "protocol of Cammarata 2026: an explanation must be specific enough to lose. explain_scan first; then write 5 "
    "positives, 5 near misses and 3 distant controls BEFORE scoring, and a blind maximum from the explanation alone; "
    "explain_test them ('strong' = at least 30% of the corpus max; it wins when positives beat near misses); revise "
    "with new texts when it loses; check the other pole and SwiGLU double-negative echoes (gate < 0 and up < 0 give a "
    "positive output that belongs to the negative pole); store the result with explain_notes.")


class Busy(Exception):
    pass


def describe(ctx):
    """The browser's selection as a sentence for the prompt."""
    ctx = ctx or {}
    bits = []
    if ctx.get("model"):
        bits.append(f"model {ctx['model']!r}")
    if ctx.get("trace"):
        bits.append(f"trace {ctx['trace']!r}" + (f" ({ctx['n_tokens']} tokens)" if ctx.get("n_tokens") else ""))
    for k in ("layer", "pos", "head"):
        if isinstance(ctx.get(k), int) and ctx[k] >= 0:
            bits.append(f"{'position' if k == 'pos' else k} {ctx[k]}")
    if ctx.get("token") is not None:
        bits.append(f"token {str(ctx['token'])[:40]!r}")
    if ctx.get("tensor"):
        bits.append(f"tensor {str(ctx['tensor'])[:80]!r}")
    if ctx.get("tab"):
        bits.append(f"tab {ctx['tab']!r}")
    if ctx.get("text"):
        bits.append(f"text {str(ctx['text'])[:400]!r}")
    return ", ".join(bits) or "nothing selected"


def prompt_of(question, ctx):
    return (f"The user's current selection in the inspector: {describe(ctx)}.\n\n"
            f"Question: {question.strip()}")


def short(v, n=SHORT):
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + f"… ({len(s) - n} more characters)"


def tool_name(n):
    return n.split("__", 2)[-1] if n.startswith("mcp__") else n


def client_gone(sock):
    """Whether the peer closed the connection (a readable socket with nothing to read)."""
    try:
        r, _, _ = select.select([sock], [], [], 0)
        return bool(r) and sock.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


class Claude:
    """Runs `claude` for /api/claude. `command`: the executable (and leading arguments); `url`: this chat server, which
    the MCP server it starts calls back."""

    def __init__(self, url, command=None, timeout=300.0, model=None, python=sys.executable):
        self.url, self.timeout, self.model, self.python = url, timeout, model, python
        self.command = list(command or [shutil.which("claude") or "claude"])
        self.lock = threading.Lock()
        self.dir = Path(tempfile.mkdtemp(prefix="ternchat-claude-"))      # the runs' cwd: sessions resume from it
        self.mcp_config = self.dir / "mcp.json"
        self.mcp_config.write_text(json.dumps({"mcpServers": {SERVER: {
            "command": python, "args": ["-m", "chat.mcp_server", "--url", url],
            "env": {"PYTHONPATH": str(ROOT)}}}}, indent=1))

    def argv(self, question, ctx, session=None):
        a = [*self.command, "-p", prompt_of(question, ctx),
             "--output-format", "stream-json", "--verbose", "--include-partial-messages",
             "--mcp-config", str(self.mcp_config), "--strict-mcp-config",
             "--tools", "",
             "--allowedTools", ALLOWED,
             "--disallowedTools", ",".join(DENIED),
             "--permission-mode", "dontAsk",
             "--append-system-prompt", SYSTEM]
        if self.model:
            a += ["--model", self.model]
        if session:
            a += ["--resume", session]
        return a

    def start(self, body):
        """Validate a request and start its run (raises ValueError, Busy)."""
        q = body.get("question")
        if not isinstance(q, str) or not q.strip():
            raise ValueError("no question")
        if len(q) > 8000:
            raise ValueError("the question is too long")
        ctx = body.get("context") if isinstance(body.get("context"), dict) else {}
        session = body.get("session") or None
        if session is not None and not (isinstance(session, str) and SESSION.match(session)):
            raise ValueError("invalid session id")
        if not self.lock.acquire(blocking=False):
            raise Busy("Claude is answering another question: wait, or stop it")
        try:
            return Run(self, self.argv(q, ctx, session))
        except BaseException:
            self.lock.release()
            raise


class Run:
    def __init__(self, owner, argv):
        self.owner, self.argv, self.t0 = owner, argv, time.monotonic()
        # not a parent Claude Code session's (a server started from inside Claude Code): a session of its own
        env = {k: v for k, v in os.environ.items() if k not in PARENT_SESSION_ENV}
        env["TERNCHAT_URL"] = owner.url
        try:
            self.proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, cwd=owner.dir, env=env, start_new_session=True)
        except OSError as e:
            raise ValueError(f"could not start {argv[0]}: {e}") from None
        self.lines, self.err = queue.Queue(), []
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()
        self.closed = False

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def _read_err(self):
        for line in self.proc.stderr:
            self.err.append(line.decode(errors="replace"))
            del self.err[:-40]

    def kill(self):
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                try:
                    self.proc.wait(2)
                except subprocess.TimeoutExpired:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                    self.proc.wait(2)
            except (ProcessLookupError, PermissionError):
                pass

    def close(self):
        if not self.closed:
            self.closed = True
            self.kill()
            self.owner.lock.release()

    def events(self, gone=lambda: False, tick=1.0):
        """The run's events for the browser; None now and then while it is quiet (a keep-alive). Stops (and kills the
        run) when gone() says the client left or the timeout passes."""
        streamed = False                 # text came as partial deltas: skip the assistant message's full text
        try:
            while True:
                if gone():
                    self.kill()
                    return
                if time.monotonic() - self.t0 > self.owner.timeout:
                    self.kill()
                    yield {"type": "error", "message": f"timed out after {self.owner.timeout:.0f} s"}
                    return
                try:
                    line = self.lines.get(timeout=tick)
                except queue.Empty:
                    yield None
                    continue
                if line is None:
                    break
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                for out in self.translate(ev, streamed):
                    if out.get("type") == "delta" and out.get("partial"):
                        streamed = True
                    if out.get("type") == "assistant_end":
                        streamed = False
                        continue
                    out.pop("partial", None)
                    yield out
            code = self.proc.wait()
            if code:
                tail = "".join(self.err[-8:]).strip()
                yield {"type": "error", "message": f"claude exited with code {code}" + (f": {tail[-800:]}" if tail else "")}
            yield {"type": "end", "code": code}
        finally:
            self.close()

    @staticmethod
    def translate(ev, streamed):
        """One stream-json line of `claude -p` -> events for the browser."""
        t = ev.get("type")
        if t == "system" and ev.get("subtype") == "init":
            mcp = {s.get("name"): s.get("status") for s in ev.get("mcp_servers") or []}
            tools = [tool_name(x) for x in ev.get("tools") or [] if str(x).startswith("mcp__")]
            yield {"type": "session", "session_id": ev.get("session_id"), "model": ev.get("model"),
                   "mcp": mcp.get(SERVER), "tools": tools}
        elif t == "stream_event":
            e = ev.get("event") or {}
            d = e.get("delta") or {}
            if e.get("type") == "content_block_delta" and d.get("type") == "text_delta":
                yield {"type": "delta", "text": d.get("text", ""), "partial": True}
        elif t == "assistant":
            for b in (ev.get("message") or {}).get("content") or []:
                if b.get("type") == "text" and not streamed and b.get("text"):
                    yield {"type": "delta", "text": b["text"]}
                elif b.get("type") == "tool_use":
                    yield {"type": "tool", "id": b.get("id"), "name": tool_name(b.get("name", "")),
                           "args": short(b.get("input") or {}, 300)}
            yield {"type": "assistant_end"}
        elif t == "user":
            content = (ev.get("message") or {}).get("content")
            for b in content if isinstance(content, list) else []:
                if b.get("type") != "tool_result":
                    continue
                c = b.get("content")
                text = "".join(x.get("text", "") for x in c if isinstance(x, dict)) if isinstance(c, list) else str(c or "")
                yield {"type": "tool_result", "id": b.get("tool_use_id"), "text": short(text), "error": bool(b.get("is_error"))}
        elif t == "result":
            out = {"type": "result", "subtype": ev.get("subtype"), "error": bool(ev.get("is_error")),
                   "session_id": ev.get("session_id")}
            for k in ("total_cost_usd", "duration_ms", "num_turns"):
                if ev.get(k) is not None:
                    out[k] = ev[k]
            if ev.get("is_error") and ev.get("result"):
                out["message"] = short(ev["result"])
            yield out
