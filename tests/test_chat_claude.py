"""Claude Code and the chat harness (docs/chat.md, "Claude Code"): the MCP server lens/mcp_server.py over stdio against a
live chat server on a tiny random model, and POST /api/claude (chat/claude.py) with a fake `claude` executable
(tests/fake_claude.py) that records its argv; the Ask Claude panel in headless Chromium when Playwright is available."""

import http.client
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from chat import claude as C
from lens import mcp_server as M
from chat.engine import RefBackend
from chat.server import Chat, serve
from test_chat import post, tiny_tokenizer
from test_int_forward import random_float_model
from tern import intref as R
from ternary.paths import ROOT

FAKE = Path(__file__).resolve().parent / "fake_claude.py"
CHROME = os.environ.get("TERN_CHROME", "/opt/pw-browsers/chromium-1194/chrome-linux/chrome")
PLAYWRIGHT = os.environ.get("TERN_PLAYWRIGHT")         # a directory with node_modules/playwright (npm i playwright)


@pytest.fixture
def served(tmp_path):
    """(base url, chat) of a chat server on a tiny random model."""
    tok = tiny_tokenizer(tmp_path / "tok.json")
    np.savez(tmp_path / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    chat = Chat(RefBackend(tmp_path / "m.npz"), tok)
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", chat
    httpd.shutdown()


class Stdio:
    """An MCP client of `python -m lens.mcp_server` over stdio."""

    def __init__(self, url):
        self.p = subprocess.Popen([sys.executable, "-m", "lens.mcp_server", "--url", url], cwd=ROOT, text=True,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.n = 0

    def send(self, obj):
        self.p.stdin.write((obj if isinstance(obj, str) else json.dumps(obj)) + "\n")
        self.p.stdin.flush()

    def recv(self):
        return json.loads(self.p.stdout.readline())

    def rpc(self, method, params=None):
        self.n += 1
        self.send({"jsonrpc": "2.0", "id": self.n, "method": method, **({"params": params} if params is not None else {})})
        r = self.recv()
        assert r["id"] == self.n and r["jsonrpc"] == "2.0"
        return r

    def tool(self, tool, **args):
        r = self.rpc("tools/call", {"name": tool, "arguments": args})["result"]
        assert [c["type"] for c in r["content"]] == ["text"]
        return json.loads(r["content"][0]["text"]), r["isError"]

    def close(self):
        self.p.stdin.close()
        self.p.wait(10)


def test_mcp_stdio(served):
    base, chat = served
    c = Stdio(base)
    try:
        r = c.rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                 "clientInfo": {"name": "test", "version": "0"}})["result"]
        assert r["protocolVersion"] == "2024-11-05" and r["serverInfo"]["name"] == "ternary-inspector"
        assert "tools" in r["capabilities"]
        assert c.rpc("initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == M.PROTOCOLS[0]
        c.send({"jsonrpc": "2.0", "method": "notifications/initialized"})          # no answer to a notification
        assert c.rpc("ping")["result"] == {}
        tools = {t["name"]: t for t in c.rpc("tools/list")["result"]["tools"]}
        for name in ("list_models", "model_info", "generate", "tokenize", "architecture", "tensor_weights", "inspect",
                     "attention", "position"):
            assert name in tools and tools[name]["inputSchema"]["type"] == "object" and tools[name]["description"]
        client = M.Client(base)
        for t in M.TOOLS:                       # another feature's tool is listed exactly when its endpoint exists
            if t.requires:
                assert (t.name in tools) == (client.status(t.method, t.path) != 404), t.name

        models, err = c.tool("list_models")
        assert not err and models["default"] == chat.default and models["models"] == [chat.default]
        info, _ = c.tool("model_info")
        assert info["vocab"] == chat.tok.vocab and info["layers"] == 2
        g, err = c.tool("generate", prompt="the cat", params={"max_new": 6, "seed": 3, "temp": 0})
        assert not err and g["reason"] in ("max", "stop", "length") and g["tokens"] <= 6
        assert g["context"][:g["prompt_tokens"]] == [0] + chat.tok.encode("the cat")
        gm, _ = c.tool("generate", messages=[{"role": "user", "content": "hi"}], params={"max_new": 4, "seed": 1})
        assert gm["prompt_tokens"] > 2
        tk, _ = c.tool("tokenize", text="the cat")
        assert tk["ids"] == chat.tok.encode("the cat")

        s, err = c.tool("inspect", ids=g["context"])
        assert not err and s["n_tokens"] == len(g["context"]) and s["n_layers"] == 2
        assert [p["id"] for p in s["positions"]] == g["context"]
        assert all(len(p["next_top3"]) == 3 for p in s["positions"]) and "surprisal" in s["positions"][1]
        assert len(s["layers"]) == 2 and len(s["layers"][0]["head_entropy"]) == s["heads"]
        assert len(s["logit_lens_last_position"]) == 2
        assert "data" not in json.dumps(s)                                          # no base64 arrays
        raw = json.loads(post(base + "/api/inspect", {"ids": g["context"]}))
        assert s["layers"][1]["lens_p"] == pytest.approx(np.mean(raw["layers"][1]["lens_p"]), rel=1e-3)

        a, err = c.tool("attention", trace=s["trace"], layer=1, query_pos=3, top_k=2)
        assert not err and a["query_pos"] == 3 and len(a["heads"]) == s["heads"]
        for h in a["heads"]:
            assert len(h["top"]) == 2 and all(k["pos"] <= 3 for k in h["top"])
            assert h["top"][0]["p"] >= h["top"][1]["p"]
        last, _ = c.tool("attention", trace=s["trace"], layer=0)
        assert last["query_pos"] == s["n_tokens"] - 1

        p, err = c.tool("position", trace=s["trace"], pos=2)
        assert not err and p["pos"] == 2 and p["token"] == s["positions"][2]["token"]
        assert len(p["logit_lens"]) == 2 and len(p["logit_lens"][0]["top"]) == 5
        assert len(p["residual"]) == 3 and p["residual"][0]["after"] == "embedding" and len(p["ffn"]) == 2

        arch, _ = c.tool("architecture")
        assert len(arch["layers"]) == 2 and "hist" not in json.dumps(arch)
        w, _ = c.tool("tensor_weights", name="layers.1.down.codes", size=8)
        assert w["shape"] == [64, 96] and w["matrix"]["rows"] <= 8 and w["matrix"]["cols"] <= 8
        assert sum(w["stats_of_sample"]["share"].values()) == pytest.approx(1)

        bad, err = c.tool("position", trace="nope", pos=0)          # a tool's failure: a result marked isError
        assert err and "error" in bad
        e = c.rpc("tools/call", {"name": "no_such_tool", "arguments": {}})["error"]
        assert e["code"] == -32602
        assert c.rpc("tools/call", {"name": "attention", "arguments": {"trace": s["trace"]}})["error"]["code"] == -32602
        assert c.rpc("no/such/method")["error"]["code"] == -32601
        c.send("{not json")
        assert c.recv()["error"]["code"] == -32700
    finally:
        c.close()


def test_mcp_hidden_tools_and_trimming(served):
    """A `requires` tool whose endpoint answers 404 is not listed and cannot be called; large results are trimmed."""
    base, _ = served
    extra = M.Tool("missing_feature", "an endpoint this server lacks", {}, "GET", "/api/no-such-feature", requires=True)
    here = M.Tool("present_feature", "an endpoint that exists", {}, "GET", "/api/arch", requires=True)
    srv = M.Server(M.Client(base), tools=[*M.TOOLS, extra, here])
    names = [t["name"] for t in srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]]
    assert "missing_feature" not in names and "present_feature" in names
    r = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "missing_feature"}})
    assert r["error"]["code"] == -32602
    down = M.Server(M.Client("http://127.0.0.1:9"), tools=[*M.TOOLS, extra])         # the chat server is not up
    listed = [t["name"] for t in down.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]]
    assert "inspect" in listed and "missing_feature" not in listed and down.available is None
    out = down.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_models"}})["result"]
    assert out["isError"] and "not reachable" in out["content"][0]["text"]
    big = {"xs": list(range(20000)), "s": "x" * 5000}
    t = M.trimmed(big, 4000)
    assert len(json.dumps(t)) <= 4000 and "_note" in t and t["xs"][-1].startswith("...")
    assert M.trimmed({"a": 1}) == {"a": 1}


def test_mcp_json_registered():
    """.mcp.json runs the MCP server written in tern through its launcher (docs/chat.md, MCP server); the Python server
    (python -m lens.mcp_server) answers the same and stays Ask Claude's (chat/claude.py)."""
    cfg = json.loads((ROOT / ".mcp.json").read_text())["mcpServers"]["ternary-inspector"]
    assert cfg["command"] == "bash" and cfg["args"] == ["scripts/mcp_tern.sh"]
    launcher = (ROOT / "scripts" / "mcp_tern.sh").read_text()
    assert "lens/tern/mcp_server.tern" in launcher and 'exec "$bin"' in launcher


# ------------------------------------------------------------------ /api/claude

def claude_events(base, body):
    req = urllib.request.Request(base + "/api/claude", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return [json.loads(line[6:]) for line in r.read().decode().split("\n") if line.startswith("data: ")]


def status_of(base, body):
    try:
        claude_events(base, body)
        return 200
    except urllib.error.HTTPError as e:
        return e.code


@pytest.fixture
def fake(served, tmp_path, monkeypatch):
    """The server with Ask Claude on, running tests/fake_claude.py; the runs' argv go to the returned log file."""
    base, chat = served
    log = tmp_path / "argv.jsonl"
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    chat.claude = C.Claude(base, command=[sys.executable, str(FAKE)], timeout=60)
    calls = []
    real = subprocess.Popen

    def spy(*a, **k):
        argv = a[0] if a else k.get("args", ())
        if str(FAKE) in [str(x) for x in argv]:      # (Claude's runs; not e.g. the lens's tern server of /api/inspect)
            calls.append(k)
        return real(*a, **k)
    monkeypatch.setattr(C.subprocess, "Popen", spy)
    yield base, chat, log, calls
    chat.claude = None


def runs(log):
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def test_claude_off(served):
    base, _ = served
    assert json.loads(urllib.request.urlopen(base + "/api/info").read())["claude"] is False
    assert status_of(base, {"question": "hi"}) == 403


def test_claude_relay(fake, tmp_path):
    base, chat, log, calls = fake
    assert json.loads(urllib.request.urlopen(base + "/api/info").read())["claude"] is True
    s = json.loads(post(base + "/api/inspect", {"text": "the cat sat"}))
    marker = tmp_path / "pwned"
    question = f'why? "; touch {marker}; $(touch {marker}) `touch {marker}`'
    ctx = {"model": chat.default, "trace": s["trace"], "layer": 1, "pos": 2, "head": -1, "tab": "act", "token": " cat"}
    ev = claude_events(base, {"question": question, "context": ctx})
    types = [e["type"] for e in ev]
    assert types[0] == "session" and types[-1] == "end" and ev[-1]["code"] == 0
    assert ev[0]["mcp"] == "connected" and "position" in ev[0]["tools"]
    text = "".join(e["text"] for e in ev if e["type"] == "delta")
    assert text.startswith("Let me look at the trace.At **layer 1, position 2**")      # deltas, not doubled
    tool = next(e for e in ev if e["type"] == "tool")
    assert tool["name"] == "position" and s["trace"] in tool["args"]
    res = next(e for e in ev if e["type"] == "tool_result")
    assert res["id"] == tool["id"] and not res["error"] and '"logit_lens"' in res["text"]
    result = next(e for e in ev if e["type"] == "result")
    assert result["total_cost_usd"] == 0.0123 and result["duration_ms"] == 2345 and not result["error"]
    session = ev[0]["session_id"]

    (run,) = runs(log)
    argv = run["argv"]
    assert argv[0] == "-p" and question in argv[1] and f"trace '{s['trace']}'" in argv[1] and "position 2" in argv[1]
    assert argv[argv.index("--allowedTools") + 1] == "mcp__ternary-inspector__*"
    denied = argv[argv.index("--disallowedTools") + 1].split(",")
    assert {"Bash", "Edit", "Write", "NotebookEdit", "WebFetch"} <= set(denied)
    assert argv[argv.index("--tools") + 1] == "" and "--strict-mcp-config" in argv
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert argv[argv.index("--output-format") + 1] == "stream-json" and "--verbose" in argv
    cfg = json.loads(Path(argv[argv.index("--mcp-config") + 1]).read_text())["mcpServers"]["ternary-inspector"]
    assert cfg["args"] == ["-m", "lens.mcp_server", "--url", base]
    assert "--resume" not in argv and not marker.exists()
    assert calls and all(not k.get("shell") for k in calls) and calls[0]["start_new_session"]

    ev2 = claude_events(base, {"question": "and layer 0?", "context": ctx, "session": session})
    assert ev2[0]["session_id"] == session
    argv2 = runs(log)[-1]["argv"]
    assert argv2[argv2.index("--resume") + 1] == session and runs(log)[-1]["cwd"] == run["cwd"]

    for bad in ({"question": ""}, {"question": "x", "session": "--dangerously-skip-permissions"},
                {"question": "x", "session": "abc"}):
        assert status_of(base, bad) == 400
    assert len(runs(log)) == 2


def test_claude_errors_busy_timeout(fake, monkeypatch):
    base, chat, log, _ = fake
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "fail")
    ev = claude_events(base, {"question": "x"})
    err = next(e for e in ev if e["type"] == "error")
    assert "code 3" in err["message"] and "fake failure" in err["message"] and ev[-1] == {"type": "end", "code": 3}
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")
    chat.claude.timeout = 3
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("ev", claude_events(base, {"question": "x"})))
    t.start()
    for _ in range(100):
        if len(runs(log)) == 2:
            break
        time.sleep(0.05)
    assert status_of(base, {"question": "y"}) == 409                  # one run at a time
    t.join(30)
    assert any(e["type"] == "error" and "timed out" in e["message"] for e in out["ev"])
    pid = runs(log)[1]["pid"]
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_claude_disconnect_kills(fake, monkeypatch):
    base, chat, log, _ = fake
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")
    host, port = base.split("//")[1].split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=30)
    conn.request("POST", "/api/claude", body=json.dumps({"question": "x"}), headers={"Content-Type": "application/json"})
    sock = conn.sock
    r = conn.getresponse()
    assert r.status == 200
    assert json.loads(r.fp.readline()[6:])["type"] == "session"
    pid = runs(log)[0]["pid"]
    os.kill(pid, 0)                                                   # running
    r.close()
    sock.close()
    conn.close()
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the run was not killed when the client went away")
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "answer")
    for _ in range(50):                                               # the lock is free again
        if status_of(base, {"question": "x"}) == 200:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the lock was not released")


# ------------------------------------------------------------------ the UI, in headless Chromium

UI_SCRIPT = r"""
const { chromium } = require(process.env.PW_DIR + "/node_modules/playwright");
(async () => {
  const [base, shots] = process.argv.slice(2);
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  const errors = [], out = {};
  async function page(opts) {
    const ctx = await browser.newContext(opts);
    const p = await ctx.newPage();
    p.on("pageerror", e => errors.push(String(e)));
    p.on("console", m => { if (m.type() === "error" && !m.text().startsWith("Failed to load resource")) errors.push(m.text()); });
    p.on("response", r => { if (r.status() >= 400 && !r.url().endsWith("/favicon.ico")) errors.push(`${r.status()} ${r.url()}`); });
    return p;
  }
  async function scenario(name, opts) {
    const p = await page(opts);
    await p.goto(base + "/inspect");
    await p.waitForSelector("#claude-open:not([hidden])");
    await p.click('[data-tab="act"]');
    await p.selectOption("#source", "text");
    await p.fill("#text", "Once upon a time there was a little cat. The cat liked to play in the sun.");
    await p.click("#run");
    await p.waitForSelector("#toks .tok");
    await p.locator("#toks .tok").nth(3).click();
    await p.click("#claude-open");
    out[name + "_about"] = await p.textContent("#cl-about");
    await p.fill("#cl-q", "Why does layer 1 predict this token here?");
    await p.keyboard.press("Enter");
    await p.waitForSelector(".cl-meta", { timeout: 60000 });
    out[name + "_meta"] = await p.textContent(".cl-meta");
    out[name + "_answer"] = await p.textContent(".cl-ans");
    await p.locator(".cl-tool summary").first().click();
    await p.screenshot({ path: `${shots}/inspect_claude_${name}.png` });
    out[name + "_links"] = await p.locator(".cl-link").allTextContents();
    const link = p.locator(".cl-link").filter({ hasText: /^position 2$/ });
    await link.click();
    out[name + "_pos"] = await p.textContent("#posbox h2");
    out[name + "_scroll"] = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    await p.context().close();
  }
  await scenario("light", { viewport: { width: 1280, height: 860 }, colorScheme: "light" });
  await scenario("dark", { viewport: { width: 1280, height: 860 }, colorScheme: "dark" });
  await scenario("phone", { viewport: { width: 390, height: 844 }, colorScheme: "light", deviceScaleFactor: 2 });
  for (const [name, opts] of [["chat", { viewport: { width: 1280, height: 700 } }], ["chat_phone", { viewport: { width: 390, height: 700 } }]]) {
    const p = await page(opts);
    await p.goto(base + "/");
    await p.waitForFunction(() => !document.getElementById("ask-claude").hidden);
    await p.screenshot({ path: `${shots}/${name}.png` });
    if (name === "chat_phone") {
      await p.click("#toggle-settings");
      out.narrow_link = await p.isVisible("#ask-claude-narrow");
      await p.screenshot({ path: `${shots}/chat_phone_settings.png` });
    }
    out[name + "_scroll"] = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    await p.context().close();
  }
  await browser.close();
  console.log(JSON.stringify({ errors, out }));
})().catch(e => { console.log(JSON.stringify({ errors: ["driver: " + e.stack], out: {} })); process.exit(0); });
"""


@pytest.mark.skipif(not (PLAYWRIGHT and Path(PLAYWRIGHT, "node_modules", "playwright").exists() and Path(CHROME).exists()
                         and shutil.which("node")), reason="set TERN_PLAYWRIGHT to a directory with playwright installed")
def test_ui_headless(fake, tmp_path):
    base, _, _, _ = fake
    shots = Path(os.environ.get("TERN_SCREENSHOTS") or tmp_path)
    shots.mkdir(parents=True, exist_ok=True)
    (tmp_path / "ui.js").write_text(UI_SCRIPT)
    r = subprocess.run(["node", str(tmp_path / "ui.js"), base, str(shots)], capture_output=True, text=True, timeout=300,
                       env={**os.environ, "PW_DIR": PLAYWRIGHT, "CHROME": CHROME})
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["errors"] == [], res["errors"]
    o = res["out"]
    for name in ("light", "dark", "phone"):
        assert o[name + "_about"].startswith("about: layer") and "position 3" in o[name + "_about"]
        assert "$0.0123" in o[name + "_meta"] and "Let me look at the trace" in o[name + "_answer"]
        assert o[name + "_links"] == ["layer 1, position 3", "position 2"] and o[name + "_pos"] == "Position 2"
        assert o[name + "_scroll"] <= 0
    assert o["chat_scroll"] <= 0 and o["chat_phone_scroll"] <= 0 and o["narrow_link"]
    for f in ("inspect_claude_light", "inspect_claude_dark", "inspect_claude_phone", "chat", "chat_phone"):
        assert (shots / f"{f}.png").stat().st_size > 1000
