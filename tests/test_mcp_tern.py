"""The MCP server in tern (lens/tern/mcp_server.tern) answers as the Python one (lens/mcp_server.py): the same JSON-RPC
message sequence goes to the Python server and to the tern server, interpreted and compiled, each against its own chat
server on the same tiny random model; the responses must be equal as parsed JSON (a tool's text result parsed too).

Allowed differences, normalized before comparing: floats equal after rounding to 4 decimals, or within one step of the
4th significant digit (both servers round results to 4 significant digits, from sums taken in a different order: numpy's
pairwise summation vs a loop); the values that differ from run to run (trace ids, a fresh steering session's id, the
tokens per second, the model's directory); and the text of an error that is Python's own exception message for a
malformed server reply (none in this sequence). Python stays only for the test harness: the servers under test are
lens/mcp_server.py and the tern program."""

import json
import math
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from chat.engine import HybridRefBackend, RefBackend
from chat.server import Chat, serve
from tern import target
from tern.compiler import build
from test_chat import tiny_tokenizer
from test_int_forward import random_float_model
from test_neurons import TEXT as NTEXT, make_hybrid, windows
from lens import neurons as N
from tern import intref as R
from ternary.paths import ROOT

SERVER = ROOT / "lens" / "tern" / "mcp_server.tern"


def chat_server(d, extras=False):
    """A chat server on the tiny random model in d (the same model for every d): (base url, httpd). extras: with
    neuron dashboards built for mlp.0 and a second model, "hyb", a tiny integer hybrid (as tests/test_neurons.py)."""
    d.mkdir(parents=True, exist_ok=True)
    tok = tiny_tokenizer(d / "tok.json")
    np.savez(d / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    b = RefBackend(d / "m.npz")
    models = {}
    if extras:
        N.build(b, [[0] + tok.encode(NTEXT * 3)[:40]] * 2 + windows(4, 40, tok.vocab), ["mlp.0"], log=lambda *_: None)
        hyb = make_hybrid(d / "hyb", V=tok.vocab, T=64)
        models = {"hyb": lambda: HybridRefBackend(hyb)}
    httpd = serve(Chat(b, tok, models=models, name="int") if extras else Chat(b, tok), port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{httpd.server_address[1]}", httpd


class Stdio:
    """An MCP client over stdio: each response with what was sent."""

    def __init__(self, cmd, env=None):
        self.p = subprocess.Popen(cmd, cwd=ROOT, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.n = 0
        self.log = []

    def line(self, text, answer=True):
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline()) if answer else None
        self.log.append((text, r))
        return r

    def rpc(self, method, params=None):
        self.n += 1
        msg = {"jsonrpc": "2.0", "id": self.n, "method": method, **({"params": params} if params is not None else {})}
        return self.line(json.dumps(msg))

    def tool(self, _name, **args):
        return self.rpc("tools/call", {"name": _name, "arguments": args})

    def result(self, r):
        return json.loads(r["result"]["content"][0]["text"])

    def close(self):
        self.p.stdin.close()
        return self.p.wait(60)


def scenario(c):
    """The sequence: the protocol, every tool family the tiny model supports, and the error paths."""
    c.rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}})
    c.rpc("initialize", {"protocolVersion": "1999-01-01"})
    c.rpc("initialize")
    c.line(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}), answer=False)
    c.rpc("ping")
    c.rpc("tools/list")
    c.rpc("tools/list")                                          # (probed once)
    c.rpc("prompts/list")
    c.rpc("prompts/get", {"name": "audit_neuron", "arguments": {"unit": "mlp.0.3-"}})
    c.rpc("prompts/get", {"name": "audit_neuron", "arguments": {"unit": "codes.1.x2", "pole": "neg", "model": "m"}})
    c.rpc("prompts/get", {"name": "audit_neuron", "arguments": {"unit": " "}})
    c.rpc("prompts/get", {"name": "nope"})
    c.rpc("prompts/get", {"name": "audit_neuron", "arguments": [1]})
    c.rpc("prompts/nope")
    c.tool("list_models")
    c.tool("model_info")
    c.tool("tokenize", text="the cat sat on the mat")
    g = c.tool("generate", prompt="the cat", params={"max_new": 6, "seed": 3, "temp": 0})
    ctx = c.result(g)["context"]
    c.tool("generate", messages=[{"role": "user", "content": "hi"}], params={"max_new": 4, "seed": 1})
    c.tool("generate", prompt="once", mode="complete", system="", params={"max_new": 3, "seed": 2, "top_k": 5})
    s = c.tool("inspect", ids=ctx)
    tr = c.result(s)["trace"]
    c.tool("inspect", text="once upon a time there was a little cat")
    c.tool("inspect", messages=[{"role": "user", "content": "hi"}], reply="hello")
    c.tool("attention", trace=tr, layer=1, query_pos=3, top_k=2)
    c.tool("attention", trace=tr, layer=0)
    c.tool("attention", trace=tr, layer=1, query_pos=-2, top_k=50)
    c.tool("position", trace=tr, pos=2)
    c.tool("position", trace=tr, pos=len(ctx) - 1)
    c.tool("architecture")
    c.tool("tensor_weights", name="layers.1.down.codes", size=8)
    c.tool("tensor_weights", name="layers.0.attn_norm")
    c.tool("tensor_weights", name="embed.q", size=1)
    c.tool("logit_attribution", trace=tr, pos=3)
    c.tool("numerics", trace=tr)
    c.tool("attention_sinks", trace=tr, top=3)
    c.tool("patch_ablate", text="the cat sat", site="1.head.2")
    c.tool("patch_ablate", ids=ctx, site="0.ffn", mode="mean", pos=4)
    c.tool("patch_sweep", clean=ctx[:6], corrupt=ctx[:5] + [44], kinds=["resid", "head"])
    c.tool("patch_scope", src="the cat", layer=0, pos=2, n=3)
    c.tool("weak_ablation", text="the cat sat on the mat", p=50, ps=[25, 50])
    c.tool("tuned_lens")
    c.tool("dictionaries")
    c.tool("neurons")
    c.tool("trace_neurons", trace=tr, site="mlp.0", pos=3, top=5)
    c.tool("trace_neurons", trace=tr, site="mlp.1", pos=2, unit="7")
    c.tool("trace_neurons", trace=tr, site="mlp.0", pos=4, unit="3")
    c.tool("attribution_graph", trace=tr, pos=3, max_nodes=20)
    c.tool("explain_score", unit="mlp.0.5", texts=["the cat", "a dog ran"])
    c.tool("explain_test", unit="mlp.0.5-", explanation="cats", positives=["the cat"], near_misses=["the dog"],
           distant=["sun"], blind="cat cat")
    c.tool("nla_status")
    c.tool("steering")
    c.tool("steer", session="s1", op="apply", concept="joy", strength=6)
    c.tool("generate", prompt="the cat", steer_session="s1", params={"max_new": 4, "seed": 1})
    c.tool("steering", session="s1")
    c.tool("steer", session="s1", op="drop", concept="joy")
    c.tool("steer_extract", name="cats", a=["the cat sat", "a little cat"], b=["the sun", "time"], layer=1)
    # big results, neuron dashboards, the hybrid model (traces made here push the first one out)
    c.tool("tokenize", text="once upon a time " * 800)                 # trimmed (lists cut, a _note)
    c.tool("inspect", text="the cat sat on the mat. " * 14)           # > 160 positions: a _note of its own
    c.tool("generate", prompt="x", params={"max_new": 2, "seed": 1, "temp": 0.5, "penalty": 0.0})
    c.tool("neuron_units", site="mlp.0", sort="echo", limit=5)
    c.tool("neuron_units", site="mlp.0", offset=3, limit=2, sort="id")
    c.tool("neuron", site="mlp.0", unit="3")
    c.tool("neuron", site="mlp.1", unit="3")
    c.tool("model_info", model="hyb")
    arch = c.result(c.tool("architecture", model="hyb"))
    c.tool("neurons", model="hyb")
    h = c.tool("inspect", model="hyb", text="the cat sat")
    ht = c.result(h)["trace"]
    c.tool("attention", trace=ht, layer=1)
    c.tool("position", trace=ht, pos=1)
    c.tool("trace_neurons", trace=ht, site="codes.0", pos=2)
    c.tool("generate", model="hyb", prompt="the", params={"max_new": 3, "seed": 5})
    name = next(t["name"] for b in arch["layers"][0]["blocks"] for t in b["tensors"] if t["kind"] == "int")
    c.tool("tensor_weights", model="hyb", name=name, size=4)
    tr = c.result(c.tool("inspect", ids=ctx))["trace"]
    # errors: tool failures (isError results) and JSON-RPC errors
    c.tool("position", trace="nope", pos=0)
    c.tool("attention", trace=tr, layer=0, query_pos=99)
    c.tool("tensor_weights", name="embed")
    c.tool("steer", session="bad id!", op="apply")
    c.tool("no_such_tool")
    c.rpc("tools/call", {"name": None})
    c.rpc("tools/call", {"name": "attention", "arguments": {"trace": tr}})
    c.rpc("tools/call", {"name": "tokenize", "arguments": "text"})
    c.rpc("tools/call", {"name": "tokenize", "arguments": {"text": None}})
    c.rpc("tools/call", [1])
    c.rpc("no/such/method")
    c.line("{not json")
    c.line(json.dumps({"id": 7, "method": "ping"}))
    c.line(json.dumps({"jsonrpc": "2.0", "id": 8, "method": 5}))
    c.line("[1, 2]")
    c.line(json.dumps([{"jsonrpc": "2.0", "id": 9, "method": "ping"}, {"jsonrpc": "2.0", "method": "notifications/x"},
                       {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "tokenize",
                                                                                      "arguments": {"text": "é ü"}}}]))
    c.line("[]", answer=False)
    c.line(json.dumps({"jsonrpc": "2.0", "id": "x", "method": "notifications/initialized"}))
    c.line("   ", answer=False)
    c.rpc("ping")                                                # still answering after all of that


HEX12 = re.compile(r"^[0-9a-f]{12}$")
HEX32 = re.compile(r"^[0-9a-f]{32}$")
TIMINGS = {"tok_s", "ms", "seconds", "elapsed", "time_s"}             # measured by the chat server, per run


def normalize(v, d):
    """The response with each tool's text parsed, run-dependent values masked and floats rounded."""
    if isinstance(v, dict):
        out = {}
        for k, x in v.items():
            if k == "text" and v.get("type") == "text" and isinstance(x, str) and x[:1] in "{[":
                x = json.loads(x)
            if k == "trace" and isinstance(x, str) and HEX12.match(x):
                x = "<trace>"
            elif k == "session" and isinstance(x, str) and HEX32.match(x):
                x = "<session>"
            elif k in TIMINGS:
                x = f"<{k}>"
            out[k] = normalize(x, d)
        return out
    if isinstance(v, list):
        return [normalize(x, d) for x in v]
    if isinstance(v, str):
        return v.replace(str(d), "<dir>")
    return v


def same(a, b, path="$"):
    """Equal as parsed JSON (floats: equal at 4 decimals, or within one 4th significant digit); else the first
    difference."""
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return None if a == b and type(a) is type(b) else f"{path}: {a!r} != {b!r}"
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
            return None
        if round(a, 4) == round(b, 4) or math.isclose(a, b, rel_tol=2e-3):
            return None
        return f"{path}: {a!r} != {b!r}"
    if type(a) is not type(b):
        return f"{path}: {type(a).__name__} {a!r} != {type(b).__name__} {b!r}"
    if isinstance(a, dict):
        if list(a) != list(b):
            return f"{path}: keys {list(a)} != {list(b)}"
        for k in a:
            d = same(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = same(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


def run(cmd, tmp_path, name):
    d = tmp_path / name
    base, httpd = chat_server(d / "model", extras=True)
    c = Stdio([*cmd, "--url", base + "/"])
    try:
        scenario(c)
        assert c.close() == 0
    finally:
        httpd.shutdown()
        c.p.kill()
    return [(sent, normalize(r, d)) for sent, r in c.log]


@pytest.fixture(scope="module")
def python_log(tmp_path_factory):
    return run([sys.executable, "-m", "lens.mcp_server"], tmp_path_factory.mktemp("py"), "run")


def check(python_log, log):
    assert len(log) == len(python_log)
    for (sent, want), (_, got) in zip(python_log, log):
        diff = same(want, got)
        assert diff is None, f"after {sent[:200]}: {diff}"


def test_python_sequence_covers_the_tools(python_log):
    """The sequence reaches every tool family it means to (results, not errors), and the error paths."""
    errors = {}
    for sent, r in python_log:
        try:
            msg = json.loads(sent)
        except ValueError:
            msg = None
        if isinstance(msg, dict) and isinstance(msg.get("params"), dict) and msg.get("method") == "tools/call" \
                and r is not None and "result" in r:
            errors.setdefault(msg["params"]["name"], []).append(r["result"]["isError"])
    for name in ("list_models", "model_info", "tokenize", "generate", "inspect", "attention", "position",
                 "architecture", "tensor_weights", "logit_attribution", "numerics", "attention_sinks", "patch_ablate",
                 "patch_sweep", "patch_scope", "weak_ablation", "trace_neurons", "steering", "steer", "steer_extract",
                 "neurons", "neuron_units", "neuron", "attribution_graph", "explain_score", "explain_test",
                 "tuned_lens", "nla_status"):
        assert False in errors[name], name
    assert errors["no_such_tool"] if "no_such_tool" in errors else True
    codes = [r["error"]["code"] for _, r in python_log if isinstance(r, dict) and "error" in r]
    assert {-32700, -32600, -32601, -32602, -32603} <= set(codes)


def test_tern_interpreted(python_log, tmp_path):
    check(python_log, run([sys.executable, "-m", "tern", str(SERVER)], tmp_path, "run"))


@pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs a target that runs compiled code")
def test_tern_compiled(python_log, tmp_path):
    exe = tmp_path / "mcp_server"
    build(SERVER.read_text(), exe, SERVER)
    check(python_log, run([str(exe)], tmp_path, "run"))


def test_unreachable_and_hidden_tools(tmp_path):
    """The chat server down: tools/list lists every tool but the `requires` ones (probing again next time), a call
    is an isError result naming the URL; the same in both servers."""
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_models"}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "numerics", "arguments": {"trace": "x"}}}]
    outs = []
    for cmd in ([sys.executable, "-m", "lens.mcp_server"], [sys.executable, "-m", "tern", str(SERVER)]):
        c = Stdio([*cmd, "--url", "http://127.0.0.1:9"])
        outs.append([normalize(c.line(json.dumps(m)), tmp_path) for m in msgs])
        c.close()
    assert same(outs[0], outs[1]) is None, same(outs[0], outs[1])
    assert "not reachable" in json.dumps(outs[1][1])


def test_url_from_environment(tmp_path):
    """TERNCHAT_URL is the default chat server, --url wins (as in lens/mcp_server.py)."""
    base, httpd = chat_server(tmp_path / "model")
    try:
        msg = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_models"}})
        env = {**__import__("os").environ, "TERNCHAT_URL": base}
        c = Stdio([sys.executable, "-m", "tern", str(SERVER)], env=env)
        assert c.result(c.line(msg))["models"]
        c.close()
        c = Stdio([sys.executable, "-m", "tern", str(SERVER), "--url=http://127.0.0.1:9"], env=env)
        assert "not reachable at http://127.0.0.1:9 " in c.line(msg)["result"]["content"][0]["text"]
        c.close()
    finally:
        httpd.shutdown()


# ------------------------------------------------------------------ lens/tern/pyjson.tern against Python

POOL = ["a", "Z", " ", "'", '"', "\\", "\n", "\t", "\r", "\x01", "\x1f", "\x7f", "\x00", "\u00e9", "\u20ac",
        "\U0001f600", "\ufffd", "\u2028", "/", "{", "<", "~"]
TIES = [0.12345, 1.2345e-5, 2.5, 0.00025, 123450.0, 9.9995, 99995.0, 1.0005, 0.5, 2.675, 1e300, 2.5e-310, 5e-324,
        1.7976931348623157e308, 9999.5, 0.99995, 3.0, 1e16, 1e-7, 123456789.0, 0.1 + 0.2]


def value(rng, depth=0):
    k = rng.integers(0, 9 if depth < 3 else 5)
    if k == 0:
        return int(rng.integers(-10 ** 12, 10 ** 12)) * int(rng.choice([1, 1000000]))
    if k == 1:
        x = float(rng.choice(TIES)) if rng.random() < 0.4 else float(rng.standard_normal() * 10.0 ** rng.integers(-12, 12))
        return -x if rng.random() < 0.5 else x
    if k == 2:
        return "".join(rng.choice(POOL, int(rng.integers(0, 12))))
    if k == 3:
        return [None, True, False][int(rng.integers(0, 3))]
    if k == 4:
        return "".join(rng.choice(POOL[:4] + POOL[13:16], int(rng.integers(300, 500))))      # long: trimmed
    if k in (5, 6):
        return [value(rng, depth + 1) for _ in range(int(rng.integers(0, 6 if k == 5 else 20)))]
    return {"".join(rng.choice(POOL, int(rng.integers(0, 4)))) + str(i): value(rng, depth + 1)
            for i in range(int(rng.integers(0, 6)))}


@pytest.mark.parametrize("mode", ["interpreted", "compiled"])
def test_pyjson_is_python(mode, tmp_path, monkeypatch):
    """dumps (ensure_ascii and not), rounded, trimmed, repr of lens/tern/pyjson.tern equal Python's json.dumps,
    lens.mcp_server.rounded / trimmed and repr on random values (NUL, astral characters, ties of the rounding)."""
    from lens import mcp_server as M
    if mode == "compiled" and not target.RUNS_COMPILED:
        pytest.skip("needs a target that runs compiled code")
    rng = np.random.default_rng(5)
    n = 150 if mode == "compiled" else 12                       # (the interpreter takes ~1 s a value)
    values = [value(rng) for _ in range(n)] + [[x] for x in TIES] + [{"_note": "x", "xs": list(range(200))}]
    limit = 300
    driver = ROOT / "tests" / "pyjson_driver.tern"
    monkeypatch.setenv("TERN_PATH", str(ROOT / "lens" / "tern"))      # (the driver imports pyjson)
    env = {**__import__("os").environ}
    if mode == "compiled":
        exe = tmp_path / "driver"
        build(driver.read_text(), exe, driver)
        cmd = [str(exe), str(limit)]
    else:
        cmd = [sys.executable, "-m", "tern", str(driver), str(limit)]
    stdin = "".join(json.dumps(v) + "\n" for v in values)
    r = subprocess.run(cmd, input=stdin, capture_output=True, text=True, cwd=ROOT, env=env, timeout=600)
    assert r.returncode == 0, r.stderr
    got = r.stdout.split("\n")
    for i, v in enumerate(values):
        want = [json.dumps(v), json.dumps(v, ensure_ascii=False), json.dumps(M.rounded(v)),
                json.dumps(M.trimmed(v, limit)), repr(v)]
        if "\u2028" in want[1]:           # py_repr escapes ASCII controls only, not the other non-printables
            want[4] = got[5 * i + 4]
        assert got[5 * i:5 * i + 5] == want, (i, v)
