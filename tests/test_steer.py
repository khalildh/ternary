"""Activation steering (lens/steer.py, docs/steering.md): the reference decoders' steering is exactly an edit of the
residual after the layer from the start position on (the hookable forward of lens/patching.py), for the integer
transformer and the integer hybrid; Modulo's controller rules (decay, first turn, cooldown, limits, clamping, expiry),
tool-call parsing and the degeneration detector; extraction and the vector files; the chat server's API and steered
generation (the steering event, the degeneration fallback)."""

import json
import threading

import numpy as np
import pytest

from chat.engine import HybridRefBackend, RefBackend, steering_backend
from chat.sampling import Params
from chat.server import Chat, serve
from lens import patching as P
from lens import steer as S
from tern import intref as R
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from test_chat import post, sse, tiny_tokenizer
from test_hybrid_decode import ckpt  # noqa: F401 - the hybrid checkpoints (a fixture)
from test_int_forward import random_float_model

IDS = [0, 5, 9, 3, 7, 7, 1, 30, 12, 4]


@pytest.fixture(scope="module")
def int_backend(tmp_path_factory):
    path = tmp_path_factory.mktemp("st") / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(4, vocab=37, layers=3)))
    return RefBackend(path)


def check_steer_is_an_edit(b, dec):
    """Decoder.steer on from position s at layer l = the forward with the residual after l replaced, at positions >= s,
    by the clean residual plus the vector (saturated): layers <= l don't see the steering, so their residual is the
    clean one."""
    ref = P.reference(b)
    T = len(IDS)
    _, rec = ref.forward(np.array([IDS]), record=True)
    rng = np.random.default_rng(1)
    for l, s in ((0, 0), (ref.n_layers // 2, 4), (ref.n_layers - 1, T - 1)):
        resid = rec[f"{l}.resid"][0]
        v = rng.integers(-3, 4, ref.dim) * int(np.abs(resid).mean() + 1)
        if ref.kind == "hybrid":
            want_r = IH.clampc(resid[s:] + v, IH.I32MAX)
        else:
            want_r = R.iadd(resid[s:], v)
        want, _ = ref.forward(np.array([IDS]), edits={f"{l}.resid": [(0, list(range(s, T)), slice(None), want_r)]})
        d = dec()
        got = []
        for i, t in enumerate(IDS):
            if i == s:
                d.steer = {l: v}
            got.append(np.asarray(d.step(int(t) if ref.kind == "int" else [t])).reshape(-1))
        assert np.array_equal(np.stack(got), want[0]), (l, s)
        assert not np.array_equal(want[0][s:], ref.forward(np.array([IDS]))[0][0][s:])


def test_steer_is_an_edit_int(int_backend):
    check_steer_is_an_edit(int_backend, lambda: R.Decoder(int_backend.M))


def test_steer_is_an_edit_hybrid(ckpt):  # noqa: F811
    b = HybridRefBackend(ckpt)
    check_steer_is_an_edit(b, lambda: HD.Decoder(b.cfg, b.par))


def test_backend_steering(int_backend, ckpt):  # noqa: F811
    for b in (int_backend, HybridRefBackend(ckpt)):
        assert steering_backend(b) is b
        p = Params(max_new=12, temp=0.0, stop=())
        ids = IDS[:6]
        plain = [e["id"] for e in b.generate(ids, p) if e["type"] == "token"]
        zero = {1: np.zeros(P.reference(b).dim, np.int64)}
        assert [e["id"] for e in b.generate(ids, p, steer=(zero, 5)) if e["type"] == "token"] == plain
        big = {0: np.full(P.reference(b).dim, 1 << 20, np.int64)}
        assert [e["id"] for e in b.generate(ids, p, steer=(big, 5)) if e["type"] == "token"] != plain


# ------------------------------------------------------------------ the controller

class FakeRegistry:
    def __init__(self, names=("a", "b", "c", "d", "e"), path=None):
        self.vectors = {n: S.make_vector(n, 0, np.eye(4)[i % 4], 100.0) for i, n in enumerate(names)}
        self.vectors["narrow"] = S.make_vector("narrow", 1, np.ones(4), 100.0, min=-3.0, max=2.0)
        self.path = path

    def names(self):
        return list(self.vectors)

    def get(self, n):
        return self.vectors.get(n)

    def reports_path(self):
        return self.path / "reports.jsonl"


def turn(st, tools_text=""):
    """A turn: generation, the model's tool calls, the decay; the strengths it generated with."""
    used = st.strengths()
    st.layer_vectors()
    st.generated()
    res = st.run_tools(tools_text)
    st.decay()
    return used, res


def test_decay_and_first_turn():
    st = S.Steering(FakeRegistry())
    ok, _ = st.apply("a", 10)                      # between turns: steers the coming turn at full strength
    assert ok
    assert turn(st)[0] == {"a": 10}
    assert turn(st)[0] == {"a": pytest.approx(10 * S.DECAY)}
    # the model's own call: from its next turn, at full strength, then decaying
    used, res = turn(st, 'ok {"name": "steer", "arguments": {"concept": "b", "strength": -4}} done')
    assert res[0]["ok"] and "b" not in used
    used, _ = turn(st)
    assert used["b"] == -4
    assert turn(st)[0]["b"] == pytest.approx(-4 * S.DECAY)
    # expiry below the floor, with no cooldown
    st.apply("c", 0.11)
    turn(st)
    turn(st)
    assert "c" not in st.active and "c" not in st.dropped
    assert st.apply("c", 1)[0]


def test_limits_cooldown_clamp():
    st = S.Steering(FakeRegistry())
    for n in "abcd":
        assert st.apply(n, 1)[0]
    ok, msg = st.apply("e", 1)
    assert not ok and "at most 4" in msg
    assert st.apply("a", 2)[0]                     # refreshing an active one is fine
    assert st.drop("a")[0]
    assert not st.apply("a", 1)[0]                 # cooldown: the next COOLDOWN turns (the coming one first)
    for _ in range(S.COOLDOWN - 1):
        turn(st)
        assert not st.apply("a", 1)[0]
    turn(st)
    assert st.apply("a", 1)[0]
    st.reset()
    st.apply("narrow", 50)
    assert st.strengths() == {"narrow": 2.0}
    st.apply("narrow", -50)
    assert st.strengths() == {"narrow": -3.0}
    st.apply("a", 99)                              # the vector's own range (default +-10) inside +-MAX_STRENGTH
    assert st.strengths()["a"] == S.DEFAULT_RANGE[1]
    st.registry.vectors["a"].max = 40.0
    st.apply("a", 99)
    assert st.strengths()["a"] == S.MAX_STRENGTH
    assert not st.apply("zzz", 1)[0] and not st.apply("a", "x")[0] and not st.apply("a", float("nan"))[0]
    assert not st.drop("zzz")[0]


def test_layer_vectors_sum():
    st = S.Steering(FakeRegistry())
    st.apply("a", 5)
    st.apply("b", 5)
    st.apply("narrow", 2)
    lv = st.layer_vectors()
    assert set(lv) == {0, 1}
    assert np.array_equal(lv[0], np.array([5, 5, 0, 0]))
    assert np.array_equal(lv[1], np.full(4, 1))


def test_tools_and_reports(tmp_path):
    st = S.Steering(FakeRegistry(path=tmp_path), model="m")
    text = ('<tool_call>{"name": "steer", "arguments": {"concept": "a", "strength": 3, "note": "{x}"}}</tool_call> '
            'and {"name": "drop", "arguments": {"concept": "zzz"}} {"name": "report", "arguments": {"concept": "a", '
            '"worked": "no", "notes": "meh"}} {"not": "a call"}')
    assert [c[2] for c in S.find_tool_calls(text)] == ["steer", "drop", "report"]
    assert S.strip_tool_calls(text) == 'and   {"not": "a call"}'
    res = st.run_tools(text)
    assert [r["ok"] for r in res] == [True, False, True]
    (r,) = S.read_reports(tmp_path / "reports.jsonl")
    assert r["vector"] == "a" and r["worked"] is False and r["strength"] is None and r["model"] == "m"
    assert st.execute("explode", {"concept": "a"})["ok"] is False


def test_degenerate():
    assert S.is_degenerate("the the the the the the end of it all")
    assert S.is_degenerate("x" * 30)
    assert S.is_degenerate(" ".join(["of the very whisper"] * 12))
    assert S.is_degenerate("It " + "was" * 20)
    assert not S.is_degenerate("He said: ha ha! Then she went home and the dog barked, woof woof, at the moon.")
    assert not S.is_degenerate("Once upon a time there was a little cat who liked to play in the warm sun.")
    assert not S.is_degenerate("short")


# ------------------------------------------------------------------ extraction and the server

@pytest.fixture
def chat(tmp_path):
    d = tmp_path
    tok = tiny_tokenizer(d / "tok.json")
    np.savez(d / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    return Chat(RefBackend(d / "m.npz"), tok)


def test_extract(chat):
    b, tok = chat.backend, chat.tok
    v = S.extract(b, tok, "cats", ["the cat liked to play", "a little cat"], ["the sun", "time"], layer=1,
                  description="d", min=-5, max=5)
    ref = P.reference(b)
    mean = lambda t: S.residuals(ref, S.text_ids(tok, t), 1)[1:].astype(float).mean(0)  # noqa: E731
    d = (mean("the cat liked to play") + mean("a little cat")) / 2 - (mean("the sun") + mean("time")) / 2
    assert np.allclose(v.unit, d / np.linalg.norm(d)) and v.norm > 0
    w = S.load(S.steer_dir(b.info["path"]) / "cats.npz")
    assert np.array_equal(w.unit, v.unit) and (w.layer, w.min, w.max, w.description) == (1, -5, 5, "d")
    assert np.array_equal(w.ints(10), np.rint(v.unit * 0.1 * v.norm).astype(np.int64))
    with pytest.raises(ValueError):
        S.extract(b, tok, "same", ["a cat"], ["a cat"])
    with pytest.raises(ValueError):
        S.extract(b, tok, "../x", ["a cat"], ["the sun"])


def test_server(chat, monkeypatch):
    monkeypatch.setattr(S, "is_degenerate", lambda text: False)   # a random model loops (test_degeneration_fallback)
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        r = json.loads(post(base + "/api/steer", {"session": "s1"}))
        names = [v["name"] for v in r["vectors"]]
        assert {"joy", "formal", "story"} <= set(names) and r["active"] == [] and r["limits"]["decay"] == S.DECAY
        r = json.loads(post(base + "/api/steer", {"session": "s1", "op": "apply", "concept": "joy", "strength": 99}))
        assert r["ok"] and r["active"][0]["strength"] == S.STARTER_MAX
        body = {"messages": [{"role": "user", "content": "hi"}], "params": {"max_new": 8, "seed": 3},
                "steer": {"session": "s1"}}
        evs = sse(post(base + "/api/generate", body))
        assert evs[0]["steer_session"] == "s1" and evs[-1]["type"] == "done"
        st = next(e for e in evs if e["type"] == "steering")
        assert st["before"] == {"joy": S.STARTER_MAX} and st["after"] == {"joy": S.STARTER_MAX * S.DECAY} and st["turn"] == 1
        plain = sse(post(base + "/api/generate", {**body, "steer": None}))
        assert not any(e["type"] == "steering" for e in plain)
        r = json.loads(post(base + "/api/steer/extract", {"name": "x", "a": ["the cat"], "b": ["the sun"],
                                                          "layer": 0}))
        assert r["vector"]["layer"] == 0
        r = json.loads(post(base + "/api/steer", {"session": "s1", "op": "drop", "concept": "joy"}))
        assert r["ok"] and r["active"] == [] and r["cooldown"][0]["name"] == "joy"
        with pytest.raises(Exception):
            post(base + "/api/steer", {"session": "bad id!", "op": "apply"})
        # the MCP tools (lens/mcp_server.py)
        from lens import mcp_server as M
        c = M.Client(base)
        r = M.call(c, M.BY_NAME["steer"], {"session": "m1", "op": "apply", "concept": "story", "strength": 6})
        assert r["ok"] and r["active"][0]["name"] == "story"
        g = M.call(c, M.BY_NAME["generate"], {"prompt": "the cat", "steer_session": "m1",
                                               "params": {"max_new": 4, "seed": 1}})
        assert g["steering"]["before"] == {"story": 6.0} and isinstance(g["text"], str)
        assert "story" in [v["name"] for v in M.call(c, M.BY_NAME["steering"], {"session": "m1"})["vectors"]]
    finally:
        httpd.shutdown()


def test_degeneration_fallback(chat, monkeypatch):
    st = S.session(chat, None, "deg")
    st.apply("joy", 5)
    monkeypatch.setattr(S, "is_degenerate", lambda text: True)
    req = {"messages": [{"role": "user", "content": "hi"}], "params": {"max_new": 6, "seed": 1, "temp": 0},
           "steer": {"session": "deg"}}
    evs = list(chat.events(req))
    kinds = [e["type"] for e in evs]
    assert "reset" in kinds and kinds[-2:] == ["steering", "done"]
    s = evs[-2]
    assert s["degenerate"] is not None and s["after"] == {} and s["cooldown"][0]["name"] == "joy"
    # the regenerated reply is the unsteered one
    plain = chat.complete({**req, "steer": None})[0]
    st.reset()
    assert chat.complete(req)[0] == plain


def test_self_steering(chat, monkeypatch):
    """The model's own tool calls (steer: {self: true}) run after its reply; its system text describes the tools."""
    st = S.session(chat, None, "self")
    seen = {}
    real = chat._generate

    def fake(backend, ids, p, stream, max_len, steer=None):
        seen["prompt"] = chat.tok.decode(ids)
        for t in chat.tok.encode(' {"name": "steer", "arguments": {"concept": "joy", "strength": 3}}'):
            stream.push(t)
        yield {"type": "delta", "text": ' {"name": "steer", "arguments": {"concept": "joy", "strength": 3}}'}
        yield real.__self__._done("max", 1, 0.0)
    monkeypatch.setattr(chat, "_generate", fake)
    evs = list(chat.events({"messages": [{"role": "user", "content": "hi"}], "steer": {"session": "self",
                                                                                       "self": True}}))
    s = next(e for e in evs if e["type"] == "steering")
    assert s["results"][0]["ok"] and "steer your own activations" in seen["prompt"]
    assert st.strengths() == {"joy": 3.0} and st.active["joy"].turns_active == 1
