"""Explanation tests of one unit (chat/explain.py, docs/explanations.md) on tiny random models: scores are the trace's
activations, the reference max is the scan's top, the strong rates and the verdict, ablation, bundles, notes, the
HTTP endpoints, the MCP tools and prompts over stdio, the CLI; the inspector's "Audit this unit" button in headless
Chromium with the fake claude (tests/fake_claude.py) when Playwright is available."""

import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from test_chat import post, tiny_tokenizer
from test_chat_claude import CHROME, FAKE, PLAYWRIGHT, Stdio
from test_int_forward import random_float_model

from chat import claude as C
from chat import explain as X
from chat import inspector as I
from chat.engine import HybridRefBackend, RefBackend
from ternary.tokens import BOS
from chat.server import Chat, serve
from tern import intref as R
from tern import intref_hybrid as IH

STORY = ("Once upon a time there was a little cat. The cat liked to play in the sun. One day the dog came to the "
         "park and the cat ran up a tree. ")


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("explain")
    tok = tiny_tokenizer(tmp / "tok.json")
    np.savez(tmp / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    (tmp / "story.txt").write_text(STORY * 12)
    return tmp, tok


def hybrid_ckpt(path, V, D=32, NL=2, H=2, F=6, T=32):
    """A random integer hybrid checkpoint (as tests/test_hybrid_decode.py's ckpt) with V tokens."""
    cfgv = [V, D, NL, H, F, 1, 1, T]
    rng = np.random.default_rng(3)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = path / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    return d


@pytest.fixture
def int_chat(files, tmp_path):
    tmp, tok = files
    m = tmp_path / "m.npz"
    shutil.copy(tmp / "m.npz", m)
    chat = Chat(RefBackend(m), tok)
    X.configure(chat, text=str(tmp / "story.txt"), windows=16, length=32)
    return chat


@pytest.fixture
def hyb_chat(files, tmp_path):
    tmp, tok = files
    chat = Chat(HybridRefBackend(hybrid_ckpt(tmp_path / "hyb", tok.vocab)), tok)
    X.configure(chat, text=str(tmp / "story.txt"), windows=12, length=24)
    return chat


# ------------------------------------------------------------------ units

def test_parse_unit():
    u, s = X.parse_unit("mlp.1.17")
    assert (u.kind, u.layer, u.index, s) == ("mlp", 1, 17, 1) and u.name == "mlp.1.17"
    assert X.parse_unit("mlp.1.17-")[1] == -1 and X.parse_unit("mlp.1.17-", "+")[1] == 1
    assert X.parse_unit("mlp.1.17−")[1] == -1
    u, s = X.parse_unit("codes.0.y3", "neg")
    assert (u.kind, u.family, u.index, s, u.name) == ("codes", "y", 3, -1, "codes.0.y3")
    u, _ = X.parse_unit("dict:resid.1:12+")
    assert (u.kind, u.site, u.layer, u.index) == ("dict", "resid.1", 1, 12)
    assert X.unit_spec(u, -1) == "dict:resid.1:12-"
    for bad in ("mlp.1", "neuron 5", "codes.0.z1", "mlp.a.b", ""):
        with pytest.raises(ValueError):
            X.parse_unit(bad)
    with pytest.raises(ValueError):
        X.parse_unit("mlp.0.1", "up")


def test_unit_checks(int_chat, hyb_chat):
    ex = X.of(int_chat)
    with pytest.raises(ValueError, match="hidden units"):
        ex.score(None, "mlp.1.96", "+", ["the cat"])
    with pytest.raises(ValueError, match="layer"):
        ex.score(None, "mlp.2.0", "+", ["the cat"])
    with pytest.raises(ValueError, match="codes"):
        X.of(hyb_chat).score(None, "mlp.0.1", "+", ["the cat"])
    with pytest.raises(ValueError, match="mlp"):
        ex.score(None, "codes.0.x1", "+", ["the cat"])


# ------------------------------------------------------------------ scores, the reference

@pytest.mark.parametrize("which,unit", [("int", "mlp.1.5"), ("int", "mlp.0.40"), ("hyb", "codes.1.x2"),
                                        ("hyb", "codes.0.y4")])
def test_score_is_the_trace(which, unit, int_chat, hyb_chat):
    chat = int_chat if which == "int" else hyb_chat
    ex = X.of(chat)
    u, _ = X.parse_unit(unit)
    col = X.column(ex.ref(None), u)
    texts = ["the cat sat in the sun", "Once upon a time", "a dog"]
    rows = [[BOS] + chat.tok.encode(t) for t in texts]
    acts = ex.acts(None, u, rows)                               # batched, padded
    for ids, a in zip(rows, acts):
        tr = I.trace(chat.backend, ids)
        assert np.array_equal(a, np.asarray(tr.ffn[u.layer][:, col], np.float64))
    for pole in (1, -1):
        out = ex.score(None, unit, pole, texts)
        for r, a in zip(out["results"], acts):
            assert r["max"] == pole * a[1:].max() if pole > 0 else r["max"] == (-a[1:]).max()
            assert r["pos"] == 1 + int(np.argmax(pole * a[1:])) and r["raw"] == a[r["pos"]]
            assert r["share"] == pytest.approx(r["max"] / out["reference"]["max"]) if out["reference"]["max"] > 0 \
                else r["share"] is None
            assert [x[1] for x in r["tokens"]] == pytest.approx(a, abs=1e-5)
            if which == "int":
                assert "regime" in r and r["regime"].startswith("gate")
        assert out["pole"] == ("+" if pole > 0 else "-") and "quick scan" in out["reference"]["source"]


def test_score_dictionary_feature(int_chat):
    class Fake:                                                 # a dictionary: the first 4 residual dims
        layer, F, meta = 0, 4, {}

        def encode(self, x):
            return np.asarray(x, np.float64)[:, :4] * 2.0
    int_chat.dicts[int_chat.default] = {"resid.0": Fake()}
    ex = X.of(int_chat)
    ids = [BOS] + int_chat.tok.encode("the cat sat")
    a = ex.acts(None, X.parse_unit("dict:resid.0:2")[0], [ids])[0]
    assert np.allclose(a, 2.0 * I.trace(int_chat.backend, ids).x[1][:, 2])
    out = ex.score(None, "dict:resid.0:2", "-", ["the cat sat"])
    assert out["results"][0]["max"] == pytest.approx(-a[1:].min())
    sc = ex.scan_api(None, "dict:resid.0:2", "+", k=3)
    assert sc["reference"]["max"] == sc["contexts"][0]["act"]
    with pytest.raises(ValueError):
        ex.score(None, "dict:resid.0:9", "+", ["x"])


def test_reference_is_the_scan_top(int_chat, tmp_path):
    ex = X.of(int_chat)
    for unit in ("mlp.1.5", "mlp.0.7-"):
        u, s = X.parse_unit(unit)
        sc = ex.scan_api(None, unit, k=5)
        acts = [c["act"] for c in sc["contexts"]]
        assert acts == sorted(acts, reverse=True) and sc["reference"]["max"] == acts[0]
        assert len({c["window"] for c in sc["contexts"]}) == len(acts)          # one context per window
        # the top is the maximum over all windows of the pole-signed activation (BOS excluded)
        ws = ex.model_windows(None)
        best = max(s * a[1:].max() if s > 0 else (-a[1:]).max() for a in ex.acts(None, u, ws))
        assert sc["reference"]["max"] == pytest.approx(best)
        top = sc["contexts"][0]
        assert s * ex.acts(None, u, [ws[top["window"]]])[0][top["pos"]] == pytest.approx(top["act"])
        assert top["tokens"][top["pos"] - max(1, top["pos"] - 24)][1] * s == pytest.approx(top["act"], abs=1e-5)
        # a score's reference is that scan's top
        assert ex.score(None, unit, None, ["the cat"])["reference"]["max"] == sc["reference"]["max"]
    # the scan file: written, then read by an explainer without windows
    full = ex.build_scan(None)
    f = ex.scan_file(None)
    assert f.name == "m.explain_scan.npz"
    full.save(f)
    ex2 = X.Explainer(int_chat)
    ref = ex2.reference(None, X.parse_unit("mlp.1.5")[0], 1)
    assert ref["max"] == pytest.approx(ex.reference(None, X.parse_unit("mlp.1.5")[0], 1)["max"], rel=1e-6)
    assert ref["source"].startswith("scan file") and ref["kind"] == "scan file"
    # no reference at all: scores still come, without shares
    f.unlink()
    ex3 = X.Explainer(int_chat)
    out = ex3.score(None, "mlp.1.5", "+", ["the cat"])
    assert out["reference"]["max"] is None and "--text" in out["reference"]["note"]
    assert out["results"][0]["share"] is None and not out["results"][0]["strong"]
    with pytest.raises(ValueError, match="no reference"):
        ex3.scan_api(None, "mlp.1.5")


# ------------------------------------------------------------------ the test's numbers

def test_strong_rate_and_verdict():
    rep = X.report({"positives": [0.9, 0.5, 0.31, 0.29, 0.6], "near_misses": [0.1, 0.0, 0.35, 0.05, 0.2],
                    "distant": [0.0, 0.01, 0.4], "blind": [1.2]}, 2.0)
    assert rep["strong_rate"] == {"positives": 0.8, "near_misses": 0.2, "distant": pytest.approx(1 / 3)}
    # pairs: 0.9, 0.5, 0.6 beat all 5; 0.31 beats 4 (not 0.35); 0.29 beats 4
    assert rep["separation"] == pytest.approx((5 + 5 + 4 + 4 + 5) / 25)
    assert rep["verdict"] == "wins" and any("distant" in w for w in rep["warnings"])
    assert X.report({"positives": [0.5, 0.4], "near_misses": [0.6, 0.45]}, 1)["verdict"] == "loses"
    assert X.report({"positives": [0.5, 0.4, 0.1], "near_misses": [0.2, 0.05, 0.45]}, 1)["verdict"] == "ties"
    assert X.report({"positives": [0.9, 0.8], "near_misses": [0.85, 0.1]}, 1)["verdict"] == "ties"     # sep 0.75
    assert X.report({"positives": [0.9, 0.8], "near_misses": [0.85, 0.7]}, 1)["verdict"] == "loses"    # rates equal
    assert X.report({"positives": [0.31, 0.2, 0.1, 0.0, 0.05], "near_misses": [0.0] * 5}, 1)["verdict"] == "loses"
    assert X.report({"positives": [0.9]}, 1)["verdict"] == "untested"
    assert X.separation([0.5], [0.5]) == 0.5 and X.rate([None, 0.3, 0.1]) == 0.5
    assert X.regime(-1, -2, 0.5).endswith("(double-negative echo)") and X.regime(1, -2, -0.5) == "gate+ up-"


def test_explain_test(int_chat):
    ex = X.of(int_chat)
    pos, near, far = ["the cat ran", "a cat in the sun"], ["the dog ran", "a tree"], ["seven plus eight"]
    t = ex.test(None, "mlp.1.5", "+", "cats", pos, near, far, "cat cat cat")
    sc = ex.score(None, "mlp.1.5", "+", pos + near + far + ["cat cat cat"])["results"]
    shares = [r["share"] for r in sc]
    assert t["strong_rate"]["positives"] == X.rate(shares[:2]) and t["strong_rate"]["near_misses"] == X.rate(shares[2:4])
    assert t["separation"] == X.separation(shares[:2], shares[2:4])
    assert t["blind"]["ratio_to_corpus_max"] == pytest.approx(sc[-1]["max"] / t["reference"]["max"])
    assert t["verdict"] == X.verdict(t["strong_rate"]["positives"], t["strong_rate"]["near_misses"], t["separation"])
    assert [r["text"] for r in t["results"]["near_misses"]] == near and t["explanation"] == "cats"
    with pytest.raises(ValueError):
        ex.test(None, "mlp.1.5", "+", "x")


def test_ablate(int_chat, hyb_chat):
    texts = ["the cat sat in the sun", "a dog"]
    for chat, unit, other, later in ((int_chat, "mlp.1.5", "mlp.0.3", "mlp.1.6"),
                                     (hyb_chat, "codes.1.x2", "codes.0.y1", "codes.1.y0")):
        ex = X.of(chat)
        base = ex.score(None, unit, "+", texts)
        same = ex.score(None, unit, "+", texts, ablate=[])
        assert [r["tokens"] for r in same["results"]] == [r["tokens"] for r in base["results"]]
        assert [r["tokens"] for r in ex.score(None, unit, "+", texts, ablate=[later])["results"]] == \
            [r["tokens"] for r in base["results"]]                     # a unit of the same layer: no effect
        zero = ex.score(None, unit, "+", texts, ablate=[unit])
        assert all(x[1] == 0 for r in zero["results"] for x in r["tokens"])
        moved = ex.score(None, unit, "+", texts, ablate=[other])
        assert moved["ablate"] == [other]
        assert [r["tokens"] for r in moved["results"]] != [r["tokens"] for r in base["results"]]
        with pytest.raises(ValueError):
            ex.score(None, unit, "+", texts, ablate=["dict:resid.0:1"])


@pytest.mark.parametrize("which,unit", [("int", "mlp.1.5"), ("int", "mlp.1.11-"), ("hyb", "codes.1.x2")])
def test_bundles(which, unit, int_chat, hyb_chat):
    chat = int_chat if which == "int" else hyb_chat
    ex = X.of(chat)
    b = ex.bundles(None, unit, top=12)
    assert 2 <= len(b["bundles"]) <= 4 and b["top_units"] == 12 and 0 < b["coverage"] <= 1
    members = [x["unit"] for g in b["bundles"] for x in g["units"]]
    assert len(members) == len(set(members)) == 12
    # the union covers the unit's top upstream edges at the primary (corpus top) context
    u, s = X.parse_unit(unit)
    sc = ex.scan(None, u)
    _, w, p = sc.top(u, s, 1)[0]
    E = X.unit_edges(chat.backend, sc.windows[w][:p + 1], u.layer, X.column(ex.ref(None), u), s).sum(1)
    order = np.argsort(-np.abs(E).ravel(), kind="stable")[:12]
    width = E.shape[1]
    top = {X.unit_of_column(ex.ref(None), int(i // width), int(i % width)).name for i in order}
    assert top == set(members)
    for g in b["bundles"]:
        assert set(g["ablate"]) == set(members) - {x["unit"] for x in g["units"]}
    # a blind maximum per bundle: score with the other bundles ablated
    out = ex.score(None, unit, None, ["the cat ran up a tree"], ablate=b["bundles"][0]["ablate"])
    assert out["results"][0]["share"] is not None
    # with a text and position of one's own
    bt = ex.bundles(None, unit, text="the cat ran up a tree", pos=3, top=6)
    assert bt["context"]["source"] == "text" and bt["context"]["pos"] == 3 and 2 <= len(bt["bundles"]) <= 4
    with pytest.raises(ValueError, match="layer 0"):
        ex.bundles(None, unit.replace(".1.", ".0."))


def test_edges_add_up(int_chat):
    """The edges of layer 0's units equal the direct effect of each unit's share of the FFN output (a check of the
    signs and scales): their sum is the direct effect of the whole layer-0 FFN output on the frozen pre-activation."""
    from chat import attribution as A
    ex = X.of(int_chat)
    ids = [BOS] + int_chat.tok.encode("the cat ran up a tree")
    u = X.parse_unit("mlp.1.5")[0]
    E = X.unit_edges(int_chat.backend, ids, 1, 5, 1)[0]                 # (T, F)
    lin = A.linearize(int_chat.backend, ids)
    y0 = lin.x[1] - lin.mid[0]
    # the direct effect of y0 through layer 1's attention and the identity, on c * w . mid[1] at the last position
    tr = lin.trace
    t = len(ids) - 1
    G = np.zeros((1, len(ids), y0.shape[1]))
    M = ex.ref(None).M
    real = M["layers.1.up.codes"].astype(np.float64) * (float(M["layers.1.up.scale"]) / 2.0 ** R.F_W)
    rms = np.sqrt((lin.mid[1][t] ** 2).mean() + A.EPS)
    w = M["layers.1.mlp_norm"] / 2.0 ** R.F_G / rms * real[5]
    c = tr.ffn[1][t, 5] / (lin.mid[1][t] @ w)
    G[0, t] = c * w
    G = G + lin.layers[1].vjp(G)
    assert E.sum() == pytest.approx(float((G[0] * y0).sum()), rel=0.05, abs=1e-3)
    assert u.layer == 1


# ------------------------------------------------------------------ notes, HTTP, MCP

@pytest.fixture
def served(int_chat):
    httpd = serve(int_chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", int_chat
    httpd.shutdown()


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read())


def status(url, body):
    try:
        post(url, body)
        return 200
    except urllib.error.HTTPError as e:
        return e.code


def test_notes_roundtrip(int_chat):
    ex = X.of(int_chat)
    assert ex.notes(None)["notes"] == []
    a = ex.add_note(None, "mlp.1.5-", None, "fires on cat after the", {"verdict": "wins", "strong_rate": {"positives": 0.8}})
    ex.add_note(None, "mlp.1.5", "+", "something else", None)
    ex.add_note(None, "mlp.0.2", "+", "a third", [1, 2])
    f = Path(a["file"])
    assert f.name == "explanations.jsonl" and f.parent == Path(int_chat.backend.info["path"]).parent
    assert len(f.read_text().splitlines()) == 3
    got = ex.notes(None, "mlp.1.5")["notes"]
    assert [n["explanation"] for n in got] == ["fires on cat after the", "something else"]
    assert got[0]["pole"] == "-" and got[0]["results"]["verdict"] == "wins" and got[0]["unit"] == "mlp.1.5"
    assert [n["explanation"] for n in ex.notes(None, "mlp.1.5-")["notes"]] == ["fires on cat after the"]
    assert ex.notes(None, limit=1)["notes"][0]["results"] == [1, 2] and ex.notes(None)["total"] == 3
    with pytest.raises(ValueError):
        ex.add_note(None, "mlp.1.5", "+", "  ")


def test_http(served):
    base, chat = served
    s = json.loads(post(base + "/api/explain/score", {"unit": "mlp.1.5", "pole": "-", "texts": ["the cat", "a dog"]}))
    assert s["pole"] == "-" and len(s["results"]) == 2 and s["reference"]["max"] is not None
    sc = json.loads(post(base + "/api/explain/scan", {"unit": "mlp.1.5-", "k": 3}))
    assert len(sc["contexts"]) == 3 and sc["reference"]["max"] == s["reference"]["max"]
    t = json.loads(post(base + "/api/explain/test", {"unit": "mlp.1.5", "explanation": "e", "positives": ["the cat"],
                                                      "near_misses": ["a dog"], "distant": ["x"], "blind": "cat"}))
    assert t["verdict"] in ("wins", "ties", "loses") and "blind" in t
    b = json.loads(post(base + "/api/explain/bundles", {"unit": "mlp.1.5", "top": 8}))
    assert 2 <= len(b["bundles"]) <= 4
    n = json.loads(post(base + "/api/explain/notes", {"unit": "mlp.1.5", "pole": "+", "explanation": "cats",
                                                       "results": {"verdict": t["verdict"]}}))
    assert n["stored"]
    assert get(base + "/api/explain/notes?unit=mlp.1.5")["notes"][-1]["explanation"] == "cats"
    assert json.loads(post(base + "/api/explain/notes", {"unit": "mlp.1.5"}))["total"] == 1
    for body in ({}, {"unit": "mlp.9.0", "texts": ["x"]}, {"unit": "bad", "texts": ["x"]}, {"unit": "mlp.0.1"}):
        assert status(base + "/api/explain/score", body) == 400
    assert status(base + "/api/explain/nothing", {}) == 404
    assert status(base + "/api/explain/score", {"unit": "dict:resid.0:1", "texts": ["x"]}) in (404, 501)


def test_mcp_tools_and_prompts(served):
    base, chat = served
    c = Stdio(base)
    try:
        r = c.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "test", "version": "0"}})["result"]
        assert r["capabilities"]["prompts"] == {"listChanged": False} and "tools" in r["capabilities"]
        assert "explanation protocol" in r["instructions"]
        tools = {t["name"]: t for t in c.rpc("tools/list")["result"]["tools"]}
        for name in ("explain_score", "explain_scan", "explain_test", "explain_bundles", "explain_notes"):
            assert name in tools, name
        d = tools["explain_test"]["description"]
        for phrase in ("specific enough to lose", "BEFORE scoring", "explanation only", "30%"):
            assert phrase in d, phrase
        assert "double-negative" in tools["explain_score"]["description"]
        assert "negative" in tools["explain_scan"]["description"] or "pole" in tools["explain_scan"]["description"]
        assert "Check both poles" in json.dumps(tools["explain_scan"]["inputSchema"])

        sc, err = c.tool("explain_scan", unit="mlp.1.5", k=4)
        assert not err and len(sc["contexts"]) == 4 and sc["reference"]["max"] == sc["contexts"][0]["act"]
        s, err = c.tool("explain_score", unit="mlp.1.5", texts=["the cat", "a dog"])
        assert not err and s["results"][0]["tokens"][0][0] == "<|endoftext|>"
        direct = X.of(chat).score(None, "mlp.1.5", "+", ["the cat", "a dog"])
        assert [r["max"] for r in s["results"]] == pytest.approx([r["max"] for r in direct["results"]], rel=1e-3)
        t, err = c.tool("explain_test", unit="mlp.1.5", explanation="cats", positives=["the cat"],
                        near_misses=["a dog"], distant=["seven"], blind="cat cat")
        assert not err and t["verdict"] in ("wins", "ties", "loses") and "tokens" not in json.dumps(t["results"])
        b, err = c.tool("explain_bundles", unit="mlp.1.5", top=6)
        assert not err and 2 <= len(b["bundles"]) <= 4
        n, err = c.tool("explain_notes", unit="mlp.1.5", explanation="cats", results={"verdict": t["verdict"]})
        assert not err and n["stored"]
        lst, err = c.tool("explain_notes", unit="mlp.1.5")
        assert not err and lst["notes"][-1]["explanation"] == "cats"
        bad, err = c.tool("explain_score", unit="mlp.7.0", texts=["x"])
        assert err and "layer" in bad["error"]

        ps = c.rpc("prompts/list")["result"]["prompts"]
        audit = next(p for p in ps if p["name"] == "audit_neuron")
        assert [a["name"] for a in audit["arguments"]] == ["unit", "pole", "model"]
        assert audit["arguments"][0]["required"] and "get" not in audit
        g = c.rpc("prompts/get", {"name": "audit_neuron", "arguments": {"unit": "mlp.1.5-"}})["result"]
        (msg,) = g["messages"]
        assert msg["role"] == "user" and msg["content"]["type"] == "text"
        text = msg["content"]["text"]
        assert 'explain_scan(unit="mlp.1.5", pole="-"' in text and "near misses" in text and "explain_notes" in text
        assert "double-negative" in text and "30%" in text
        assert c.rpc("prompts/get", {"name": "audit_neuron", "arguments": {}})["error"]["code"] == -32602
        assert c.rpc("prompts/get", {"name": "nope"})["error"]["code"] == -32602
    finally:
        c.close()


def test_panel_system_prompt():
    for phrase in ("explain_", "specific enough to lose", "BEFORE scoring", "30%", "explain_notes"):
        assert phrase in C.SYSTEM


# ------------------------------------------------------------------ the CLI

def test_cli(files, tmp_path, capsys):
    tmp, _ = files
    m = tmp_path / "m.npz"
    shutil.copy(tmp / "m.npz", m)
    spec = {"explanation": "the cat", "positives": ["the cat", "a cat ran"], "near_misses": ["the dog", "a tree"],
            "distant": ["seven plus eight"], "blind": "cat cat cat"}
    (tmp_path / "t.json").write_text(json.dumps(spec))
    args = ["--model", str(m), "--tokenizer", str(tmp / "tok.json"), "--text", str(tmp / "story.txt"),
            "--windows", "16", "--len", "32"]
    X.main(["audit", *args, "--unit", "mlp.1.5", "--pole", "+", "--k", "3"])
    out = capsys.readouterr().out
    assert "reference max" in out and "#0" in out and "#2" in out and '"near_misses"' in out      # the template
    X.main(["audit", *args, "--unit", "mlp.1.5", "--tests", str(tmp_path / "t.json"), "--note"])
    out = capsys.readouterr().out
    assert "verdict" in out and "positives:" in out and "blind maximum" in out and "explanations.jsonl" in out
    X.main(["scan", *args])
    assert (tmp_path / "m.explain_scan.npz").exists()
    X.main(["audit", "--model", str(m), "--tokenizer", str(tmp / "tok.json"), "--unit", "mlp.1.5", "--k", "2"])
    assert "scan file" in capsys.readouterr().out
    r = subprocess.run([sys.executable, "-m", "chat.explain", "audit", *args, "--unit", "mlp.1.5", "--tests",
                        str(tmp_path / "t.json"), "--json"], capture_output=True, text=True, cwd=Path(__file__).parent.parent,
                       timeout=300)
    assert r.returncode == 0, r.stderr
    rep = json.loads(r.stdout[r.stdout.index("\n{") + 1:])
    assert rep["verdict"] in ("wins", "ties", "loses") and set(rep["results"]) == {"positives", "near_misses", "distant",
                                                                                     "blind"}


# ------------------------------------------------------------------ the inspector's button, in headless Chromium

UI_SCRIPT = r"""
const { chromium } = require(process.env.PW_DIR + "/node_modules/playwright");
(async () => {
  const [base, shots] = process.argv.slice(2);
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  const errors = [], out = {};
  for (const [name, opts] of [["wide", { viewport: { width: 1280, height: 900 } }], ["phone", { viewport: { width: 390, height: 844 } }]]) {
    const ctx = await browser.newContext(opts);
    const p = await ctx.newPage();
    p.on("pageerror", e => errors.push(String(e)));
    p.on("console", m => { if (m.type() === "error" && !m.text().startsWith("Failed to load resource")) errors.push(m.text()); });
    p.on("response", r => { if (r.status() >= 400 && !r.url().endsWith("/favicon.ico") && !r.url().includes("/api/dicts")) errors.push(`${r.status()} ${r.url()}`); });
    await p.goto(base + "/inspect");
    await p.waitForSelector("#claude-open:not([hidden])");
    await p.click('[data-tab="act"]');
    await p.selectOption("#source", "text");
    await p.fill("#text", "Once upon a time there was a little cat. The cat liked to play in the sun.");
    await p.click("#run");
    await p.waitForSelector("#toks .tok");
    await p.locator("#toks .tok").nth(4).click();
    await p.waitForSelector("#audit-btn");
    out[name + "_chips"] = await p.locator("#auditbox .chip").allTextContents();
    out[name + "_first"] = await p.inputValue("#audit-unit");
    await p.locator("#auditbox .chip").nth(1).click();
    const want = await p.inputValue("#audit-unit");
    out[name + "_pressed"] = await p.locator('#auditbox .chip[aria-pressed="true"]').count();
    await p.locator("#auditbox").scrollIntoViewIfNeeded();
    await p.screenshot({ path: `${shots}/explain_audit_${name}.png` });
    await p.click("#audit-btn");
    out[name + "_panel"] = await p.isVisible("#claude-panel");
    out[name + "_q"] = await p.inputValue("#cl-q");
    out[name + "_want"] = want;
    await p.screenshot({ path: `${shots}/explain_panel_${name}.png` });
    if (name === "wide") {
      await p.keyboard.press("Enter");
      await p.waitForSelector(".cl-meta", { timeout: 60000 });
      out.answer = await p.textContent(".cl-ans");
      await p.click("#cl-close");
      // a click on the FFN rows (layer 0 row) selects that unit
      const c = p.locator("#posbox canvas.px").last();
      const b = await c.boundingBox();
      await c.click({ position: { x: b.width * 0.5, y: b.height * 0.25 } });
      await p.waitForFunction(() => document.querySelector("#auditbox h2") && document.querySelector("#auditbox h2").textContent.includes("layer 0"));
      out.canvas_unit = await p.inputValue("#audit-unit");
    }
    out[name + "_scroll"] = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    await ctx.close();
  }
  // without --claude there is no button
  await browser.close();
  console.log(JSON.stringify({ errors, out }));
})().catch(e => { console.log(JSON.stringify({ errors: ["driver: " + e.stack], out: {} })); process.exit(0); });
"""


@pytest.mark.skipif(not (PLAYWRIGHT and Path(PLAYWRIGHT, "node_modules", "playwright").exists() and Path(CHROME).exists()
                         and shutil.which("node")), reason="set TERN_PLAYWRIGHT to a directory with playwright installed")
def test_ui_audit_button(served, tmp_path, monkeypatch):
    base, chat = served
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "argv.jsonl"))
    chat.claude = C.Claude(base, command=[sys.executable, str(FAKE)], timeout=60)
    shots = Path(os.environ.get("TERN_SCREENSHOTS") or tmp_path)
    shots.mkdir(parents=True, exist_ok=True)
    (tmp_path / "ui.js").write_text(UI_SCRIPT)
    try:
        r = subprocess.run(["node", str(tmp_path / "ui.js"), base, str(shots)], capture_output=True, text=True,
                           timeout=300, env={**os.environ, "PW_DIR": PLAYWRIGHT, "CHROME": CHROME})
    finally:
        chat.claude = None
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["errors"] == [], res["errors"]
    o = res["out"]
    for name in ("wide", "phone"):
        assert 1 <= len(o[name + "_chips"]) <= 6 and all(c.startswith("mlp.") for c in o[name + "_chips"])
        assert o[name + "_first"].startswith("mlp.") and o[name + "_first"][-1] in "+-"
        assert o[name + "_pressed"] == 1 and o[name + "_panel"]
        assert o[name + "_q"] == f"Audit {o[name + '_want']} using the explanation protocol"
        assert o[name + "_scroll"] <= 0
    assert "Let me look" in o["answer"]
    assert o["canvas_unit"].startswith("mlp.0.")
    argv = json.loads((tmp_path / "argv.jsonl").read_text().splitlines()[-1])["argv"]
    assert f"Audit {o['wide_want']} using the explanation protocol" in argv[1]
    assert "explain_" in argv[argv.index("--append-system-prompt") + 1]
